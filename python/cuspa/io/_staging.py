# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode Parquet row groups on worker threads, ahead of the GPU.

A batch is a run of row groups whose columns land in one slot of page-locked
memory: ``x`` and ``y`` as stored, and the gene column as the codes of each
row group's own dictionary. The GPU interleaves the coordinates and maps the
codes, so no Python thread touches a row, and the slots carry results back.
"""

from __future__ import annotations

import contextlib
import mmap
import queue
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import _core

# Rows of a batch: large enough that kernel launches and merges stay rare,
# small enough that its page-locked slot is quick to allocate.
_BATCH_ROWS = 1 << 23
# Slots beyond those decoding ahead: one in upload, the others carry results out.
_SPARE_SLOTS = 6
# The least bytes of a slot: a small table over many cells still has a large
# count matrix, which the slots carry to the host.
_SLOT_BYTES = 1 << 20
# A pair result asks for this size or more at first, and at least doubles as it fills.
_PAIRS_BYTES = 64 << 20


class Unreadable(Exception):
    """A read by row group that cannot go on: the points are read as before."""


def _encode(names, column, out):
    """Copy the dictionary codes of a gene column to ``out``.

    Returns ``(rows, ids)`` per chunk, where ``ids`` holds, for each entry of
    the chunk's dictionary, its id in the name table that the reader threads
    share. A missing gene has the code -1.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    segments = []
    start = 0
    for chunk in column.chunks:
        codes = chunk.indices
        if codes.null_count:
            codes = pc.fill_null(codes.cast(pa.int32()), -1)
        stop = start + len(chunk)
        out[start:stop] = codes.to_numpy(zero_copy_only=False)
        # The table takes 32-bit offsets, and some writers store large strings.
        entries = chunk.dictionary.cast(pa.string())
        ids = np.empty(len(entries), np.int32)
        if len(entries):
            _, offsets, data = entries.buffers()
            offsets = np.frombuffer(offsets, np.int32, len(ids) + 1, 4 * entries.offset)
            data = np.frombuffer(b"" if data is None else data, np.uint8)
            names.intern(offsets, data, ids)
        segments.append((stop - start, ids))
        start = stop
    return segments


class Stage(contextlib.AbstractContextManager):
    """Read a :class:`~cuspa.io._points.RowGroups` plan in batches, in source order.

    Worker threads decode the batches ahead into free slots, and copy results
    out of slots. Uploads, kernels and downloads share the current CUDA
    stream, so each waits for the one before. ``names`` is the ``NameTable``
    of a plan whose gene column is read.
    """

    def __init__(self, plan, cp, *, names=None, result_bytes=0):
        """Size the batches, the slots and the read-ahead: nothing is read yet."""
        import pyarrow as pa

        self._plan = plan
        self._cp = cp
        self._names = names
        # The columns of a slot in use: none of x and y where the plan has none.
        self._held = slice(0 if "x" in plan.columns else 2, 2 + (names is not None))
        self.stream = cp.cuda.get_current_stream()
        # The flags of the gene ids that rows refer to.
        self._seen = cp.zeros(0, cp.uint8)
        total = sum(plan.rows)
        # A batch holds whole row groups, and a small table is one batch.
        self.batch_rows = max([min(_BATCH_ROWS, total), *plan.rows, 1])
        # A slot holds the columns of a batch, or ``result_bytes`` per row.
        width = 2 * plan.dtype.itemsize + (0 if names is None else 4)
        self.slot_bytes = max(self.batch_rows * max(result_bytes, width), _SLOT_BYTES)
        workers = max(1, pa.cpu_count())
        # Decode enough batches ahead of the GPU to keep every worker busy.
        per_batch = max(1, self.batch_rows * len(plan.rows) // max(1, total))
        self._ahead = min(8, max(2, -(-workers // per_batch)))
        self._unmade = self._ahead + _SPARE_SLOTS
        self.free = queue.SimpleQueue()
        self._tasks = []
        self._pool = ThreadPoolExecutor(workers)

    def __exit__(self, kind, error, trace):
        """Stop the workers and wait for the device, before any other read."""
        # Both use the slots and the arrays of the caller, whose memory the
        # next reader gets.
        self._pool.shutdown(wait=True, cancel_futures=True)
        with contextlib.suppress(Exception):
            self.stream.synchronize()
        # CuPy without a memory pool says that the device is full in a
        # RuntimeError: no room, which the callers know as a MemoryError.
        if str(error).startswith("cudaErrorMemoryAllocation"):
            raise MemoryError(str(error)) from error

    def acquire(self):
        """Take a free slot: a new one at first, then one that is handed back."""
        if not self._unmade or not self.free.empty():
            return self.free.get()
        self._unmade -= 1
        try:
            return self._cp.cuda.alloc_pinned_memory(self.slot_bytes)
        except (MemoryError, self._cp.cuda.runtime.CUDARuntimeError):
            # A host that cannot lock the pages still reads, from plain memory.
            return np.empty(self.slot_bytes, np.uint8)

    def _slot_columns(self, slot):
        """The x, y and gene code columns that a slot holds."""
        x, y = np.ndarray((2, self.batch_rows), self._plan.dtype, slot)
        if self._names is None:
            return x, y
        return x, y, np.ndarray(self.batch_rows, np.int32, slot, 2 * x.nbytes)

    def _read(self, index, slot, start, stop):
        """Decode row group ``index`` into rows of a slot, on a worker thread."""
        table = self._plan.read(index)
        if table.num_rows != stop - start:
            raise ValueError("number of points changed while reading the points")
        x, y, *codes = self._slot_columns(slot)
        for out, name in ((x, "x"), (y, "y"))[self._held]:
            chunks = table.column(name).chunks
            arrays = [chunk.to_numpy(zero_copy_only=False) for chunk in chunks]
            np.concatenate(arrays, out=out[start:stop])
        if self._names is None:
            return []
        return _encode(self._names, table.column("gene"), codes[0][start:stop])

    def columns(self, batches=1):
        """Yield ``(columns, segments)`` on the device, ``batches`` at a time.

        The columns of the plan, of x, y and the gene codes, are views that the
        next step overwrites. ``segments`` is what :meth:`gene_ids` takes.
        """
        cp, plan = self._cp, self._plan
        kinds = [plan.dtype, plan.dtype, np.int32][self._held]
        device = [cp.empty(batches * self.batch_rows, kind) for kind in kinds]
        pieces = deque(enumerate(plan.rows))
        pending = deque()
        filled, parts = 0, []
        while pieces or pending:
            # Keep batches decoding ahead: each fills a slot with whole row groups.
            while pieces and len(pending) <= self._ahead:
                slot = self.acquire()
                rows, reads = 0, []
                while pieces and (not reads or rows + pieces[0][1] <= self.batch_rows):
                    index, count = pieces.popleft()
                    stop = rows + count
                    reads.append(self._pool.submit(self._read, index, slot, rows, stop))
                    rows = stop
                pending.append((slot, rows, reads))
            slot, rows, reads = pending.popleft()
            try:
                segments = [part for read in reads for part in read.result()]
            except Exception as error:
                # Whatever a file does to a worker, the reader that takes any
                # file reads it, or reports what is wrong with it. The reads
                # hold the error, and the error this frame with its arrays.
                reads.clear()
                raise Unreadable from error
            if filled + rows > len(device[0]):
                yield [column[:filled] for column in device], parts
                filled, parts = 0, []
            hosts = self._slot_columns(slot)[self._held]
            for column, host in zip(device, hosts, strict=True):
                column[filled : filled + rows].set(host[:rows], stream=self.stream)
            # The copies end before a worker writes the slot again.
            self.stream.synchronize()
            self.free.put(slot)
            filled += rows
            parts += segments
        if filled:
            yield [column[:filled] for column in device], parts

    def gene_ids(self, codes, parts, out):
        """Map the dictionary codes of a batch to ids of the name table."""
        cp = self._cp
        if len(self._names) > len(self._seen):
            # The workers add names while the device maps: leave room for them.
            grown = cp.zeros(2 * len(self._names), cp.uint8)
            grown[: len(self._seen)] = self._seen
            self._seen = grown
        bounds = np.zeros((2, len(parts) + 1), np.int64)
        np.cumsum([(rows, len(ids)) for rows, ids in parts], axis=0, out=bounds.T[1:])
        if bounds[1, -1] > 2**31 - 1:
            # The kernel takes int32 offsets. The bounded batches have no tables.
            raise MemoryError("gene dictionaries exceed the staged lookup table")
        lookup = cp.asarray(np.concatenate([ids for _, ids in parts]))
        rows, tables = cp.asarray(bounds.astype(np.int32))
        _core.map_codes(codes, rows, tables, lookup, out, self._seen, self.stream.ptr)

    def genes(self):
        """Sort the names that occur; return them with the rank of every id.

        The ids are numbered as the threads meet the names, which differs
        from run to run, and a name whose rows a filter drops is no gene.
        """
        names = self._names.names()
        order = np.flatnonzero(self._seen[: len(names)].get()).tolist()
        order.sort(key=names.__getitem__)
        rank = np.full(len(names), -1, np.int32)
        rank[order] = np.arange(len(order), dtype=np.int32)
        return [names[i] for i in order], rank

    def submit(self, function, *args):
        """Run ``function`` on a worker; :meth:`wait` collects it."""
        self._tasks.append(self._pool.submit(function, *args))

    def wait(self):
        """Finish every submitted task."""
        tasks, self._tasks = self._tasks, []
        for task in tasks:
            task.result()

    def _copy(self, out, block, slot, at=None):
        """Copy a block of a slot to a result, or to a mapping ``at`` a byte."""
        try:
            if at is not None:
                # A view of a mapping ends with the task: no resize sees it.
                out = np.frombuffer(out, block.dtype, block.size, at)
            out[:] = block.reshape(out.shape)
        finally:
            # wait() reports a failed copy. The readers need its slot meanwhile.
            self.free.put(slot)

    def download(self, device, out):
        """Copy a 1-D device array to ``out`` through the slots; workers finish it."""
        step = self.slot_bytes // device.itemsize
        for start in range(0, len(device), step):
            slot = self.acquire()
            block = np.ndarray(min(step, len(device) - start), device.dtype, slot)
            stop = start + len(block)
            device[start:stop].get(out=block, stream=self.stream, blocking=True)
            self.submit(self._copy, out[start:stop], block, slot)


class HostPairs:
    """A growing ``int64[K, 2]`` host result that workers fill side by side.

    The buffer is an anonymous private mapping, which the system moves and
    extends without copying or touching its pages.
    """

    def __init__(self, stage, pairs):
        """Map room for ``pairs`` pairs to start with: untouched pages cost nothing."""
        self._stage = stage
        self._pairs = 0
        self._map = mmap.mmap(-1, mmap.PAGESIZE, flags=mmap.MAP_PRIVATE)
        # Where the system maps less, the result grows as it fills.
        with contextlib.suppress(MemoryError):
            self._resize(max(16 * pairs, _PAIRS_BYTES))

    def _resize(self, size):
        """Map ``size`` bytes, once no worker holds a view of the mapping."""
        self._stage.wait()
        try:
            self._map.resize(size)
        except OSError as error:
            raise MemoryError("insufficient host memory for the pairs") from error
        # A hint: a system without transparent huge pages rejects it.
        with contextlib.suppress(OSError, AttributeError):
            self._map.madvise(mmap.MADV_HUGEPAGE)

    def append(self, page):
        """Download ``page``, a device ``int64[k, 2]``, and queue it for the result."""
        stage = self._stage
        slot = stage.acquire()
        block = np.ndarray(page.shape, np.int64, slot)
        page.get(out=block, stream=stage.stream, blocking=True)
        start, self._pairs = self._pairs, self._pairs + len(block)
        if 16 * self._pairs > len(self._map):
            self._resize(max(16 * self._pairs, 2 * len(self._map)))
        stage.submit(stage._copy, self._map, block, slot, 16 * start)

    def finish(self):
        """Return the pairs, in a mapping cut to their number."""
        if not self._pairs:
            return np.empty((0, 2), np.int64)
        self._resize(16 * self._pairs)
        return np.frombuffer(self._map, np.int64).reshape(-1, 2)
