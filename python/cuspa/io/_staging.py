# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode Parquet row groups on worker threads, ahead of the GPU.

A batch is a run of row groups whose columns land in one slot of page-locked
memory: ``x`` and ``y`` as stored, and the gene column as the codes of each
row group's own dictionary. The GPU maps the codes, so no Python thread touches
a row, and the slots carry results back.
"""

from __future__ import annotations

import contextlib
import mmap
import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import _core
from .._memory import _HostMemoryError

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


class NameTable:
    """Number names in the order in which the reader threads first meet them."""

    def __init__(self, names=()):
        import pyarrow as pa

        self._names = pa.array(names, pa.string())
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._names)

    def names(self):
        """Return the names in the order of their ids."""
        return self._names.to_pylist()

    def intern(self, entries):
        """Return the ids of an Arrow string array, and -1 for a missing name."""
        import pyarrow as pa
        import pyarrow.compute as pc

        # Ids never change, so a table that knows every name needs no lock.
        ids = pc.index_in(entries, value_set=self._names)
        if ids.null_count > entries.null_count:
            with self._lock:
                ids = pc.index_in(entries, value_set=self._names)
                new = entries.filter(pc.and_(pc.is_null(ids), pc.is_valid(entries)))
                new = new.unique()
                new.validate(full=True)  # Raises for a name that is not UTF-8.
                self._names = pa.concat_arrays([self._names, new])
                ids = pc.index_in(entries, value_set=self._names)
        return pc.fill_null(ids, -1).to_numpy(zero_copy_only=False)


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
        # Some writers store large strings.
        ids = names.intern(chunk.dictionary.cast(pa.string()))
        segments.append((stop - start, ids))
        start = stop
    return segments


def _missing_genes(column, segments, codes):
    """Count rows whose gene is null or points to a null dictionary entry."""
    missing = 0
    pos = 0
    for chunk, (rows, ids) in zip(column.chunks, segments, strict=True):
        if (ids < 0).any():
            part = codes[pos : pos + rows]
            missing += int((np.append(ids, np.int32(-1))[part] < 0).sum())
        else:
            missing += int(chunk.indices.null_count)
        pos += rows
    return missing


class Stage(contextlib.AbstractContextManager):
    """Read a :class:`~cuspa.io._points.RowGroups` plan in batches, in source order.

    Worker threads decode the batches ahead into free slots, and copy results
    out of slots. Uploads, kernels and downloads share the current CUDA
    stream, so each waits for the one before. ``names`` is the ``NameTable``
    of a plan whose gene column is read.
    """

    def __init__(self, plan, cp, *, names=None, result_bytes=0, least_bytes=0):
        """Size the batches, the slots and the read-ahead: nothing is read yet.

        A slot holds ``result_bytes`` per row of a batch, and ``least_bytes``.
        """
        import pyarrow as pa

        self._plan = plan
        self._cp = cp
        self._names = names
        self._has_xy = "x" in plan.columns
        self.stream = cp.cuda.get_current_stream()
        # The flags of the gene ids that rows refer to.
        self._seen = cp.zeros(0, cp.uint8)
        # The gene ids that the row groups list, in source order, and their flags.
        self._listed = []
        self._known = np.zeros(0, bool)
        self.missing = 0
        total = sum(plan.rows)
        # A batch holds whole row groups, and a small table is one batch.
        self.batch_rows = max([min(_BATCH_ROWS, total), *plan.rows, 1])
        width = (2 * plan.dtype.itemsize if self._has_xy else 0) + (
            0 if names is None else 4
        )
        width = self.batch_rows * max(result_bytes, width)
        self.slot_bytes = max(width, least_bytes, _SLOT_BYTES)
        self._workers = max(1, pa.cpu_count())
        self._ahead = 2
        self._unmade = self._ahead + _SPARE_SLOTS
        self.free = queue.SimpleQueue()
        self._events = {}
        self._tasks = []
        self._pool = ThreadPoolExecutor(self._workers)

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

    def acquire(self, *, for_download=False):
        """Take a free slot: a new one at first, then one that is handed back."""
        if not self._unmade or not self.free.empty():
            slot = self.free.get()
            # CPU writers must wait for a previous transfer. A download
            # already follows it on the same CUDA stream.
            if not for_download:
                self._events[id(slot)].synchronize()
            return slot
        self._unmade -= 1
        try:
            slot = self._cp.cuda.alloc_pinned_memory(self.slot_bytes)
        except (MemoryError, self._cp.cuda.runtime.CUDARuntimeError):
            # A host that cannot lock the pages still reads, from plain memory.
            slot = np.empty(self.slot_bytes, np.uint8)
        self._events[id(slot)] = self._cp.cuda.Event(disable_timing=True)
        return slot

    def fetch(self, device):
        """Start to copy a device array to a slot.

        Returns the host array in the slot, the slot and the event to wait for.
        """
        slot = self.acquire(for_download=True)
        try:
            block = np.ndarray(device.shape, device.dtype, slot)
            pageable = isinstance(slot, np.ndarray)
            device.get(out=block, stream=self.stream, blocking=pageable)
            event = self._events[id(slot)]
            if not pageable:
                event.record(self.stream)
        except BaseException:
            self.free.put(slot)
            raise
        return block, slot, event

    def _slot_columns(self, slot):
        """The active x, y and/or gene code columns that a slot holds."""
        cols = []
        offset = 0
        if self._has_xy:
            x, y = np.ndarray((2, self.batch_rows), self._plan.dtype, slot)
            cols.extend((x, y))
            offset = 2 * x.nbytes
        if self._names is not None:
            cols.append(np.ndarray(self.batch_rows, np.int32, slot, offset))
        return tuple(cols)

    def _read(self, index, slot, start, stop):
        """Decode row group ``index`` into rows of a slot, on a worker thread."""
        plan = self._plan
        mask = None if plan.gene or plan.masks is None else plan.masks[index]
        table = plan.read(index, filtered=mask is None)
        cols = self._slot_columns(slot)
        if mask is not None:
            if table.num_rows != len(mask):
                raise ValueError("number of points changed while reading the points")
            # Compact directly into the slot. Leave sliced or nullable masks
            # and coordinates that need conversion or concatenation to Arrow.
            x, y = table["x"], table["y"]
            if (
                not mask.offset
                and not mask.null_count
                and x.num_chunks == y.num_chunks == 1
                and not (x.null_count or y.null_count)
            ):
                _core.filter_points(
                    x.chunk(0).to_numpy(),
                    y.chunk(0).to_numpy(),
                    np.frombuffer(mask.buffers()[1], np.uint8, (len(mask) + 7) // 8),
                    cols[0][start:stop],
                    cols[1][start:stop],
                )
                return [], 0
            table = table.filter(mask)
        if table.num_rows != stop - start:
            raise ValueError("number of points changed while reading the points")
        pos = 0
        if self._has_xy:
            for out, name in ((cols[0], "x"), (cols[1], "y")):
                at = start
                for chunk in table.column(name).chunks:
                    arr = chunk.to_numpy(zero_copy_only=False)
                    end = at + len(arr)
                    out[at:end] = arr
                    at = end
            pos = 2
        if self._names is None:
            return [], 0
        column = table.column("gene")
        codes = cols[pos][start:stop]
        segments = _encode(self._names, column, codes)
        return segments, _missing_genes(column, segments, codes)

    def columns(self, batches=1):
        """Yield ``(columns, segments)`` on the device, ``batches`` at a time.

        The columns of the plan, of x, y and the gene codes, are views that the
        next step overwrites. ``segments`` is what :meth:`gene_ids` takes.
        """
        cp, plan = self._cp, self._plan
        kinds = ([plan.dtype, plan.dtype] if self._has_xy else []) + (
            [np.int32] if self._names is not None else []
        )
        device = [cp.empty(batches * self.batch_rows, kind) for kind in kinds]
        pieces = deque(enumerate(plan.rows))
        pending = deque()
        filled, parts = 0, []
        self.missing = 0
        while pieces or pending:
            # Start the GPU before waiting for a free slot or another decode.
            if pending and filled + pending[0][1] > len(device[0]):
                yield [column[:filled] for column in device], parts
                filled, parts = 0, []
            # Keep batches decoding ahead: each fills a slot with whole row groups.
            while pieces and len(pending) <= 8:
                # Count the actual groups queued. Several large groups in a
                # row need more slots to keep the workers busy than small ones.
                if len(pending) > 2:
                    if sum(len(tasks) for _, _, tasks in pending) > self._workers:
                        break
                    if len(pending) > self._ahead:
                        self._ahead = len(pending)
                        self._unmade += 1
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
                segments = []
                for read in reads:
                    parts_i, missing_i = read.result()
                    segments += parts_i
                    self.missing += missing_i
            except Exception as error:
                # Whatever a file does to a worker, the reader that takes any
                # file reads it, or reports what is wrong with it. The reads
                # hold the error, and the error this frame with its arrays.
                reads.clear()
                raise Unreadable from error
            if plan.listed:
                self._list(segments)
                segments = [part for part in segments if part[0]]
                if not rows:
                    self.free.put(slot)
                    continue
            hosts = self._slot_columns(slot)
            for column, host in zip(device, hosts, strict=True):
                column[filled : filled + rows].set(host[:rows], stream=self.stream)
            # Track H2D completion per slot so workers only wait when recycling it.
            if isinstance(slot, np.ndarray):
                self.stream.synchronize()
            else:
                self._events[id(slot)].record(self.stream)
            self.free.put(slot)
            filled += rows
            parts += segments
        if filled:
            yield [column[:filled] for column in device], parts

    def _list(self, segments):
        """Note the names that the dictionaries of a batch add to the list."""
        if len(self._names) > len(self._known):
            grown = np.zeros(2 * len(self._names), bool)
            grown[: len(self._known)] = self._known
            self._known = grown
        for _, ids in segments:
            ids = ids[ids >= 0]  # A dictionary may hold a missing name.
            fresh = ids[~self._known[ids]]
            self._known[fresh] = True
            self._listed += dict.fromkeys(fresh.tolist())

    def gene_ids(self, codes, parts, out):
        """Map the dictionary codes of a batch to ids of the name table."""
        cp = self._cp
        if not parts or len(codes) == 0:
            return
        if not any(len(ids) for _, ids in parts):
            # Every gene is missing, and no name says what a code stands for.
            out.fill(-1)
            return
        if len(self._names) >= len(self._seen):
            # The workers add names while the device maps: leave room for them.
            # Never empty: such an array names no managed memory to the kernel.
            grown = cp.zeros(2 * len(self._names) + 1, cp.uint8)
            grown[: len(self._seen)] = self._seen
            self._seen = grown
        bounds = np.zeros((2, len(parts) + 1), np.int64)
        np.cumsum([(rows, len(ids)) for rows, ids in parts], axis=0, out=bounds.T[1:])
        if bounds[0, -1] > 2**31 - 1 or bounds[1, -1] > 2**31 - 1:
            # The kernel takes int32 offsets. The bounded batches have no tables.
            raise MemoryError("gene dictionaries exceed the staged lookup table")
        lookup = cp.asarray(np.concatenate([ids for _, ids in parts]))
        rows, tables = cp.asarray(bounds.astype(np.int32))
        _core.map_codes(codes, rows, tables, lookup, out, self._seen, self.stream.ptr)

    def genes(self):
        """Return the names of the genes in order, with the rank of every id.

        They are the sorted names that occur or, of a plan whose names are
        listed, all names in the order in which the row groups list them. The
        ids are numbered as the threads meet the names, which differs from run
        to run, and a name of text whose rows a filter drops is no gene.
        """
        names = self._names.names()
        if self._plan.listed:
            order = self._listed
        else:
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
        if not tasks:
            return
        from concurrent.futures import wait

        wait(tasks)
        for task in tasks:
            task.result()

    def _copy(self, out, block, slot, done, at=None):
        """Copy a block of a slot to a result, or to a mapping ``at`` a byte."""
        try:
            done.synchronize()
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
            part = slice(start, start + step)
            self.submit(self._copy, out[part], *self.fetch(device[part]))


class HostPairs:
    """A growing ``int64[K, 2]`` host result that workers fill side by side.

    The buffer is an anonymous private mapping, which the system moves and
    extends without copying or touching its pages.
    """

    def __init__(self, stage, pairs):
        """Map room for ``pairs`` pairs to start with: untouched pages cost nothing."""
        self._stage = stage
        self._pairs = 0
        self._exported = False
        self._map = mmap.mmap(-1, mmap.PAGESIZE, flags=mmap.MAP_PRIVATE)
        # Where the system maps less, the result grows as it fills.
        with contextlib.suppress(MemoryError):
            self._resize(max(16 * pairs, _PAIRS_BYTES))

    def close(self):
        """Close the mapping unless it was exported to a returned NumPy array."""
        if self._map is not None and not self._exported:
            with contextlib.suppress(Exception):
                self._stage.wait()
            self._map.close()
            self._map = None

    def _resize(self, size):
        """Map ``size`` bytes, once no worker holds a view of the mapping."""
        self._stage.wait()
        try:
            self._map.resize(size)
        except OSError as error:
            raise _HostMemoryError("insufficient host memory for the pairs") from error

    def append(self, page):
        """Download ``page``, a device ``int64[k, 2]``, and queue it for the result."""
        stage = self._stage
        block, slot, done = stage.fetch(page)
        try:
            start = self._pairs
            new_pairs = start + len(block)
            if 16 * new_pairs > len(self._map):
                self._resize(max(16 * new_pairs, 2 * len(self._map)))
            self._pairs = new_pairs
        except BaseException:
            stage.free.put(slot)
            raise
        stage.submit(stage._copy, self._map, block, slot, done, 16 * start)

    def finish(self):
        """Return the pairs, in a mapping cut to their number."""
        if not self._pairs:
            self.close()
            return np.empty((0, 2), np.int64)
        self._resize(16 * self._pairs)
        result = np.frombuffer(self._map, np.int64).reshape(-1, 2)
        self._exported = True
        return result
