# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode Parquet row groups on worker threads into pinned column buffers.

A plan reads its row groups in pieces: a row group, or a run of small ones.
Each batch is a run of pieces whose columns land in one page-locked slot:
``x`` and ``y`` as decoded, and the gene column as the codes of each row
group's own dictionary. The GPU interleaves the coordinates and maps the codes,
so the host writes every row once and the upload skips the pageable copy.
"""

from __future__ import annotations

import contextlib
import mmap
import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Rows per staged batch: large enough that launches and merges stay rare, small
# enough that the pinned slots are quick to allocate.
_BATCH_ROWS = 1 << 23
# Slots beyond the ones being decoded: results on their way to the host.
_SPARE_SLOTS = 6
# First size of a growing pair result, which doubles from there.
_PAIRS_BYTES = 64 << 20
# Rows a piece needs before its columns decode apart. Below that, setting up
# the extra reads takes longer than decoding the columns side by side saves.
_SPLIT_ROWS = 200_000
# A piece read with its columns side by side.
_WHOLE = (None,)


class Slot:
    """Page-locked host memory for the columns of one batch."""

    def __init__(self, cp, rows, dtype, gene, size):
        # At least the columns of ``rows`` rows.
        size = max(1, size, rows * (2 * dtype.itemsize + (4 if gene else 0)))
        try:
            memory = cp.cuda.alloc_pinned_memory(size)
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError):
            memory = np.empty(size, np.uint8)
        self.memory = memory
        self.bytes = np.ndarray(size, np.uint8, buffer=memory)
        self.x = np.ndarray(rows, dtype, buffer=memory)
        self.y = np.ndarray(rows, dtype, buffer=memory, offset=rows * dtype.itemsize)
        self.codes = None
        if gene:
            start = 2 * rows * dtype.itemsize
            self.codes = np.ndarray(rows, np.int32, buffer=memory, offset=start)

    def view(self, dtype, shape):
        """Reuse the slot for a result once its columns are on the device."""
        return np.ndarray(shape, dtype, buffer=self.memory)


class Vocabulary:
    """Gene ids in the order the reader threads first met the names.

    Every thread translates the dictionaries it decodes through one shared
    table, so a name has the same id in every row group. The order of the ids
    depends on timing; the caller sorts the names once the table is read.
    """

    def __init__(self):
        from .. import _core

        self._table = _core.NameTable()
        # The last dictionary translated and its ids. A dictionary-typed
        # column repeats one dictionary in every row group.
        self._last = None
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._table)

    def names(self):
        """Return the names in id order."""
        return self._table.names()

    def seed(self, names):
        """Give distinct ``names`` the ids 0, 1, ... before anything is read."""
        import pyarrow as pa

        ids = self._intern(pa.array(names, pa.string()))
        if not np.array_equal(ids, np.arange(len(names))):
            raise ValueError("seeded names must be distinct and the first")

    def encode(self, column, out, *, listed=True):
        """Copy a gene column's codes to ``out``.

        Returns ``(rows, ids)`` per dictionary, where ``ids`` holds the id of
        each dictionary entry. Equal dictionaries share one ``ids`` array.
        Unless every name a dictionary lists counts (``listed``), one that
        cannot be read is cut down to the names its rows have.
        """
        import pyarrow as pa
        import pyarrow.compute as pc

        segments, start = [], 0
        for chunk in column.chunks:
            if not pa.types.is_dictionary(chunk.type):
                chunk = chunk.dictionary_encode()
            try:
                ids = self._ids(chunk.dictionary)
            except ValueError:
                if listed:
                    raise
                # A name that is not text may belong to rows that a row
                # filter left out, and then it is no name of these points.
                chunk = chunk.dictionary_decode().dictionary_encode()
                ids = self._ids(chunk.dictionary)
            stop = start + len(chunk)
            codes = chunk.indices
            if codes.null_count:
                # Unsigned index types have no -1 to mark the nulls with.
                codes = pc.fill_null(codes.cast(pa.int32()), -1)
            out[start:stop] = codes.to_numpy(zero_copy_only=False)
            if segments and segments[-1][1] is ids:
                # Chunks of one row group share its dictionary.
                segments[-1] = (segments[-1][0] + stop - start, ids)
            else:
                segments.append((stop - start, ids))
            start = stop
        return segments

    def _ids(self, dictionary):

        last = self._last
        if last is not None and last[0].equals(dictionary):
            return last[1]
        ids = self._intern(dictionary)
        with self._lock:
            # Threads that met the same dictionary at once keep one array.
            last = self._last
            if last is not None and last[0].equals(dictionary):
                return last[1]
            self._last = (dictionary, ids)
        return ids

    def _intern(self, dictionary):
        import pyarrow as pa

        if dictionary.type != pa.string():
            try:
                dictionary = dictionary.cast(pa.string())
            except pa.ArrowInvalid as error:
                from ._points import _NOT_TEXT, _name_kind

                if _name_kind(dictionary.type) != "bytes":
                    raise
                # Arrow reports an "Invalid UTF8 payload", of no column.
                raise ValueError(_NOT_TEXT) from error
        count = len(dictionary)
        ids = np.empty(count, np.int32)
        if count:
            _, offsets, data = dictionary.buffers()
            first = 4 * dictionary.offset
            offsets = np.frombuffer(offsets, np.int32, count + 1, first)
            data = np.frombuffer(b"" if data is None else data, np.uint8)
            valid = None
            if dictionary.null_count:
                valid = dictionary.is_valid().to_numpy(zero_copy_only=False)
                valid = valid.view(np.uint8)
            self._table.intern(offsets, data, ids, valid)
        return ids


def _fill(out, column):
    start = 0
    for chunk in column.chunks:
        stop = start + len(chunk)
        out[start:stop] = chunk.to_numpy(zero_copy_only=False)
        start = stop


def _enlist(threads):
    """Add the calling thread to ``threads``, as a thread of a pool starts."""
    threads.append(threading.current_thread())


class Stage:
    """Read a :class:`~cuspa.io._points.RowGroups` plan in batches, in source order."""

    def __init__(self, plan, cp, *, vocabulary=None, result_bytes=0):
        import pyarrow as pa

        self._plan, self._cp, self._vocabulary = plan, cp, vocabulary
        # A batch holds whole pieces, and a small table is one batch.
        self.rows = max([min(_BATCH_ROWS, sum(plan.rows)), *plan.rows, 1])
        # A slot holds the columns of a batch, or ``result_bytes`` per row of
        # the result it carries back.
        width = max(result_bytes, 2 * plan.dtype.itemsize + (4 if plan.gene else 0))
        self._bytes = self.rows * width
        # The slots of a small table grow for a larger result, up to the size
        # a full batch gives them. That is the most one slot carries.
        self.page = max(self._bytes, _BATCH_ROWS * width)
        workers = max(1, pa.cpu_count())
        # A table of fewer pieces than threads leaves some of them idle. The
        # columns of its larger pieces decode apart to use them. The only
        # piece of a table competes with no other for the threads, so half
        # the rows pay for its extra reads. Reads that outnumber the threads
        # queue, which takes twice the rows.
        names = ["x", "y", *(["gene"] if plan.gene else [])]
        groups = len(plan.rows)
        self._columns = [(name,) for name in names]
        self._split = None
        if groups == 1 < workers:
            self._split = _SPLIT_ROWS // 2
        elif 1 < groups < workers:
            large = sum(rows >= _SPLIT_ROWS for rows in plan.rows)
            reads = groups + large * (len(names) - 1)
            self._split = _SPLIT_ROWS if reads < workers else 2 * _SPLIT_ROWS
        # Decode enough batches ahead of the GPU to keep every worker busy.
        groups = max(1, groups)
        per_batch = max(1, self.rows * groups // max(1, sum(plan.rows)))
        self._ahead = min(8, max(2, -(-workers // per_batch)))
        self._slots = self._ahead + _SPARE_SLOTS
        self._free = queue.SimpleQueue()
        self._made = 0
        # Set by Uploads: waits for a copy in flight and frees its slot.
        self._reclaim = None
        self._tasks = []
        # The pool lists a thread once the thread has started, and waits for
        # the threads it lists. An interrupt that arrives in between leaves
        # the pool without a thread that reads, so each thread lists itself
        # here before it takes a read.
        self._threads = []
        self._pool = ThreadPoolExecutor(
            workers, initializer=_enlist, initargs=(self._threads,)
        )

    def __enter__(self):
        return self

    def __exit__(self, kind, *exc):
        # Workers and device copies use the slots, so none may outlive them.
        self._pool.shutdown(wait=True, cancel_futures=True)
        # The pool has waited for the threads it lists, and these are all.
        for thread in self._threads:
            thread.join()
        # A failed copy that nothing waited for would keep this stage and its
        # slots through its traceback.
        self._tasks.clear()
        if kind is not None:
            with contextlib.suppress(Exception):
                self._cp.cuda.get_current_stream().synchronize()
        self._reclaim = None

    def _slot(self, size):
        plan = self._plan
        return Slot(self._cp, self.rows, plan.dtype, plan.gene, size)

    def _take(self):
        while True:
            try:
                return self._free.get_nowait()
            except queue.Empty:
                pass
            if self._made < self._slots:
                self._made += 1
                return self._slot(self._bytes)
            # Uploaded slots come back on this thread, result copies on workers.
            if self._reclaim is None or not self._reclaim():
                return self._free.get()

    def acquire(self, size=0):
        """Take a free slot with room for ``size`` bytes of result."""
        return self.fit(self._take(), size)

    def fit(self, slot, size):
        """Return ``slot``, or a larger one in its place, for ``size`` bytes."""
        if len(slot.bytes) >= size:
            return slot
        # Doubling, so that a few sizes serve results of any length.
        return self._slot(max(size, min(self.page, 1 << (size - 1).bit_length())))

    def release(self, slot):
        self._free.put(slot)

    def _reads(self, rows):
        """Return the column sets that a piece of ``rows`` rows is read in."""
        if self._split is None or rows < self._split:
            return _WHOLE
        return self._columns

    def _read(self, index, slot, start, rows, names):
        table = self._plan.read(index, names=names)
        if table.num_rows != rows:
            raise ValueError("number of points changed while reading the points")
        stop = start + rows
        segments = ()
        for name in table.column_names:
            column = table.column(name)
            if name == "gene":
                segments = self._vocabulary.encode(
                    column, slot.codes[start:stop], listed=self._plan.declared
                )
            else:
                _fill(getattr(slot, name)[start:stop], column)
        return segments

    def _plan_batches(self):
        batch, rows = [], 0
        for index, count in enumerate(self._plan.rows):
            if batch and rows + count > self.rows:
                yield batch, rows
                batch, rows = [], 0
            batch.append((index, rows, count))
            rows += count
        if batch:
            yield batch, rows

    def batches(self):
        """Yield ``(slot, rows, segments)``; the caller releases each slot.

        ``segments`` lists ``(rows, lookup)`` per gene dictionary, where
        ``lookup`` maps that dictionary's codes to vocabulary ids.
        """
        planned = self._plan_batches()
        pending = deque()
        read = reads = None
        try:
            while True:
                while len(pending) <= self._ahead:
                    batch = next(planned, None)
                    if batch is None:
                        break
                    pieces, rows = batch
                    slot = self.acquire()
                    reads = [
                        self._start(self._read, i, slot, s, n, names)
                        for i, s, n in pieces
                        for names in self._reads(n)
                    ]
                    pending.append((slot, rows, reads))
                if not pending:
                    return
                slot, rows, reads = pending.popleft()
                segments = []
                for read in reads:
                    segments += read.result()
                yield slot, rows, segments
        finally:
            # A failed read holds its error, whose traceback holds this frame.
            # Letting go of the reads lets the caller's buffers die with the
            # error instead of waiting for the cycle collector.
            read = reads = None
            pending.clear()

    def _start(self, function, *args):
        """Hand a call to a worker and return its task."""
        try:
            return self._pool.submit(function, *args)
        except BaseException as error:
            # An interrupt can arrive while the pool queues the call or starts
            # a thread for it. The call of the pool that it passes has ended,
            # and holds the function and its arguments for as long as anyone
            # holds the interrupt: this stage, and a slot. No variable names
            # that call here: it refers to this one, which would then keep it,
            # and the stage with both, until a collection.
            if error.__traceback__.tb_next is not None:
                error.__traceback__.tb_next.tb_frame.clear()
            raise

    def submit(self, function, *args):
        """Run a result copy on a worker; :meth:`wait` collects it.

        Return its task, for a caller that asks for the result in an order
        of its own.
        """
        task = self._start(function, *args)
        self._tasks.append(task)
        return task

    def wait(self):
        """Finish every submitted copy."""
        tasks, self._tasks = self._tasks, []
        task = None
        try:
            for task in tasks:
                task.result()
        finally:
            # As in batches: a failed task must not be kept by its traceback.
            task = None
            tasks.clear()

    def _copy_out(self, out, start, block, slot):
        try:
            out[start : start + len(block)] = block
        finally:
            # A failed copy is reported by wait(). Until then the readers
            # need its slot like any other.
            self.release(slot)

    def copy_out(self, out, start, block, slot):
        """Copy a result block of ``slot`` into ``out``, then free the slot."""
        self.submit(self._copy_out, out, start, block, slot)

    def download(self, arrays, stream):
        """Copy device arrays into new host arrays through the pinned slots."""
        cp = self._cp
        hosts = [np.empty(a.shape, a.dtype) for a in arrays]
        for device, host in zip(arrays, hosts, strict=True):
            source = device.reshape(-1).view(cp.uint8)
            target = host.reshape(-1).view(np.uint8)
            start = 0
            while start < source.size:
                # The row pointers of many cells outgrow a small table's slots.
                slot = self.acquire(min(source.size - start, self.page))
                block = slot.bytes[: source.size - start]
                source[start : start + len(block)].get(out=block, stream=stream)
                self.copy_out(target, start, block, slot)
                start += len(block)
        self.wait()
        return hosts


class CallerStream:
    """Hand the caller's CUDA stream back as it was after a block on another.

    Arrays allocated while the caller's stream was current may be chunks that
    a kernel of that stream still writes: the pool orders their reuse on one
    stream only. That stream is waited for, so that another may write them.
    CuPy's ``with`` leaves the default stream current in place of one that
    ``Stream.use()`` made current, so the caller's is made current again.
    """

    def __init__(self, cp):
        self._cp = cp
        self._stream = None

    def __enter__(self):
        self._stream = self._cp.cuda.get_current_stream()
        if self._stream.ptr != self._cp.cuda.Stream.null.ptr:
            self._stream.synchronize()
        return self

    def __exit__(self, *exc):
        if self._cp.cuda.get_current_stream().ptr != self._stream.ptr:
            self._stream.use()


class Uploads:
    """Copy staged columns to the device on a stream of their own.

    The copies overlap the kernels of the previous batch. A slot returns to the
    readers as soon as its copy has finished.
    """

    def __init__(self, stage):
        cp = stage._cp
        self._stage = stage
        self._stream = cp.cuda.Stream(non_blocking=True)
        self._event = cp.cuda.Event
        self._sent = deque()
        stage._reclaim = self._reclaim

    def send(self, slot, columns):
        for target, source in columns:
            target.set(source[: len(target)], stream=self._stream)
        event = self._event()
        event.record(self._stream)
        self._sent.append((event, slot))
        while self._sent and self._sent[0][0].done:
            self._stage.release(self._sent.popleft()[1])

    def follow(self, stream):
        """Hold the copies sent next until the work queued on ``stream`` is done."""
        event = self._event()
        event.record(stream)
        self._stream.wait_event(event)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # A copy in flight still writes to the device buffers.
        with contextlib.suppress(Exception):
            self._stream.synchronize()
        # The stage must not keep this object, and its slots, alive.
        self._stage._reclaim = None

    def _reclaim(self):
        """Wait for the oldest copy and free its slot, if one is in flight."""
        if not self._sent:
            return False
        event, slot = self._sent.popleft()
        event.synchronize()
        self._stage.release(slot)
        return True

    def finish(self):
        """Wait until every sent column is on the device."""
        self._stream.synchronize()
        while self._sent:
            self._stage.release(self._sent.popleft()[1])


class HostPairs:
    """A growing ``int64[K, 2]`` host result that workers fill in parallel.

    The buffer is an anonymous private mapping, which the kernel can move and
    extend without copying or touching its pages.
    """

    def __init__(self, stage):
        self._stage = stage
        self._map = None
        self._pairs = 0

    def _resize(self, size):
        # No worker may hold a view of the mapping while it moves.
        self._stage.wait()
        try:
            if self._map is None:
                flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
                self._map = mmap.mmap(-1, size, flags=flags)
            else:
                self._map.resize(size)
        except OSError as error:
            raise MemoryError("insufficient host memory for the pairs") from error
        if hasattr(mmap, "MADV_HUGEPAGE"):
            # A hint: kernels without transparent huge pages reject it.
            with contextlib.suppress(OSError):
                self._map.madvise(mmap.MADV_HUGEPAGE)

    def _copy(self, start, block, slot):
        out = None
        try:
            out = np.frombuffer(self._map, np.int64, block.size, 16 * start)
            out[:] = block.reshape(-1)
        finally:
            # Drop the view before the task completes, so a resize never sees
            # it. A failed copy returns its slot like any other.
            del out
            self._stage.release(slot)

    def reserve(self, pairs):
        """Map room for ``pairs`` pairs at once. Untouched pages cost nothing."""
        size = 16 * pairs
        if size > (0 if self._map is None else len(self._map)):
            # The estimate may exceed what the system maps; growth still works.
            with contextlib.suppress(MemoryError):
                self._resize(size)

    def append(self, block, slot):
        """Queue ``block``, an ``int64[k, 2]`` view of ``slot``, for the result."""
        start, self._pairs = self._pairs, self._pairs + len(block)
        size = 16 * self._pairs
        capacity = 0 if self._map is None else len(self._map)
        if size > capacity:
            self._resize(max(size, 2 * capacity, _PAIRS_BYTES))
        self._stage.submit(self._copy, start, block, slot)

    def finish(self):
        self._stage.wait()
        if not self._pairs:
            return np.empty((0, 2), np.int64)
        self._resize(16 * self._pairs)
        return np.frombuffer(self._map, np.int64).reshape(-1, 2)
