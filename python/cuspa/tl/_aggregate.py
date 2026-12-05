# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import warnings
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _core
from .._memory import _Released, release_cached_blocks
from .._types import (
    Polygons,
    _array_device,
    _array_mod,
    _cupy_stream,
    _require_array,
    _require_stream,
)
from ._assign import (
    _as_2d_xy,
    _empty_int32_like,
    _free_bytes,
    _out_of_memory,
    _staged_plan,
    _warn_host_result,
    assign_points,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


# Staged reader slots reduced together on the device.
_STAGED_SLOTS = 4
# Dictionary entries the lookup tables of one reduction may hold.
_LOOKUP_ENTRIES = 2**31 - 1

# Largest non-zero count that int32 indptr and indices can address. Beyond
# it, aggregate_to_cells switches both to int64, as scipy does.
_INT32_MAX = 2**31 - 1


@dataclass(slots=True)
class CSRMatrix:
    """CSR matrix backed by CuPy, CUDA PyTorch, or NumPy arrays.

    ``indptr`` and ``indices`` share one dtype: ``int32``, or ``int64`` when the
    matrix has more than ``2**31 - 1`` non-zeros. ``data`` is always ``int32``.
    """

    indptr: Any  # int32 or int64 [num_cells + 1]
    indices: Any  # same dtype as indptr [K]  gene ids in CSR column order
    data: Any  # int32[K]  counts
    shape: tuple[int, int]
    gene_names: list[str] | None = None

    @property
    def nnz(self) -> int:
        return int(self.indices.shape[0])

    def to_cupy_csr(self, dtype: Any = "float32") -> Any:
        """Wrap as ``cupyx.scipy.sparse.csr_matrix``.

        ``cupyx.scipy.sparse`` only supports float and complex data. Counts are
        cast to ``dtype``, which defaults to ``float32``.

        ``cupyx.scipy.sparse`` also only supports ``int32`` indices, so this
        raises ``OverflowError`` for a matrix with more than ``2**31 - 1``
        non-zeros. Use :meth:`to_torch_sparse` or the arrays directly instead.
        """
        import cupy as cp  # type: ignore[import-not-found]

        if self.nnz > _INT32_MAX:
            raise OverflowError(
                f"cupyx.scipy.sparse supports at most {_INT32_MAX:,} non-zeros, "
                f"but this matrix has {self.nnz:,}"
            )
        from cupyx.scipy.sparse import csr_matrix  # type: ignore[import-not-found]

        def as_cupy(a: Any) -> Any:
            if _array_mod(a) == "cupy":
                return a
            if _array_mod(a) == "torch":
                return cp.from_dlpack(a)
            return cp.asarray(a)

        # cupyx casts int64 indices to int32; the check above makes that safe.
        data = as_cupy(self.data).astype(dtype, copy=False)
        return csr_matrix(
            (data, as_cupy(self.indices), as_cupy(self.indptr)), shape=self.shape
        )

    def to_torch_sparse(self, dtype: Any = None) -> Any:
        """Wrap as a ``torch.sparse_csr_tensor``."""
        import torch  # type: ignore[import-not-found]

        def as_torch(a: Any) -> Any:
            if _array_mod(a) == "torch":
                return a
            if _array_mod(a) == "cupy":
                return torch.from_dlpack(a)
            return torch.from_numpy(a)

        data = as_torch(self.data)
        if dtype is not None:
            data = data.to(dtype=dtype)
        return torch.sparse_csr_tensor(
            as_torch(self.indptr),
            as_torch(self.indices),
            data,
            size=self.shape,
            device=data.device,
            check_invariants=False,
        )


def _aggregate_one_batch(
    points: Any,
    gene_ids: Any,
    polygons: Polygons,
    num_genes: int,
    *,
    num_cells: int,
    stream: int = 0,
) -> CSRMatrix:
    """Aggregate one device-resident batch into a CSR matrix."""
    points_xy = _as_2d_xy(points)
    if isinstance(points_xy, np.ndarray):
        import cupy as cp

        points_xy = cp.asarray(points_xy, dtype=polygons.points_xy.dtype, order="C")
        gene_ids = cp.asarray(gene_ids, order="C")
    N = int(points_xy.shape[0])

    if N > 2**31 - 1:
        raise OverflowError("aggregate_to_cells supports at most 2^31-1 points")
    if N:
        max_gene = int(gene_ids.max().item())
        if max_gene >= num_genes:
            raise ValueError(
                f"gene_ids contains {max_gene}, but num_genes is {num_genes}"
            )

    cell_ids = assign_points(
        points_xy, polygons, out=_empty_int32_like(points_xy, N), stream=stream
    )

    indptr = _empty_int32_like(cell_ids, num_cells + 1)
    indices_scratch = _empty_int32_like(cell_ids, N)
    data_scratch = _empty_int32_like(cell_ids, N)

    K = int(
        _core.aggregate_to_cells(
            cell_ids,
            gene_ids,
            num_cells,
            indptr,
            indices_scratch,
            data_scratch,
            stream,
            num_genes,
        )
    )

    # Copy slices so the N-sized scratch buffers can be released.
    indices = indices_scratch[:K]
    data = data_scratch[:K]
    if hasattr(indices, "copy"):
        indices = indices.copy()
        data = data.copy()
    else:  # torch
        indices = indices.clone()
        data = data.clone()

    return CSRMatrix(
        indptr=indptr,
        indices=indices,
        data=data,
        shape=(num_cells, num_genes),
    )


def _after(first, rest):
    """Yield ``first`` and then the items of ``rest``, keeping none it has given.

    ``itertools.chain`` keeps the iterables it is given until the last of
    them ends: a batch handed to it in a tuple stays for as long as the
    source behind it gives another.
    """
    yield first
    del first
    for item in rest:
        yield item
        del item


def _bounded_pairs(batches, coords):
    import cupy as cp

    for points, genes in batches:
        xy = _as_2d_xy(points)
        host = isinstance(xy, np.ndarray)
        if host:
            if xy.dtype.kind not in "fiu":
                raise TypeError("point coordinates must be numeric")
            if not isinstance(genes, np.ndarray) or genes.dtype != np.int32:
                raise TypeError("NumPy points require NumPy int32 gene_ids")
        else:
            if not isinstance(xy, cp.ndarray) or not isinstance(genes, cp.ndarray):
                raise TypeError("expected a pair of NumPy or CuPy arrays")
            _require_array(
                genes,
                "gene_ids",
                ndim=1,
                dtype="int32",
                module="cupy",
                device=_array_device(coords),
            )
            if not xy.flags.c_contiguous:
                raise ValueError("points must be C-contiguous")
        if genes.shape != (len(xy),):
            raise ValueError("gene_ids length must equal number of points")
        free, pooled = _free_bytes(cp)
        rows = max(1, min(_INT32_MAX, free // 128))
        budget = free if pooled else 0
        if host:
            rows = min(rows, 1 << 24)
        for start in range(0, max(1, len(xy)), rows):
            yield xy[start : start + rows], genes[start : start + rows], budget


class _Runs:
    """Canonical CSR runs of one shape, merged pairwise as they grow.

    A new run merges with its predecessor while the two are of similar size, as
    in a binary counter, so every entry is rewritten a logarithmic number of
    times instead of once per batch.
    """

    def __init__(self, stream):
        self._runs, self._stream = [], stream

    def push(self, run):
        runs = self._runs
        runs.append(run)
        # The list alone keeps the run from here on: once it has merged into
        # another one, the folds that follow may need its memory.
        del run
        while len(runs) > 1 and runs[-2].nnz <= 2 * runs[-1].nnz:
            self._fold()

    def _fold(self):
        runs = self._runs
        if len(runs) > 2 and runs[-2].nnz + runs[-1].nnz > _INT32_MAX:
            # A merge takes int64 indices on one side only, so the oldest run
            # alone may outgrow int32: fold everything else into it first.
            last = runs.pop()
            while len(runs) > 1:
                runs[0] = _merge_csr(runs[0], runs.pop(1), stream=self._stream)
            runs.append(last)
        last = runs.pop()
        runs.append(_merge_csr(runs.pop(), last, stream=self._stream))

    def result(self):
        while len(self._runs) > 1:
            self._fold()
        return self._runs[0] if self._runs else None


def _canonical_genes(names, seen):
    """Sort the names that occur; return them with the rank of every id."""
    order = sorted(np.flatnonzero(seen).tolist(), key=names.__getitem__)
    rank = np.full(len(names), -1, np.int32)
    rank[order] = np.arange(len(order), dtype=np.int32)
    return [names[i] for i in order], rank, order


class _Declared:
    """The ids of the names that dictionaries list, in the order they list them.

    Fed every dictionary in source order, it gives the order in which pandas
    unites the categories of the partitions, unused ones included.
    """

    def __init__(self):
        self._listed = np.zeros(0, bool)
        self._order = []
        self._last = None

    def add(self, table):
        if table is self._last:
            return
        self._last = table
        # A null entry of a dictionary has no name.
        ids = table[table >= 0]
        if len(ids) and (top := int(ids.max())) >= len(self._listed):
            listed = np.zeros(2 * (top + 1), bool)
            listed[: len(self._listed)] = self._listed
            self._listed = listed
        fresh = ids[~self._listed[ids]]
        if len(fresh):
            # A dictionary may repeat a name, which counts where it is first.
            fresh = fresh[np.sort(np.unique(fresh, return_index=True)[1])]
            self._listed[fresh] = True
            self._order += fresh.tolist()

    def genes(self, names):
        """Return the names in order, with the rank of every id."""
        order = self._order
        rank = np.full(len(names), -1, np.int32)
        rank[order] = np.arange(len(order), dtype=np.int32)
        return [names[i] for i in order], rank, order


def _lookups(parts):
    """Join the ``(rows, lookup)`` segments of a reduction.

    Returns the row and entry bounds of the lookup tables, and the tables.
    """
    # Row groups that repeat a dictionary share its lookup table.
    shared = []
    for count, table in parts:
        if shared and shared[-1][1] is table:
            shared[-1][0] += count
        else:
            shared.append([count, table])
    tables = [table for _, table in shared]
    if sum(map(len, tables)) > _LOOKUP_ENTRIES:
        # The table offsets are int32. The bounded reader has no tables.
        raise MemoryError("gene dictionaries exceed the staged lookup table")
    bounds = np.zeros((2, len(shared) + 1), np.int32)
    np.cumsum([count for count, _ in shared], out=bounds[0, 1:])
    np.cumsum([len(table) for table in tables], out=bounds[1, 1:])
    return bounds, np.concatenate(tables)


def _staged_reductions(
    stage,
    uploads,
    plan,
    vocabulary,
    polygons,
    *,
    num_cells,
    stream,
    slots,
    seeded=0,
    declared=None,
):
    """Count the batches of ``stage`` on the device, ``slots`` of them at a time.

    Yields ``(indptr, indices, data, seen)`` per reduction: a count matrix
    over the gene ids, and the flags of the ids that rows have referred to so
    far. ``indices`` and ``data`` are views that the next reduction
    overwrites. The first ``seeded`` ids have their flags from the start.
    Others get theirs as their names are read, unless the plan states its
    categories: a row of any other name then counts as missing. ``declared``
    is fed the dictionaries in source order.
    """
    import cupy as cp

    coords = polygons.points_xy
    # Several staged slots share one sort and one merge. Their columns
    # upload while the workers decode the slots that follow.
    rows = slots * stage.rows
    kinds = (plan.dtype, plan.dtype, cp.int32)
    indices, data = cp.empty(rows, cp.int32), cp.empty(rows, cp.int32)
    seen = cp.zeros(seeded, cp.uint8)
    batches = stage.batches()
    columns, filled, parts = None, 0, []
    while True:
        batch = next(batches, None)
        if batch is None or filled + batch[1] > rows:
            uploads.finish()
            if filled:
                if plan.categories is None and len(vocabulary) > len(seen):
                    # Leave room for the names later batches add.
                    grown = cp.zeros(2 * len(vocabulary), cp.uint8)
                    grown[: len(seen)] = seen
                    seen = grown
                bounds, tables = _lookups(parts)
                bounds = cp.asarray(bounds)
                # Each array of the batches is let go after the last step
                # that reads it, and all of them before the caller merges the
                # counts: a matrix close to the size of the device needs their
                # memory.
                x, y, codes = (column[:filled] for column in columns)
                xy = cp.empty((rows, 2), coords.dtype)[:filled]
                _core.pack_xy(x, y, xy, stream)
                columns = x = y = None
                _core.map_codes(
                    codes, bounds[0], bounds[1], cp.asarray(tables), codes, seen, stream
                )
                labels = cp.empty(rows, cp.int32)[:filled]
                assign_points(xy, polygons, out=labels, stream=stream)
                xy = None
                indptr = cp.empty(num_cells + 1, cp.int32)
                nnz = _core.aggregate_to_cells(
                    labels,
                    codes,
                    num_cells,
                    indptr,
                    indices[:filled],
                    data[:filled],
                    stream,
                    len(seen),
                )
                labels = codes = None
                # The caller alone keeps the row pointers, or lets them go:
                # no name here holds them while it merges or counts them.
                handed = [indptr]
                indptr = None
                yield handed.pop(), indices[:nnz], data[:nnz], seen
            filled, parts = 0, []
        if batch is None:
            return
        if columns is None:
            columns = [cp.empty(rows, kind) for kind in kinds]
            # The pool gives out memory as soon as its arrays are let go, while
            # a step queued on this stream may still read or write it: one of
            # the count, of the caller before this call, or of a call on
            # another thread. The uploads have a stream of their own, which
            # waits for such a step only when it is told to, and is told once
            # the columns are taken: a step queued later has none of them.
            uploads.follow(cp.cuda.get_current_stream())
        slot, count, segments = batch
        targets = (column[filled : filled + count] for column in columns)
        uploads.send(slot, zip(targets, (slot.x, slot.y, slot.codes), strict=True))
        # A view kept here would keep the columns past their reduction.
        targets = None
        parts += segments
        filled += count
        if declared is not None:
            for _, table in segments:
                declared.add(table)


def _staged_slots(cp, stage, num_cells):
    """Return the staged batches that a reduction takes on the device.

    As many as the bounded batches would take rows of, beside the row
    pointers of a reduction, so that a device with room for one batch reduces
    one. A reader that runs out of memory after that is short of room for its
    counts, not for its batches.
    """
    free = _free_bytes(cp)[0] - 4 * (num_cells + 1)
    slots = min(_STAGED_SLOTS, free // (128 * stage.rows))
    if slots < 1:
        raise MemoryError("insufficient GPU memory for a staged batch")
    return slots


def _aggregate_staged(plan, polygons, num_genes, num_cells, stream):
    """Aggregate Parquet row groups staged in pinned memory.

    Gene ids are assigned while reading, so the table is decoded once. The
    count matrix is built over those ids. At the end its columns are renamed
    to the sorted names of the genes that occur or, for a categorical column,
    to its categories. Categories that the frame states are the columns from
    the start.
    """
    import cupy as cp

    from ..io._staging import Stage, Uploads, Vocabulary

    queue = cp.cuda.get_current_stream()
    vocabulary = Vocabulary()
    stated = plan.categories
    if stated is not None:
        # The stated names take the first ids in their order. map_codes drops
        # an id past the flags it is given, as set_categories drops a value
        # that is none of the categories.
        vocabulary.seed(stated)
    declared = _Declared() if plan.declared else None
    runs = _Runs(stream)
    seen = cp.zeros(0, cp.uint8)
    with Stage(plan, cp, vocabulary=vocabulary) as stage, Uploads(stage) as uploads:
        reductions = _staged_reductions(
            stage,
            uploads,
            plan,
            vocabulary,
            polygons,
            num_cells=num_cells,
            stream=stream,
            slots=_staged_slots(cp, stage, num_cells),
            seeded=len(vocabulary),
            declared=declared,
        )
        for indptr, indices, data, seen in reductions:
            # The column count is only known once every name has been read.
            run = [CSRMatrix(indptr, indices.copy(), data.copy(), (num_cells, 0))]
            # A run that merged into another one is no more: the folds that
            # follow within its push, and the next reduction, may need the
            # memory of its row pointers. No name here keeps it meanwhile.
            indptr = None
            runs.push(run.pop())
        # The final sort needs the memory of the batch buffers, which the
        # views of the last reduction would keep.
        indices = data = None
        counts = runs.result()

        names = vocabulary.names()
        if stated is not None:
            # Already the columns of the counts, used or not.
            names = names[: len(stated)]
            rank = np.arange(len(names), dtype=np.int32)
            order = rank.tolist()
        elif declared is not None:
            names, rank, order = declared.genes(names)
        else:
            names, rank, order = _canonical_genes(names, seen[: len(names)].get())
        if num_genes is not None and num_genes != len(names):
            raise ValueError("num_genes differs from the table's gene vocabulary")
        shape = (num_cells, len(names))
        if counts is None:
            return CSRMatrix(
                np.zeros(num_cells + 1, np.int32),
                np.empty(0, np.int32),
                np.empty(0, np.int32),
                shape,
                names,
            )
        if order != sorted(order):
            _core.sort_csr_rows(
                counts.indptr,
                counts.indices,
                counts.data,
                cp.asarray(rank),
                len(names),
                stream,
            )
        elif len(order) != len(rank):
            # Dropping unused ids keeps every row in order.
            table = cp.asarray(rank.astype(counts.indices.dtype))
            cp.take(table, counts.indices, out=counts.indices)
        _core.synchronize_stream(stream)
        arrays = stage.download((counts.indptr, counts.indices, counts.data), queue)
    return CSRMatrix(*arrays, shape, names)


def _staged_names(plan):
    """Read the gene column of ``plan`` alone: the names its counts have as columns."""
    import pyarrow as pa

    from ..io._staging import Vocabulary

    if plan.categories is not None:
        return list(plan.categories)
    vocabulary = Vocabulary()

    def read(index):
        column = plan.read(index, names=["gene"]).column("gene")
        codes = np.empty(len(column), np.int32)
        tables, start = [], 0
        for rows, table in vocabulary.encode(column, codes, listed=plan.declared):
            if not plan.declared:
                # Only the entries that a row refers to are names of the table.
                # A missing value has the code -1, which the last flag takes.
                used = np.zeros(len(table) + 1, bool)
                used[codes[start : start + rows]] = True
                table = table[used[:-1]]
            tables.append(table)
            start += rows
        return tables

    pool = ThreadPoolExecutor(max(1, pa.cpu_count()))
    try:
        tables = list(chain.from_iterable(pool.map(read, range(len(plan.rows)))))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    names = vocabulary.names()
    if plan.declared:
        declared = _Declared()
        for table in tables:
            declared.add(table)
        return declared.genes(names)[0]
    seen = np.zeros(len(names), bool)
    for table in tables:
        # A null entry of a dictionary has no name.
        seen[table[table >= 0]] = True
    return _canonical_genes(names, seen)[0]


def _settle(tasks):
    """Take the first of ``tasks`` off once it has ended well, or raise its failure.

    A task that failed stays first, so that whoever looks next finds the same
    failure and not one of the tasks behind it. It is held under no name: a
    failure keeps the frame that it passes, which would keep the failure, and
    the stage with it.

    A task that handed work over in its turn returns the task of that work,
    which takes its place: it comes before the tasks handed over behind it.
    """
    handed = tasks[0].result()
    if handed is None:
        tasks.popleft()
    else:
        tasks[0] = handed


def _aggregate_staged_host(plan, polygons, num_genes, num_cells, stream):
    """Aggregate staged row groups into a count matrix in host memory.

    For a matrix that outgrows the device. The gene column is read first, so
    that the ids of the names are the columns from the start. One pass over
    the table then marks the cell and gene pairs that occur, which sizes the
    matrix, and a second pass adds their counts.
    """
    import cupy as cp

    from ..io._staging import Stage, Uploads, Vocabulary

    queue = cp.cuda.get_current_stream()
    vocabulary = Vocabulary()
    result, tasks = [], deque()
    # The reader that ran out of memory left its blocks to the pool, and the
    # budget counts them as free. They return to the device first: a buffer
    # that took a piece of the block of its row pointers would leave none
    # for the row pointers of a reduction here.
    release_cached_blocks()
    # The matrix takes one caller at a time. A thread of its own lets it mark
    # and count the entries of a reduction while the next one is read.
    host = ThreadPoolExecutor(1)
    with Stage(plan, cp, vocabulary=vocabulary) as stage, Uploads(stage) as uploads:
        # A device without room for a batch has no use for the names.
        slots = _staged_slots(cp, stage, num_cells)
        names = _staged_names(plan)
        if num_genes is not None and num_genes != len(names):
            raise ValueError("num_genes differs from the table's gene vocabulary")
        vocabulary.seed(names)
        shape = (num_cells, len(names))
        matrix = _core.HostCSRPlan(*shape)
        cells = cp.empty(slots * stage.rows + 1, cp.int32)

        def size():
            nnz = matrix.nnz()
            dtype = np.int64 if nnz > _INT32_MAX else np.int32
            arrays = (np.empty(num_cells + 1, dtype), np.empty(nnz, dtype))
            result.append(CSRMatrix(*arrays, np.zeros(nnz, np.int32), shape, names))
            # Listing the entries only reads the sized matrix, as counting
            # them does, so a reader thread lists them meanwhile. Its task is
            # the next in the order of the work, before any count.
            return stage.submit(matrix.layout, *arrays)

        def record(slot, block, counted):
            try:
                if counted:
                    matrix.add(block[0], block[1], result[0].data, block[2])
                else:
                    matrix.mark(block[0], block[1])
            finally:
                stage.release(slot)

        def read(*, counted):
            reductions = _staged_reductions(
                stage,
                uploads,
                plan,
                vocabulary,
                polygons,
                num_cells=num_cells,
                stream=stream,
                slots=slots,
                seeded=len(names),
            )
            for indptr, indices, data, seen in reductions:
                # A name that is not stated is a column. One the gene column
                # did not give when it was read alone has no column to take.
                if len(seen) > len(names) and (
                    plan.declared or bool(seen[len(names) :].any())
                ):
                    raise ValueError("gene names changed while reading the points")
                count = len(indices)
                # The cell of every entry: one more at each start of a row.
                rows = cells[: count + 1]
                rows.fill(0)
                cp.add.at(rows, indptr[1:-1], 1)
                # The next reduction has row pointers of its own, which may
                # not fit beside these.
                indptr = None
                cp.cumsum(rows, out=rows)
                columns = (rows, indices, data) if counted else (rows, indices)
                for start in range(0, count, stage.rows):
                    stop = min(start + stage.rows, count)
                    slot = stage.acquire(12 * (stop - start))
                    block = slot.view(np.int32, (3, stop - start))
                    for column, out in zip(columns, block, strict=False):
                        column[start:stop].get(out=out, stream=queue)
                    # The task frees the slot.
                    tasks.append(host.submit(record, slot, block, counted))
                    while tasks and tasks[0].done():
                        _settle(tasks)

        try:
            read(counted=False)
            # The matrix is sized and laid out while the second pass starts.
            tasks.append(host.submit(size))
            read(counted=True)
            while tasks:
                _settle(tasks)
            stage.wait()
            (counts,) = result
        except Exception:
            # The failure to report is the first in the order the work was
            # handed over. A record that failed before the device ran out of
            # memory may be none of memory, and the counts behind a matrix
            # that the host had no room to size fail for want of it.
            host.shutdown(wait=True, cancel_futures=True)
            while tasks:
                if tasks[0].cancelled():
                    tasks.popleft()
                else:
                    # The entries are listed by a task of the stage, handed
                    # over with the matrix: its failure counts as a record's.
                    _settle(tasks)
            raise
        finally:
            # No task may outlive the slots, and none may keep them.
            host.shutdown(wait=True, cancel_futures=True)
            tasks.clear()
            # A call of the functions above that an error has passed keeps
            # its function for as long as anyone keeps the error, and the
            # function keeps the names it shares with this call, whatever
            # becomes of the call: they let go of the stage, the row numbers
            # on the device and the matrix here.
            result.clear()
            stage = uploads = cells = matrix = None
    if counts.nnz and counts.data.min() == 0:
        raise ValueError("observed cell/gene pairs changed between aggregation passes")
    return counts


def _host_csr(shape, first, replay):
    """Plan exact row/column positions, then fill their counts in host memory."""
    plan = _core.HostCSRPlan(*shape)
    saved = []
    for cells, genes, values in first:
        plan.mark(cells, genes)
        if replay is None:
            saved.append((cells, genes, values))
    nnz = plan.nnz()
    dtype = np.int64 if nnz > _INT32_MAX else np.int32
    counts = CSRMatrix(
        np.empty(shape[0] + 1, dtype),
        np.empty(nnz, dtype),
        np.zeros(nnz, np.int32),
        shape,
    )
    plan.layout(counts.indptr, counts.indices)
    for cells, genes, values in saved if replay is None else replay():
        plan.add(cells, genes, counts.data, values)
    if replay is not None and nnz and counts.data.min() == 0:
        raise ValueError("observed cell/gene pairs changed between aggregation passes")
    return counts


def _count_records(csr):
    """Download bounded, already coalesced (cell, gene, count) triples."""
    ptr = csr.indptr.get()
    for start in range(0, csr.nnz, 1 << 20):
        end = min(start + (1 << 20), csr.nnz)
        cells = (
            np.searchsorted(ptr, np.arange(start, end, dtype=np.int64), side="right")
            - 1
        )
        yield (
            cells.astype(np.int32),
            csr.indices[start:end].get().astype(np.int32, copy=False),
            csr.data[start:end].get(),
        )


def aggregate_to_cells(
    batches: Iterable[Any],
    polygons: Polygons,
    num_genes: int | None = None,
    *,
    gene_column: str = "feature_name",
    num_cells: int | None = None,
    stream: int = 0,
) -> CSRMatrix:
    """Aggregate transcript batches into one ``(cells × genes)`` CSR.

    Each batch is a ``(points, gene_ids)`` pair of NumPy or CuPy arrays. Batches are
    sized for GPU memory. A points frame, an Arrow dataset or an Arrow table
    supplies ``num_genes`` and ``gene_names``.
    The returned CSR has sorted, duplicate-free ``int32`` data.
    ``indptr`` and ``indices`` are ``int32``, or ``int64`` once the result has
    more than ``2**31 - 1`` non-zeros.

    Parameters
    ----------
    batches
        Iterable of NumPy or CuPy ``(points, int32 gene_ids)`` pairs. The iterable
        is consumed one batch at a time; earlier point and gene-id arrays are
        not retained after their sparse contribution is merged.
        Also accepts a SpatialData or pandas points frame, or an Arrow Dataset
        or Table with x/y (or x_location/y_location) and a string gene column.
        A gene column of bytes, as early Xenium releases wrote it, is read as
        UTF-8.
    polygons
        Cell polygons shared by every batch.
    num_genes
        Number of gene columns in the output matrix.
    gene_column
        Frame column whose values identify genes.
    num_cells
        Output row count. Defaults to ``polygons.num_polygons``.
    stream
        CUDA stream handle for transfers, kernels, and merges. Defaults to stream 0.
        Parquet-backed points upload their columns on a stream of their own.

    Returns
    -------
    CSRMatrix
        NumPy batches, points frames and Arrow datasets return a NumPy-backed
        CSR. CuPy batches return a CuPy-backed CSR when the reduction fits in
        GPU memory and a NumPy-backed CSR when it must finish in host memory.

    Raises
    ------
    OverflowError
        If a ``(cell, gene)`` count exceeds ``2**31 - 1``, the limit of the
        ``int32`` ``data`` array.
    ValueError
        If the gene column of a Dask frame holds values outside the categories
        the frame declares, or if a source that is read more than once holds
        other points or other gene labels the next time.
    IndexError
        If a later read of such a source finds a cell and gene pair that the
        read before it did not.

    Notes
    -----
    Batches are merged with exact integer arithmetic, so counts are never
    rounded.

    Parquet-backed points with float32 or float64 coordinates and a string
    gene column are read once: worker threads decode the row groups into
    page-locked memory while the GPU reduces the previous ones. So are
    Parquet-backed frames whose gene column is a categorical of names,
    whether the frame leaves its categories to the files, as SpatialData
    stores a feature key, or states them, as ``PointsModel.parse`` does.
    Frames and Arrow datasets that filter rows by comparing columns with
    values are read by row group after a read of the columns they test, for
    a frame with up to 256 such tests. A frame may also look a column up in
    a list of values, test it for missing values, test a text column for a
    start, an end or a part, and compute a coordinate from the numbers of
    its files with ``+``, ``-``, ``*``, ``/`` and a cast to floats. The
    thread count follows ``pyarrow.cpu_count()``. Other sources, frames that
    compute their rows in any other way, and Parquet files whose row groups
    hold more than ``2**24`` rows, are read in bounded batches.

    A count matrix that outgrows GPU memory is built in host memory. The read
    that ran out of device memory is discarded, and the row groups are read
    three more times: the gene column alone for its names, unless the frame
    states them, then the table once to find the entries of the matrix and
    once to count them. With little free GPU memory a reduction first takes
    fewer batches at a time, down to one, so that the matrix stays on the
    device while it fits.
    """
    import cupy as cp

    coords = polygons.points_xy
    if not isinstance(coords, cp.ndarray):
        raise TypeError("aggregate_to_cells requires CuPy polygons")
    _require_stream(stream)
    if num_cells is None:
        num_cells = polygons.num_polygons
    if isinstance(num_cells, bool) or not isinstance(num_cells, int):
        raise TypeError("num_cells must be an integer")
    if num_cells < polygons.num_polygons:
        raise ValueError("num_cells cannot be smaller than polygons.num_polygons")
    if num_cells > 2**31 - 1:
        raise ValueError("num_cells must fit in int32")
    names = replay = None
    arrow = sys.modules.get("pyarrow")
    if arrow is not None and isinstance(batches, (arrow.Table, arrow.RecordBatch)):
        import pyarrow.dataset as ds

        # A table in memory is read as the dataset it makes.
        batches = ds.dataset(batches)
    frame = hasattr(batches, "iloc") or hasattr(batches, "get_partition")
    if frame or callable(getattr(batches, "scanner", None)):
        from ..io._points import _Unstaged
        from ..io._spatialdata import _transcript_source

        if frame and gene_column not in batches.columns:
            raise ValueError(f"points must contain gene column {gene_column!r}")
        # None for a pandas frame, which has no files, and for a plan that
        # runs out of memory, as for one that is refused.
        plan = _staged_plan(batches, gene_column)
        if plan is not None and plan.gene:
            # A count matrix that outgrows the device is built in host memory.
            for staged in (_aggregate_staged, _aggregate_staged_host):
                try:
                    # Whoever keeps the error of the read keeps none of its
                    # memory: the stage and the counts made so far.
                    with _Released(), coords.device, _cupy_stream(cp, stream):
                        return staged(plan, polygons, num_genes, num_cells, stream)
                except Exception as error:
                    # The bounded batches below take any amount of memory.
                    if not _out_of_memory(error):
                        raise
                    # Rows that only the partitions give are no want of
                    # memory. The matrix in host memory is made of the same
                    # row groups, and its reader would come to the same rows.
                    if isinstance(error, _Unstaged):
                        break
        # The bounded batches read without the plan, and without the masks of
        # a row filter that it holds. An error of theirs holds this call,
        # until a collection where it is the error of a task of Dask.
        del plan
        # The names of a frame that is read as it computes are listed on this
        # thread, a partition at a time, while the rest of its group waits
        # with every column. Whoever keeps an error of the names keeps no
        # partition that was read for them.
        with _Released():
            replay, names = _transcript_source(batches, gene_column, coords.dtype)
        if num_genes is not None and num_genes != len(names):
            raise ValueError("num_genes differs from the table's gene vocabulary")
        num_genes = len(names)
        source = replay()
    else:
        source = iter(batches)
        # An iterable can yield a fresh iterator over the same one-shot cursor.
        if isinstance(batches, Sequence):
            replay = partial(iter, batches)

    if (
        isinstance(num_genes, bool)
        or not isinstance(num_genes, int)
        or num_genes < 0
        or num_genes > 2**31 - 1
    ):
        raise ValueError("num_genes must be a non-negative int32-sized integer")

    def aggregate(points, ids):
        return _aggregate_one_batch(
            points, ids, polygons, num_genes, num_cells=num_cells, stream=stream
        )

    # A reader of this package that is left waiting holds what it has read
    # ahead, and the threads that read it: it ends with the call. An iterator
    # of the caller's is the caller's to end. Whoever keeps an error of the
    # batches keeps none of the memory of the calls that counted them.
    reader = nullcontext() if names is None else closing(source)
    with _Released(), reader, coords.device, _cupy_stream(cp, stream):
        # Keep the first batch for iterables that can only be consumed once.
        first = next(source, None)
        if first is None:
            if names is None:
                raise ValueError("batches must contain at least one transcript batch")
            first = (np.empty((0, 2), coords.dtype), np.empty(0, np.int32))
        bounded = _bounded_pairs(_after(first, source), coords)
        host_result = isinstance(first[0], np.ndarray)
        del first
        shape = (num_cells, num_genes)

        prior = accumulator = None
        rows = 0
        try:
            for batch in chain(bounded, (None,)):
                chunk = None
                try:
                    if batch is not None:
                        points, ids, free = batch
                        if accumulator is not None:
                            csr_bytes = 12 * (prior or accumulator).nnz + 16 * (
                                num_cells + 1
                            )
                            capacity = min(
                                1 << 25, _INT32_MAX, (free - csr_bytes) // 64
                            )
                            if rows + len(points) > capacity:
                                prior = _merge_csr(prior, accumulator, stream=stream)
                                accumulator, rows = None, 0
                        chunk = aggregate(points, ids)
                        accumulator = _merge_csr(accumulator, chunk, stream=stream)
                        del chunk
                        rows += len(points)
                        continue
                    counts = _merge_csr(prior, accumulator, stream=stream)
                except MemoryError:
                    break
                if host_result:
                    return CSRMatrix(
                        counts.indptr.get(),
                        counts.indices.get(),
                        counts.data.get(),
                        shape,
                        names,
                    )
                return counts
        except BaseException:
            # The error of a source holds this call for as long as anyone
            # keeps it, and Dask keeps the error of a partition in a cycle
            # with the calls it has passed until a collection finds it. The
            # counts made so far wait for neither, nor does the batch that
            # was being counted, nor do the final counts when their download
            # fails.
            prior = accumulator = chunk = batch = points = ids = bounded = None
            counts = None
            raise

        if not host_result:
            _warn_host_result("the count matrix")

        def labels(points, ids):
            if isinstance(points, np.ndarray):
                points = cp.asarray(points, dtype=coords.dtype, order="C")
            with warnings.catch_warnings():
                # The result is already going to the host.
                warnings.simplefilter("ignore", RuntimeWarning)
                cells = assign_points(points, polygons, stream=stream)
            if isinstance(cells, np.ndarray):
                return cells, np.ascontiguousarray(cp.asnumpy(ids)), None
            # Group writes to the same host CSR rows while the labels are on the GPU.
            order = cells.argsort()
            return cells[order].get(), cp.asarray(ids)[order].get(), None

        def parts(bounded, operation):
            for points, ids, _ in bounded:
                try:
                    partial = operation(points, ids)
                except MemoryError:
                    if len(points) <= 1:
                        raise
                else:
                    yield partial
                    del partial
                    continue
                mid = len(points) // 2
                yield from parts(
                    ((points[:mid], ids[:mid], 0), (points[mid:], ids[mid:], 0)),
                    operation,
                )

        def repeat():
            return parts(_bounded_pairs(replay(), coords), labels)

        # Transfer completed reductions before the next GPU batch. The failing
        # operation did not change its inputs; retry only an unfinished batch.
        if batch is not None and chunk is None:
            bounded = _after(batch, bounded)
        retained = [p for p in (prior, accumulator, chunk) if p is not None]
        # The batch that ran out of memory is the first of those that remain,
        # and no name here keeps it past its turn.
        prior = accumulator = chunk = batch = points = ids = None

        def remaining():
            while retained:
                yield from _count_records(retained.pop())
            if replay is not None:
                yield from parts(bounded, labels)
            else:
                for block in parts(bounded, aggregate):
                    yield from _count_records(block)

        try:
            counts = _host_csr(shape, remaining(), repeat if replay else None)
        except BaseException:
            # As for the counts on the device: whoever keeps the error keeps
            # this call, and the functions above share its names. Neither the
            # batch in hand nor the counts that were still to be downloaded
            # wait for the error to go.
            bounded = None
            retained.clear()
            raise
    counts.gene_names = names
    return counts


def _index_dtype(nnz: int, current: Any) -> Any:
    """Index dtype for a merged CSR: int32 while it fits, int64 after."""
    import cupy as cp  # type: ignore[import-not-found]

    if current == cp.int64 or nnz > _INT32_MAX:
        return cp.int64
    return cp.int32


def _merge_csr(a: CSRMatrix | None, b: CSRMatrix, *, stream: int = 0) -> CSRMatrix:
    """Return the exact sum of two canonical CuPy CSR matrices.

    ``a`` is the accumulator, with ``int32`` or ``int64`` indices; ``b`` is a
    batch, with ``int32`` indices. Both must have sorted, duplicate-free indices
    and non-negative ``int32`` counts. The result has the same form, with
    ``int64`` indices once it has more than ``2**31 - 1`` non-zeros. Raises
    ``OverflowError`` if a count exceeds ``2**31 - 1``.
    """
    import cupy as cp  # type: ignore[import-not-found]

    if a is None:
        return b
    if a.shape != b.shape:
        raise ValueError(f"cannot merge CSR shapes {a.shape} and {b.shape}")

    # One bit per B entry plus one popcount per 32 entries; see the kernels.
    num_words = (b.nnz + 31) // 32
    rank_scratch = cp.empty(2 * num_words + 1, dtype=cp.int32)
    nnz = int(
        _core.merge_csr_count(
            a.indptr, a.indices, b.indptr, b.indices, rank_scratch, stream
        )
    )
    index_dtype = _index_dtype(nnz, a.indptr.dtype)

    indptr = cp.empty(a.shape[0] + 1, dtype=index_dtype)
    indices = cp.empty(nnz, dtype=index_dtype)
    data = cp.empty(nnz, dtype=cp.int32)
    _core.merge_csr_fill(
        a.indptr,
        a.indices,
        a.data,
        b.indptr,
        b.indices,
        b.data,
        rank_scratch,
        indptr,
        indices,
        data,
        stream,
    )
    return CSRMatrix(indptr=indptr, indices=indices, data=data, shape=a.shape)
