# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _core
from .._memory import _gpu_free_bytes, release_cached_blocks
from .._types import (
    Polygons,
    _array_device,
    _array_mod,
    _require_array,
    _require_stream,
)
from ..io import _points, _staging
from ._assign import _as_2d_xy, _caller_work, _empty_int32_like, _oom, assign_points

if TYPE_CHECKING:
    from collections.abc import Iterable


# Largest non-zero count that int32 indptr and indices can address. Beyond
# it, aggregate_to_cells switches both to int64, as scipy does.
_INT32_MAX = 2**31 - 1
# Batches of row groups that one reduction counts on the device.
_STAGED_BATCHES = 4
# Rows of partitions that one reduction counts on the device.
_PARTITION_ROWS = 1 << 23
# Device points of a batch however little memory is free: a pool may hold more than
# it says, and a batch that finds no room is halved.
_DEVICE_ROWS = 1 << 20
# Non-zeros from which a merge first returns the cached blocks of earlier ones.
_LARGE_MERGE = 1 << 29


class _HostMemoryError(MemoryError):
    """Host allocation failure that retrying with smaller GPU batches cannot fix."""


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
    key_num_genes: int | None = None,
    check_genes: bool = True,
) -> CSRMatrix:
    """Aggregate one device-resident batch into a CSR matrix."""
    soa = isinstance(points, tuple)
    if soa:
        px, py = points
        N = int(px.shape[0])
        ref = px
    else:
        points_xy = _as_2d_xy(points)
        if isinstance(points_xy, np.ndarray):
            import cupy as cp

            points_xy = cp.asarray(points_xy, dtype=polygons.points_xy.dtype, order="C")
            gene_ids = cp.asarray(gene_ids, order="C")
        N = int(points_xy.shape[0])
        ref = points_xy

    if N > 2**31 - 1:
        raise OverflowError("aggregate_to_cells supports at most 2^31-1 points")
    if N and check_genes:
        max_gene = int(gene_ids.max().item())
        if max_gene >= num_genes:
            raise ValueError(
                f"gene_ids contains {max_gene}, but num_genes is {num_genes}"
            )

    cell_ids = _empty_int32_like(ref, N)
    if soa:
        idx = polygons.ensure_index(stream=stream)
        _core.assign_points_xy(
            px,
            py,
            idx.origin_x,
            idx.origin_y,
            idx.cell_size_x,
            idx.cell_size_y,
            idx.nx,
            idx.ny,
            idx.grid_offsets,
            idx.poly_ids,
            idx.aabbs,
            polygons.part_offsets,
            polygons.ring_offsets,
            _as_2d_xy(polygons.points_xy),
            cell_ids,
            0,
            stream,
        )
    else:
        cell_ids = assign_points(points_xy, polygons, out=cell_ids, stream=stream)

    indptr = _empty_int32_like(cell_ids, num_cells + 1)
    if N == 0:
        # An empty array names no managed memory, which the kernels take apart.
        indptr[:] = 0
        none = _empty_int32_like(cell_ids, 0)
        return CSRMatrix(indptr, none, none, (num_cells, num_genes))
    indices_scratch = _empty_int32_like(cell_ids, N)
    data_scratch = _empty_int32_like(cell_ids, N)

    bound = num_genes if key_num_genes is None else key_num_genes
    K = int(
        _core.aggregate_to_cells(
            cell_ids,
            gene_ids,
            num_cells,
            indptr,
            indices_scratch,
            data_scratch,
            stream,
            bound,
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
        free = _gpu_free_bytes(cp)
        rows = free // 128
        rows = max(1, min(rows, 1 << 20)) if host else max(_DEVICE_ROWS, rows)
        rows = min(_INT32_MAX, rows)
        for start in range(0, max(1, len(xy)), rows):
            yield xy[start : start + rows], genes[start : start + rows], free
        # Release the batch before the caller's iterable makes the next.
        del points, genes, xy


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


def _fold(runs, stream, *, every=False):
    """Merge the last CSR runs while they are of similar size, or all of them.

    As in a binary counter, so that an entry is rewritten a logarithmic number
    of times instead of once per batch.
    """
    while len(runs) > 1 and (every or runs[-2].nnz <= 2 * runs[-1].nnz):
        a, b = sorted(runs[-2:], key=lambda run: -run.nnz)
        if b.nnz > _INT32_MAX:
            # A merge takes int64 indices on its first side only.
            raise MemoryError("count matrix too large to merge on the device")
        if a.nnz + b.nnz >= _LARGE_MERGE:
            # Each merge outgrows the blocks the last one freed, so they pile up.
            release_cached_blocks()
        runs[-2:] = [_merge_csr(a, b, stream=stream)]


def _staged_host(plan, count, num_genes, num_cells, batches):
    """Count the row groups of ``plan`` into a matrix in host memory, in three reads.

    The gene column is read first: the names of the genes, as of
    :meth:`~cuspa.io._staging.Stage.genes`, are the columns, which they take as ids. One read of the table marks the
    cell and gene pairs that occur, which sizes the matrix, and one adds their
    counts, on a thread of its own while the device counts ``batches`` at a time.
    """
    import cupy as cp
    import pyarrow as pa

    only = plan._replace(columns={"gene": plan.columns["gene"]})
    with _staging.Stage(only, cp, names=_core.NameTable()) as stage:
        for (codes,), parts in stage.columns():
            stage.gene_ids(codes, parts, codes)
        genes = stage.genes()[0]
    if num_genes is not None and num_genes != len(genes):
        raise ValueError("num_genes differs from the table's gene vocabulary")
    shape = num_cells, len(genes)
    matrix = _core.HostCSRPlan(*shape)
    names = _core.NameTable()
    listed = pa.chunked_array([pa.array(genes, pa.string()).dictionary_encode()])
    _staging._encode(names, listed, np.empty(len(genes), np.int32))

    def size():
        """Size the matrix from its marks; a worker lists its entries meanwhile."""
        try:
            nnz = matrix.nnz()
            dtype = np.int64 if nnz > _INT32_MAX else np.int32
            arrays = np.empty(num_cells + 1, dtype), np.empty(nnz, dtype)
            data = np.zeros(nnz, np.int32)
        except MemoryError as exc:
            raise _HostMemoryError(str(exc)) from exc
        stage.submit(matrix.layout, *arrays)
        return CSRMatrix(*arrays, data, shape, genes)

    def record(slots, event, sized, run_arrays):
        """Mark the entries of a CSR run, or add them to the sized matrix."""
        indptr, indices, values = run_arrays
        try:
            if event is not None:
                event.synchronize()
            try:
                if sized is None:
                    matrix.mark_csr(indptr, indices)
                else:
                    matrix.add_csr(indptr, indices, sized.result().data, values)
            except MemoryError as exc:
                raise _HostMemoryError(str(exc)) from exc
        finally:
            for slot in slots:
                stage.free.put(slot)

    key_genes = max(1, len(genes))
    with _staging.Stage(plan, cp, names=names) as stage, ThreadPoolExecutor(1) as host:
        for marked in range(2):
            # The thread sizes the matrix while the read of the counts starts.
            sized = host.submit(size) if marked else None
            tasks = []
            for (x, y, codes), parts in stage.columns(batches):
                stage.gene_ids(codes, parts, codes)
                run = count(
                    x,
                    y,
                    codes,
                    num_genes=len(genes),
                    key_num_genes=key_genes,
                    check_genes=False,
                )
                if run.nnz == 0:
                    del run
                    continue
                d_indptr = cp.ascontiguousarray(run.indptr)
                d_indices = cp.ascontiguousarray(run.indices)
                d_data = cp.ascontiguousarray(run.data) if marked else None
                arrays = (d_indptr, d_indices, d_data)
                max_bytes = max(a.nbytes for a in arrays if a is not None)
                if max_bytes <= stage.slot_bytes:
                    # Keep at most two host tasks queued so spare slots stay free.
                    while len(tasks) >= 2:
                        tasks.pop(0).result()
                    slots = []
                    try:
                        views = []
                        transfers = []
                        cur_slot = None
                        off = 0
                        for arr in arrays:
                            if arr is None:
                                views.append(None)
                                continue
                            if cur_slot is None or off + arr.nbytes > stage.slot_bytes:
                                cur_slot = stage.acquire()
                                slots.append(cur_slot)
                                off = 0
                            view = np.ndarray(
                                arr.shape, arr.dtype, cur_slot, offset=off
                            )
                            off += arr.nbytes
                            views.append(view)
                            transfers.append((arr, view, cur_slot))
                        h_indptr, h_indices, h_data = views
                        has_async = False
                        for arr, view, slot in transfers:
                            if isinstance(slot, np.ndarray):
                                arr.get(out=view, stream=stage.stream, blocking=True)
                            else:
                                arr.data.copy_to_host_async(
                                    view.ctypes.data, arr.nbytes, stage.stream
                                )
                                has_async = True
                        if has_async:
                            event = cp.cuda.Event(disable_timing=True)
                            event.record(stage.stream)
                        else:
                            event = None
                    except BaseException:
                        stage.stream.synchronize()
                        for slot in slots:
                            stage.free.put(slot)
                        raise
                    tasks.append(
                        host.submit(
                            record, slots, event, sized, (h_indptr, h_indices, h_data)
                        )
                    )
                else:
                    # Keep at most one large pageable transfer in flight.
                    if tasks:
                        tasks.pop(0).result()
                    try:
                        h_indptr = np.empty(d_indptr.shape, d_indptr.dtype)
                        h_indices = np.empty(d_indices.shape, d_indices.dtype)
                        h_data = (
                            np.empty(d_data.shape, d_data.dtype)
                            if d_data is not None
                            else None
                        )
                    except MemoryError as exc:
                        raise _HostMemoryError(str(exc)) from exc
                    d_indptr.get(out=h_indptr, stream=stage.stream, blocking=True)
                    d_indices.get(out=h_indices, stream=stage.stream, blocking=True)
                    if d_data is not None:
                        d_data.get(out=h_data, stream=stage.stream, blocking=True)
                    tasks.append(
                        host.submit(
                            record, (), None, sized, (h_indptr, h_indices, h_data)
                        )
                    )
                del run, d_indptr, d_indices, d_data
            # Any other name has a later id, and no row had it at first.
            if len(names) > len(genes) and bool(
                stage._seen[len(genes) : len(names)].any()
            ):
                raise _staging.Unreadable("genes changed between the reads")
            for task in tasks:
                task.result()
        counts = sized.result()
        try:
            stage.wait()
        except MemoryError as exc:
            raise _HostMemoryError(str(exc)) from exc
    if counts.nnz and counts.data.min() == 0:
        raise ValueError("observed cell/gene pairs changed between aggregation passes")
    return counts


def _aggregate_staged(plan, polygons, num_genes, num_cells, stream):
    """Aggregate Parquet row groups that worker threads decode ahead of the GPU.

    On the device, gene ids are given while reading, so the table is decoded
    once, and at the end the columns are put in the order of
    :meth:`~cuspa.io._staging.Stage.genes`. :func:`_staged_host` counts a matrix
    that outgrows it.
    """
    import cupy as cp

    coords = polygons.points_xy
    queue = cp.cuda.ExternalStream(stream) if stream else cp.cuda.Stream.null

    def count(
        x, y, codes, *, num_genes=_INT32_MAX, key_num_genes=None, check_genes=True
    ):
        """Count a batch on the device: a CSR run over the ids of its genes."""
        return _aggregate_one_batch(
            (x, y),
            codes,
            polygons,
            num_genes,
            num_cells=num_cells,
            stream=stream,
            key_num_genes=key_num_genes,
            check_genes=check_genes,
        )

    def on_device():
        """Merge the runs of the batches on the device; return the matrix."""
        runs = []
        with _staging.Stage(plan, cp, names=_core.NameTable()) as stage:
            for (x, y, codes), parts in stage.columns(_STAGED_BATCHES):
                stage.gene_ids(codes, parts, codes)
                runs.append(
                    count(
                        x,
                        y,
                        codes,
                        key_num_genes=max(1, len(stage._names)),
                        check_genes=False,
                    )
                )
                _fold(runs, stream)
            _fold(runs, stream, every=True)
            genes, rank = stage.genes()
            if num_genes is not None and num_genes != len(genes):
                raise ValueError("num_genes differs from the table's gene vocabulary")
            arrays = runs[0].indptr, runs[0].indices, runs[0].data
            if runs[0].nnz:
                _core.sort_csr_rows(*arrays, cp.asarray(rank), len(genes), stream)
            hosts = [np.empty(a.shape, a.dtype) for a in arrays]
            for device, host in zip(arrays, hosts, strict=True):
                stage.download(device, host)
            stage.wait()
        return CSRMatrix(*hosts, (num_cells, len(genes)), genes)

    with coords.device, queue:
        host = partial(_staged_host, plan, count, num_genes, num_cells)
        # Two batches give the host denser runs than one, for twice the room.
        for step in (on_device, partial(host, 2), partial(host, 1)):
            try:
                return step()
            except _HostMemoryError:
                raise
            except MemoryError as error:
                error.__traceback__ = None  # Its frames hold the memory of the step.
        raise MemoryError("insufficient memory for the count matrix of staged batches")


def _aggregate_partitions(
    frame, gene_column, polygons, num_genes, *, num_cells, stream
):
    """Aggregate a Dask frame by partition, computing each once.

    The genes are numbered as the partitions name them, and the columns are put in
    order at the end, as in :func:`_aggregate_staged`.
    """
    import cupy as cp

    from ..io._spatialdata import _encoded, _Names, _renumbered

    coords = polygons.points_xy
    queue = cp.cuda.ExternalStream(stream) if stream else cp.cuda.Stream.null
    found, runs, held = _Names(), [], []

    def count():
        """Count the partitions held on the device, and merge the counts."""
        rows = sum(len(ids) for _, ids in held)
        xy, ids = cp.empty((rows, 2), coords.dtype), cp.empty(rows, cp.int32)
        stop = 0
        for part, codes in held:
            start, stop = stop, stop + len(codes)
            xy[start:stop].set(part)
            ids[start:stop].set(codes)
        held.clear()
        runs.append(
            _aggregate_one_batch(
                xy,
                ids,
                polygons,
                _INT32_MAX,
                num_cells=num_cells,
                stream=stream,
                key_num_genes=max(1, len(found)),
                check_genes=False,
            )
        )
        _fold(runs, stream)

    encode = partial(_encoded, gene_column=gene_column, dtype=np.dtype(coords.dtype))
    with coords.device, queue:
        for xy, codes, genes in _points._partitions(
            frame, ("x", "y", gene_column), encode
        ):
            codes = _renumbered(codes, found.add(*genes))
            for start in range(0, len(xy), _PARTITION_ROWS):
                rows = slice(start, start + _PARTITION_ROWS)
                held.append((xy[rows], codes[rows]))
                if sum(len(ids) for _, ids in held) >= _PARTITION_ROWS:
                    count()
        if held or not runs:
            count()
        _fold(runs, stream, every=True)
        names, places = found.finish()
        if num_genes is not None and num_genes != len(names):
            raise ValueError("num_genes differs from the table's gene vocabulary")
        arrays = runs[0].indptr, runs[0].indices, runs[0].data
        if runs[0].nnz:
            _core.sort_csr_rows(*arrays, cp.asarray(places), len(names), stream)
        arrays = [array.get() for array in arrays]
    names = [str(name) for name in names]
    return CSRMatrix(*arrays, (num_cells, len(names)), names)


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
    sized for GPU memory. A points frame supplies ``num_genes`` and ``gene_names``.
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
        with x/y (or x_location/y_location) and a string gene column.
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

    Notes
    -----
    Batches are merged with exact integer arithmetic, so counts are never
    rounded.

    Where the files allow, points in Parquet files with a gene column of text
    or of categories, also under one row filter or with x and y scaled, are decoded by row
    group on worker threads, their gene ids from the dictionary codes of
    each row group. A matrix that outgrows the device is summed in host memory.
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
    frame = hasattr(batches, "iloc") or _points._is_dask(batches)
    tabular = frame or callable(getattr(batches, "scanner", None))
    if num_genes is not None or not tabular:
        if (
            isinstance(num_genes, bool)
            or not isinstance(num_genes, int)
            or num_genes < 0
            or num_genes > 2**31 - 1
        ):
            raise ValueError("num_genes must be a non-negative int32-sized integer")

    if tabular:
        from ..io._spatialdata import _transcript_source

        batches = _points._settled(batches, ("x", "y", gene_column))
        if frame and gene_column not in batches.columns:
            raise ValueError(f"points must contain gene column {gene_column!r}")
        # Parquet-backed points are read by row group where a plan says how,
        # into a matrix that the device can address.
        plan = _points._row_groups(batches, gene_column)
        if plan is not None and plan.gene and plan.rows:
            try:
                return _aggregate_staged(plan, polygons, num_genes, num_cells, stream)
            except _HostMemoryError as error:
                raise MemoryError(str(error)) from error
            except (MemoryError, _staging.Unreadable):
                pass  # The bounded batches below take little memory and any file.
        # A read by row group that gave up leaves little hope for another on the device.
        elif _points._is_dask(batches) and {"x", "y"} <= set(batches.columns):
            try:
                return _aggregate_partitions(
                    batches,
                    gene_column,
                    polygons,
                    num_genes,
                    num_cells=num_cells,
                    stream=stream,
                )
            except (MemoryError, RuntimeError) as error:
                if not _oom(error):
                    raise
                error.__traceback__ = None  # Its frames hold the memory of the step.
        replay, names = _transcript_source(batches, gene_column, coords.dtype)
        if num_genes is not None and num_genes != len(names):
            raise ValueError("num_genes differs from the table's gene vocabulary")
        num_genes = len(names)
        if num_genes > 2**31 - 1:
            raise ValueError("num_genes must be a non-negative int32-sized integer")
        source = replay()
    else:
        source = iter(batches)
        # An iterable can yield a fresh iterator over the same one-shot cursor.
        if isinstance(batches, Sequence):
            replay = partial(iter, batches)

    def aggregate(points, ids):
        return _aggregate_one_batch(
            points, ids, polygons, num_genes, num_cells=num_cells, stream=stream
        )

    queue = cp.cuda.ExternalStream(stream) if stream else cp.cuda.Stream.null
    with coords.device:
        # The current stream may still compute the batches that the caller made.
        queue.wait_event(_caller_work(cp))
    with coords.device, queue:
        # Keep the first batch for iterables that can only be consumed once.
        first = next(source, None)
        if first is None:
            if names is None:
                raise ValueError("batches must contain at least one transcript batch")
            first = (np.empty((0, 2), coords.dtype), np.empty(0, np.int32))
        points, ids = first  # Once: a pair may be an iterator.
        host_result = isinstance(points, np.ndarray)
        # The iterator of a tuple lets go of it at its end, and chain() does not.
        first = iter(((points, ids),))
        del points, ids
        bounded = _bounded_pairs(chain(first, source), coords)
        shape = (num_cells, num_genes)

        prior = accumulator = None
        rows = 0
        for batch in chain(bounded, (None,)):
            chunk = None
            try:
                if batch is not None:
                    points, ids, free = batch
                    if accumulator is not None:
                        csr_bytes = 12 * (prior or accumulator).nnz + 16 * (
                            num_cells + 1
                        )
                        capacity = min(1 << 25, _INT32_MAX, (free - csr_bytes) // 64)
                        if rows + len(points) > capacity:
                            prior = _merge_csr(prior, accumulator, stream=stream)
                            accumulator, rows = None, 0
                    chunk = aggregate(points, ids)
                    accumulator = _merge_csr(accumulator, chunk, stream=stream)
                    del chunk
                    rows += len(points)
                    del batch, points, ids
                    continue
                counts = _merge_csr(prior, accumulator, stream=stream)
            except (MemoryError, RuntimeError) as error:
                if not _oom(error):
                    raise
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

        def labels(points, ids):
            if isinstance(points, np.ndarray):
                points = cp.asarray(points, dtype=coords.dtype, order="C")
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
                except (MemoryError, RuntimeError) as error:
                    if not _oom(error) or len(points) <= 1:
                        raise
                else:
                    del points, ids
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
            bounded = chain(iter((batch,)), bounded)
        retained = [p for p in (prior, accumulator, chunk) if p is not None]
        prior = accumulator = chunk = batch = points = ids = None

        def remaining():
            while retained:
                yield from _count_records(retained.pop())
            if replay is not None:
                yield from parts(bounded, labels)
            else:
                for block in parts(bounded, aggregate):
                    yield from _count_records(block)

        counts = _host_csr(shape, remaining(), repeat if replay else None)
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
    # An empty array names no managed memory, which the kernels take apart.
    if not b.nnz:
        return a
    if not a.nnz:
        return b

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
