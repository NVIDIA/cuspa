# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from itertools import cycle
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import _core
from .._memory import _collect_host, _gpu_free_bytes, _HostMemoryError
from .._types import (
    Polygons,
    _array_device,
    _array_mod,
    _dtype_name,
    _require_array,
    _require_stream,
)
from ..io import _points, _staging

if TYPE_CHECKING:
    from collections.abc import Iterator

Predicate = Literal["contains", "intersects"]
_ASSIGN_WORK_BYTES = 32 << 20
# Pieces of points that fit the device before larger ones are tried again.
_GROW_AFTER = 4


def _predicate_flag(predicate: Predicate) -> int:
    if predicate == "contains":
        return 0
    if predicate == "intersects":
        return 1
    raise ValueError(f"predicate must be 'contains' or 'intersects', got {predicate!r}")


def _as_2d_xy(points: Any) -> Any:
    shape = tuple(points.shape)
    if len(shape) == 2 and shape[1] == 2:
        return points
    if len(shape) == 1 and shape[0] % 2 == 0:
        return points.reshape(shape[0] // 2, 2)
    raise ValueError(f"expected (N, 2) or (2N,) xy tensor, got shape {shape}")


def _grid_args(polygons: Polygons, stream: int) -> tuple:
    """The arguments that every query kernel takes after the points."""
    idx = polygons.ensure_index(stream=stream)
    return (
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
    )


def _empty_like(ref: Any, shape, dtype: str) -> Any:
    mod = _array_mod(ref)
    if mod == "cupy":
        import cupy as xp  # type: ignore[import-not-found]

        return xp.empty(shape, dtype=getattr(xp, dtype))
    if mod == "torch":
        import torch  # type: ignore[import-not-found]

        return torch.empty(shape, dtype=getattr(torch, dtype), device=ref.device)
    raise TypeError(f"Cannot auto-allocate for array of type {type(ref)!r}")


def _empty_int32_like(ref: Any, shape) -> Any:
    return _empty_like(ref, shape, "int32")


def _device_span(a: Any) -> tuple[int, int]:
    if _array_mod(a) == "torch":
        nbytes = int(a.numel()) * int(a.element_size())
        return (int(a.data_ptr()), nbytes) if nbytes else (0, 0)
    nbytes = int(a.nbytes)
    return (int(a.data.ptr), nbytes) if nbytes else (0, 0)


def _device_buffers_overlap(a: Any, b: Any) -> bool:
    a_ptr, a_len = _device_span(a)
    b_ptr, b_len = _device_span(b)
    return bool(a_len and b_len and a_ptr < b_ptr + b_len and b_ptr < a_ptr + a_len)


def _validate_query_arrays(
    points_xy: Any, polygons: Polygons, out: Any | None = None
) -> None:
    module = _require_array(
        points_xy,
        "points",
        ndim=2,
        dtype=("float32", "float64"),
    )
    if module != _array_mod(polygons.points_xy):
        raise TypeError("points and polygon buffers must use the same array provider")
    device = _array_device(points_xy)
    if device != _array_device(polygons.points_xy):
        raise TypeError("points and polygon buffers must use the same CUDA device")
    if _dtype_name(points_xy) != _dtype_name(polygons.points_xy):
        raise TypeError("points and polygon coordinates must have the same dtype")
    if out is not None:
        _require_array(out, "out", ndim=1, dtype="int32", module=module, device=device)
        if int(out.shape[0]) != int(points_xy.shape[0]):
            raise ValueError("out_cell_id size must equal number of points")
        if _device_buffers_overlap(points_xy, out):
            raise ValueError("out must not overlap input coordinates")


def _workspace_bytes(cp):
    return min(_ASSIGN_WORK_BYTES, _gpu_free_bytes(cp) // 2)


def _is_non_cupy_device(points: Any) -> bool:
    mod = _array_mod(points)
    if mod == "torch":
        return True
    return mod != "cupy" and hasattr(points, "__cuda_array_interface__")


def _batch_coordinate_buffers(points):
    if isinstance(points, np.ndarray):
        yield points
        return
    if isinstance(points, dict):
        columns = (points[k] for k in ("x", "y") if k in points)
    elif _array_mod(points) in ("pandas", "geopandas"):
        columns = (points[k].values for k in "xy" if k in points.columns)
    elif _array_mod(points) == "pyarrow" and hasattr(points, "columns"):
        columns = (points[k] for k in _points._point_columns(points.schema).values())
    else:
        return
    for column in columns:
        # Nullable pandas columns wrap a NumPy array or Arrow chunks.
        column = getattr(column, "_values", column)
        column = getattr(column, "_pa_array", column)
        values = getattr(column, "_data", column)
        if isinstance(values, np.ndarray):
            yield values
        elif _array_mod(values) == "pyarrow":
            import pyarrow as pa

            dtype = values.type
            if not (pa.types.is_floating(dtype) or pa.types.is_integer(dtype)):
                continue
            width = dtype.bit_width // 8
            chunks = (values,) if isinstance(values, pa.Array) else values.iterchunks()
            for chunk in chunks:
                data = chunk.buffers()[1]
                if data is not None and data.is_cpu:
                    yield data.slice(chunk.offset * width, len(chunk) * width)


def _coordinate_buffers(points):
    """Expose existing host storage without computing or copying coordinates."""
    if isinstance(points, (list, tuple)):
        for batch in points:
            yield from _batch_coordinate_buffers(batch)
        return
    yield from _batch_coordinate_buffers(points)


def _staged_plan(points, polygons):
    """Plan a read by row group of lazy points for CuPy polygons, or None."""
    cupy = _array_mod(polygons.points_xy) == "cupy"
    plan = _points._row_groups(points) if cupy else None
    # Points without rows are left to the bounded batches, which index the polygons.
    return plan if plan is not None and plan.rows else None


def _caller_work(cp):
    """Record the work of the caller's current stream, which computes its arrays."""
    return cp.cuda.get_current_stream().record()


def _oom(error):
    # CuPy without a memory pool reports a full device in a CUDARuntimeError.
    return (
        isinstance(error, MemoryError)
        or str(error) == "CUDA error: out of memory"
        or str(error).startswith("cudaErrorMemoryAllocation")
    )


def _assignment_batches(
    points: Any,
    polygons: Polygons,
    *,
    predicate: Predicate = "contains",
    stream: int = 0,
) -> Iterator[np.ndarray]:
    """Yield labels for immediate copying to the host result."""
    import cupy as cp

    from ..io._points import host_points

    _predicate_flag(predicate)
    _require_stream(stream)
    coords = polygons.points_xy
    if not isinstance(coords, cp.ndarray):
        raise TypeError("host point assignment requires CuPy polygons")
    device = coords.device
    with device:
        queue = cp.cuda.ExternalStream(stream) if stream else cp.cuda.Stream.null
        if isinstance(points, cp.ndarray):
            queue.wait_event(_caller_work(cp))
        with queue:
            polygons.ensure_index(stream=stream)
        row_bytes = 2 * coords.itemsize + np.dtype(np.int32).itemsize
        rows = _workspace_bytes(cp) // row_bytes
    if rows < 1:
        raise MemoryError("insufficient GPU memory for an assignment batch")
    device_input = isinstance(points, cp.ndarray)
    if not device_input and _is_non_cupy_device(points):
        raise TypeError(
            f"host assignment requires NumPy, CuPy, or tabular points; got {type(points)!r}"
        )
    if device_input or isinstance(points, np.ndarray):
        rows = min(rows, max(1, len(_as_2d_xy(points))))
    with device, queue:
        while True:
            try:
                xy, labels = (
                    None if device_input else cp.empty((rows, 2), coords.dtype),
                    cp.empty(rows, cp.int32),
                )
                break
            except (MemoryError, RuntimeError) as error:
                if rows == 1 or not _oom(error):
                    raise
                rows = max(1, rows // 2)
    if device_input:
        _validate_query_arrays(points, polygons)
        for start in range(0, len(points), rows):
            block = points[start : start + rows]
            with device, queue:
                result = labels[: len(block)]
                assign_points(
                    block, polygons, predicate=predicate, out=result, stream=stream
                )
                host = result.get()
            yield host
        return
    with device, queue:
        try:
            storage = cp.cuda.alloc_pinned_memory(2 * xy.nbytes + labels.nbytes)
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError):
            storage = np.empty(2 * xy.nbytes + labels.nbytes, np.uint8)
        inputs = np.ndarray((2, rows, 2), coords.dtype, buffer=storage)
        output = np.ndarray(rows, np.int32, buffer=storage, offset=inputs.nbytes)
        pageable = isinstance(storage, np.ndarray)
    batches = host_points(points, rows=rows, dtype=coords.dtype, buffers=cycle(inputs))
    block = next(batches, None)
    while block is not None:
        n = len(block)
        try:
            with device, queue:
                xy[:n].set(block, stream=queue)
                assign_points(
                    xy[:n], polygons, predicate=predicate, out=labels[:n], stream=stream
                )
                labels[:n].get(out=output[:n], stream=queue, blocking=pageable)
            # Pack the next host slot while this upload, assignment and download run.
            block = next(batches, None)
        finally:
            with device:
                queue.synchronize()
        yield output[:n]


def _staged(plan, polygons, predicate, stream, out, *, overlap=False):
    """Read Parquet row groups once for labels in ``out``, pairs, or both."""
    import cupy as cp

    edge_flag = _predicate_flag(predicate)
    _require_stream(stream)
    coords = polygons.points_xy
    queue = cp.cuda.ExternalStream(stream) if stream else cp.cuda.Stream.null
    # A slot carries the labels of a batch back, or a page of its pairs.
    width = 16 if overlap else 4
    with coords.device, queue, _staging.Stage(plan, cp, result_bytes=width) as stage:
        grid = _grid_args(polygons, stream)
        masks = cp.empty(stage.batch_rows, cp.int64) if overlap else None
        labels = cp.empty(stage.batch_rows, cp.int32) if out is not None else None
        pairs = _staging.HostPairs(stage, sum(plan.rows)) if overlap else None
        try:
            limit = stage.slot_bytes // 16
            start = 0
            for (x, y), _ in stage.columns():
                n = len(x)
                batch = labels[:n] if labels is not None else None
                if pairs is None:
                    _core.assign_points(x, *grid, batch, edge_flag, stream, y)
                else:
                    pages = _overlap_pages(
                        (x, y),
                        polygons,
                        predicate,
                        stream,
                        limit,
                        at=start,
                        masks=masks[:n],
                        labels=batch,
                    )
                    for page in pages:
                        if len(page):
                            pairs.append(page)
                        # The next page takes the memory of this one.
                        del page
                if batch is not None:
                    stage.download(batch, out[start : start + n])
                start += n
            stage.wait()
            if pairs is None:
                return out
            result = pairs.finish()
            return (result, out) if out is not None else result
        finally:
            if pairs is not None:
                pairs.close()


def assign_points(
    points: Any,
    polygons: Polygons,
    *,
    predicate: Predicate = "contains",
    out: Any | None = None,
    stream: int = 0,
) -> Any:
    """Assign each point to one polygon.

    Parameters
    ----------
    points
        Device tensor of shape ``(N, 2)`` or flat interleaved ``(2N,)``.
        CuPy polygons also accept NumPy coordinates, a points frame, an Arrow
        dataset, or an iterable of batches: ``(N, 2)`` arrays, or tables with
        ``x`` and ``y`` columns.
    polygons
        :class:`cuspa.Polygons`. Its ``aabbs`` and ``index`` fields are
        populated on first call and reused on subsequent calls.
    predicate
        ``"contains"`` (default) — strict interior; on-edge points excluded
        (matches GEOS ``contains``). ``"intersects"`` — edge-inclusive.
    out
        Optional writable ``int32`` array of length ``N``, including a chunked host array.
    stream
        CUDA stream handle. ``0`` means the default stream.

    Returns
    -------
    array
        One ``int32`` polygon index per point, or ``-1`` for an unassigned point.
        Returns ``out`` when supplied. Otherwise host inputs return NumPy labels
        and device inputs return device labels. If a CuPy label array exceeds
        available GPU memory, the labels are returned in NumPy.

    Notes
    -----
    When polygons overlap, the first containing polygon found (in index order
    within each grid cell) wins. Use :func:`overlap_pairs` if you need all
    containing polygons per point.

    Where the files allow, points in Parquet files, also under one row filter
    or with x and y scaled, are decoded by row group on worker threads while
    the GPU labels the batches before. Other sources, and a host ``out`` that
    is no NumPy array, are read in bounded batches or by partition.
    """
    module = _array_mod(points)
    if module not in ("cupy", "torch") or (
        out is not None and _array_mod(out) not in ("cupy", "torch")
    ):
        if _is_non_cupy_device(points):
            raise TypeError(
                f"host output requires NumPy, CuPy, or tabular points; got {type(points)!r}"
            )
        if out is not None and (
            _array_mod(out) in ("cupy", "torch")
            or getattr(out, "dtype", None) != np.int32
        ):
            raise TypeError("out must be a writable host int32 array")
        if isinstance(points, np.ndarray) or module in ("cupy", "torch"):
            points = _as_2d_xy(points)
            rows = len(points)
        elif hasattr(points, "iloc") and not _points._is_dask(points):
            rows = len(points)
        else:
            rows = getattr(points, "num_rows", None)
            if not isinstance(rows, int):
                rows = None  # A column of a frame, or a method.
        if isinstance(out, np.ndarray):
            if not out.flags.writeable:
                raise ValueError("out must be writable")
            if any(np.shares_memory(out, buf) for buf in _coordinate_buffers(points)):
                raise ValueError("out must not overlap input coordinates")
        plain = out is None or isinstance(out, np.ndarray)
        plan = _staged_plan(points, polygons) if plain else None
        if plan is not None:
            total = sum(plan.rows)
            if out is not None and out.shape != (total,):
                raise ValueError("out has the wrong shape")
            target = out
            try:
                if target is None:
                    target = np.empty(total, np.int32)
                return _staged(plan, polygons, predicate, stream, target)
            except (MemoryError, _staging.Unreadable) as error:
                # Restart at row zero in the same label array, even if the
                # staged reader already filled part of it, unless the source
                # length itself changed and the caller did not supply out.
                del plan
                if (
                    out is None
                    and target is not None
                    and not isinstance(error.__cause__, ValueError)
                ):
                    out = target
        labels = _assignment_batches(
            points, polygons, predicate=predicate, stream=stream
        )
        return _collect_host(labels, np.int32, size=rows, out=out)
    points_xy = _as_2d_xy(points)
    _require_stream(stream)
    _validate_query_arrays(points_xy, polygons, out)

    edge_flag = _predicate_flag(predicate)
    grid = _grid_args(polygons, stream)
    n = int(points_xy.shape[0])
    if out is None:
        try:
            out = _empty_int32_like(points_xy, n)
        except (MemoryError, RuntimeError) as error:
            if module != "cupy" or not _oom(error):
                raise
        if out is None:
            labels = _assignment_batches(
                points_xy, polygons, predicate=predicate, stream=stream
            )
            return _collect_host(labels, np.int32, size=n)
    if n == 0 and int(out.shape[0]) == 0:
        # An empty array names no managed memory, which the kernels take apart.
        return out

    _core.assign_points(points_xy, *grid, out, edge_flag, stream)
    return out


def overlap_pairs(
    points: Any,
    polygons: Polygons,
    *,
    predicate: Predicate = "contains",
    return_labels: bool = False,
    stream: int = 0,
) -> Any:
    """Return all matching ``(point_idx, polygon_idx)`` pairs.

    A point can appear more than once when polygons overlap.

    Parameters
    ----------
    points
        Device XY tensor. CuPy polygons also accept NumPy coordinates, a points
        frame, an Arrow dataset, or an iterable of batches: ``(N, 2)`` arrays,
        or tables with ``x`` and ``y`` columns.
    polygons
        :class:`cuspa.Polygons`. The shared uniform-grid index is built on
        first call and reused.
    predicate
        ``"contains"`` (default) or ``"intersects"`` (edge-inclusive).
    return_labels
        Also record the first match per point while counting overlaps.
    stream
        CUDA stream handle.

    Returns
    -------
    array or tuple of arrays
        All ``(point_idx, polygon_idx)`` pairs, ordered by input point and then
        by the polygon's position in the grid cell list. Host inputs return an
        ``int64`` NumPy array. Device inputs return an ``int32`` device tensor.
        CuPy inputs use the host result when there are more than ``2**31 - 1``
        input points or GPU memory is insufficient for the operation.
        With ``return_labels=True``, returns ``(pairs, labels)`` on the same
        device or host. The ``int32`` labels match :func:`assign_points`,
        including ``-1`` for points without a match.

    Notes
    -----
    Points in Parquet files are read as for :func:`assign_points`.
    """
    module = _array_mod(points)
    n = len(_as_2d_xy(points)) if module in ("cupy", "torch") else None
    if n is not None and n <= 2**31 - 1:
        try:
            labels = _empty_int32_like(points, (n,)) if return_labels else None
            pairs = next(
                _overlap_pages(points, polygons, predicate, stream, None, labels=labels)
            )
            return (pairs, labels) if return_labels else pairs
        except (RuntimeError, MemoryError) as exc:
            if module != "cupy" or not _oom(exc):
                raise
            labels = None  # Release the full device buffer before retrying in batches.
    elif module == "torch":
        raise OverflowError("overlap_pairs supports at most 2^31-1 input points")
    elif _is_non_cupy_device(points):
        raise TypeError(
            f"points must be a CuPy, CUDA PyTorch, or host point source; got {type(points)!r}"
        )
    plan = _staged_plan(points, polygons)
    if plan is not None:
        try:
            labels = np.empty(sum(plan.rows), np.int32) if return_labels else None
            return _staged(plan, polygons, predicate, stream, labels, overlap=True)
        except _HostMemoryError as error:
            raise MemoryError(str(error)) from error
        except (MemoryError, _staging.Unreadable):
            del plan  # Release the row masks before restarting in bounded batches.
    # A one-shot source may have an unknown number of points, including misses.
    labels = bytearray() if return_labels else None
    batches = _overlap_batches(
        points, polygons, predicate=predicate, stream=stream, labels=labels
    )
    pairs = _collect_host(batches, np.int64, (2,))
    return (pairs, np.frombuffer(labels, np.int32)) if return_labels else pairs


def _overlap_pages(
    points, polygons, predicate, stream, max_pairs, *, at=0, masks=None, labels=None
):
    _require_stream(stream)
    y = None
    if isinstance(points, tuple):
        points, y = points  # Of a staged read, whose plan fits the polygons.
    else:
        points = _as_2d_xy(points)
        _validate_query_arrays(points, polygons)
    n = int(points.shape[0])
    if n > 2**31 - 1:
        raise OverflowError("overlap_pairs supports at most 2^31-1 input points")

    grid = _grid_args(polygons, stream)
    edge_flag = _predicate_flag(predicate)
    if n == 0:
        if masks is None:
            yield _empty_int32_like(points, (0, 2))
        return

    # int64 offsets let the total pair count exceed 2^31-1.
    offsets = _empty_like(points, n + 1, "int64")
    args = points, *grid, offsets
    # The hits recorded in masks while counting are not tested again.
    count = int(
        _core.overlap_count_and_scan(*args, edge_flag, stream, masks, y, labels)
    )
    if count == 0:
        if masks is None:
            yield _empty_int32_like(points, (0, 2))
        return
    limit = min(max_pairs, count) if max_pairs else count
    first = 0
    while first < count:
        n_pairs = min(limit, count - first)
        try:
            if masks is None:
                pairs = _empty_int32_like(points, (n_pairs, 2))
            else:
                # A staged read numbers the points of the whole table. Its
                # pages are of one size, so each takes the block of the last.
                pairs = _empty_like(points, (min(limit, count), 2), "int64")[:n_pairs]
        except (MemoryError, RuntimeError) as error:
            # A staged read leaves a device this full to the bounded batches.
            smaller = max_pairs is not None and n_pairs >= 2 and masks is None
            if not smaller or not _oom(error):
                raise
            limit = n_pairs // 2
            continue
        _core.overlap_emit(*args, pairs, edge_flag, stream, first, at, masks, y)
        yield pairs
        first += n_pairs
        del pairs


def _overlap_batches(
    points: Any,
    polygons: Polygons,
    *,
    predicate: Predicate = "contains",
    stream: int = 0,
    labels: bytearray | None = None,
) -> Iterator[np.ndarray]:
    """Yield NumPy int64 (global point index, polygon index) pairs in input order.

    Accepts host point sources or a CuPy array with CuPy polygons. Input and
    output batches are bounded independently, including multiple hits per point.
    """
    import cupy as cp

    from ..io._points import host_points

    _predicate_flag(predicate)
    _require_stream(stream)
    coords = polygons.points_xy
    if not isinstance(coords, cp.ndarray):
        raise TypeError("streamed overlaps require CuPy polygons")
    device = coords.device
    with device:
        queue = cp.cuda.ExternalStream(stream) if stream else cp.cuda.Stream.null
        if isinstance(points, cp.ndarray):
            queue.wait_event(_caller_work(cp))
        with queue:
            polygons.ensure_index(stream=stream)
        budget = _workspace_bytes(cp)
    if budget < 64:
        raise MemoryError("insufficient GPU memory for an overlap batch")
    rows = budget // 64  # XY, counts, scan offsets and scratch in addition to output.
    if isinstance(points, cp.ndarray):
        points = _as_2d_xy(points)
        _validate_query_arrays(points, polygons)
        blocks = (points,)
    elif _is_non_cupy_device(points):
        raise TypeError(
            f"streamed overlaps require NumPy, CuPy, or tabular points; got {type(points)!r}"
        )
    else:
        blocks = host_points(points, rows=rows, dtype=coords.dtype)
    base = 0
    size = rows  # Smaller while the device has no room for as many.
    fitted = 0
    for block in blocks:
        start = 0
        while start < len(block):
            n = min(size, len(block) - start)
            batch = None
            try:
                with device, queue:
                    if labels is not None:
                        batch = cp.empty(n, cp.int32)
                    pages = _overlap_pages(
                        cp.asarray(block[start : start + n]),
                        polygons,
                        predicate,
                        stream,
                        budget // 32,
                        labels=batch,
                    )
                    page = next(pages)
            except (MemoryError, RuntimeError) as exc:
                if n == 1 or not _oom(exc):
                    raise
                size, fitted = n // 2, 0
                continue
            if labels is not None:
                # Count succeeded. Append once, even for an empty or multi-page result.
                with device, queue:
                    labels.extend(memoryview(batch.get()).cast("B"))
            fitted += 1
            if fitted == _GROW_AFTER:
                size, fitted = min(rows, 2 * size), 0
            while page is not None:
                with device, queue:
                    pairs = page.get().astype(np.int64)
                    del page
                if len(pairs):
                    pairs[:, 0] += base
                    yield pairs
                with device, queue:
                    page = next(pages, None)
            start += n
            base += n
