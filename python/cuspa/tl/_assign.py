# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import warnings
from contextlib import closing
from itertools import cycle
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import _core
from .._memory import _collect_host, _Released
from .._types import (
    Polygons,
    _array_device,
    _array_mod,
    _cupy_stream,
    _dtype_name,
    _require_array,
    _require_stream,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

Predicate = Literal["contains", "intersects"]
_ASSIGN_WORK_BYTES = 32 << 20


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


def _free_bytes(cp):
    """Return allocatable GPU bytes and whether CuPy's pool makes that exact."""
    free, _ = cp.cuda.runtime.memGetInfo()
    pool = getattr(cp.cuda.get_allocator(), "__self__", None)
    pooled = isinstance(pool, cp.cuda.MemoryPool)
    if pooled:
        free += pool.free_bytes()
        if limit := pool.get_limit():
            free = min(free, limit - pool.used_bytes())
    return free, pooled


def _out_of_memory(error: BaseException) -> bool:
    """Whether an allocator ran out: CuPy's pool, CUDA without one, or PyTorch.

    So did a system without room for one more thread.
    """
    if isinstance(error, MemoryError):
        return True
    # A thread that cannot start has no room for its stack, under a limit on
    # the address space, say. CPython says so in a RuntimeError of this text
    # and of no class of its own. A reader that starts fewer threads answers.
    # Only a plain string is compared with the text. An array in its place
    # answers with an array, which is neither true nor false, and a string of
    # a class of its own answers as that class sees fit.
    if (
        type(error) is RuntimeError
        and len(error.args) == 1
        and type(error.args[0]) is str
        and error.args[0] == "can't start new thread"
    ):
        return True
    status = getattr(error, "status", None)
    # The compiler of CuPy's kernels numbers its errors its own way: its 1 is
    # the memory it ran out of, and its 2 a program that it could not create.
    nvrtc = sys.modules.get("cupy_backends.cuda.libs.nvrtc")
    kind = getattr(nvrtc, "NVRTCError", None)
    if isinstance(kind, type) and isinstance(error, kind):
        return status == 1
    # CUDA reports cudaErrorMemoryAllocation, which is no MemoryError.
    if status == 2:
        return True
    # PyTorch raises a RuntimeError of its own, and only if it is loaded. A
    # module that is still being imported, or stands in for it, has no such
    # class, and asking it must not replace the error at hand.
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    kind = getattr(cuda, "OutOfMemoryError", None)
    return isinstance(kind, type) and isinstance(error, kind)


def _workspace_bytes(cp):
    return min(_ASSIGN_WORK_BYTES, _free_bytes(cp)[0] // 2)


def _warn_host_result(what, reason="GPU memory is insufficient"):
    warnings.warn(
        f"{reason}; returning {what} in NumPy instead of CuPy",
        RuntimeWarning,
        stacklevel=3,
    )


def _query_args(points_xy: Any, polygons: Polygons, stream: int) -> tuple:
    idx = polygons.ensure_index(stream=stream)
    return (
        points_xy,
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


def _staged_plan(points: Any, gene_column: str | None = None) -> Any:
    """Plan row-group reads for Parquet-backed points, or return None.

    A plan that runs out of memory is none either: the bounded batches read
    without it, and without the masks of a row filter that it holds.
    """
    if not (
        callable(getattr(points, "scanner", None)) or hasattr(points, "get_partition")
    ):
        return None
    from ..io._points import _row_groups

    try:
        return _row_groups(points, gene_column)
    except Exception as error:
        # A plan is given or refused. Any other failure is the caller's to see.
        if not _out_of_memory(error):
            raise
        return None


def _assign_staged(
    plan: Any, polygons: Polygons, predicate: Predicate, out: Any, stream: int
) -> Any:
    """Label Parquet row groups staged in pinned memory.

    Worker threads decode the columns and copy finished labels into ``out``
    while the GPU assigns the batch in between.
    """
    import cupy as cp

    from ..io._staging import Stage

    _predicate_flag(predicate)
    _require_stream(stream)
    coords = polygons.points_xy
    if not isinstance(coords, cp.ndarray):
        raise TypeError("host point assignment requires CuPy polygons")
    total = sum(plan.rows)
    if out is None:
        out = np.empty(total, np.int32)
    elif tuple(out.shape) != (total,):
        raise ValueError("out has the wrong shape")
    parallel = isinstance(out, np.ndarray)
    queue = _cupy_stream(cp, stream)
    with coords.device, queue, Stage(plan, cp) as stage:
        rows = stage.rows
        x, y = cp.empty(rows, plan.dtype), cp.empty(rows, plan.dtype)
        xy, labels = cp.empty((rows, 2), coords.dtype), cp.empty(rows, cp.int32)
        start = 0
        for slot, n, _ in stage.batches():
            x[:n].set(slot.x[:n], stream=queue)
            y[:n].set(slot.y[:n], stream=queue)
            _core.pack_xy(x[:n], y[:n], xy[:n], stream)
            assign_points(
                xy[:n], polygons, predicate=predicate, out=labels[:n], stream=stream
            )
            # The slot carries the labels back once its columns are uploaded.
            block = slot.view(np.int32, n)
            labels[:n].get(out=block, stream=queue)
            if parallel:
                stage.copy_out(out, start, block, slot)
            else:
                out[start : start + n] = block
                stage.release(slot)
            start += n
        stage.wait()
    return out


def _overlap_staged(
    plan: Any, polygons: Polygons, predicate: Predicate, stream: int
) -> np.ndarray:
    """Find the pairs of Parquet row groups staged in pinned memory.

    The device writes ``int64`` pairs with global point indices, and worker
    threads copy them into the growing host result.
    """
    import cupy as cp

    from ..io import _staging

    edge_flag = _predicate_flag(predicate)
    _require_stream(stream)
    coords = polygons.points_xy
    if not isinstance(coords, cp.ndarray):
        raise TypeError("streamed overlaps require CuPy polygons")
    queue = _cupy_stream(cp, stream)
    # A slot holds one pair per point, which most batches stay under.
    with coords.device, queue, _staging.Stage(plan, cp, result_bytes=16) as stage:
        rows = stage.rows
        x, y = cp.empty(rows, plan.dtype), cp.empty(rows, plan.dtype)
        xy, offsets = cp.empty((rows, 2), coords.dtype), cp.empty(rows + 1, cp.int64)
        pairs, masks = cp.empty((rows, 2), cp.int64), cp.empty(rows, cp.int64)
        # The most pairs one launch writes and one slot carries. Sized by the
        # rows of a small table, points in many polygons each would take a
        # launch per polygon.
        page = stage.page // 16
        result = _staging.HostPairs(stage)
        total, base = sum(plan.rows), 0
        for slot, n, _ in stage.batches():
            x[:n].set(slot.x[:n], stream=queue)
            y[:n].set(slot.y[:n], stream=queue)
            _core.pack_xy(x[:n], y[:n], xy[:n], stream)
            args = (*_query_args(xy[:n], polygons, stream), offsets[: n + 1])
            # Counting waits for the stream, so the slot is free for the pairs.
            hits = masks[:n]
            count = int(_core.overlap_count_and_scan(*args, edge_flag, stream, hits))
            if base == 0:
                # Expect the density of the first batch, with some headroom.
                result.reserve(count * total // n + (count * total // n >> 3))
            if len(pairs) < min(count, page):
                # Doubling, so that batches of a similar density allocate once.
                pairs = None
                grown = min(page, 1 << (count - 1).bit_length())
                pairs = cp.empty((grown, 2), cp.int64)
            first = 0
            while first < count:
                k = min(len(pairs), count - first)
                _core.overlap_emit(
                    *args, pairs[:k], edge_flag, stream, first, base, hits
                )
                slot = stage.fit(slot, 16 * k) if slot else stage.acquire(16 * k)
                block = slot.view(np.int64, (k, 2))
                pairs[:k].get(out=block, stream=queue)
                result.append(block, slot)
                slot, first = None, first + k
            if slot is not None:
                stage.release(slot)
            base += n
        return result.finish()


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
        queue = _cupy_stream(cp, stream)
        with queue:
            polygons.ensure_index(stream=stream)
        row_bytes = 2 * coords.itemsize + np.dtype(np.int32).itemsize
        rows = _workspace_bytes(cp) // row_bytes
    if rows < 1:
        raise MemoryError("insufficient GPU memory for an assignment batch")
    device_input = isinstance(points, cp.ndarray)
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
            except MemoryError:
                if rows == 1:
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
    try:
        block = next(batches, None)
        while block is not None:
            n = len(block)
            try:
                with device, queue:
                    xy[:n].set(block, stream=queue)
                    assign_points(
                        xy[:n],
                        polygons,
                        predicate=predicate,
                        out=labels[:n],
                        stream=stream,
                    )
                    labels[:n].get(out=output[:n], stream=queue, blocking=pageable)
                # Pack the next host slot while this upload, assignment and
                # download run.
                block = next(batches, None)
            finally:
                with device:
                    queue.synchronize()
            yield output[:n]
    finally:
        # Dask keeps the error of a partition in a cycle with the calls it has
        # passed, this one among them, until a collection finds it. The arrays
        # of the batches and their page-locked memory do not wait for that.
        xy = labels = storage = inputs = output = block = None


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
        dataset, or batches of x/y columns.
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

    Parquet-backed points with float32 or float64 coordinates are decoded on
    ``pyarrow.cpu_count()`` worker threads into page-locked memory while the
    GPU labels the previous row groups.
    """
    module = _array_mod(points)
    if module not in ("cupy", "torch") or (
        out is not None and _array_mod(out) not in ("cupy", "torch")
    ):
        if out is not None and (
            _array_mod(out) in ("cupy", "torch")
            or getattr(out, "dtype", None) != np.int32
        ):
            raise TypeError("out must be a writable host int32 array")
        if isinstance(points, np.ndarray) or module in ("cupy", "torch"):
            points = _as_2d_xy(points)
            rows = len(points)
        elif hasattr(points, "iloc") and not hasattr(points, "get_partition"):
            rows = len(points)
        elif callable(getattr(points, "scanner", None)):
            from ..io._points import _dataset_rows

            # Size the labels once. Parquet answers from file metadata.
            rows = _dataset_rows(points)
        elif hasattr(points, "get_partition"):
            from ..io._points import _parquet_scan

            scan = _parquet_scan(points)
            rows = None if scan is None else scan.count_rows()
        else:
            rows = getattr(points, "num_rows", None)
        if isinstance(out, np.ndarray) and not out.flags.writeable:
            raise ValueError("out must be writable")
        if (
            isinstance(points, np.ndarray)
            and isinstance(out, np.ndarray)
            and np.shares_memory(out, points)
        ):
            raise ValueError("out must not overlap input coordinates")
        plan = _staged_plan(points)
        if plan is not None:
            try:
                # Whoever keeps the error of the read keeps none of its memory.
                with _Released():
                    return _assign_staged(plan, polygons, predicate, out, stream)
            except Exception as error:
                # The bounded batches below need far less GPU memory.
                if not _out_of_memory(error):
                    raise
            # The batches read without the plan, and without the masks of a
            # row filter that it holds. An error of theirs holds this call,
            # until a collection where it is the error of a task of Dask.
            del plan
        labels = _assignment_batches(
            points, polygons, predicate=predicate, stream=stream
        )
        # The bounded batches end with the call, and whoever keeps an error
        # of theirs keeps none of their memory: the arrays of a batch, its
        # page-locked buffers, and what a reader behind them has read ahead.
        with _Released(), closing(labels):
            return _collect_host(labels, np.int32, size=rows, out=out)
    points_xy = _as_2d_xy(points)
    poly_xy = _as_2d_xy(polygons.points_xy)
    _require_stream(stream)
    _validate_query_arrays(points_xy, polygons, out)

    edge_flag = _predicate_flag(predicate)
    idx = polygons.ensure_index(stream=stream)
    n = int(points_xy.shape[0])
    if out is None:
        try:
            out = _empty_int32_like(points_xy, n)
        except MemoryError:
            if module != "cupy":
                raise
        if out is None:
            _warn_host_result("labels")
            labels = _assignment_batches(
                points_xy, polygons, predicate=predicate, stream=stream
            )
            # As above: the labels of a batch on the device go with the call.
            with _Released(), closing(labels):
                return _collect_host(labels, np.int32, size=n)

    _core.assign_points(
        points_xy,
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
        poly_xy,
        out,
        edge_flag,
        stream,
    )
    return out


def overlap_pairs(
    points: Any,
    polygons: Polygons,
    *,
    predicate: Predicate = "contains",
    stream: int = 0,
) -> Any:
    """Return all matching ``(point_idx, polygon_idx)`` pairs.

    A point can appear more than once when polygons overlap.

    Parameters
    ----------
    points
        Device XY tensor. CuPy polygons also accept NumPy coordinates, a points
        frame, an Arrow dataset, or batches of x/y columns.
    polygons
        :class:`cuspa.Polygons`. The shared uniform-grid index is built on
        first call and reused.
    predicate
        ``"contains"`` (default) or ``"intersects"`` (edge-inclusive).
    stream
        CUDA stream handle.

    Returns
    -------
    array
        All ``(point_idx, polygon_idx)`` pairs, ordered by input point and then
        by the polygon's position in the grid cell list. Host inputs return an
        ``int64`` NumPy array. Device inputs return an ``int32`` device tensor.
        CuPy inputs use the host result when there are more than ``2**31 - 1``
        input points or GPU memory is insufficient for the operation.

    Notes
    -----
    Parquet-backed points with float32 or float64 coordinates are decoded on
    ``pyarrow.cpu_count()`` worker threads into page-locked memory, and the
    same threads copy finished pairs into the result.
    """
    module = _array_mod(points)
    if module == "torch" or (module == "cupy" and len(_as_2d_xy(points)) <= 2**31 - 1):
        try:
            return next(_overlap_pages(points, polygons, predicate, stream, None))
        except MemoryError:
            if module != "cupy":
                raise
        _warn_host_result("overlap pairs")
    elif module == "cupy":
        _warn_host_result("overlap pairs", "more than 2**31 - 1 input points")
    elif (plan := _staged_plan(points)) is not None:
        try:
            # Whoever keeps the error of the read keeps none of its memory.
            with _Released():
                return _overlap_staged(plan, polygons, predicate, stream)
        except Exception as error:
            # The bounded batches below need far less GPU memory.
            if not _out_of_memory(error):
                raise
        # As the bounded labels, the batches read without the plan and its masks.
        del plan
    batches = _overlap_batches(points, polygons, predicate=predicate, stream=stream)
    # As the bounded labels do: the batches end with the call, and whoever
    # keeps an error of theirs keeps none of their memory.
    with _Released(), closing(batches):
        return _collect_host(batches, np.int64, (2,))


def _overlap_pages(points, polygons, predicate, stream, max_pairs):
    points_xy = _as_2d_xy(points)
    _require_stream(stream)
    _validate_query_arrays(points_xy, polygons)
    n = int(points_xy.shape[0])
    if n > 2**31 - 1:
        raise OverflowError("overlap_pairs supports at most 2^31-1 input points")

    edge_flag = _predicate_flag(predicate)

    # int64 offsets let the total pair count exceed 2^31-1.
    offsets = _empty_like(points_xy, n + 1, "int64")
    args = (*_query_args(points_xy, polygons, stream), offsets)
    try:
        # The hits found while counting, so emitting need not test them again.
        masks = _empty_like(points_xy, n, "int64")
        count = int(_core.overlap_count_and_scan(*args, edge_flag, stream, masks))
    except Exception as error:
        if not _out_of_memory(error):
            raise
        # The masks only save time, and counting may fit without them.
        masks = None
        count = int(_core.overlap_count_and_scan(*args, edge_flag, stream))
    limit = max_pairs or max(1, count)
    first = 0
    while first < max(1, count):
        n_pairs = min(limit, count - first)
        try:
            pairs = _empty_int32_like(points_xy, (n_pairs, 2))
        except Exception as error:
            if not _out_of_memory(error):
                raise
            if masks is not None:
                # Their memory may be what the pairs lack. Emitting tests the
                # polygons again without them.
                masks = None
                continue
            if max_pairs is None or n_pairs < 2:
                raise
            limit = n_pairs // 2
            continue
        if count:
            _core.overlap_emit(*args, pairs, edge_flag, stream, first, 0, masks)
        yield pairs
        first += max(1, n_pairs)
        del pairs


def _overlap_batches(
    points: Any,
    polygons: Polygons,
    *,
    predicate: Predicate = "contains",
    stream: int = 0,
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
        queue = _cupy_stream(cp, stream)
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
    else:
        blocks = host_points(points, rows=rows, dtype=coords.dtype)
    base = 0
    for block in blocks:
        start = 0
        while start < len(block):
            n = min(rows, len(block) - start)
            try:
                with device, queue:
                    pages = _overlap_pages(
                        cp.asarray(block[start : start + n]),
                        polygons,
                        predicate,
                        stream,
                        budget // 32,
                    )
                    page = next(pages)
            except MemoryError:
                if n == 1:
                    raise
                rows = n // 2
                continue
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
