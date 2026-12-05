# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import types
import warnings
import weakref
from unittest import mock

import pytest

cp = pytest.importorskip("cupy")
import numpy as np

import cuspa as cs
from cuspa import _core
from cuspa.tl import _assign


def _square(cx: float, cy: float, r: float, dtype=cp.float32):
    xs = cp.array([cx - r, cx + r, cx + r, cx - r, cx - r], dtype=dtype)
    ys = cp.array([cy - r, cy - r, cy + r, cy + r, cy - r], dtype=dtype)
    return cp.stack([xs, ys], axis=1)


def _polys_from_squares(squares):
    poly_pts = cp.concatenate(squares, axis=0)
    ring_offsets = cp.asarray([i * 5 for i in range(len(squares) + 1)], dtype=cp.int32)
    part_offsets = cp.arange(len(squares) + 1, dtype=cp.int32)
    return cs.Polygons(part_offsets, ring_offsets, poly_pts)


def test_overlap_pairs_disjoint_polygons_match_assign():
    polys = _polys_from_squares([_square(0, 0, 1), _square(10, 10, 1)])
    points = cp.asarray(
        [
            [0.0, 0.0],  # poly 0
            [10.0, 10.0],  # poly 1
            [5.0, 5.0],  # neither
            [0.5, -0.5],  # poly 0
            [100.0, 0.0],  # outside bbox
        ],
        dtype=cp.float32,
    )
    pairs = cp.asnumpy(cs.tl.overlap_pairs(points, polys))
    expected = np.array([[0, 0], [1, 1], [3, 0]], dtype=np.int32)
    assert np.array_equal(pairs, expected)


def test_overlap_pairs_overlapping_polygons_multi_assign():
    # Two squares sharing overlap at (0,0)..(1,1)
    polys = _polys_from_squares([_square(0.5, 0.5, 1.0), _square(0.5, 0.5, 0.8)])
    pt_inside_both = (0.5, 0.5)
    pt_inside_one = (1.3, 0.5)  # inside poly 0 only
    pt_outside = (5.0, 5.0)
    points = cp.asarray([pt_inside_both, pt_inside_one, pt_outside], dtype=cp.float32)
    pairs = cp.asnumpy(cs.tl.overlap_pairs(points, polys))
    assert pairs.shape == (3, 2)
    assert sorted(map(tuple, pairs.tolist())) == [(0, 0), (0, 1), (1, 0)]


def test_overlap_pairs_empty_when_no_hits():
    polys = _polys_from_squares([_square(0, 0, 0.1)])
    points = cp.asarray([[100.0, 100.0], [200.0, 200.0]], dtype=cp.float32)
    pairs = cs.tl.overlap_pairs(points, polys)
    assert pairs.shape == (0, 2)
    assert pairs.dtype == cp.int32


def test_overlap_pairs_accepts_empty_point_array():
    polys = _polys_from_squares([_square(0, 0, 1)])
    pairs = cs.tl.overlap_pairs(cp.empty((0, 2), dtype=cp.float32), polys)
    assert pairs.shape == (0, 2)
    assert pairs.dtype == cp.int32


def test_overlap_pairs_counts_match_assign_on_random_data():
    rng = np.random.default_rng(0)
    side = 20
    cx = np.tile(np.arange(side), side).astype(np.float32)
    cy = np.repeat(np.arange(side), side).astype(np.float32)
    r = 0.4

    polys = _polys_from_squares(
        [_square(float(x), float(y), r) for x, y in zip(cx, cy)]
    )
    pts = cp.asarray(rng.uniform(-1, side + 1, size=(10_000, 2)).astype(np.float32))

    ids = cp.asnumpy(cs.tl.assign_points(pts, polys))
    pairs = cp.asnumpy(cs.tl.overlap_pairs(pts, polys))
    assigned = (ids >= 0).sum()
    assert pairs.shape[0] == assigned
    assert np.array_equal(ids[pairs[:, 0]], pairs[:, 1])


def test_intersects_includes_boundary_points():
    polys = _polys_from_squares([_square(0, 0, 1)])

    on_edge = cp.asarray([[1.0, 0.0]], dtype=cp.float32)
    interior = cp.asarray([[0.0, 0.0]], dtype=cp.float32)

    ids_c = cp.asnumpy(cs.tl.assign_points(on_edge, polys, predicate="contains"))
    assert ids_c.tolist() == [-1]
    ids_c_interior = cp.asnumpy(
        cs.tl.assign_points(interior, polys, predicate="contains")
    )
    assert ids_c_interior.tolist() == [0]

    ids_i = cp.asnumpy(cs.tl.assign_points(on_edge, polys, predicate="intersects"))
    assert ids_i.tolist() == [0]


def test_overlap_pairs_intersects_toggles_edge():
    polys = _polys_from_squares([_square(0, 0, 1)])
    on_edge = cp.asarray([[1.0, 0.5]], dtype=cp.float32)

    assert cs.tl.overlap_pairs(on_edge, polys, predicate="contains").shape == (0, 2)

    p = cp.asnumpy(cs.tl.overlap_pairs(on_edge, polys, predicate="intersects"))
    assert p.tolist() == [[0, 0]]


def test_predicate_validation():
    polys = _polys_from_squares([_square(0, 0, 1)])
    pts = cp.asarray([[0.0, 0.0]], dtype=cp.float32)
    with pytest.raises(ValueError, match="predicate"):
        cs.tl.assign_points(pts, polys, predicate="nonsense")
    with pytest.raises(ValueError, match="predicate"):
        cs.tl.overlap_pairs(pts, polys, predicate="nonsense")


def _nested_squares(count, dtype=cp.float32):
    # Around one centre: a point at distance d lies in the squares wider than d.
    polys = _polys_from_squares([_square(0, 0, 1 + i, dtype) for i in range(count)])
    # One cell lists every square, more than the 64 a hit mask covers.
    polys.ensure_index(nx=1, ny=1)
    return polys


def _nested_points(count, dtype=cp.float32):
    rng = np.random.default_rng(5)
    points = rng.uniform(-count - 8, count + 8, (600, 2))
    # In every square, in the last ones only, and in none.
    points[:3] = [[0.25, -0.5], [count - 0.5, 0.0], [count + 4, 0.0]]
    return cp.asarray(points, dtype=dtype)


def _emit(points, polys, masks, page=None, dtype=cp.int32):
    offsets = cp.empty(len(points) + 1, cp.int64)
    args = (*_assign._query_args(points, polys, 0), offsets)
    count = _core.overlap_count_and_scan(*args, out_masks=masks)
    pairs = cp.full((count, 2), -1, dtype)
    page = page or max(1, count)
    for first in range(0, count, page):
        block = pairs[first : first + page]
        _core.overlap_emit(*args, block, pair_start=first, masks=masks)
    return pairs.get()


@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("page", [None, 1, 7, 64, 65, 1000])
def test_overlap_masks_give_the_pairs_of_testing_twice(dtype, page):
    count = 150
    polys, points = _nested_squares(count, dtype), _nested_points(count, dtype)
    distance = np.abs(points.get()).max(axis=1)
    inside = distance[:, None] < 1 + np.arange(count)[None]
    expected = np.argwhere(inside)
    assert inside[:3].sum(axis=1).tolist() == [count, 1, 0]

    masks = cp.full(len(points), -1, cp.int64)
    with_masks = _emit(points, polys, masks, page)
    np.testing.assert_array_equal(with_masks, _emit(points, polys, None, page))
    np.testing.assert_array_equal(with_masks, expected)

    order = polys.ensure_index().poly_ids.get()[:64]
    bits = inside[:, order].astype(np.uint64) << np.arange(64, dtype=np.uint64)
    np.testing.assert_array_equal(masks.get().view(np.uint64), bits.sum(axis=1))


@pytest.mark.parametrize("pairs_dtype", [cp.int32, cp.int64])
@pytest.mark.parametrize("page", [None, 1, 3, 64, 65, 999])
def test_overlap_masks_with_gaps_give_the_pairs_of_testing_twice(pairs_dtype, page):
    # Scattered squares in one cell: a point's hits lie anywhere among the
    # candidates, with misses between them, before and past the 64 of a mask.
    rng = np.random.default_rng(9)
    count = 150
    centers, radii = rng.uniform(-10, 10, (count, 2)), rng.uniform(1, 8, count)
    squares = [_square(x, y, r) for (x, y), r in zip(centers, radii, strict=True)]
    polys = _polys_from_squares(squares)
    polys.ensure_index(nx=1, ny=1)
    points = cp.asarray(rng.uniform(-12, 12, (700, 2)), cp.float32)
    offset = np.abs(points.get()[:, None] - centers.astype(np.float32)[None])
    inside = offset.max(axis=2) < radii.astype(np.float32)[None]
    expected = np.argwhere(inside)

    masks = cp.full(len(points), -1, cp.int64)
    with_masks = _emit(points, polys, masks, page, pairs_dtype)
    np.testing.assert_array_equal(with_masks, _emit(points, polys, None, page))
    np.testing.assert_array_equal(with_masks, expected)

    order = polys.ensure_index().poly_ids.get()[:64]
    hits = inside[:, order]
    bits = hits.astype(np.uint64) << np.arange(64, dtype=np.uint64)
    np.testing.assert_array_equal(masks.get().view(np.uint64), bits.sum(axis=1))
    # Misses between hits, and masks whose last candidate is a miss.
    gaps = (np.diff(hits.astype(np.int8), axis=1) == 1).sum(axis=1) + hits[:, 0] > 1
    assert gaps.sum() > 100 and (hits.any(axis=1) & ~hits[:, -1]).sum() > 100


def test_overlap_masks_are_validated():
    polys, points = _nested_squares(3), _nested_points(3)
    args = (*_assign._query_args(points, polys, 0), cp.empty(len(points) + 1, cp.int64))
    count = _core.overlap_count_and_scan(*args)
    pairs = cp.empty((count, 2), cp.int32)
    for masks, message in [
        (cp.empty(len(points), cp.int32), "masks must be int64"),
        (cp.empty(len(points) + 1, cp.int64), "masks size must be num_points"),
        (cp.empty((len(points), 1), cp.int64), "masks must be 1-D"),
    ]:
        with pytest.raises(ValueError, match=message):
            _core.overlap_count_and_scan(*args, out_masks=masks)
        with pytest.raises(ValueError, match=message):
            _core.overlap_emit(*args, pairs, masks=masks)
    # A strided view would be copied, and the copy written instead of it.
    strided = cp.zeros(2 * len(points), cp.int64)[::2]
    with pytest.raises(TypeError):
        _core.overlap_count_and_scan(*args, out_masks=strided)
    with pytest.raises(TypeError):
        _core.overlap_emit(*args, pairs, masks=strided)


def test_overlap_pairs_writes_from_the_counted_hits(monkeypatch):
    emits = []

    def emit(*args, function=_core.overlap_emit, **kwargs):
        emits.append(args)
        return function(*args, **kwargs)

    monkeypatch.setattr(_core, "overlap_emit", emit)
    polys, points = _nested_squares(150), _nested_points(150)
    pairs = cs.tl.overlap_pairs(points, polys)
    (args,) = emits
    assert isinstance(args[-1], cp.ndarray) and args[-1].dtype == cp.int64
    assert args[-1].shape == (len(points),)
    np.testing.assert_array_equal(pairs.get(), _emit(points, polys, None))


def test_overlap_pairs_gives_up_its_masks_when_memory_is_short(monkeypatch, own_pool):
    # Offsets and pairs fit under the limit, but not with the masks beside them.
    n = 1 << 20
    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.zeros((n, 2), cp.float32)
    cs.tl.overlap_pairs(points[:8], polys)
    emits = []

    def emit(*args, function=_core.overlap_emit, **kwargs):
        emits.append(args[-1] is not None)
        return function(*args, **kwargs)

    monkeypatch.setattr(_core, "overlap_emit", emit)
    # A pool of its own: the limit holds whatever allocator the process uses
    # and whatever earlier tests left in the default pool.
    pool = own_pool
    # int64 offsets and int32 pairs take 16 bytes per point, the masks 8 more.
    pool.set_limit(size=20 * n)
    with cp.cuda.using_allocator(pool.malloc), warnings.catch_warnings():
        warnings.simplefilter("error")
        pairs = cs.tl.overlap_pairs(points, polys)
    assert isinstance(pairs, cp.ndarray) and pairs.shape == (n, 2)
    assert emits == [False]
    assert bool((pairs[:, 0] == cp.arange(n, dtype=cp.int32)).all())
    assert not bool(pairs[:, 1].any())


class _TorchOutOfMemory(RuntimeError):
    """Stands in for PyTorch's error, which is no MemoryError."""


@pytest.fixture(params=[MemoryError, _TorchOutOfMemory])
def out_of_memory(request, monkeypatch):
    if request.param is _TorchOutOfMemory:
        cuda = types.SimpleNamespace(OutOfMemoryError=_TorchOutOfMemory)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    return request.param


def _pages(points, polys, max_pairs):
    found = _assign._overlap_pages(points, polys, "contains", 0, max_pairs)
    return np.concatenate([page.get() for page in found])


@pytest.mark.parametrize("max_pairs", [None, 5000])
def test_overlap_pages_work_without_memory_for_masks(
    monkeypatch, max_pairs, out_of_memory
):
    polys, points = _nested_squares(150), _nested_points(150)
    expected = _pages(points, polys, max_pairs)
    assert len(expected) > 5000
    empty_like = _assign._empty_like

    refused = []

    def refuse_masks(ref, shape, dtype):
        if shape == len(points):
            refused.append(dtype)
            raise out_of_memory
        return empty_like(ref, shape, dtype)

    monkeypatch.setattr(_assign, "_empty_like", refuse_masks)
    np.testing.assert_array_equal(_pages(points, polys, max_pairs), expected)
    assert refused == ["int64"]


@pytest.mark.parametrize("max_pairs", [None, 5000])
def test_overlap_pages_drop_their_masks_for_the_pairs(
    monkeypatch, max_pairs, out_of_memory
):
    polys, points = _nested_squares(150), _nested_points(150)
    expected = _pages(points, polys, max_pairs)
    empty_like = _assign._empty_like
    masks, emits = [], []
    # With pages, the first is written from the masks.
    written = 1 if max_pairs else 0

    def allocate(ref, shape, dtype):
        if shape == len(points):
            masks.append(weakref.ref(array := empty_like(ref, shape, dtype)))
            return array
        # The next pairs fit only once the masks are gone.
        if dtype == "int32" and len(emits) == written and masks[0]() is not None:
            raise out_of_memory
        return empty_like(ref, shape, dtype)

    def emit(*args, function=_core.overlap_emit):
        emits.append(args[-1] is not None)
        return function(*args)

    monkeypatch.setattr(_assign, "_empty_like", allocate)
    monkeypatch.setattr(_core, "overlap_emit", emit)
    np.testing.assert_array_equal(_pages(points, polys, max_pairs), expected)
    assert len(masks) == 1 and masks[0]() is None
    assert emits == [True] * written + [False] * (len(emits) - written)
    assert len(emits) > written


def test_overlap_pages_count_again_without_masks(monkeypatch, out_of_memory):
    polys, points = _nested_squares(150), _nested_points(150)
    expected = _pages(points, polys, None)
    counts, emits = [], []

    def count(*args, function=_core.overlap_count_and_scan):
        counts.append(isinstance(args[-1], cp.ndarray))
        if counts[-1]:
            # The scratch of the count fits only without the masks.
            raise out_of_memory
        return function(*args)

    def emit(*args, function=_core.overlap_emit):
        emits.append(args[-1] is not None)
        return function(*args)

    monkeypatch.setattr(_core, "overlap_count_and_scan", count)
    monkeypatch.setattr(_core, "overlap_emit", emit)
    np.testing.assert_array_equal(_pages(points, polys, None), expected)
    assert counts == [True, False] and emits == [False]


@pytest.fixture(params=[None, "module", "mock", "old", "class"])
def torch_stand_in(request, monkeypatch):
    """What other code leaves in ``sys.modules`` under PyTorch's name."""
    stand_ins = {
        # A namespace package, or PyTorch while another thread imports it.
        "module": types.ModuleType("torch"),
        "mock": mock.MagicMock(),
        # A release from before the error class existed.
        "old": types.SimpleNamespace(cuda=types.SimpleNamespace()),
        # PyTorch itself: only its own error is a memory shortage.
        "class": types.SimpleNamespace(
            cuda=types.SimpleNamespace(OutOfMemoryError=_TorchOutOfMemory)
        ),
    }
    if request.param is not None:
        monkeypatch.setitem(sys.modules, "torch", stand_ins[request.param])


def test_overlap_pages_raise_what_is_no_memory_shortage(monkeypatch, torch_stand_in):
    assert _assign._out_of_memory(MemoryError())
    assert not _assign._out_of_memory(ValueError())
    polys, points = _nested_squares(150), _nested_points(150)
    empty_like = _assign._empty_like
    failed = []

    def fail(ref, shape, dtype):
        if dtype == "int32":
            failed.append(shape)
            raise RuntimeError("no allocation failure")
        return empty_like(ref, shape, dtype)

    monkeypatch.setattr(_assign, "_empty_like", fail)
    with pytest.raises(RuntimeError, match="no allocation failure"):
        _pages(points, polys, 5000)
    # Neither a retry without the masks nor one with fewer pairs.
    assert failed == [(5000, 2)]

    counts = []

    def count(*args):
        counts.append(len(args))
        raise RuntimeError("no memory shortage")

    monkeypatch.setattr(_core, "overlap_count_and_scan", count)
    with pytest.raises(RuntimeError, match="no memory shortage"):
        _pages(points, polys, 5000)
    assert len(counts) == 1


@pytest.fixture(params=["absent", "blocked", "module", "mock"])
def no_compiler(request, monkeypatch):
    """What a program has under the name of the compiler of CuPy's kernels."""
    name = "cupy_backends.cuda.libs.nvrtc"
    stand_ins = {
        # An import that was refused.
        "blocked": None,
        # A namespace package, or the compiler while another thread imports it.
        "module": types.ModuleType(name),
        "mock": mock.MagicMock(),
    }
    if request.param == "absent":
        # A program of PyTorch tensors never loads CuPy.
        monkeypatch.delitem(sys.modules, name, raising=False)
    else:
        monkeypatch.setitem(sys.modules, name, stand_ins[request.param])


def test_overlap_pages_tell_a_memory_shortage_without_the_compiler(
    monkeypatch, no_compiler, out_of_memory
):
    # The compiler numbers its errors its own way, and only if it is loaded
    # with its class. Asking for it must not replace the error at hand.
    assert _assign._out_of_memory(out_of_memory())
    assert not _assign._out_of_memory(RuntimeError())
    assert _assign._out_of_memory(cp.cuda.runtime.CUDARuntimeError(2))
    assert not _assign._out_of_memory(cp.cuda.runtime.CUDARuntimeError(1))
    polys, points = _nested_squares(150), _nested_points(150)
    expected = _pages(points, polys, None)
    counts = []

    def count(*args, function=_core.overlap_count_and_scan):
        counts.append(isinstance(args[-1], cp.ndarray))
        if counts[-1]:
            # The scratch of the count fits only without the masks.
            raise out_of_memory
        return function(*args)

    monkeypatch.setattr(_core, "overlap_count_and_scan", count)
    np.testing.assert_array_equal(_pages(points, polys, None), expected)
    assert counts == [True, False]

    def fail(*args):
        counts.append(None)
        raise RuntimeError("no memory shortage")

    monkeypatch.setattr(_core, "overlap_count_and_scan", fail)
    with pytest.raises(RuntimeError, match="no memory shortage"):
        _pages(points, polys, None)
    # No count again without the masks.
    assert counts == [True, False, None]


def test_overlap_pairs_more_than_int32_max_pairs():
    # Every point lies in all P identical squares, so K = N * P > 2^31-1.
    n_polys = 4096
    n_points = 2**19 + 1
    expected_k = n_points * n_polys
    free_bytes, _ = cp.cuda.Device().mem_info
    if free_bytes < 8 * expected_k + 2**30:
        pytest.skip("needs ~18 GB of free device memory")

    polys = _polys_from_squares([_square(0, 0, 1)] * n_polys)
    rng = cp.random.default_rng(0)
    points = rng.random((n_points, 2), dtype=cp.float32) - 0.5
    pairs = cs.tl.overlap_pairs(points, polys)
    assert pairs.shape == (expected_k, 2)
    assert pairs.dtype == cp.int32
    chunk_size = 2**16
    for start in range(0, n_points, chunk_size):
        stop = min(start + chunk_size, n_points)
        point_ids = pairs[start * n_polys : stop * n_polys, 0].reshape(
            stop - start, n_polys
        )
        expected = cp.arange(start, stop, dtype=cp.int32)[:, None]
        assert bool((point_ids == expected).all())
    tail = pairs[-n_polys:]
    assert bool((tail[:, 0] == n_points - 1).all())
    assert bool((cp.sort(tail[:, 1]) == cp.arange(n_polys)).all())


def test_overlap_pairs_int32_max_input_points():
    n_points = 2**31 - 1
    free_bytes, _ = cp.cuda.Device().mem_info
    # Points, counts, and offsets each need 8 bytes per point.
    if free_bytes < 24 * n_points + 2**30:
        pytest.skip("needs ~49 GiB of free device memory")

    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.full((n_points, 2), 100, dtype=cp.float32)
    points[-1] = 0
    pairs = cs.tl.overlap_pairs(points, polys)
    assert cp.asnumpy(pairs).tolist() == [[n_points - 1, 0]]


@pytest.mark.parametrize("device_points", [False, True])
def test_overlap_batches_dense_points_and_keeps_global_ids(monkeypatch, device_points):
    from cuspa.tl import _assign

    polys = _polys_from_squares([_square(0, 0, 1)] * 7)
    points = cp.asarray([[0, 0], [3, 3], [1, 0], [0, 0]], dtype=cp.float32)
    expected = cs.tl.overlap_pairs(points, polys, predicate="intersects").get()
    monkeypatch.setattr(_assign, "_ASSIGN_WORK_BYTES", 128)
    allocate = _assign._empty_int32_like

    def limited(ref, shape):
        if shape[0] > 4:
            raise MemoryError
        return allocate(ref, shape)

    monkeypatch.setattr(_assign, "_empty_int32_like", limited)
    stream = cp.cuda.Stream(non_blocking=True)
    source = points if device_points else iter([points[:2].get(), points[2:].get()])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cs.tl.overlap_pairs(
            source, polys, predicate="intersects", stream=stream.ptr
        )
    # Only a CuPy input changes container, so only it warns.
    moved = [w for w in caught if "overlap pairs in NumPy" in str(w.message)]
    assert len(moved) == device_points
    assert isinstance(result, np.ndarray) and result.dtype == np.int64
    np.testing.assert_array_equal(result, expected)
