# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
import numpy as np

import cuspa as cs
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


@pytest.mark.parametrize("predicate", ["contains", "intersects"])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_overlap_labels_match_first_hit(predicate, dtype):
    # The first point's first match is beyond the 64 cached candidates.
    polys = _polys_from_squares(
        [_square(0, 0, 1, dtype)] * 64 + [_square(5, 0, 1, dtype)] * 2
    )
    polys.ensure_index(nx=1, ny=1)
    points = cp.asarray([[5, 0], [1, 0], [2, 0], [99, 0]], dtype=dtype)
    for xy in (points, points[2:], points[:0]):
        pairs, labels = cs.tl.overlap_pairs(
            xy.ravel(), polys, predicate=predicate, return_labels=True
        )
        assert labels.dtype == cp.int32
        expected = cs.tl.assign_points(xy, polys, predicate=predicate)
        cp.testing.assert_array_equal(labels, expected)
        expected = cs.tl.overlap_pairs(xy, polys, predicate=predicate)
        cp.testing.assert_array_equal(pairs, expected)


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
    result, labels = cs.tl.overlap_pairs(
        source, polys, predicate="intersects", stream=stream.ptr, return_labels=True
    )
    assert isinstance(result, np.ndarray) and result.dtype == np.int64
    np.testing.assert_array_equal(result, expected)
    assert isinstance(labels, np.ndarray) and labels.dtype == np.int32
    np.testing.assert_array_equal(labels, [0, -1, 0, 0])


@pytest.mark.parametrize("hits", [0, 1])
def test_overlap_pages_masks_zero_and_single_match(monkeypatch, hits):
    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.asarray([[0, 0] if hits else [10, 10], [20, 20]], cp.float32)
    allocated = []
    real_empty_like = _assign._empty_like

    def track(ref, shape, dtype):
        if isinstance(shape, tuple):
            allocated.append(shape)
        return real_empty_like(ref, shape, dtype)

    monkeypatch.setattr(_assign, "_empty_like", track)
    masks = cp.empty(2, dtype=cp.int64)
    pages = list(
        _assign._overlap_pages(points, polys, "contains", 0, 1000, masks=masks)
    )
    # Allocate only the actual matches, even with a large page limit.
    assert allocated == [(1, 2)] * hits
    assert len(pages) == hits
    if hits:
        assert pages[0].tolist() == [[0, 0]]


def test_overlap_staged_pairs_resize_oom_does_not_rescan(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.dataset as ds

    from cuspa.io import _staging

    table = pa.table({"x": [0.0, 5.0, 0.25], "y": [0.0, 5.0, -0.25]})
    ds.write_dataset(table, tmp_path, format="parquet")
    source = ds.dataset(tmp_path, format="parquet")
    polys = _polys_from_squares([_square(0, 0, 1)])

    def rescan(*args, **kwargs):
        pytest.fail("retried the read after HostPairs resize failed")

    monkeypatch.setattr(_assign, "_overlap_batches", rescan)

    class _FullMap:
        def __init__(self, real):
            self._real = real

        def __len__(self):
            return 0

        def resize(self, size):
            raise OSError("no space left")

        def close(self):
            self._real.close()

        def __getattr__(self, name):
            return getattr(self._real, name)

    real_init = _staging.HostPairs.__init__

    def wrapped_init(self, stage, rows):
        real_init(self, stage, rows)
        self._capacity = 0
        self._map = _FullMap(self._map)

    monkeypatch.setattr(_staging.HostPairs, "__init__", wrapped_init)
    with pytest.raises(MemoryError, match="insufficient host memory for the pairs"):
        cs.tl.overlap_pairs(source, polys)
