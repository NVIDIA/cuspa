# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
import textwrap
from fractions import Fraction
from unittest.mock import Mock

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


def test_aabbs_match_numpy():
    polys = _polys_from_squares([_square(0, 0, 1.5), _square(10, 10, 2.0)])
    aabbs = polys.ensure_aabbs()
    expected = cp.asarray(
        [[-1.5, -1.5, 1.5, 1.5], [8.0, 8.0, 12.0, 12.0]], dtype=cp.float32
    )
    assert cp.allclose(aabbs, expected)


def test_index_builds_and_is_cached():
    polys = _polys_from_squares(
        [_square(0, 0, 1), _square(5, 5, 1), _square(10, 10, 1)]
    )
    idx1 = polys.ensure_index()
    idx2 = polys.ensure_index()
    assert idx1 is idx2  # cached
    assert idx1.num_cells == idx1.nx * idx1.ny
    go = cp.asnumpy(idx1.grid_offsets)
    assert np.all(np.diff(go) >= 0)
    assert int(go[-1]) == int(idx1.poly_ids.shape[0])


def test_assign_exact_containment():
    polys = _polys_from_squares([_square(0, 0, 1), _square(10, 10, 1)])
    points = cp.asarray(
        [
            [0.0, 0.0],  # poly 0
            [10.0, 10.0],  # poly 1
            [5.0, 5.0],  # neither
            [0.5, -0.5],  # poly 0
            [-5.0, 0.0],  # neither (inside grid bbox, outside polys)
            [100.0, 0.0],  # outside grid bbox -> -1
        ],
        dtype=cp.float32,
    )
    ids = cs.tl.assign_points(points, polys)
    assert ids.dtype == cp.int32
    assert ids.tolist() == [0, 1, -1, 0, -1, -1]


def test_assign_numpy_under_workspace_limit():
    polys = _polys_from_squares([_square(0, 0, 1)])
    polys.ensure_index()
    pattern = np.array([[0, 1, 3, -1, 0.5], [0, 0, 0, 0, 0]], dtype=np.float32)
    coords = np.tile(pattern, 20_000).T
    stream = cp.cuda.Stream(non_blocking=True)
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=1 << 20)
    with cp.cuda.using_allocator(lambda n: pool.malloc(n)):
        labels = cs.tl.assign_points(
            coords, polys, predicate="intersects", stream=stream.ptr
        )
    assert isinstance(labels, np.ndarray) and labels.dtype == np.int32
    expected = np.tile([0, 0, -1, 0, 0], 20_000)
    np.testing.assert_array_equal(labels, expected)
    out = np.empty(5, dtype=np.int32)
    assert cs.tl.assign_points(coords[:5], polys, out=out) is out
    assert out.tolist() == [0, -1, -1, -1, 0]
    empty = cs.tl.assign_points(coords[:0], polys)
    assert isinstance(empty, np.ndarray)
    assert empty.shape == (0,) and empty.dtype == np.int32


@pytest.mark.parametrize("source", ["numpy", "dict", "list", "pandas", "arrow", "cupy"])
def test_assign_rejects_output_overlapping_coordinates(source):
    xy = np.arange(8, dtype=np.float32).reshape(2, 4)
    x, y = xy
    polys = _polys_from_squares([_square(0, 0, 1)])
    if source == "cupy":
        d_xy = cp.arange(8, dtype=cp.float32).reshape(4, 2)
        with pytest.raises(ValueError, match="overlap input coordinates"):
            cs.tl.assign_points(d_xy, polys, out=d_xy.ravel()[:4].view(cp.int32))
        return
    if source == "pandas":
        pd = pytest.importorskip("pandas")
        points = pd.DataFrame({"x": x, "y": y}, copy=False)
    elif source == "arrow":
        pa = pytest.importorskip("pyarrow")
        points = pa.table({"x_location": x, "y_location": y})
    elif source == "dict":
        points = {"x": x, "y": y}
    elif source == "list":
        points = [xy[:, :2].T, xy[:, 2:].T]
    else:
        points = xy.T
    for axis in (x, y):
        # Writing the first labels would overwrite coordinates of later rows.
        with pytest.raises(ValueError, match="overlap input coordinates"):
            cs.tl.assign_points(points, polys, out=axis[::-1].view(np.int32))


def test_assign_empty_points_rejects_mismatched_out():
    polys = _polys_from_squares([_square(0, 0, 1)])
    pts = cp.empty((0, 2), dtype=cp.float32)
    with pytest.raises(ValueError, match="out_cell_id size must equal"):
        cs.tl.assign_points(pts, polys, out=cp.empty(2, dtype=cp.int32))


@pytest.mark.parametrize("pinned", [True, False])
def test_assign_streams_into_chunk_writable_output(monkeypatch, pinned):
    polys = _polys_from_squares([_square(0, 0, 1)])
    if not pinned:
        monkeypatch.setattr(
            cp.cuda, "alloc_pinned_memory", Mock(side_effect=MemoryError)
        )

    class Target:
        data = np.empty(4, np.int32)
        shape, dtype = data.shape, data.dtype
        written = 0

        def __setitem__(self, key, value):
            self.data[key] = value
            self.written += len(value)

    out = Target()

    def points():
        xy = np.zeros((1, 2), dtype=np.float32)
        for i, x in enumerate([0, 5, 0, 5]):
            assert i <= out.written + 1
            xy[0, 0] = x
            yield xy

    assert cs.tl.assign_points(points(), polys, out=out) is out
    assert out.data.tolist() == [0, -1, 0, -1]


def test_assign_device_falls_back_when_complete_labels_exceed_gpu_budget(monkeypatch):
    polys = _polys_from_squares([_square(0, 0, 1)])
    xy = cp.asarray([[0, 0], [2, 2], [0, 1]], dtype=cp.float32)
    monkeypatch.setattr(_assign, "_empty_int32_like", Mock(side_effect=MemoryError))
    monkeypatch.setattr(_assign, "_ASSIGN_WORK_BYTES", 12)
    labels = cs.tl.assign_points(xy, polys)
    assert isinstance(labels, np.ndarray)
    assert labels.tolist() == [0, -1, -1]


def test_hole_edge_extension_is_not_treated_as_boundary():
    outer = cp.asarray([[-5, -5], [5, -5], [5, 5], [-5, 5], [-5, -5]], dtype=cp.float32)
    hole = cp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype=cp.float32)
    polys = cs.Polygons(
        cp.asarray([0, 2], dtype=cp.int32),
        cp.asarray([0, 5, 10], dtype=cp.int32),
        cp.concatenate([outer, hole]),
    )

    # This point is inside the shell and collinear with the hole's right edge,
    # but it is not on that finite edge segment.
    point = cp.asarray([[1.0, 3.0]], dtype=cp.float32)
    assert cs.tl.assign_points(point, polys).tolist() == [0]


def test_polygon_metadata_is_validated_before_kernel_launch():
    with pytest.raises(ValueError, match=r"ring_offsets\[-1\]"):
        cs.Polygons(
            cp.asarray([0, 1], dtype=cp.int32),
            cp.asarray([0, 4], dtype=cp.int32),
            cp.zeros((5, 2), dtype=cp.float32),
        )


def test_native_binding_rejects_cpu_memory():
    with pytest.raises(TypeError, match="incompatible function arguments"):
        _core.compute_poly_aabbs(
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0, 5], dtype=np.int32),
            np.zeros((5, 2), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
        )


@pytest.mark.parametrize(
    "name",
    [
        "compute_poly_aabbs",
        "compute_index_size",
        "build_index",
        "assign_points",
        "overlap_count_and_scan",
        "overlap_emit",
        "aggregate_to_cells",
    ],
)
def test_native_binding_accepts_cuda_and_managed_arrays(name):
    signature = getattr(_core, name).__doc__
    assert "device='cuda'" in signature
    assert "device='cuda_managed'" in signature


def test_explicit_grid_shape_rebuilds_cached_index():
    polys = _polys_from_squares([_square(0, 0, 1), _square(10, 10, 1)])
    first = polys.ensure_index(nx=1, ny=1)
    second = polys.ensure_index(nx=2, ny=3)
    assert first is not second
    assert (second.nx, second.ny) == (2, 3)


def test_torch_cuda_arrays_are_supported_directly():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch is required")

    polys = cs.Polygons(
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        torch.tensor([0, 5], dtype=torch.int32, device="cuda"),
        torch.tensor(
            [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]],
            dtype=torch.float32,
            device="cuda",
        ),
    )
    points = torch.tensor([[0, 0], [2, 2]], dtype=torch.float32, device="cuda")

    assert cs.tl.assign_points(points, polys).cpu().tolist() == [0, -1]
    pairs, labels = cs.tl.overlap_pairs(points, polys, return_labels=True)
    assert pairs.cpu().tolist() == [[0, 0]]
    assert labels.cpu().tolist() == [0, -1]
    with pytest.raises(OverflowError, match="input points"):
        cs.tl.overlap_pairs(points[:1].expand(2**31, 2), polys, return_labels=True)


def test_rmm_managed_cupy_allocator():
    pytest.importorskip("rmm")

    # RMM reinitialization invalidates existing RMM allocations, and CuPy's
    # allocator is process-global. Keep this interoperability check isolated
    # from the rest of the test process.
    script = textwrap.dedent(
        """
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator

        import cuspa as cs

        rmm.reinitialize(pool_allocator=True, managed_memory=True)
        cp.cuda.set_allocator(rmm_cupy_allocator)

        polygons = cs.Polygons(
            points_xy=cp.asarray(
                [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
                dtype=cp.float32,
            ),
            ring_offsets=cp.asarray([0, 5], dtype=cp.int32),
            part_offsets=cp.asarray([0, 1], dtype=cp.int32),
        )
        points = cp.asarray([[0.5, 0.5], [2, 2]], dtype=cp.float32)

        labels = cs.tl.assign_points(points, polygons)
        pairs = cs.tl.overlap_pairs(points, polygons)
        csr = cs.tl.aggregate_to_cells(
            [(points, cp.asarray([1, 0], dtype=cp.int32))],
            polygons,
            num_genes=2,
        )
        cp.cuda.Stream.null.synchronize()
        assert labels.tolist() == [0, -1]
        assert pairs.tolist() == [[0, 0]]
        assert csr.indptr.tolist() == [0, 1]
        assert csr.indices.tolist() == [1]
        assert csr.data.tolist() == [1]
        assert polygons.aabbs.__dlpack_device__()[0] == 13
        """
    )

    subprocess.run([sys.executable, "-c", script], check=True)


def test_non_default_cuda_stream():
    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.asarray([[0.0, 0.0], [2.0, 2.0]], dtype=cp.float32)
    stream = cp.cuda.Stream(non_blocking=True)

    ids = cs.tl.assign_points(points, polys, stream=stream.ptr)
    stream.synchronize()

    assert ids.tolist() == [0, -1]


def test_assign_1000_polygons_random_grid():
    rng = np.random.default_rng(42)
    cx = np.tile(np.arange(30), 30).astype(np.float32)
    cy = np.repeat(np.arange(30), 30).astype(np.float32)
    r = 0.4

    squares = [_square(float(x), float(y), r) for x, y in zip(cx, cy)]
    polys = _polys_from_squares(squares)
    P = polys.num_polygons
    assert P == 900

    n = 50_000
    pts_host = rng.uniform(-2, 32, size=(n, 2)).astype(np.float32)
    pts = cp.asarray(pts_host)
    ids = cp.asnumpy(cs.tl.assign_points(pts, polys))

    # Reference: for each point, find the square whose AABB contains it
    # (squares are disjoint, so AABB == membership).
    expected = np.full(n, -1, dtype=np.int32)
    # Grid cells' integer centers → infer idx from rounding
    for i in range(n):
        x, y = pts_host[i]
        ix = round(x)
        iy = round(y)
        if 0 <= ix < 30 and 0 <= iy < 30 and abs(x - ix) <= r and abs(y - iy) <= r:
            expected[i] = iy * 30 + ix

    assert np.array_equal(ids, expected)


def test_assign_large_scale():
    rng = np.random.default_rng(0)
    P = 5_000
    side = int(np.sqrt(P))
    centers = (
        np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="xy"), axis=-1)
        .reshape(-1, 2)[:P]
        .astype(np.float32)
    )
    centers += rng.uniform(-0.1, 0.1, size=centers.shape).astype(np.float32)
    r = 0.35

    squares = [_square(float(c[0]), float(c[1]), r) for c in centers]
    polys = _polys_from_squares(squares)

    n = 1_000_000
    pts = cp.asarray(rng.uniform(-2, side + 2, size=(n, 2)).astype(np.float32))

    ids = cs.tl.assign_points(pts, polys)
    cp.cuda.Stream.null.synchronize()

    ids_host = cp.asnumpy(ids)
    assert (ids_host >= -1).all()
    assert (ids_host < P).all()
    hit_frac = (ids_host >= 0).mean()
    assert 0.05 < hit_frac < 0.9, f"unexpected hit fraction: {hit_frac}"


def test_native_geometry_at_large_vertex_offset():
    start = 2**30  # The vertex fits int32, but its interleaved XY offset does not.
    if cp.cuda.Device().mem_info[0] < 9 * 2**30:
        pytest.skip("needs 9 GiB of free GPU memory")
    with cp.cuda.using_allocator(cp.cuda.MemoryPool().malloc):
        xy = cp.empty((start + 5, 2), dtype=cp.float32)
        xy[start:] = _square(0, 0, 1)
        parts = cp.array([1, 2], dtype=cp.int32)  # Select only the last ring.
        rings = cp.array([0, start, start + 5], dtype=cp.int32)
        aabbs = cp.empty((1, 4), dtype=cp.float32)
        _core.compute_poly_aabbs(parts, rings, xy, aabbs, 0)
        assert aabbs.tolist() == [[-1, -1, 1, 1]]
        offsets = cp.array([0, 1], dtype=cp.int32)
        ids = cp.array([0], dtype=cp.int32)
        points = cp.array([[0, 0], [2, 2]], dtype=cp.float32)
        out = cp.empty(2, dtype=cp.int32)
        grid = (-1.0, -1.0, 4.0, 4.0, 1, 1, offsets, ids)
        _core.assign_points(points, *grid, aabbs, parts, rings, xy, out, 0, 0)
        assert out.tolist() == [0, -1]


def _lattice_polygons(shapely):
    """Polygons on a dyadic lattice, so even edge midpoints are exact."""
    rng = np.random.default_rng(7)
    polygons = []
    hole = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) / 2
    for _ in range(160):
        center = rng.integers(8 * 8, 56 * 8, size=2) / 8
        # Jittered angles keep every ring simple and the hole inside the shell.
        angles = 2 * np.pi * (np.arange(12) + rng.uniform(0.1, 0.9, 12)) / 12
        delta = rng.uniform(2, 6, (12, 1)) * np.c_[np.cos(angles), np.sin(angles)]
        holes = [center + hole] if rng.random() < 0.3 else None
        polygons.append(shapely.Polygon(center + np.round(8 * delta) / 8, holes))
    return polygons


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("predicate", ["contains", "intersects"])
def test_boundary_points_match_geos(dtype, predicate):
    shapely = pytest.importorskip("shapely")
    geometries = _lattice_polygons(shapely)
    assert all(shapely.is_valid(geometries))
    _, vertices, (rings, parts) = shapely.to_ragged_array(geometries)
    polys = cs.Polygons(
        cp.asarray(parts, cp.int32),
        cp.asarray(rings, cp.int32),
        cp.asarray(vertices, dtype),
    )
    # Omit the closing vertex of each ring from the list of edge starts.
    edges = np.delete(np.arange(len(vertices)), rings[1:] - 1)
    middle = ((vertices[edges] + vertices[edges + 1]) / 2).astype(np.float32)
    near = [np.nextafter(middle, np.float32(side)) for side in (-np.inf, np.inf)]
    step = np.arange(0, 64.25, 0.25)
    lattice = np.stack(np.meshgrid(step, step), axis=-1).reshape(-1, 2)
    points = np.concatenate([lattice, vertices, middle, *near])
    tree = shapely.STRtree(geometries)
    geos = "within" if predicate == "contains" else "intersects"
    hits = tree.query(shapely.points(points), predicate=geos)
    expected = set(zip(*hits.tolist(), strict=True))
    assert len(expected) > 10_000

    device = cp.asarray(points, dtype=dtype)
    pairs = cs.tl.overlap_pairs(device, polys, predicate=predicate).get()
    assert set(map(tuple, pairs.tolist())) == expected

    labels = cs.tl.assign_points(device, polys, predicate=predicate).get()
    inside = np.zeros(len(points), bool)
    inside[hits[0]] = True
    assert np.array_equal(labels >= 0, inside)
    assert all((i, labels[i]) in expected for i in np.flatnonzero(inside))


def _check_triangle(vertices, points, signs, predicate):
    """Positive signs are inside the diagonal edge, zero is on the edge."""
    triangle = cp.asarray(np.vstack([*vertices, vertices[0]]), cp.float64)
    polys = cs.Polygons(
        cp.asarray([0, 1], cp.int32), cp.asarray([0, 4], cp.int32), triangle
    )
    device = cp.asarray(points, cp.float64)
    inside = signs > 0 if predicate == "contains" else signs >= 0
    labels = cs.tl.assign_points(device, polys, predicate=predicate)
    np.testing.assert_array_equal(labels.get(), np.where(inside, 0, -1))
    pairs = cs.tl.overlap_pairs(device, polys, predicate=predicate)
    assert pairs.tolist() == [[i, 0] for i in np.flatnonzero(inside)]


@pytest.mark.parametrize("predicate", ["contains", "intersects"])
def test_float64_orientation_is_exact_where_rounding_fails(predicate):
    # Rounded float64 arithmetic gets many signs wrong within a few ulps.
    i, j = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    points = 0.5 + np.stack([i.ravel(), j.ravel()], axis=1) * 2.0**-53
    triangle = [[-24, -24], [24, 24], [-24, 24]]
    _check_triangle(triangle, points, (j - i).ravel(), predicate)


@pytest.mark.parametrize("predicate", ["contains", "intersects"])
def test_float64_orientation_is_exact_where_products_round(predicate):
    # These integers fit float64 exactly but the six coordinate products
    # round by up to 2**52. Since d x (1, 1) = 1, moving m steps off the
    # edge a -> a + 63*d changes the determinant by only 63*m.
    n = 173205080756887
    a, d = np.array([-3141592653589793, -2718281828459045]), np.array([n + 1, n])
    k, m = (v.ravel() for v in np.meshgrid(np.arange(1, 63), np.arange(-3, 4)))
    b, points = a + 63 * d, a + k[:, None] * d + m[:, None]
    a, b, points = (v.astype(np.float64) for v in (a, b, points))

    # The determinant (b - a) x (p - a) of the float64 values, in rationals.
    ax, ay, bx, by = map(Fraction, (*a.tolist(), *b.tolist()))
    det = [
        (bx - ax) * (Fraction(y) - ay) - (by - ay) * (Fraction(x) - ax)
        for x, y in points.tolist()
    ]
    assert det == (63 * m).tolist()
    _check_triangle([a, b, [a[0], b[1]]], points, m, predicate)


@pytest.mark.parametrize("predicate", ["contains", "intersects"])
@pytest.mark.parametrize(
    ("a", "b"),
    [
        (2.0**512, 2.0**512 + 2.0**482),
        (2.0**-550, 2.0**-550 + 2.0**-580),
        (-(2.0**600), 2.0**600),
        (-(2.0**-600), 2.0**-600),
    ],
)
def test_float64_orientation_at_extreme_scales(predicate, a, b):
    # The midpoint is exactly on the diagonal. Products of the coordinates
    # overflow or underflow, even though the coordinates themselves are finite.
    # When the midpoint is zero its immediate neighbours are subnormal.
    mid = (a + b) / 2
    points = [[mid, y] for y in (np.nextafter(mid, a), mid, np.nextafter(mid, b))]
    _check_triangle([[a, a], [b, a], [b, b]], points, np.array([1, 0, -1]), predicate)


@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("predicate", ["contains", "intersects"])
def test_nan_coordinates_never_match(dtype, predicate):
    polys = _polys_from_squares([_square(0, 0, 1, dtype)])
    pts = cp.asarray(
        [[np.nan, 0.0], [0.0, np.nan], [np.nan, np.nan], [0.0, 0.0], [-5.0, 0.0]],
        dtype=dtype,
    )
    labels = cs.tl.assign_points(pts, polys, predicate=predicate).get()
    assert labels.tolist() == [-1, -1, -1, 0, -1]
    pairs = cs.tl.overlap_pairs(pts, polys, predicate=predicate).get()
    assert pairs.tolist() == [[3, 0]]

    # A polygon with a NaN vertex must not fabricate phantom crossings even if
    # the raw kernel is called directly without Polygons.validate().
    grid = _assign._grid_args(polys, 0)[:-1]
    out = cp.empty(len(pts), dtype=cp.int32)
    for bad_vertex in (1, 2):
        bad_xy = polys.points_xy.copy()
        bad_xy[bad_vertex, 0] = cp.nan
        _core.assign_points(pts, *grid, bad_xy, out, int(predicate == "intersects"), 0)
        assert out.get().tolist() == [-1, -1, -1, -1, -1]


@pytest.fixture
def staged_points(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.dataset as ds

    table = pa.table({"x": [0.0, 5.0, 0.25], "y": [0.0, 5.0, -0.25]})
    ds.write_dataset(table, tmp_path, format="parquet")
    return ds.dataset(tmp_path, format="parquet"), _polys_from_squares(
        [_square(0, 0, 1)]
    )


def test_assign_points_staged_out_in_place_and_eager_shape_check(staged_points):
    with pytest.raises(ValueError, match="wrong shape"):
        cs.tl.assign_points(*staged_points, out=np.empty(2, np.int32))

    out = np.full(3, -9, np.int32)
    assert cs.tl.assign_points(*staged_points, out=out) is out
    assert out.tolist() == [0, -1, 0]


@pytest.mark.parametrize("failure", [MemoryError, _assign._staging.Unreadable])
def test_assign_reuses_host_labels_after_staged_failure(
    staged_points, monkeypatch, failure
):
    allocated = []

    def fail_after_first_label(plan, polygons, predicate, stream, out):
        allocated.append(out)
        out[0] = -9
        raise failure

    monkeypatch.setattr(_assign, "_staged", fail_after_first_label)
    labels = cs.tl.assign_points(*staged_points)
    assert labels is allocated[0]
    assert labels.tolist() == [0, -1, 0]


def test_assign_staged_recovers_when_file_grows_before_read(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.dataset as ds

    table = pa.table({"x": [0.0, 5.0, 0.25, 0.5], "y": [0.0, 5.0, -0.25, 0.5]})
    ds.write_dataset(table, tmp_path, format="parquet")
    polys = _polys_from_squares([_square(0, 0, 1)])
    source = ds.dataset(tmp_path, format="parquet")

    real_plan = _assign._staged_plan

    def stale_plan(points, polygons):
        plan = real_plan(points, polygons)
        return plan._replace(rows=(2,))

    monkeypatch.setattr(_assign, "_staged_plan", stale_plan)
    labels = cs.tl.assign_points(source, polys)
    assert labels.tolist() == [0, -1, 0, 0]
