# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
import numpy as np

import cuspa as cs
from cuspa.tl import _aggregate as aggregate_mod
from cuspa.tl._aggregate import CSRMatrix, _merge_csr


def _square(cx: float, cy: float, r: float, dtype=cp.float32):
    xs = cp.array([cx - r, cx + r, cx + r, cx - r, cx - r], dtype=dtype)
    ys = cp.array([cy - r, cy - r, cy + r, cy + r, cy - r], dtype=dtype)
    return cp.stack([xs, ys], axis=1)


def _polys_from_squares(squares):
    poly_pts = cp.concatenate(squares, axis=0)
    ring_offsets = cp.asarray([i * 5 for i in range(len(squares) + 1)], dtype=cp.int32)
    part_offsets = cp.arange(len(squares) + 1, dtype=cp.int32)
    return cs.Polygons(part_offsets, ring_offsets, poly_pts)


def _aggregate(points, gene_ids, polygons, num_genes, **kwargs):
    return cs.tl.aggregate_to_cells([(points, gene_ids)], polygons, num_genes, **kwargs)


def test_aggregate_basic():
    polys = _polys_from_squares([_square(0, 0, 1), _square(10, 10, 1)])
    points = cp.asarray(
        [
            [0.0, 0.0],  # cell 0, gene 0
            [0.5, 0.5],  # cell 0, gene 0
            [-0.5, -0.5],  # cell 0, gene 1
            [10.0, 10.0],  # cell 1, gene 2
            [5.0, 5.0],  # unassigned
        ],
        dtype=cp.float32,
    )
    gene_ids = cp.asarray([0, 0, 1, 2, 0], dtype=cp.int32)

    csr = _aggregate(points, gene_ids, polys, num_genes=3)

    assert csr.shape == (2, 3)
    assert csr.nnz == 3  # (cell0,gene0)=2, (cell0,gene1)=1, (cell1,gene2)=1

    indptr = cp.asnumpy(csr.indptr).tolist()
    indices = cp.asnumpy(csr.indices).tolist()
    data = cp.asnumpy(csr.data).tolist()
    assert indptr == [0, 2, 3]  # cell 0 has 2 unique genes, cell 1 has 1
    assert indices == [0, 1, 2]
    assert data == [2, 1, 1]


def test_aggregate_wraps_to_cupyx_csr():
    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.asarray([[0.0, 0.0], [0.5, 0.5]], dtype=cp.float32)
    gene_ids = cp.asarray([3, 3], dtype=cp.int32)
    csr = _aggregate(points, gene_ids, polys, num_genes=5)

    mat = csr.to_cupy_csr()
    assert mat.shape == (1, 5)
    dense = cp.asnumpy(mat.toarray())
    assert dense.tolist() == [[0, 0, 0, 2, 0]]


def test_aggregate_to_cells_accumulates_batches_on_device(monkeypatch):
    polys = _polys_from_squares([_square(0, 0, 1), _square(10, 10, 1)])
    points = cp.asarray(
        [[0.0, 0.0], [0.5, 0.5], [-0.5, -0.5], [10.0, 10.0], [5.0, 5.0]],
        dtype=cp.float32,
    )
    gene_ids = cp.asarray([0, 0, 1, 2, 0], dtype=cp.int32)

    batches = [(points[:2], gene_ids[:2]), (points[2:], gene_ids[2:])]
    with monkeypatch.context() as m:
        m.setattr(aggregate_mod, "_INT32_MAX", 2)
        slices = aggregate_mod._bounded_pairs(batches, polys.points_xy)
        assert [len(p) for p, _, _ in slices] == [2, 2, 1]
        streamed = cs.tl.aggregate_to_cells(batches, polys, num_genes=3)
    expected = _aggregate(points, gene_ids, polys, num_genes=3)

    assert type(streamed.data).__module__.split(".", 1)[0] == "cupy"
    assert streamed.to_cupy_csr().has_canonical_format
    assert cp.array_equal(
        streamed.to_cupy_csr().toarray(), expected.to_cupy_csr().toarray()
    )


def test_aggregate_matches_scipy_reference():
    from scipy.sparse import csr_matrix as sp_csr

    rng = np.random.default_rng(7)
    P = 400
    side = 20  # 20x20 grid of disjoint squares
    centers = (
        np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="xy"), axis=-1)
        .reshape(-1, 2)[:P]
        .astype(np.float32)
    )
    r = 0.4

    squares = [_square(float(c[0]), float(c[1]), r) for c in centers]
    polys = _polys_from_squares(squares)

    N = 50_000
    G = 200
    pts_host = rng.uniform(-1, side + 1, size=(N, 2)).astype(np.float32)
    genes_host = rng.integers(0, G, size=N).astype(np.int32)

    pts = cp.asarray(pts_host)
    genes = cp.asarray(genes_host)
    gpu_csr = _aggregate(pts, genes, polys, num_genes=G)
    gpu_dense = cp.asnumpy(gpu_csr.to_cupy_csr().toarray())

    # CPU reference: find (cell, gene) by simple AABB (squares are disjoint)
    cell_ids = np.full(N, -1, dtype=np.int32)
    for i in range(N):
        x, y = pts_host[i]
        ix = round(x)
        iy = round(y)
        if 0 <= ix < side and 0 <= iy < side and abs(x - ix) <= r and abs(y - iy) <= r:
            cell_ids[i] = iy * side + ix
    mask = cell_ids >= 0
    ref = sp_csr(
        (np.ones(mask.sum(), dtype=np.int32), (cell_ids[mask], genes_host[mask])),
        shape=(P, G),
    )
    ref_dense = ref.toarray()

    assert np.array_equal(gpu_dense, ref_dense)


def _csr(indptr, indices, data, shape):
    return CSRMatrix(
        indptr=cp.asarray(indptr, dtype=cp.int32),
        indices=cp.asarray(indices, dtype=cp.int32),
        data=cp.asarray(data, dtype=cp.int32),
        shape=shape,
    )


def _random_canonical_csr(rng, shape, density):
    from scipy.sparse import random as sp_random

    mat = sp_random(*shape, density=density, format="csr", random_state=rng)
    mat.data = rng.integers(1, 1000, size=mat.nnz).astype(np.int32)
    mat.sort_indices()
    return mat, _csr(mat.indptr, mat.indices, mat.data, shape)


def _assert_csr_equal(csr, ref, index_dtype=cp.int32):
    assert csr.shape == ref.shape
    assert cp.asnumpy(csr.indptr).tolist() == ref.indptr.tolist()
    assert cp.asnumpy(csr.indices).tolist() == ref.indices.tolist()
    assert cp.asnumpy(csr.data).tolist() == ref.data.tolist()
    assert csr.indptr.dtype == csr.indices.dtype == index_dtype
    assert csr.data.dtype == cp.int32


def test_merge_csr_is_exact_past_float32():
    a = _csr([0, 1], [0], [2**24 - 1], (1, 1))
    b = _csr([0, 1], [0], [2], (1, 1))
    merged = _merge_csr(a, b)
    # float32 cannot represent 2**24 + 1.
    assert cp.asnumpy(merged.data).tolist() == [2**24 + 1]


def test_merge_csr_matches_scipy_with_empty_rows_and_inputs():
    rng = np.random.default_rng(3)
    shape = (300, 50)
    for density_a, density_b in [(0.1, 0.1), (0.0, 0.2), (0.2, 0.0), (0.0, 0.0)]:
        ref_a, a = _random_canonical_csr(rng, shape, density_a)
        ref_b, b = _random_canonical_csr(rng, shape, density_b)
        ref = (ref_a + ref_b).tocsr()
        ref.sort_indices()
        _assert_csr_equal(_merge_csr(a, b), ref)


def test_merge_csr_raises_on_count_overflow():
    a = _csr([0, 1], [0], [2**31 - 1], (1, 1))
    b = _csr([0, 1], [0], [1], (1, 1))
    with pytest.raises(OverflowError, match="2\\^31-1"):
        _merge_csr(a, b)
    # The largest representable count still merges.
    b = _csr([0, 1], [0], [0], (1, 1))
    assert cp.asnumpy(_merge_csr(a, b).data).tolist() == [2**31 - 1]


def test_merge_csr_switches_to_int64_indices(monkeypatch):
    # Lower the int32 limit so small inputs take the int64 paths.
    monkeypatch.setattr(aggregate_mod, "_INT32_MAX", 100)
    rng = np.random.default_rng(5)
    shape = (40, 30)
    ref, acc = _random_canonical_csr(rng, shape, 0.05)
    assert acc.nnz <= 100
    for step in range(4):
        ref_b, b = _random_canonical_csr(rng, shape, 0.1)
        ref = (ref + ref_b).tocsr()
        ref.sort_indices()
        acc = _merge_csr(acc, b)  # int32 -> int64, then int64 -> int64
        assert ref.nnz > 100, step
        _assert_csr_equal(acc, ref, index_dtype=cp.int64)


def test_aggregate_to_cells_returns_int64_indices_past_int32(monkeypatch):
    monkeypatch.setattr(aggregate_mod, "_INT32_MAX", 10)
    polys = _polys_from_squares([_square(float(x), 0, 0.4) for x in range(8)])
    rng = np.random.default_rng(2)
    xs = rng.integers(0, 8, size=500).astype(np.float32)
    genes = rng.integers(0, 6, size=500).astype(np.int32)
    pts = np.stack([xs, np.zeros_like(xs)], axis=1)
    batches = [
        (cp.asarray(pts[i : i + 100]), cp.asarray(genes[i : i + 100]))
        for i in range(0, 500, 100)
    ]
    csr = cs.tl.aggregate_to_cells(batches, polys, num_genes=6)

    from scipy.sparse import csr_matrix as sp_csr

    ref = sp_csr(
        (np.ones(500, dtype=np.int32), (xs.astype(np.int64), genes)), shape=(8, 6)
    )
    ref.sum_duplicates()
    ref.sort_indices()
    _assert_csr_equal(csr, ref, index_dtype=cp.int64)
    with pytest.raises(OverflowError, match="cupyx"):
        csr.to_cupy_csr()


def test_merge_csr_past_int32_nnz_on_device():
    """A real merge past 2^31-1 non-zeros; needs a large GPU, so CI often skips."""
    if cp.cuda.Device().mem_info[0] < 48 * 2**30:
        pytest.skip("needs about 48 GiB of free GPU memory")
    rows, genes = 2**21, 2**10  # rows * genes == 2**31
    nnz_a = rows * genes - 1  # the last (row, gene) is missing
    indptr = cp.minimum(cp.arange(rows + 1, dtype=cp.int64) * genes, nnz_a)
    a = CSRMatrix(
        indptr=indptr.astype(cp.int32),
        indices=cp.tile(cp.arange(genes, dtype=cp.int32), rows)[:nnz_a],
        data=cp.ones(nnz_a, dtype=cp.int32),
        shape=(rows, genes),
    )
    del indptr
    # B adds the missing entry and bumps the first one.
    b_indptr = cp.zeros(rows + 1, dtype=cp.int32)
    b_indptr[1:] = 1
    b_indptr[-1] = 2
    b = _csr(b_indptr, [0, genes - 1], [5, 7], (rows, genes))

    merged = _merge_csr(a, b)
    del a
    assert merged.nnz == 2**31
    assert merged.indptr.dtype == merged.indices.dtype == cp.int64
    assert int(merged.indptr[-1]) == 2**31
    assert int(merged.indptr[-2]) == 2**31 - genes
    assert int(merged.indices[-1]) == genes - 1
    assert cp.asnumpy(merged.data[[0, 1, -2, -1]]).tolist() == [6, 1, 1, 7]
    assert int(merged.data.sum(dtype=cp.int64)) == 2**31 - 1 + 12

    # int64 accumulator + int32 batch.
    again = _merge_csr(merged, b)
    del merged
    assert again.nnz == 2**31
    assert cp.asnumpy(again.data[[0, -1]]).tolist() == [11, 14]


def test_aggregate_to_cells_counts_past_float32_limit():
    polys = _polys_from_squares([_square(0, 0, 1)])
    n = 2**24
    batches = [
        (cp.zeros((n, 2), dtype=cp.float32), cp.zeros(n, dtype=cp.int32)),
        (cp.zeros((1, 2), dtype=cp.float32), cp.zeros(1, dtype=cp.int32)),
    ]
    csr = cs.tl.aggregate_to_cells(batches, polys, num_genes=1)
    assert cp.asnumpy(csr.data).tolist() == [2**24 + 1]


def test_aggregate_to_cells_many_overlapping_batches_match_scipy():
    from scipy.sparse import csr_matrix as sp_csr

    rng = np.random.default_rng(11)
    side = 10
    squares = [
        _square(float(x), float(y), 0.45) for y in range(side) for x in range(side)
    ]
    polys = _polys_from_squares(squares)

    N, G, num_batches = 40_000, 30, 13
    pts_host = rng.uniform(-0.5, side - 0.5, size=(N, 2)).astype(np.float32)
    genes_host = rng.integers(0, G, size=N).astype(np.int32)
    splits = np.sort(rng.choice(np.arange(1, N), size=num_batches - 1, replace=False))
    batches = [
        (cp.asarray(p), cp.asarray(g))
        for p, g in zip(np.split(pts_host, splits), np.split(genes_host, splits))
    ]
    csr = cs.tl.aggregate_to_cells(batches, polys, num_genes=G)

    ix = np.rint(pts_host[:, 0]).astype(np.int64)
    iy = np.rint(pts_host[:, 1]).astype(np.int64)
    inside = (np.abs(pts_host[:, 0] - ix) <= 0.45) & (
        np.abs(pts_host[:, 1] - iy) <= 0.45
    )
    cells = (iy * side + ix)[inside]
    ref = sp_csr(
        (np.ones(cells.size, dtype=np.int32), (cells, genes_host[inside])),
        shape=(side * side, G),
    )
    ref.sum_duplicates()
    ref.sort_indices()
    _assert_csr_equal(csr, ref)


def test_aggregate_all_unassigned_returns_empty():
    polys = _polys_from_squares([_square(0, 0, 0.1)])
    points = cp.asarray([[100.0, 100.0], [200.0, 200.0]], dtype=cp.float32)
    gene_ids = cp.asarray([0, 1], dtype=cp.int32)
    csr = _aggregate(points, gene_ids, polys, num_genes=3)
    assert csr.nnz == 0
    assert cp.asnumpy(csr.indptr).tolist() == [0, 0]


def test_aggregate_rejects_out_of_range_gene_ids():
    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.asarray([[0.0, 0.0]], dtype=cp.float32)
    genes = cp.asarray([3], dtype=cp.int32)
    with pytest.raises(ValueError, match="num_genes"):
        _aggregate(points, genes, polys, num_genes=3)


def test_aggregate_rejects_too_few_rows():
    polys = _polys_from_squares([_square(0, 0, 1), _square(5, 5, 1)])
    points = cp.asarray([[0.0, 0.0]], dtype=cp.float32)
    genes = cp.asarray([0], dtype=cp.int32)
    with pytest.raises(ValueError, match="num_cells"):
        _aggregate(points, genes, polys, num_genes=1, num_cells=1)


def test_csr_converts_to_torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch is required")

    polys = _polys_from_squares([_square(0, 0, 1)])
    points = cp.asarray([[0.0, 0.0], [0.5, 0.5]], dtype=cp.float32)
    genes = cp.asarray([1, 1], dtype=cp.int32)
    csr = _aggregate(points, genes, polys, num_genes=2)

    dense = csr.to_torch_sparse(dtype=torch.float32).to_dense().cpu().tolist()
    assert dense == [[0.0, 2.0]]


@pytest.fixture
def cell():
    return _polys_from_squares([_square(0, 0, 1)])


def _limited_gpu(cell, mib=2):
    cell.ensure_index()
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=mib << 20)
    return cp.cuda.using_allocator(pool.malloc)


def _assert_host(csr, indptr, indices, data):
    assert all(isinstance(a, np.ndarray) for a in (csr.indptr, csr.indices, csr.data))
    assert csr.data.shape == csr.indices.shape
    np.testing.assert_array_equal(csr.indptr, indptr)
    np.testing.assert_array_equal(csr.indices, indices)
    np.testing.assert_array_equal(csr.data, data)


def test_numpy_aggregate_sizes_before_upload(cell):
    xy = np.zeros((400_000, 4), dtype=np.float64)[:, ::2]
    ids = np.zeros(len(xy), np.int32)
    stream = cp.cuda.Stream(non_blocking=True)
    with _limited_gpu(cell):
        for block, _, _ in aggregate_mod._bounded_pairs([(xy, ids)], cell.points_xy):
            assert isinstance(block, np.ndarray) and len(block) < len(xy)
        result = _aggregate(xy, ids, cell, 1, stream=stream.ptr)
        _assert_host(result, [0, 1], [0], [len(xy)])
        with pytest.raises(TypeError, match="int32 gene_ids"):
            _aggregate(xy, ids.astype(np.int64), cell, 1)


@pytest.mark.parametrize(
    "fail_at,one_shot",
    [(None, None), (2, None), (1, 0), (1, 1), (1, 2)],
    ids=["fits", "replay", "iterator_before", "iterator_at", "iterator_after"],
)
def test_numpy_aggregate_replays_only_reusable_pairs(
    cell, monkeypatch, fail_at, one_shot
):
    points = np.array([[0, 0], [0, 0], [5, 5]], np.float32)
    reads = []

    class Batches(list):
        def __iter__(self):
            for i, batch in enumerate(super().__iter__()):
                reads.append(i)
                yield batch

    merges = 0

    def merge(a, b, **kwargs):
        nonlocal merges
        if a is not None:
            merges += 1
            if fail_at is not None and merges >= fail_at:
                raise MemoryError("GPU merge exhausted its workspace")
        return _merge_csr(a, b, **kwargs)

    monkeypatch.setattr(aggregate_mod, "_merge_csr", merge)
    batches = Batches((points, np.array([gene, 1, 0], np.int32)) for gene in range(4))
    if one_shot is not None:
        batches[one_shot] = iter(batches[one_shot])
    csr = cs.tl.aggregate_to_cells(batches, cell, 4, num_cells=2)
    if fail_at:
        assert merges >= fail_at
    passes = 2 if fail_at and one_shot is None else 1
    assert reads == [0, 1, 2, 3] * passes
    _assert_host(csr, [0, 4, 4], [0, 1, 2, 3], [1, 5, 1, 1])


@pytest.mark.parametrize("source", ["numpy", "device", "iterator"])
def test_exact_host_csr_handles_duplicates_and_empty_rows(monkeypatch, source):
    from scipy.sparse import csr_matrix

    polys = _polys_from_squares([_square(0, 0, 1), _square(5, 5, 1)])
    xp = np if source == "numpy" else cp
    points = xp.asarray([[0, 0], [0, 0], [5, 5], [0, 0], [9, 9]], np.float32)
    ids = xp.asarray([514, 0, 514, -1, 6], np.int32)
    monkeypatch.setattr(aggregate_mod, "_INT32_MAX", 2)

    def exhausted(a, b, **kwargs):
        if a is not None:
            raise RuntimeError("CUDA error: out of memory")
        return b

    if xp is cp:
        monkeypatch.setattr(aggregate_mod, "_merge_csr", exhausted)
    batches = [(points, ids)] * 3
    csr = cs.tl.aggregate_to_cells(
        iter(batches) if source == "iterator" else batches, polys, 600, num_cells=5
    )
    _assert_host(csr, [0, 2, 3, 3, 3, 3], [0, 514, 514], [3, 3, 3])
    assert csr.shape == (5, 600) and csr.indices.dtype == csr.indptr.dtype == np.int64
    assert csr_matrix(
        (csr.data, csr.indices, csr.indptr), shape=csr.shape
    ).has_canonical_format


@pytest.mark.parametrize("wrapped", [False, True], ids=["iterator", "cursor_wrapper"])
@pytest.mark.parametrize("size", [4, 300_000], ids=["fits", "exceeds_gpu_limit"])
def test_one_shot_numpy_aggregate(cell, wrapped, size):
    batch = (np.zeros((size, 2), np.float32), np.arange(size, dtype=np.int32))
    cursor = iter([batch, batch])

    class Batches:
        def __iter__(self):
            yield from cursor

    with _limited_gpu(cell):
        csr = cs.tl.aggregate_to_cells(Batches() if wrapped else cursor, cell, size)
    _assert_host(csr, [0, size], batch[1], 2)


@pytest.mark.parametrize("xp", [np, cp])
@pytest.mark.parametrize("host_labels", [False, True])
def test_one_shot_aggregate_when_indptr_exceeds_device_memory(
    cell, monkeypatch, xp, host_labels
):
    from cuspa.tl import _assign

    points = xp.asarray([[0, 0], [0, 0], [5, 5]], dtype=xp.float32)
    ids = xp.zeros(3, dtype=xp.int32)

    def batches():
        yield points, ids
        ids.fill(1)  # A producer may reuse its storage.
        yield points, ids

    def full(*args):
        raise MemoryError("no room for labels")

    if host_labels:
        monkeypatch.setattr(_assign, "_empty_int32_like", full)
    with _limited_gpu(cell, mib=1):
        csr = cs.tl.aggregate_to_cells(batches(), cell, 2, num_cells=300_000)
    assert csr.shape == (300_000, 2)
    assert isinstance(csr.indptr, np.ndarray)
    assert csr.indptr[0] == 0 and (csr.indptr[1:] == 2).all()
    assert csr.indices.tolist() == [0, 1] and csr.data.tolist() == [2, 2]


def test_host_csr_rejects_count_overflow_across_batches():
    key = np.zeros(1, np.int32)
    first = [(key, key, np.asarray([value], np.int32)) for value in (2**31 - 1, 1)]
    with pytest.raises(OverflowError):
        aggregate_mod._host_csr((1, 1), first, None)


def test_host_csr_rejects_missing_pairs_on_second_pass():
    key = np.zeros(1, np.int32)
    with pytest.raises(ValueError, match="changed between aggregation passes"):
        aggregate_mod._host_csr((1, 1), [(key, key, None)], lambda: ())


def test_aggregate_does_not_return_partial_input_on_source_error(cell):
    def broken():
        yield cp.zeros((1, 2), cp.float32), cp.zeros(1, cp.int32)
        raise MemoryError("failed to load second batch")

    with pytest.raises(MemoryError, match="second batch"):
        cs.tl.aggregate_to_cells(broken(), cell, 1)


@pytest.mark.parametrize("gene_column,counts", [("x", [2, 1]), ("y", [1, 2])])
def test_dask_coordinate_as_gene_column(cell, gene_column, counts):
    import dask.dataframe as dd
    import pandas as pd

    table = pd.DataFrame({"x": [0.5, 0.0, 0.0], "y": [0.0, 0.5, 0.5]})
    frame = dd.from_pandas(table, npartitions=2)
    for points in (frame, frame.sort_values("x")):
        csr = cs.tl.aggregate_to_cells(points, cell, gene_column=gene_column)
        assert csr.gene_names == ["0.0", "0.5"]
        _assert_host(csr, [0, 2], [0, 1], counts)


@pytest.fixture
def transcripts(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.dataset as ds

    table = pa.table({"x": [0.0], "y": [0.0], "feature_name": ["A"]})
    ds.write_dataset(table, tmp_path, format="parquet")
    return ds.dataset(tmp_path, format="parquet")


@pytest.mark.parametrize("reader", ["row_groups", "partitions"])
def test_host_result_oom_does_not_rescan_points(cell, transcripts, monkeypatch, reader):
    import dask.dataframe as dd

    from cuspa.io import _spatialdata

    points = transcripts
    if reader == "partitions":
        points = dd.from_pandas(transcripts.to_table().to_pandas(), npartitions=1)
    num_cells = 4096
    empty = np.empty

    def no_indptr(shape, *args, **kwargs):
        if isinstance(shape, (tuple, list)) and tuple(shape) == (num_cells + 1,):
            raise MemoryError("no room for host indptr")
        return empty(shape, *args, **kwargs)

    def rescan(*args, **kwargs):
        pytest.fail("retried the read after a host output allocation failed")

    monkeypatch.setattr(np, "empty", no_indptr)
    monkeypatch.setattr(aggregate_mod, "_staged_host", rescan)
    monkeypatch.setattr(_spatialdata, "_transcript_source", rescan)
    with pytest.raises(MemoryError, match="no room for host indptr"):
        cs.tl.aggregate_to_cells(points, cell, num_cells=num_cells)


@pytest.mark.parametrize("fmt", ["parquet", "ipc"])
def test_aggregate_arrow_dataset(tmp_path, cell, fmt):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.dataset as ds

    table = pa.table(
        {
            "x_location": [0.0, 0.5, 0.0, 0.0, 10.0],
            "y_location": [0.0] * 5,
            "gene": pa.array(["Z", None, "A", "Z", "outside"]).dictionary_encode(),
        }
    )
    ds.write_dataset(table, tmp_path, format=fmt)
    source = ds.dataset(tmp_path, format=fmt)
    for view, names in [
        (source, ["A", "Z", "outside"]),
        (source.filter(ds.field("x_location") < 1.0), ["A", "Z"]),
        (source.filter(ds.field("x_location") > 100.0), []),
    ]:
        csr = cs.tl.aggregate_to_cells(view, cell, gene_column="gene")
        assert csr.shape == (1, len(names))
        assert csr.gene_names == names
        if names:
            _assert_host(csr, [0, 2], [0, 1], [1, 2])
        else:
            _assert_host(csr, [0, 0], [], [])


def test_aggregate_validates_num_genes_and_num_cells_upfront(cell, transcripts):
    for bad_genes in (True, False, -1, 2**31, 1.5):
        with pytest.raises(ValueError, match="num_genes"):
            cs.tl.aggregate_to_cells(transcripts, cell, num_genes=bad_genes)
    for bad_cells, error in [(True, TypeError), (-1, ValueError), (0, ValueError)]:
        with pytest.raises(error, match="num_cells"):
            cs.tl.aggregate_to_cells(transcripts, cell, num_cells=bad_cells)


def test_staged_host_detects_new_genes_after_empty_pass(tmp_path, cell, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from cuspa.io import _points, _staging

    path = tmp_path / "transcripts.parquet"
    empty_genes = pa.table(
        {
            "x": pa.array([0.0, 0.5], type=pa.float32()),
            "y": pa.array([0.0, 0.0], type=pa.float32()),
            "gene": pa.array([None, None], type=pa.string()).dictionary_encode(),
        }
    )
    with_genes = pa.table(
        {
            "x": pa.array([0.0, 0.5], type=pa.float32()),
            "y": pa.array([0.0, 0.0], type=pa.float32()),
            "gene": pa.array(["A", "B"], type=pa.string()).dictionary_encode(),
        }
    )
    pq.write_table(empty_genes, path)
    plan = _points._row_groups(ds.dataset(path, format="parquet"), "gene")
    assert plan is not None

    calls = 0

    def read_with_changed_genes(self, i, columns=None, *, filtered=True):
        nonlocal calls
        calls += 1
        table = empty_genes if calls == 1 else with_genes
        return table.select(list(columns or self.columns))

    def count(points, codes, bound):
        return aggregate_mod._aggregate_one_batch(
            points,
            codes,
            cell,
            aggregate_mod._INT32_MAX,
            num_cells=1,
            stream=0,
            bound=bound,
        )

    monkeypatch.setattr(_points.RowGroups, "read", read_with_changed_genes)
    with pytest.raises(_staging.Unreadable, match="genes changed between the reads"):
        aggregate_mod._staged_host(plan, count, None, 1, 1)
