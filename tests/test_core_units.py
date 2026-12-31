# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The native units of ``cuspa._core`` that the readers are built on."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pa = pytest.importorskip("pyarrow")

import cuspa as cs
from cuspa import _core
from cuspa.io import _staging
from cuspa.tl import _assign


def _squares(n, dtype):
    offsets = cp.arange(n + 1, dtype=cp.int32)
    corners = cp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype)
    rings = cp.tile(corners, (n, 1, 1))
    rings[:, :, 0] += cp.arange(n, dtype=dtype)[:, None]
    return cs.Polygons(offsets, 5 * offsets, rings.reshape(-1, 2))


def test_name_table_is_consistent_across_threads():
    table = _staging.NameTable()
    names = [f"name-{i % 7000}" for i in range(20_000)]
    parts = [names[start::8] + names[: start + 1] for start in range(8)]
    # Released together, so that the calls overlap inside the table.
    barrier = threading.Barrier(len(parts), timeout=30)

    def intern(part):
        entries = pa.array(part)
        barrier.wait()
        return table.intern(entries).tolist()

    with ThreadPoolExecutor(len(parts)) as pool:
        results = list(pool.map(intern, parts))
    stored = table.names()
    # Dense ids, one per distinct name, the same for every thread.
    assert len(table) == len(stored) == 7000 and len(set(stored)) == 7000
    assert [[stored[i] for i in ids] for ids in results] == parts


def test_name_table_takes_only_utf8_names():
    table = _staging.NameTable(["A"])
    entries = pa.array(["", None, "A", "\U0010ffff"])
    assert table.intern(entries).tolist() == [1, -1, 0, 2]
    # A stray byte, and overlong, surrogate and out-of-range sequences.
    for bad in (b"be\xffta", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80"):
        data = pa.array([b"new", bad]).buffers()
        with pytest.raises(ValueError, match="UTF8"):
            table.intern(pa.StringArray.from_buffers(2, data[1], data[2]))
    assert table.names() == ["A", "", "\U0010ffff"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_filter_points(dtype):
    rng = np.random.default_rng(42)
    for n in (0, 1, 7, 8, 63, 64, 65, 289):
        x, y = rng.normal(size=(2, n)).astype(dtype)
        for keep in (np.ones(n, bool), np.zeros(n, bool), rng.random(n) < 0.8):
            # Set padding bits and leave guard values around each worker's slice.
            mask = np.packbits(
                np.pad(keep, (0, -n % 8), constant_values=True), bitorder="little"
            )
            dst = np.full((2, keep.sum() + 2), -8, dtype)
            _core.filter_points(x, y, mask, *dst[:, 1:-1])
            np.testing.assert_array_equal(dst[:, 1:-1], np.stack([x[keep], y[keep]]))
            assert (dst[:, [0, -1]] == -8).all()


def test_filter_points_rejects_mismatched_sizes():
    x = np.arange(65, dtype=np.float32)
    bits = np.full(9, 255, np.uint8)
    dst = np.zeros((2, 66), np.float32)
    with pytest.raises(ValueError, match="too many"):
        _core.filter_points(x, x, bits, *dst[:, :64])
    assert (dst[:, 64:] == 0).all()
    with pytest.raises(ValueError, match="too few"):
        _core.filter_points(x, x, bits, *dst)
    with pytest.raises(ValueError, match="lengths"):
        _core.filter_points(x, x, bits[:-1], *dst)


@pytest.mark.parametrize("large_groups", [1, 12])
def test_staging_sizes_prefetch_to_queued_groups(monkeypatch, large_groups):
    from cuspa.io._points import RowGroups

    monkeypatch.setattr(pa, "cpu_count", lambda: 8)
    monkeypatch.setattr(_staging, "_BATCH_ROWS", 8)
    monkeypatch.setattr(_staging, "_SLOT_BYTES", 128)
    sizes = [16] * large_groups + [1] * 160
    plan = RowGroups(
        [], sizes, None, {"x": None, "y": None}, np.dtype("float32"), False
    )

    def read(self, i, **kwargs):
        values = np.full(sizes[i], i, np.float32)
        return pa.table({"x": values, "y": values})

    monkeypatch.setattr(RowGroups, "read", read)
    with _staging.Stage(plan, cp) as stage:
        batches = [x.get() for (x, _), _ in stage.columns()]
        # A single large group sets the slot size. Only a run of them
        # calls for the maximum number of slots to keep all workers busy.
        assert len(stage._events) == (3 if large_groups == 1 else 9)
    np.testing.assert_array_equal(
        np.concatenate(batches), np.repeat(np.arange(len(sizes)), sizes)
    )


def test_map_codes():
    # Two dictionaries around an empty segment; null and unknown codes drop out.
    codes = cp.asarray([0, 1, -1, 2, 1, 0, 3], dtype=cp.int32)
    rows, bounds = cp.asarray([[0, 4, 4, 7], [0, 2, 5, 8]], dtype=cp.int32)
    tables = cp.asarray([5, 3, 0, 5, 4, 9, 9, -1], dtype=cp.int32)
    seen, out = cp.zeros(6, cp.uint8), cp.empty(7, cp.int32)
    _core.map_codes(codes, rows, bounds, tables, out, seen)
    # Row 3 is past its two-entry table, id 9 is past `seen`, and -1 is a null.
    assert out.get().tolist() == [5, 3, -1, -1, -1, -1, -1]
    assert seen.get().tolist() == [0, 0, 0, 1, 0, 1]
    _core.map_codes(codes, rows, bounds, tables, codes, seen)
    assert codes.get().tolist() == out.get().tolist()


@pytest.mark.parametrize("index_dtype", [cp.int32, cp.int64])
@pytest.mark.parametrize("group_entries", [1, 7, 1 << 26, None])
def test_sort_csr_rows_renames_and_orders(index_dtype, group_entries):
    group = {} if group_entries is None else {"group_entries": group_entries}
    rng = np.random.default_rng(3)
    num_rows, old_columns, new_columns = 60, 50, 37
    # Only some old columns survive, and their new order is unrelated.
    rank = np.full(old_columns, -1, np.int32)
    kept = rng.choice(old_columns, new_columns, replace=False)
    rank[kept] = rng.permutation(new_columns)
    sizes = rng.integers(0, new_columns, num_rows)
    sizes[[0, 17]] = 0
    rows = [np.sort(rng.choice(kept, n, replace=False)) for n in sizes]
    data = rng.integers(1, 1000, sizes.sum())
    cases = [(rank, np.cumsum([0, *sizes]), np.concatenate(rows), data)]
    # A lone entry needs no sorting but still gets its new column.
    cases += [([2, 0, 1], [0, 0, 1, 1], [0], [7])]
    cases += [([2, 0, 1], [0, 1, 1, 2, 3], [1, 2, 0], [4, 5, 6])]
    for rank, indptr, indices, data in cases:
        # Each row by its new columns, which differ within the row.
        columns, row = np.array(rank)[indices], np.arange(len(indptr) - 1)
        order = np.lexsort((columns, row.repeat(np.diff(indptr))))
        device = [cp.asarray(a, index_dtype) for a in (indptr, indices)]
        device += [cp.asarray(a, cp.int32) for a in (data, rank)]
        _core.sort_csr_rows(*device, int(max(rank)) + 1, **group)
        assert device[1].get().tolist() == columns[order].tolist()
        assert device[2].get().tolist() == np.array(data)[order].tolist()


def _aggregate(cells, genes, num_cells, num_genes):
    cells, genes = cp.asarray([cells, genes], cp.int32)
    indptr = cp.full(num_cells + 1, 99, cp.int32)
    indices, data = cp.empty((2, len(cells)), cp.int32)
    k = _core.aggregate_to_cells(
        cells, genes, num_cells, indptr, indices, data, 0, num_genes
    )
    assert k == int(indptr[-1])
    return indptr.tolist(), indices[:k].tolist(), data[:k].tolist()


def test_aggregate_to_cells_exact_bounds():
    assert _aggregate([-1, 0], [0, 0], 0, 1) == ([0], [], [])
    # Gene 3 fits the two-bit key but is outside the vocabulary.
    result = _aggregate([0, 0, 0, 1], [0, 2, 3, 1], 2, 3)
    assert result == ([0, 2, 3], [0, 2, 1], [1, 1, 1])


@pytest.mark.parametrize(
    ("num_cells", "num_genes"),
    # Below 32 bits, 32 bits with and without room for a sentinel, and above.
    [(100, 50), (2**16 - 1, 2**16), (2**16, 2**16), (2**17, 2**16)],
)
def test_aggregate_key_widths(num_cells, num_genes):
    c, g = num_cells - 1, num_genes - 1
    result = _aggregate([c, c, -1], [g, g, 0], num_cells, num_genes)
    assert result == ([0] * num_cells + [1], [g], [2])


@pytest.mark.parametrize(
    ("dtype", "error"), [(cp.int32, "int64 out_pairs"), (cp.int64, "int64")]
)
def test_overlap_emit_point_base_boundaries(dtype, error):
    grid = _assign._grid_args(_squares(1, cp.float32), 0)
    base = np.iinfo(dtype).max
    # At the highest representable point index, only one point fits.
    for n in (0, 1, 2):
        points = cp.zeros((n, 2), cp.float32)
        args = points, *grid, cp.empty(n + 1, cp.int64)
        assert _core.overlap_count_and_scan(*args) == n
        out = cp.empty((n, 2), dtype)
        if n == 2:
            with pytest.raises(OverflowError, match=error):
                _core.overlap_emit(*args, out, point_base=base)
        else:
            _core.overlap_emit(*args, out, point_base=base)
            assert out.tolist() == [[base, 0]] * n


def test_map_codes_bounds():
    # Rows 0 and 2 have no segment. Row 1's table extends past the lookup.
    codes = cp.asarray([0, 1, 0], cp.int32)
    rows, bounds, lut = cp.asarray([[1, 2], [0, 99], [5, 6]], cp.int32)
    seen, out = cp.zeros(8, cp.uint8), cp.empty_like(codes)
    _core.map_codes(codes, rows, bounds, lut, out, seen)
    assert out.get().tolist() == [-1, -1, -1]


@pytest.mark.parametrize("rank", [[-1, 0], [0, 2]])
def test_sort_csr_rows_invalid_rank(rank):
    arrays = cp.asarray([[0, 2], [0, 1], [1, 2], rank], cp.int32)
    with pytest.raises(ValueError, match="rank"):
        _core.sort_csr_rows(*arrays, 2)


def test_sort_csr_rows_rejects_invalid_interior_indptr_when_empty():
    indptr = cp.asarray([0, 5, 0], cp.int32)
    empty = cp.empty(0, cp.int32)
    with pytest.raises(ValueError, match="CSR indptr"):
        _core.sort_csr_rows(indptr, empty, empty, empty, 0)


@pytest.mark.parametrize("pt_dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("poly_dtype", [cp.float32, cp.float64])
def test_soa_query_bindings_match_aos(pt_dtype, poly_dtype):
    polys = _squares(2, poly_dtype)
    pts = cp.asarray([[0.5, 0.0], [3.0, 0.0], [-0.5, 0.5]], dtype=pt_dtype)
    px, py = cp.ascontiguousarray(pts.T)
    out = cp.empty(len(pts), dtype=cp.int32)
    args = px, *_assign._grid_args(polys, 0)
    _core.assign_points(*args, out, points_y=py)
    expected_labels = cs.tl.assign_points(pts.astype(poly_dtype), polys)
    cp.testing.assert_array_equal(out, expected_labels)

    off = cp.empty(len(pts) + 1, dtype=cp.int64)
    masks = cp.empty(len(pts), dtype=cp.int64)
    args = *args, off
    count = _core.overlap_count_and_scan(*args, 0, 0, masks, py)
    pairs = cp.empty((count, 2), dtype=cp.int64)
    _core.overlap_emit(*args, pairs, 0, 0, 0, 2**33, masks, py)
    expected_pairs = cs.tl.overlap_pairs(pts.astype(poly_dtype), polys).get()
    np.testing.assert_array_equal(pairs.get() - [2**33, 0], expected_pairs)
