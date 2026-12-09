# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The native units of ``cuspa._core`` that the readers are built on."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import cuspa as cs
from cuspa import _core


def intern(table, names, ready=lambda: None):
    """Intern byte strings, once ``ready`` returns, and return their ids."""
    offsets = np.cumsum([0, *map(len, names)]).astype(np.int32)
    data, ids = np.frombuffer(b"".join(names), np.uint8), np.empty(len(names), np.int32)
    ready()
    table.intern(offsets, data, ids)
    return ids.tolist()


def test_name_table_is_consistent_across_threads():
    table = _core.NameTable()
    names = [b"name-%d" % (i % 7000) for i in range(20_000)]
    parts = [names[start::8] + names[: start + 1] for start in range(8)]
    # Released together, so that the calls overlap inside the table.
    barrier = threading.Barrier(len(parts), timeout=30)
    with ThreadPoolExecutor(len(parts)) as pool:
        results = list(pool.map(lambda part: intern(table, part, barrier.wait), parts))
    stored = [name.encode() for name in table.names()]
    # Dense ids, one per distinct name, the same for every thread.
    assert len(table) == len(stored) == 7000 and len(set(stored)) == 7000
    assert [[stored[i] for i in ids] for ids in results] == parts
    # Offsets that do not lie in the data are refused, and add no name.
    data, ids = np.frombuffer(b"ab", np.uint8), np.empty(2, np.int32)
    texts = "within data", "one more entry", "not decrease", "within data"
    for match, bad in zip(texts, ([0, 1, 3], [0, 1], [1, 0, 2], [-1, 1, 2])):
        with pytest.raises(ValueError, match=match):
            table.intern(np.array(bad, np.int32), data, ids)
    assert len(table) == 7000


def test_name_table_takes_only_utf8_names():
    table, rng = _core.NameTable(), np.random.default_rng(3)
    names = "|A|A\0|é|e\u0301|\U0001f600|\ud7ff|\ue000|\U0010ffff".split("|")
    assert intern(table, [name.encode() for name in names]) == list(range(len(names)))
    assert table.names() == names
    # Python's decoder decides what a name is: the table must agree with it on
    # truncated, overlong, surrogate and out-of-range sequences.
    alphabet = bytes.fromhex("00417f8090a0bfc0c2e0edeff0f4f5ff8f")
    for _ in range(4000):
        name = bytes(rng.choice(list(alphabet), rng.integers(1, 6)).tolist())
        try:
            text = name.decode()
        except UnicodeDecodeError:
            with pytest.raises(ValueError, match="valid UTF-8"):
                intern(table, [name])
        else:
            (index,) = intern(table, [name])
            assert table.names()[index] == text
    # A rejected name leaves no trace, also among names that are stored.
    known = len(table)
    with pytest.raises(ValueError, match="valid UTF-8"):
        intern(table, [b"new-name", b"be\xffta", b"never-reached"])
    assert len(table) == known + 1 and table.names()[-1] == "new-name"
    assert intern(table, [b"never-reached", b"new-name"]) == [known + 1, known]


def test_pack_xy_and_map_codes():
    x, y = cp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 0.1]], dtype=cp.float64)
    for dtype in (cp.float32, cp.float64):
        xy = cp.empty((3, 2), dtype)
        _core.pack_xy(x, y, xy)
        cp.testing.assert_array_equal(xy, cp.stack([x, y], axis=1).astype(dtype))
    with pytest.raises(ValueError, match="same number of rows"):
        _core.pack_xy(x, y, cp.empty((2, 2), cp.float32))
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


def test_overlap_emit_numbers_the_points_of_a_table_past_int32():
    offsets = cp.arange(4, dtype=cp.int32)
    corners = cp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], cp.float32)
    centers = cp.asarray([[0, 0], [1, 0], [3, 0]], cp.float32)
    xy = cp.ascontiguousarray((centers[:, None] + corners[None]).reshape(-1, 2))
    polys = cs.Polygons(offsets, 5 * offsets, xy)
    points = cp.asarray([[0.5, 0.0], [30.0, 0.0], [3.0, 0.2]], dtype=cp.float32)
    expected = cs.tl.overlap_pairs(points, polys).get().astype(np.int64)
    index = polys.ensure_index()
    args = (points, index.origin_x, index.origin_y, index.cell_size_x)
    args += (index.cell_size_y, index.nx, index.ny, index.grid_offsets, index.poly_ids)
    args += (index.aabbs, polys.part_offsets, polys.ring_offsets, polys.points_xy)
    args += (cp.empty(4, cp.int64),)
    # The hits that counting records in the masks are written without a test.
    masks = cp.empty(3, cp.int64)
    count = _core.overlap_count_and_scan(*args, out_masks=masks)
    assert count == len(expected) == 3
    base, pairs = 2**33, cp.empty((count, 2), cp.int64)
    _core.overlap_emit(*args, pairs, point_base=base, masks=masks)
    np.testing.assert_array_equal(pairs.get() - [base, 0], expected)
    with pytest.raises(OverflowError, match="int64 out_pairs"):
        _core.overlap_emit(*args, cp.empty((count, 2), cp.int32), point_base=base)


def test_aggregate_to_cells_zero_cells_exact_num_genes_and_key_widths():
    # num_cells == 0, num_genes == 1, N > 0 must cleanly return 0 and zero indptr.
    cells = cp.asarray([-1, 0], dtype=cp.int32)
    genes = cp.asarray([0, 0], dtype=cp.int32)
    indptr = cp.full(1, 99, dtype=cp.int32)
    indices = cp.empty(2, dtype=cp.int32)
    data = cp.empty(2, dtype=cp.int32)
    k = _core.aggregate_to_cells(cells, genes, 0, indptr, indices, data, 0, 1)
    assert k == 0
    assert indptr.get().tolist() == [0]

    # Non-power-of-2 num_genes rejects g == num_genes (3) instead of accepting up to 3.
    cells = cp.asarray([0, 0, 0, 1], dtype=cp.int32)
    genes = cp.asarray([0, 2, 3, 1], dtype=cp.int32)
    indptr = cp.empty(3, dtype=cp.int32)
    indices = cp.empty(4, dtype=cp.int32)
    data = cp.empty(4, dtype=cp.int32)
    k = _core.aggregate_to_cells(cells, genes, 2, indptr, indices, data, 0, 3)
    assert k == 3
    assert indptr.get().tolist() == [0, 2, 3]
    assert indices[:k].get().tolist() == [0, 2, 1]
    assert data[:k].get().tolist() == [1, 1, 1]

    # Key-width boundaries: key_bits < 32 (uint32), key_bits == 32 with sentinel
    # fitting in uint32, key_bits == 32 requiring uint64 sentinel, and key_bits > 32.
    for num_cells, num_genes, c_id, g_id in [
        (100, 50, 99, 49),
        ((1 << 16) - 1, 1 << 16, (1 << 16) - 2, (1 << 16) - 1),
        (1 << 16, 1 << 16, (1 << 16) - 1, (1 << 16) - 1),
        (1 << 17, 1 << 16, (1 << 17) - 1, (1 << 16) - 1),
    ]:
        c = cp.asarray([c_id, c_id, -1], dtype=cp.int32)
        g = cp.asarray([g_id, g_id, 0], dtype=cp.int32)
        ptr = cp.empty(num_cells + 1, dtype=cp.int32)
        idx = cp.empty(3, dtype=cp.int32)
        val = cp.empty(3, dtype=cp.int32)
        k = _core.aggregate_to_cells(c, g, num_cells, ptr, idx, val, 0, num_genes)
        assert k == 1
        assert int(ptr[c_id]) == 0 and int(ptr[c_id + 1]) == 1
        assert idx[:1].get().tolist() == [g_id]
        assert val[:1].get().tolist() == [2]


def test_overlap_emit_point_base_boundaries():
    offsets = cp.asarray([0, 1], dtype=cp.int32)
    rings = cp.asarray([0, 5], dtype=cp.int32)
    xy = cp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype=cp.float32)
    polys = cs.Polygons(offsets, rings, xy)
    index = polys.ensure_index()

    def make_args(pts):
        off = cp.empty(len(pts) + 1, dtype=cp.int64)
        return (
            pts,
            index.origin_x,
            index.origin_y,
            index.cell_size_x,
            index.cell_size_y,
            index.nx,
            index.ny,
            index.grid_offsets,
            index.poly_ids,
            index.aabbs,
            polys.part_offsets,
            polys.ring_offsets,
            polys.points_xy,
            off,
        )

    # N = 1, point_base = INT32_MAX fits in int32 out_pairs.
    one = cp.asarray([[0.0, 0.0]], dtype=cp.float32)
    args1 = make_args(one)
    assert _core.overlap_count_and_scan(*args1) == 1
    out32 = cp.empty((1, 2), dtype=cp.int32)
    _core.overlap_emit(*args1, out32, point_base=2**31 - 1)
    assert out32.get().tolist() == [[2**31 - 1, 0]]

    # N = 1, point_base = INT64_MAX fits in int64 out_pairs.
    out64 = cp.empty((1, 2), dtype=cp.int64)
    _core.overlap_emit(*args1, out64, point_base=2**63 - 1)
    assert out64.get().tolist() == [[2**63 - 1, 0]]

    # N = 2 overflows at INT32_MAX for int32 and at INT64_MAX for int64.
    two = cp.asarray([[0.0, 0.0], [0.0, 0.0]], dtype=cp.float32)
    args2 = make_args(two)
    assert _core.overlap_count_and_scan(*args2) == 2
    with pytest.raises(OverflowError, match="int64 out_pairs"):
        _core.overlap_emit(
            *args2, cp.empty((2, 2), dtype=cp.int32), point_base=2**31 - 1
        )
    with pytest.raises(OverflowError, match="int64"):
        _core.overlap_emit(
            *args2, cp.empty((2, 2), dtype=cp.int64), point_base=2**63 - 1
        )

    # N = 0 early-returns cleanly.
    empty = cp.empty((0, 2), dtype=cp.float32)
    args0 = make_args(empty)
    assert _core.overlap_count_and_scan(*args0) == 0
    _core.overlap_emit(*args0, cp.empty((0, 2), dtype=cp.int32), point_base=2**31 - 1)


def test_map_codes_bounds_and_sort_csr_rows_invalid_rank():
    # Out-of-bounds lut_offsets and segment_rows must safely write -1.
    codes = cp.asarray([0, 1, 0], dtype=cp.int32)
    rows = cp.asarray([1, 2], dtype=cp.int32)  # does not cover index 0 or 2
    bounds = cp.asarray([0, 99], dtype=cp.int32)  # lut_end > len(lut)
    lut = cp.asarray([5, 6], dtype=cp.int32)
    seen = cp.zeros(8, dtype=cp.uint8)
    out = cp.empty(3, dtype=cp.int32)
    _core.map_codes(codes, rows, bounds, lut, out, seen)
    assert out.get().tolist() == [-1, -1, -1]

    # sort_csr_rows must reject negative or >= num_columns active ranks.
    indptr = cp.asarray([0, 2], dtype=cp.int32)
    indices = cp.asarray([0, 1], dtype=cp.int32)
    data = cp.asarray([1, 2], dtype=cp.int32)
    with pytest.raises(ValueError, match="rank"):
        _core.sort_csr_rows(
            indptr, indices, data, cp.asarray([-1, 0], dtype=cp.int32), 2
        )
    with pytest.raises(ValueError, match="rank"):
        _core.sort_csr_rows(
            indptr, indices, data, cp.asarray([0, 2], dtype=cp.int32), 2
        )


@pytest.mark.parametrize("pt_dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("poly_dtype", [cp.float32, cp.float64])
def test_soa_query_bindings_match_aos(pt_dtype, poly_dtype):
    offsets = cp.arange(3, dtype=cp.int32)
    corners = cp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], poly_dtype)
    centers = cp.asarray([[0, 0], [1, 0]], poly_dtype)
    xy = cp.ascontiguousarray((centers[:, None] + corners[None]).reshape(-1, 2))
    polys = cs.Polygons(offsets, 5 * offsets, xy)
    idx = polys.ensure_index()

    pts = cp.asarray([[0.5, 0.0], [3.0, 0.0], [-0.5, 0.5]], dtype=pt_dtype)
    px, py = cp.ascontiguousarray(pts[:, 0]), cp.ascontiguousarray(pts[:, 1])
    out = cp.empty(len(pts), dtype=cp.int32)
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
        polys.part_offsets,
        polys.ring_offsets,
        polys.points_xy,
        out,
        0,
        0,
    )
    expected_labels = cs.tl.assign_points(pts.astype(poly_dtype), polys)
    cp.testing.assert_array_equal(out, expected_labels)

    off = cp.empty(len(pts) + 1, dtype=cp.int64)
    masks = cp.empty(len(pts), dtype=cp.int64)
    args = (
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
        polys.part_offsets,
        polys.ring_offsets,
        polys.points_xy,
        off,
    )
    count = _core.overlap_count_and_scan_xy(*args, 0, 0, masks)
    pairs = cp.empty((count, 2), dtype=cp.int64)
    _core.overlap_emit_xy(*args, pairs, 0, 0, 0, 10, masks)
    expected_pairs = cs.tl.overlap_pairs(pts.astype(poly_dtype), polys).get()
    np.testing.assert_array_equal(pairs.get() - [10, 0], expected_pairs)
