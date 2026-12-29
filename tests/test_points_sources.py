# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Point sources whose rows, genes or errors depend on how they are read."""

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
dd = pytest.importorskip("dask.dataframe")
pa = pytest.importorskip("pyarrow")

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from _readers import _assert_counts, _labels, _polygons, _table

import cuspa as cs
from cuspa import _core
from cuspa.io._spatialdata import transcripts_from_spatialdata
from cuspa.tl import _assign


def _assert_transcripts(tx, expected):
    """Compare loaded transcripts with the rows of a pandas frame."""
    np.testing.assert_array_equal(tx.xy.get(), expected[["x", "y"]])
    named = [tx.gene_names[i] if i >= 0 else None for i in tx.gene_ids.get()]
    assert named == [None if pd.isna(g) else g for g in expected["feature_name"]]


@pytest.mark.parametrize(
    "step",
    [
        lambda f: f.sample(frac=0.3, random_state=0),
        lambda f: f.random_split([0.5, 0.5], random_state=0)[0],
        lambda f: f.map_partitions(
            lambda part, partition_info=None: part.assign(
                x=part.x + (partition_info or {"number": 0})["number"]
            ),
            meta=f._meta,
        ),
    ],
    ids=["sample", "random_split", "partition_info"],
)
@pytest.mark.parametrize("source", ["memory", "files", "arrow files"])
def test_partitions_hold_the_rows_that_compute_gives(tmp_path, source, step):
    frame = dd.from_pandas(_table(400), npartitions=8)
    if source != "memory":
        frame.to_parquet(tmp_path)
        options = {"filesystem": "arrow"} if source == "arrow files" else {}
        frame = dd.read_parquet(tmp_path, **options)
    frame = step(frame)
    expected = frame.compute()
    polygons = _polygons()
    labels = cs.tl.assign_points(frame, polygons)
    np.testing.assert_array_equal(labels, _labels(expected))
    pairs = cs.tl.overlap_pairs(frame, polygons)
    np.testing.assert_array_equal(pairs[:, 0], np.flatnonzero(labels >= 0))
    _assert_transcripts(transcripts_from_spatialdata({"t": frame}, "t"), expected)


def test_staged_filter_handles_nullable_groups_alongside_dense_ones(
    tmp_path, monkeypatch
):
    # Each group has a different reason to take or bypass the direct copy.
    table = pa.table(
        {
            "x": [5.0, 25.0, 5.0, 5.0, 25.0, 5.0, None, 25.0, 5.0],
            "y": [5.0, 25.0, 5.0] * 3,
            "keep": [True, True, False, None, True, False, True, False, True],
        }
    )
    pq.write_table(table, tmp_path / "points.parquet", row_group_size=3)
    points = ds.dataset(tmp_path, format="parquet").filter(ds.field("keep"))
    calls = []
    compact = _core.filter_points

    def copy(x, y, mask, out_x, out_y):
        compact(x, y, mask, out_x, out_y)
        calls.append(len(out_x))

    monkeypatch.setattr(_core, "filter_points", copy)
    labels = cs.tl.assign_points(points, _polygons())
    np.testing.assert_array_equal(labels, [0, 1, 1, -1, 0])
    assert calls == [2]


def test_empty_gene_column_name_is_preserved_in_dask_partitions():
    frame = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0], "": ["B", None, "A"]}
    )
    points = dd.from_pandas(frame, npartitions=2)
    tx = transcripts_from_spatialdata({"p": points}, "p", gene_column="")
    assert tx.gene_names == ["A", "B"]
    np.testing.assert_array_equal(tx.gene_ids.get(), [1, -1, 0])
    np.testing.assert_array_equal(tx.xy.get(), frame[["x", "y"]])


@pytest.mark.skipif(
    not hasattr(pa, "string_view"), reason="requires Arrow string views"
)
@pytest.mark.parametrize("encoded", [False, True])
def test_arrow_string_view_genes(encoded):
    from cuspa.io._spatialdata import _transcript_source

    # Include a name longer than a view's inline storage, null values, and
    # a null dictionary index. An unused dictionary entry is not a gene.
    long_name = "long transcript name"
    if encoded:
        names = pa.array(["B", None, "A", long_name, "unused"], pa.string_view())
        genes = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 0, None, 3]), names)
    else:
        genes = pa.array(["B", None, "A", "B", None, long_name], pa.string_view())
    axis = np.full(len(genes), 5, np.float32)
    points = ds.dataset(pa.table({"x": axis, "y": axis, "gene": genes}))
    batches, names = _transcript_source(points, "gene", np.float32)
    assert names == ["A", "B", long_name]
    np.testing.assert_array_equal(
        np.concatenate([ids for _, ids in batches()]), [1, -1, 0, 1, -1, 2]
    )
    counts = cs.tl.aggregate_to_cells(points, _polygons(), gene_column="gene")
    assert counts.indptr.tolist() == [0, 3, 3]
    assert counts.gene_names == names
    np.testing.assert_array_equal(counts.data, [1, 2, 1])


def _files_of_genes(directory):
    paths = []
    for i, genes in enumerate((["a", "b"], ["b", "c", "d"], ["e", "a"])):
        part = _table(20 + i, genes).astype({"feature_name": "category"})
        paths.append(directory / f"{i}.parquet")
        part.to_parquet(paths[-1])
    return paths


@pytest.mark.parametrize("how", ["from_map", "map_partitions", "categorize"])
def test_every_partition_names_its_genes(tmp_path, how):
    paths = _files_of_genes(tmp_path)
    if how == "from_map":
        frame = dd.from_map(pd.read_parquet, paths)
    else:
        text = _table(60, ("a", "b", "c", "d", "e"))
        frame = dd.from_pandas(text, npartitions=3)
        if how == "categorize":
            frame = frame.categorize(["feature_name"])
        else:
            frame = frame.map_partitions(
                lambda part: part.astype({"feature_name": "category"})
            )
    expected = frame.compute()
    _assert_transcripts(transcripts_from_spatialdata({"t": frame}, "t"), expected)

    _assert_counts(frame, expected)


@pytest.mark.parametrize("extra", [False, True])
def test_a_batch_may_be_a_dict_of_columns(extra):
    table = _table(400)
    batch = {"x": table.x.to_numpy(), "y": table.y.to_numpy()}
    if extra:
        batch["gene"] = np.zeros(len(table), np.int32)
    polygons = _polygons()
    labels = cs.tl.assign_points([batch, batch], polygons)
    np.testing.assert_array_equal(labels, np.tile(_labels(table), 2))
    pairs = cs.tl.overlap_pairs([batch], polygons)
    np.testing.assert_array_equal(pairs[:, 0], np.flatnonzero(_labels(table) >= 0))
    with pytest.raises(ValueError, match="same length"):
        cs.tl.assign_points([batch | {"y": batch["y"][:-1]}], polygons)


def test_boxes_are_finished_before_other_threads_see_them(monkeypatch):
    polygons = _polygons()
    stream = cp.cuda.Stream(non_blocking=True)
    seen = []
    launch, wait = _core.compute_poly_aabbs, _core.synchronize_stream

    def launched(*args):
        seen.append("launch")
        return launch(*args)

    def waited(handle=0):
        # Another thread runs while this wait has released the GIL.
        seen.append(polygons.aabbs is None and polygons.index is None)
        return wait(handle)

    monkeypatch.setattr(_core, "compute_poly_aabbs", launched)
    monkeypatch.setattr(_core, "synchronize_stream", waited)
    polygons.ensure_aabbs(stream=stream.ptr)
    assert seen == ["launch", True]


def test_filtered_points_whose_column_name_holds_another(tmp_path):
    # Dask fails to plan the length of a column under a mask of such a column.
    table = _table(1200).astype({"feature_name": "category"})
    for i in range(60):
        part = table.iloc[20 * i : 20 * (i + 1)].assign(a=0, b=1)
        part.to_parquet(tmp_path / f"part.{i:02}.parquet")
    points = dd.read_parquet(tmp_path)
    good = points[points.qv >= 20]
    _assert_transcripts(transcripts_from_spatialdata({"t": good}, "t"), good.compute())


@pytest.mark.parametrize("kind", [pd.Index, np.array], ids=["index", "array"])
@pytest.mark.parametrize("parquet", [False, True])
def test_columns_may_be_renamed_with_an_array(tmp_path, kind, parquet):
    table = _table(400)[["x", "y"]]
    stored = table.rename(columns={"x": "x_location", "y": "y_location"})
    if parquet:
        stored.to_parquet(tmp_path / "points.parquet", row_group_size=100)
        frame = dd.read_parquet(tmp_path / "points.parquet")
    else:
        frame = dd.from_pandas(stored, npartitions=2)
    frame.columns = kind(["x", "y"])
    labels = cs.tl.assign_points(frame, _polygons())
    np.testing.assert_array_equal(labels, _labels(table))


def test_a_frame_is_computed_once():
    calls = []

    def count(part):
        calls.append(len(part))
        # An answer that changes from one computation to the next.
        return part.sample(frac=0.5)

    table = _table(400)
    frame = dd.from_pandas(table, npartitions=4)
    frame = frame.map_partitions(count, meta=frame._meta)
    calls.clear()
    tx = transcripts_from_spatialdata({"t": frame}, "t")
    assert len(calls) == 4
    assert len(tx.xy) == len(tx.gene_ids) == 200
    assert int(tx.gene_ids.min()) >= 0


def test_a_filter_on_a_delta_encoded_gene_column(tmp_path):
    table = _table(400)
    path = tmp_path / "points.parquet"
    pq.write_table(
        pa.Table.from_pandas(table, preserve_index=False),
        path,
        use_dictionary=False,
        column_encoding={"feature_name": "DELTA_BYTE_ARRAY"},
    )
    points = dd.read_parquet(path)
    kept = points[points.feature_name != "a"]
    expected = kept.compute()
    _assert_transcripts(transcripts_from_spatialdata({"t": kept}, "t"), expected)
    frame = cs.tl.aggregate_to_cells(kept, _polygons())
    arrow = ds.dataset(path, format="parquet").filter(ds.field("feature_name") != "a")
    dataset = cs.tl.aggregate_to_cells(arrow, _polygons())
    assert frame.gene_names == dataset.gene_names == ["b", "c", "d"]
    assert frame.data.sum() == dataset.data.sum() == (_labels(expected) >= 0).sum()


@pytest.mark.parametrize("gene_column", [None, "feature_name"])
def test_dask_cudf_points(gene_column):
    pytest.importorskip("dask_cudf")
    table = _table(400)
    frame = dd.from_pandas(table, npartitions=3).to_backend("cudf")
    tx = transcripts_from_spatialdata({"t": frame}, "t", gene_column=gene_column)
    np.testing.assert_array_equal(tx.xy.get(), table[["x", "y"]])
    if gene_column:
        _assert_transcripts(tx, table)
    polygons = _polygons()
    expected = _labels(table)
    for source in (frame, frame.compute()):
        labels = cs.tl.assign_points(source, polygons)
        np.testing.assert_array_equal(labels, expected)
        pairs = cs.tl.overlap_pairs(source, polygons)
        np.testing.assert_array_equal(pairs[:, 0], np.flatnonzero(expected >= 0))


@pytest.mark.parametrize("name", ["scanner", "schema", "to_batches", "to_pandas"])
def test_pandas_columns_named_like_arrow_attributes(name):
    table = _table(400)
    frame = table.assign(**{name: 1})
    polygons = _polygons()
    labels = cs.tl.assign_points(frame, polygons)
    np.testing.assert_array_equal(labels, _labels(table))
    pairs = cs.tl.overlap_pairs(frame, polygons)
    np.testing.assert_array_equal(pairs[:, 0], np.flatnonzero(labels >= 0))


@pytest.fixture
def managed():
    """Allocate managed memory, of which an empty array reports none."""
    with cp.cuda.using_allocator(cp.cuda.malloc_managed):
        yield


@pytest.mark.parametrize("managed_polygons", [True, False])
@pytest.mark.parametrize("cached_index", [True, False])
def test_host_queries_across_cuda_allocators(tmp_path, managed_polygons, cached_index):
    """Polygon, index and batch allocations can use different memory kinds."""
    device, unified = cp.get_default_memory_pool().malloc, cp.cuda.malloc_managed
    with cp.cuda.using_allocator(unified if managed_polygons else device):
        polygons = _polygons()
        if cached_index:
            polygons.ensure_index()

    frame = pd.DataFrame(
        {
            "x": [5.0, 15.0, 25.0],
            "y": [5.0, 15.0, 25.0],
            "feature_name": ["b", "b", "a"],
        }
    )
    frame.to_parquet(tmp_path / "points.parquet", row_group_size=1)
    dataset = ds.dataset(tmp_path, format="parquet")
    with cp.cuda.using_allocator(device if managed_polygons else unified):
        for points in (dataset, frame):
            assert cs.tl.assign_points(points, polygons).tolist() == [0, -1, 1]
            assert cs.tl.overlap_pairs(points, polygons).tolist() == [[0, 0], [2, 1]]
            counts = cs.tl.aggregate_to_cells(points, polygons)
            assert counts.gene_names == ["a", "b"]
            assert counts.indptr.tolist() == [0, 1, 2]
            assert counts.indices.tolist() == [1, 0]
            assert counts.data.tolist() == [1, 1]


def test_mixed_cuda_arguments_still_reject_cpu_outputs():
    with cp.cuda.using_allocator(cp.cuda.malloc_managed):
        polygons = _polygons()
    grid = _assign._grid_args(polygons, 0)
    xy = cp.empty((0, 2), cp.float32)
    with pytest.raises(TypeError, match="incompatible function arguments"):
        _core.assign_points(xy, *grid, np.empty(0, np.int32))


@pytest.mark.usefixtures("managed")
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("case", ["outside", "empty partition", "no gene"])
def test_managed_memory_takes_results_without_entries(tmp_path, case, categorical):
    table = _table(400)
    if case == "outside":
        table[["x", "y"]] += 1000
    elif case == "no gene":
        table["feature_name"] = pd.array([None] * len(table), dtype="string")
    if categorical:
        table["feature_name"] = table["feature_name"].astype("category")
    for i in range(2):
        part = table.iloc[200 * i : 200 * (i + 1)]
        part.to_parquet(tmp_path / f"part.{i}.parquet")
    points = dd.read_parquet(tmp_path)
    if case == "empty partition":
        table["qv"] = np.where(np.arange(400) < 200, 0, 30).astype("f4")
        points = dd.from_pandas(table, npartitions=2)
        points = points[points.qv >= 20]
        table = table.iloc[200:]
    polygons = _polygons()
    inside = int((_labels(table) >= 0).sum())
    counted = inside if case == "empty partition" else 0
    sources = [points]
    if case != "empty partition" and not categorical:
        sources.append(ds.dataset(tmp_path, format="parquet"))
    for source in sources:
        csr = cs.tl.aggregate_to_cells(source, polygons)
        assert csr.data.sum() == counted
        assert csr.indptr[-1] == csr.nnz == len(csr.data)
    tx = transcripts_from_spatialdata({"t": points}, "t")
    _assert_transcripts(tx, table)


@pytest.mark.usefixtures("managed")
def test_managed_memory_takes_empty_device_batches():
    polygons = _polygons()
    none = cp.empty((0, 2), cp.float32), cp.empty(0, cp.int32)
    some = cp.asarray([[5, 5], [25, 25]], cp.float32), cp.asarray([1, 0], cp.int32)
    assert cs.tl.assign_points(none[0], polygons).shape == (0,)
    assert cs.tl.overlap_pairs(none[0], polygons).shape == (0, 2)
    for batches in ([none], [none, none]):
        csr = cs.tl.aggregate_to_cells(batches, polygons, 2)
        assert csr.indptr.tolist() == [0, 0, 0] and csr.nnz == 0
    for batches in ([none, some], [some, none], [none, some, none]):
        csr = cs.tl.aggregate_to_cells(batches, polygons, 2)
        assert csr.indptr.tolist() == [0, 1, 2]
        assert csr.indices.tolist() == [1, 0] and csr.data.tolist() == [1, 1]


@pytest.mark.parametrize("call", ["assign", "pairs", "aggregate"])
def test_a_full_device_without_a_pool_finishes_in_host_memory(monkeypatch, call):
    table = _table(20_000)
    xy = cp.asarray(table[["x", "y"]].to_numpy(), order="C")
    genes = cp.zeros(len(xy), cp.int32)
    polygons = _polygons()
    polygons.ensure_index()
    expected = _labels(table)
    failed = []

    def allocate(size):
        # CuPy without a pool reports a full device in a RuntimeError.
        if size > 32_000:
            failed.append(size)
            raise cp.cuda.runtime.CUDARuntimeError(2)
        return cp.cuda.Memory(size)

    def pointer(size):
        return cp.cuda.MemoryPointer(allocate(size), 0)

    monkeypatch.setattr(_assign, "_ASSIGN_WORK_BYTES", 1 << 16)
    with cp.cuda.using_allocator(pointer):
        if call == "assign":
            result = cs.tl.assign_points(xy, polygons)
            assert isinstance(result, np.ndarray)
            np.testing.assert_array_equal(result, expected)
        elif call == "pairs":
            result = cs.tl.overlap_pairs(xy, polygons)
            assert isinstance(result, np.ndarray)
            np.testing.assert_array_equal(result[:, 0], np.flatnonzero(expected >= 0))
        else:
            result = cs.tl.aggregate_to_cells([(xy, genes)], polygons, 1)
            assert isinstance(result.data, np.ndarray)
            assert result.data.tolist() == np.bincount(expected[expected >= 0]).tolist()
    assert failed
