# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gene labels of points frames that are read partition by partition."""

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
dd = pytest.importorskip("dask.dataframe")

import numpy as np
import pandas as pd

import cuspa as cs
from cuspa.io import _points
from cuspa.io._spatialdata import (
    _check_labels,
    _PartitionBatches,
    _transcript_source,
)


def _cells():
    # Squares of side 2 around (0, 0) and (10, 10).
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], np.float32)
    xy = np.concatenate([corners, corners + 10])
    offsets = cp.arange(3, dtype=cp.int32)
    return cs.Polygons(offsets, 5 * offsets, cp.asarray(xy))


@pytest.mark.parametrize("layout", ["added", "files"])
def test_values_outside_the_declared_categories_are_not_dropped(tmp_path, layout):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rng = np.random.default_rng(3)
    x, y = rng.uniform(-1, 11, (2, 900))
    genes = np.array([f"g{i % 6}" for i in range(900)])
    if layout == "added":
        # Dask lists only the category added to a dictionary column whose
        # own categories it does not know, and calls the list complete.
        gene = pa.array(genes).dictionary_encode()
        pq.write_table(pa.table({"x": x, "y": y, "gene": gene}), tmp_path / "points")
        frame = dd.read_parquet(tmp_path / "points")
        frame = frame.assign(gene=frame["gene"].cat.add_categories(["control"]))
    else:
        # Dask takes the categories of the first file for those of every file.
        paths = []
        for part in range(3):
            rows = slice(300 * part, 300 * (part + 1))
            names = pd.Categorical(np.char.add(genes[rows], str(part)))
            piece = pd.DataFrame({"x": x[rows], "y": y[rows], "gene": names})
            paths.append(tmp_path / f"part-{part}.parquet")
            piece.to_parquet(paths[-1])
        frame = dd.from_map(pd.read_parquet, paths)
    assert frame["gene"].cat.known
    declared = set(frame["gene"].dtype.categories)
    assert declared and not set(frame["gene"].compute().dropna()) <= declared
    polys = _cells()
    with pytest.raises(ValueError, match="outside the categories"):
        cs.tl.aggregate_to_cells(frame, polys, gene_column="gene")
    with pytest.raises(ValueError, match="outside the categories"):
        cs.io.transcripts_from_spatialdata(
            {"points": frame}, "points", gene_column="gene"
        )
    # The remedy the message names reads the categories from the partitions.
    frame = frame.assign(gene=frame["gene"].cat.as_unknown())
    counts = cs.tl.aggregate_to_cells(frame, polys, gene_column="gene")
    expected = cs.tl.aggregate_to_cells(frame.compute(), polys, gene_column="gene")
    assert counts.gene_names == expected.gene_names and counts.nnz > 6
    for field in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(counts, field), getattr(expected, field))


def test_nulls_do_not_hide_values_outside_the_declared_categories(monkeypatch):
    import weakref

    import dask

    first = pd.DataFrame(
        {"x": [1.0, 2.0], "y": [1.0, 2.0], "gene": pd.Categorical(["z", None])}
    )
    second = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [1.0, 2.0, 3.0],
            "gene": pd.Categorical([None, None, "q"]),
        }
    )
    # Dask takes the categories of the first partition for those of the frame.
    frame = dd.from_map(lambda part: part, [first, second, first])
    assert frame["gene"].cat.known and list(frame["gene"].dtype.categories) == ["z"]
    packed = []

    def pack(self, part, pack=_PartitionBatches.__call__):
        batches = pack(self, part)
        packed.extend(
            weakref.ref(batch[0]) for batch in batches if type(batch) is tuple
        )
        return batches

    monkeypatch.setattr(_PartitionBatches, "__call__", pack)
    blocks, names = _transcript_source(frame, "gene", np.float64)
    assert names == ["z"]
    # Computed on this thread: a thread of a pool may hold its last result a
    # moment longer.
    with dask.config.set(scheduler="synchronous"):
        read = blocks()
        # Rows without a label are no reason to raise, with or without the
        # others. The labels of a partition are read where Dask computes it,
        # with those of the partitions computed with it, and each raises at
        # its own turn.
        np.testing.assert_array_equal(next(read)[1], [0, -1])
        with pytest.raises(ValueError, match="outside the categories") as raised:
            next(read)
    # Whoever keeps the error keeps none of the batches that were packed with
    # it: the one before it is handed over, and the one behind it is let go.
    assert len(packed) == 2 and [batch() for batch in packed] == [None, None]
    assert raised.value.__traceback__ is not None


def test_a_value_outside_the_declared_categories_ends_the_batches_of_its_partition(
    monkeypatch,
):
    import dask

    # More rows than two batches hold, with the value in the second of three.
    size = 1 << 20
    codes = np.zeros(2 * size + 3, np.int8)
    codes[size + 5] = 1
    x = np.arange(len(codes), dtype=np.float32)
    second = pd.DataFrame(
        {"x": x, "y": -x, "gene": pd.Categorical.from_codes(codes, ["z", "q"])}
    )
    first = second.iloc[:2].assign(gene=pd.Categorical(["z", "z"]))
    # Dask takes the categories of the first partition for those of the frame.
    frame = dd.from_map(lambda part: part, [first, second])
    assert frame["gene"].cat.known and list(frame["gene"].dtype.categories) == ["z"]
    packed = []

    def pack(self, part, pack=_PartitionBatches.__call__):
        batches = pack(self, part)
        packed.append([type(batch) for batch in batches])
        return batches

    monkeypatch.setattr(_PartitionBatches, "__call__", pack)
    blocks, names = _transcript_source(frame, "gene", np.float32)
    assert names == ["z"]
    handed = []
    # Computed on this thread, which packs one partition after another.
    with dask.config.set(scheduler="synchronous"):
        with pytest.raises(ValueError, match="outside the categories"):
            for coords, _ in blocks():
                handed.append(coords)
    # The batches before the one with the value are handed over, with the rows
    # of the frame as it computes.
    expected = frame.compute()[["x", "y"]].to_numpy()
    np.testing.assert_array_equal(np.concatenate(handed), expected[: 2 + size])
    # The error stands for its batch and is the last of its partition: a read
    # that ends there packs none of the rows behind it.
    assert [len(batches) for batches in packed] == [1, 2]
    assert packed[1][0] is tuple and issubclass(packed[1][1], ValueError)


@pytest.mark.parametrize("scheduler", ["threads", "synchronous", "processes"])
def test_transcripts_of_a_miscounted_frame_do_not_wait_for_later_labels(
    tmp_path, scheduler
):
    dask = pytest.importorskip("dask")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rng = np.random.default_rng(4)
    names = [f"g{i}" for i in range(6)]
    for part, rows in enumerate((10, 30, 20)):
        # The last file alone holds gene labels.
        codes = rng.integers(0, 6, rows).astype(np.int32)
        codes = pa.array(codes, mask=np.full(rows, part < 2))
        gene = pa.DictionaryArray.from_arrays(codes, pa.array(names))
        x, y = rng.uniform(-1, 11, (2, rows)).astype(np.float32)
        table = pa.table({"x": x, "y": y, "gene": gene})
        pq.write_table(table, tmp_path / f"part-{part}.parquet")

    def stating(frame):
        # Dask lists only the category added to a dictionary column whose
        # own categories it does not know, and calls the list complete.
        frame = frame.assign(gene=frame["gene"].cat.add_categories(["control"]))
        assert frame["gene"].cat.known
        assert list(frame["gene"].dtype.categories) == ["control"]
        return frame

    def load(frame):
        return cs.io.transcripts_from_spatialdata({"p": frame}, "p", gene_column="gene")

    points = dd.read_parquet(tmp_path)
    # Files 1 and 2 count as file 2 alone, so the rows of file 1 pass the
    # count. The frame computed in memory decides from there on, whatever a
    # partition that is computed with file 1 and handed over after it holds:
    # the labels of file 2 are no reason to raise before their turn.
    subset = stating(points.partitions[1:3])
    expected = subset.compute()
    assert (len(subset["x"]), len(expected)) == (20, 50)
    assert expected["gene"].notna().tolist() == [False] * 30 + [True] * 20
    with dask.config.set(scheduler=scheduler, num_workers=2):
        loaded = load(subset)
        np.testing.assert_array_equal(loaded.xy.get(), expected[["x", "y"]].to_numpy())
        assert loaded.gene_names == [*names, "control"]
        labels = np.array([*loaded.gene_names, None], dtype=object)
        genes = expected["gene"].astype(object).where(expected["gene"].notna(), None)
        assert labels[loaded.gene_ids.get()].tolist() == genes.tolist()
        # Labels that are met before the count is passed are the frame's to
        # state, as they are where Dask counts the rows it computes.
        for stated in (stating(points.partitions[2:0:-1]), stating(points)):
            with pytest.raises(ValueError, match="outside the categories"):
                load(stated)


@pytest.mark.parametrize("lazy", [False, True])
def test_nan_in_arrow_backed_float_labels_is_no_label(lazy):
    pa = pytest.importorskip("pyarrow")
    nan = float("nan")
    # pandas counts NaN as a value of an Arrow-backed float column and as a
    # missing one everywhere else. Neither names a gene.
    labels = pd.Series(
        pa.array([3.0, nan, None, 3.0, 1.5, nan]), dtype="double[pyarrow]"
    )
    frame = pd.DataFrame({"x": 0.0, "y": np.arange(6) / 10, "gene": labels})
    plain = frame.assign(gene=np.array([3.0, nan, nan, 3.0, 1.5, nan]))
    source = dd.from_pandas(frame, npartitions=2) if lazy else frame
    blocks, names = _transcript_source(source, "gene", np.float64)
    assert names == ["1.5", "3.0"]
    ids = np.concatenate([codes for _, codes in blocks()])
    np.testing.assert_array_equal(ids, [1, -1, -1, 1, 0, -1])
    counts = cs.tl.aggregate_to_cells(source, _cells(), gene_column="gene")
    expected = cs.tl.aggregate_to_cells(plain, _cells(), gene_column="gene")
    assert counts.gene_names == expected.gene_names == names
    assert counts.data.tolist() == expected.data.tolist() == [1, 2]
    # A label lost beside the NaN rows is still reported.
    read = pd.Categorical(labels)
    assert read.codes.tolist() == [1, 2, -1, 1, 0, 2]
    _check_labels("gene", read, np.array([1, -1, -1, 1, 0, -1]), False)
    with pytest.raises(ValueError, match="'gene' holds labels that an earlier read"):
        _check_labels("gene", read, np.array([1, -1, -1, 1, -1, -1]), False)


@pytest.mark.parametrize("missing", ["a row", "every row", "no row"])
def test_number_labels_are_named_as_the_computed_frame_holds_them(tmp_path, missing):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rng = np.random.default_rng(9)
    gone = {"a row": np.arange(30) == 3, "every row": True, "no row": False}
    for part in range(3):
        # The last file alone has rows without a label, and no label that
        # the files before it lack.
        mask = np.full(30, part == 2) & gone[missing]
        gene = pa.array(rng.integers(0, 4, 30), pa.int64(), mask=mask)
        x, y = rng.uniform(-1, 1, (2, 30)).astype(np.float32) + 10 * (part % 2)
        table = pa.table({"x": x, "y": y, "gene": gene, "file": np.full(30, part)})
        pq.write_table(table, tmp_path / f"part-{part}.parquet")
    points = dd.read_parquet(tmp_path)
    # Dask states the integers of the files. pandas reads those of a file as
    # floats where a row has none, and the computed frame then holds every
    # label as a float.
    last = "int64" if missing == "no row" else "float64"
    kinds = [str(points.get_partition(i).compute()["gene"].dtype) for i in range(3)]
    assert (str(points.dtypes["gene"]), kinds) == ("int64", ["int64", "int64", last])
    names = {"int64": ["0", "1", "2", "3"], "float64": ["0.0", "1.0", "2.0", "3.0"]}
    frames = {
        "files": (points, last),
        "coordinate": (points.assign(x=points.x + 0), last),
        "as computed": (points.map_partitions(lambda part: part.iloc[::-1]), last),
        # A partition without rows is no part of the frame that Dask computes.
        "emptied": (points[points.file < 2], "int64"),
    }

    def load(frame):
        return cs.io.transcripts_from_spatialdata({"p": frame}, "p", gene_column="gene")

    for name, (frame, kind) in frames.items():
        eager = frame.compute()
        assert str(eager["gene"].dtype) == kind, name
        expected = cs.tl.aggregate_to_cells(eager, _cells(), gene_column="gene")
        counts = cs.tl.aggregate_to_cells(frame, _cells(), gene_column="gene")
        assert counts.gene_names == expected.gene_names == names[kind], name
        assert counts.nnz == 8, name
        for field in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(
                getattr(counts, field), getattr(expected, field), name
            )
        loaded, whole = load(frame), load(eager)
        assert loaded.gene_names == whole.gene_names == names[kind], name
        np.testing.assert_array_equal(loaded.gene_ids.get(), whole.gene_ids.get(), name)
        np.testing.assert_array_equal(loaded.xy.get(), whole.xy.get(), name)
    if missing != "a row":
        return
    # A nullable column and an Arrow column hold the numbers that NumPy gives
    # for theirs: beside a partition of floats their integers are floats in
    # the computed frame, whatever the frame states.
    integers, floats = np.array([1, 2, 3, 1]), np.array([1.0, np.nan, 2.0, 3.0])
    for held in ("Int64", "int64[pyarrow]"):
        parts = [
            pd.DataFrame({"x": np.zeros(4, "f4"), "y": np.zeros(4, "f4"), "gene": gene})
            for gene in (pd.array(integers, held), floats, integers)
        ]
        frame = dd.from_map(lambda part: part, parts, meta=parts[0].iloc[:0])
        assert str(frame.dtypes["gene"]) == held
        loaded, whole = load(frame), load(frame.compute())
        assert loaded.gene_names == whole.gene_names == ["1.0", "2.0", "3.0"], held
        np.testing.assert_array_equal(loaded.gene_ids.get(), whole.gene_ids.get(), held)


@pytest.mark.parametrize("kind", ["string", "category"])
def test_frames_that_give_other_labels_on_a_second_read_say_so(kind, monkeypatch):
    loads = []

    def genes(values):
        column = pd.Series(values, dtype="string")
        return column.astype("category") if kind == "category" else column

    def load(part):
        loads.append(part)
        # The second read of a partition holds a label the first did not.
        values = ["a", "b", "a"] if loads.count(part) == 1 else ["a", "c", "a"]
        return pd.DataFrame({"x": [0.0, 0.5, 0.2], "y": 0.0, "gene": genes(values)})

    meta = pd.DataFrame({"x": [0.0], "y": 0.0, "gene": genes(["a"])}).iloc[:0]
    frame = dd.from_map(load, [0, 1], meta=meta)
    if kind == "category":
        frame = frame.assign(gene=frame["gene"].cat.as_unknown())
        assert not frame["gene"].cat.known
    # The labels of a partition are read where Dask computes it, and the first
    # partition that raises ends the read: which others of its group are loaded
    # by then is up to the threads Dask has. Here each partition is alone.
    monkeypatch.setattr(_points, "_PARTITIONS", 1)
    # The frame declares no categories, and has no .cat to make them unknown.
    with pytest.raises(ValueError, match="earlier read") as error:
        cs.tl.aggregate_to_cells(frame, _cells(), gene_column="gene")
    assert "declares" not in str(error.value) and "as_unknown" not in str(error.value)
    # One read of the partitions for the names, and one of the rows as far as
    # the partition that holds another label.
    assert loads == [0, 1, 0]


@pytest.mark.parametrize("edit", ["fillna", "replace"])
def test_frame_edits_keyed_by_column_reach_the_gene_names(tmp_path, edit):
    rng = np.random.default_rng(6)
    x, y = rng.uniform(-1, 11, (2, 900))
    genes = pd.array([f"g{i % 6}" if i % 9 else None for i in range(900)], "string")
    pd.DataFrame({"x": x, "y": y, "gene": genes}).to_parquet(
        tmp_path / "points.parquet", row_group_size=300
    )
    frame = dd.read_parquet(tmp_path / "points.parquet", split_row_groups=True)
    if edit == "fillna":
        edited, new = frame.fillna({"gene": "missing"}), "missing"
    else:
        edited, new = frame.replace({"gene": {"g0": "renamed"}}), "renamed"
    eager = edited.compute()
    assert (eager["gene"] == new).sum() > 50
    # The files do not hold the edit, so Dask computes the partitions. It
    # moves the selection of a series below an edit keyed by column, where
    # the edit no longer applies: the names are read as a frame, as the rows.
    counts = cs.tl.aggregate_to_cells(edited, _cells(), gene_column="gene")
    expected = cs.tl.aggregate_to_cells(eager, _cells(), gene_column="gene")
    assert new in counts.gene_names and counts.gene_names == expected.gene_names
    for field in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(counts, field), getattr(expected, field))
    assert counts.nnz > 6
    loaded = cs.io.transcripts_from_spatialdata({"p": edited}, "p", gene_column="gene")
    assert loaded.gene_names == counts.gene_names
    names = np.array([*loaded.gene_names, None], dtype=object)[loaded.gene_ids.get()]
    assert (
        names.tolist() == eager["gene"].to_numpy(dtype=object, na_value=None).tolist()
    )


@pytest.mark.parametrize(
    "entries", [["A", "B", "A"], [None, "B", "C"]], ids=["repeated", "null"]
)
@pytest.mark.parametrize("nulls", [False, True])
def test_arrow_dictionaries_that_pandas_refuses_are_read_by_value(entries, nulls):
    pa = pytest.importorskip("pyarrow")
    # Dask names a frame by the codes of an Arrow dictionary, not its entries,
    # and gives frames of one name one answer. Each case has its own rows.
    rng = np.random.default_rng(5 + entries.count(None))
    x, y = rng.uniform(-1, 11, (2, 600))
    mask = nulls & (np.arange(600) % 7 == 0)
    codes = pa.array(np.arange(600) % 3, pa.int32(), mask=mask)
    array = pa.DictionaryArray.from_arrays(codes, pa.array(entries, pa.string()))
    gene = pd.Series(array, dtype=pd.ArrowDtype(array.type))
    # pandas takes the codes of the dictionary for its own.
    with pytest.raises(ValueError):
        pd.Categorical(gene)
    frame = pd.DataFrame({"x": x, "y": y, "gene": gene})
    plain = frame.assign(gene=pd.array(array.to_pylist(), dtype=object))
    polys = _cells()
    for points in (frame, dd.from_pandas(frame, npartitions=3)):
        counts = cs.tl.aggregate_to_cells(points, polys, gene_column="gene")
        expected = cs.tl.aggregate_to_cells(plain, polys, gene_column="gene")
        assert counts.gene_names == expected.gene_names == sorted(set(entries) - {None})
        assert counts.nnz == 2 * len(counts.gene_names)
        for field in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(
                getattr(counts, field), getattr(expected, field)
            )


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("kind", ["category", "text"])
def test_partitions_of_more_rows_than_a_batch_are_handed_over_in_order(kind, lazy):
    import weakref

    import dask

    pa = pytest.importorskip("pyarrow")
    # More rows than a batch holds: two batches and a short one of a partition.
    sizes = [1 << 20, 1 << 20, 3]
    rows = sum(sizes)
    names = [f"g{i}" for i in range(5)]
    codes = (np.arange(rows) * 7 % 5).astype(np.int8)
    if kind == "category":
        genes = pd.Categorical.from_codes(codes, names)
    else:
        text = pa.DictionaryArray.from_arrays(pa.array(codes), pa.array(names))
        genes = pd.Series(text.cast(pa.string()), dtype=pd.ArrowDtype(pa.string()))
    x = np.arange(rows, dtype=np.float64)
    frame = pd.DataFrame({"x": x, "y": -x, "gene": genes})
    source = dd.from_pandas(frame, npartitions=1) if lazy else frame
    blocks, listed = _transcript_source(source, "gene", np.float64)
    assert listed == names
    handed, start = [], 0
    # Computed on this thread: a thread of a pool may hold its last result a
    # moment longer.
    with dask.config.set(scheduler="synchronous"):
        for coords, labels in blocks():
            stop = start + len(coords)
            # Every row once, in the order of the frame, with its own label.
            np.testing.assert_array_equal(coords[:, 0], x[start:stop])
            np.testing.assert_array_equal(coords[:, 1], -x[start:stop])
            np.testing.assert_array_equal(labels, codes[start:stop])
            handed.append((len(coords), weakref.ref(coords)))
            start = stop
            del coords, labels
            # The reader keeps no batch that it has handed over.
            assert all(batch() is None for _, batch in handed)
    assert [size for size, _ in handed] == sizes


def test_labels_of_a_frame_dask_cannot_count_are_those_of_the_computed_frame(
    tmp_path,
):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rng = np.random.default_rng(8)
    names = [f"g{i}" for i in range(6)]
    for part in range(3):
        codes = pa.array(rng.integers(0, 6, 40).astype(np.int32))
        gene = pa.DictionaryArray.from_arrays(codes, pa.array(names))
        x, y = rng.uniform(-1, 11, (2, 40)).astype(np.float32)
        table = pa.table({"x": x, "y": y, "gene": gene, "depth": np.arange(40)})
        pq.write_table(table, tmp_path / f"part-{part}.parquet")
    points = dd.read_parquet(tmp_path)

    def stating(frame):
        # Dask lists only the category added to a dictionary column whose own
        # categories it does not know, and calls the list complete.
        frame = frame.assign(gene=frame["gene"].cat.add_categories(["control"]))
        assert list(frame["gene"].dtype.categories) == ["control"]
        return frame

    def load(frame):
        return cs.io.transcripts_from_spatialdata({"p": frame}, "p", gene_column="gene")

    # Where Dask counts the rows, labels that are none of the stated
    # categories are the frame's to answer for.
    stated = stating(points)
    counted = stated[stated.x + 0 > 2].rename(columns={"depth": "z"})
    eager = counted.compute()
    assert len(counted["x"]) == len(eager) > 60
    with pytest.raises(ValueError, match="outside the categories"):
        load(counted)
    # Dask cannot count the same rows where a column is renamed before a
    # filter that does not test it. The frame computed in memory says what
    # the categories of such a frame are, as it does of every frame that Dask
    # does not count as it computes it: it lists the names of the files beside
    # the one that was added.
    renamed = points.rename(columns={"depth": "z"})
    uncounted = stating(renamed[renamed.x + 0 > 2])
    with pytest.raises(AssertionError, match="Mismatched divisions"):
        len(uncounted["x"])
    loaded = load(uncounted)
    np.testing.assert_array_equal(loaded.xy.get(), eager[["x", "y"]].to_numpy())
    assert loaded.gene_names == [*names, "control"]
    labels = np.array(loaded.gene_names, dtype=object)[loaded.gene_ids.get()]
    assert labels.tolist() == eager["gene"].astype(object).tolist()
    # The counts read no row count, and raise for either frame.
    for frame in (counted, uncounted):
        with pytest.raises(ValueError, match="outside the categories"):
            cs.tl.aggregate_to_cells(frame, _cells(), gene_column="gene")
