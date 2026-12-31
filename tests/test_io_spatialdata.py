# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
sd = pytest.importorskip("spatialdata")
shapely = pytest.importorskip("shapely")

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from shapely.geometry import Polygon

import cuspa as cs
from cuspa.io._points import _parquet_source, _row_groups, host_points
from cuspa.io._spatialdata import _transcript_source


def _square_geom(cx: float, cy: float, r: float) -> Polygon:
    return Polygon(
        [
            (cx - r, cy - r),
            (cx + r, cy - r),
            (cx + r, cy + r),
            (cx - r, cy + r),
            (cx - r, cy - r),
        ]
    )


def _tiny_sdata():
    cells = gpd.GeoDataFrame(
        {"cell_id": [0, 1]},
        geometry=[_square_geom(0, 0, 1.0), _square_geom(10, 10, 1.0)],
    )
    shapes = sd.models.ShapesModel.parse(cells)

    tx = pd.DataFrame(
        {
            "x": [0.0, 0.5, -0.2, 10.0, 9.9, 100.0],  # last is unassigned
            "y": [0.0, 0.5, 0.3, 10.0, 9.8, 100.0],
            "feature_name": [
                "GENE_A",
                "GENE_A",
                "GENE_B",
                "GENE_C",
                "GENE_A",
                "GENE_Z",
            ],
        }
    )
    points = sd.models.PointsModel.parse(
        dd.from_pandas(tx, npartitions=1), coordinates={"x": "x", "y": "y"}
    )

    return sd.SpatialData(shapes={"cells": shapes}, points={"transcripts": points})


def test_live_parquet_coordinates_follow_frame_order_and_edits(tmp_path):
    for i in (1, 2, 10):
        part = pd.DataFrame({"x": [i + 1e-9, -1.0], "y": [0.0, i]})
        if i == 1:
            part = part.astype("float32")
        part.to_parquet(tmp_path / f"part.{i}.parquet", row_group_size=1)
    points = dd.read_parquet(tmp_path)
    filtered = dd.read_parquet(tmp_path, filters=[("x", ">", 0)])
    split = dd.read_parquet(tmp_path, split_row_groups=True).partitions[1::2]
    edited = points[points.x > 0].assign(y=lambda df: df.x + 4)
    for frame in (points, filtered, split, edited):
        blocks = list(host_points(frame, rows=1, dtype=np.float64))
        assert all(len(block) == 1 for block in blocks)
        expected = frame.compute()[["x", "y"]]
        np.testing.assert_array_equal(np.concatenate(blocks), expected)


def test_pointsmodel_parquet_aliases_and_row_groups(tmp_path):
    path = tmp_path / "transcripts.parquet"
    axes = {"x": "x_location", "y": "y_location"}
    genes = ["b", None, "c", "b", "a", "b", "c"]
    y = np.arange(len(genes), dtype=np.float32)
    data = pd.DataFrame(
        {
            "y_location": y,
            "x_location": y[::-1],
            "gene": pd.array(genes, dtype="string"),
        }
    )
    data.to_parquet(path, row_group_size=2)
    raw = dd.read_parquet(path, split_row_groups=2)
    points = sd.models.PointsModel.parse(raw, coordinates=axes, sort=False)
    src = _parquet_source(points, dictionary="gene")
    assert src.aliases == axes
    plan = _row_groups(points, "gene")
    for _ in range(2):
        rows = pa.concat_tables([plan.read(i) for i in range(len(plan.pieces))])
        np.testing.assert_array_equal(rows["x"], y[::-1])
        np.testing.assert_array_equal(rows["y"], y)
        assert rows["gene"].to_pylist() == genes

    for edit in ({"x": points.x + 1}, {"gene": raw.gene.str.upper()}):
        edited = points.assign(**edit)
        assert _parquet_source(edited, dictionary="gene") is None
        assert _row_groups(edited, "gene") is None
    xy = dd.read_parquet(path, columns=list(axes.values()))
    coords = sd.models.PointsModel.parse(xy, coordinates=axes, sort=False)
    assert _parquet_source(coords) is not None
    assert _row_groups(coords) is not None


def _check_transcript_batches(points, expected):
    genes = expected.gene.astype("category").cat
    batches, names = _transcript_source(points, "gene", np.float64)
    assert names == list(genes.categories)
    for _ in range(2):  # The source must be replayable.
        xy, ids = zip(*batches(), strict=True)
        np.testing.assert_array_equal(np.concatenate(ids), genes.codes)
        np.testing.assert_array_equal(np.concatenate(xy), expected[["x", "y"]])


@pytest.mark.parametrize("all_missing", [False, True])
def test_live_parquet_transcripts_preserve_gene_codes_and_edits(tmp_path, all_missing):
    for i, genes in [(1, ["z", None]), (2, ["a", "z"]), (10, ["b", "a"])]:
        frame = pd.DataFrame({"x": [float(i), -2.0], "y": [0.0, 1.0]})
        frame["gene"] = pd.array([None, None] if all_missing else genes, dtype="string")
        frame.to_parquet(tmp_path / f"part.{i}.parquet", row_group_size=1)
    points = dd.read_parquet(tmp_path)
    edited = points[points.x > 0].assign(gene=lambda df: df.gene.fillna("missing"))
    for source in (points, edited):
        _check_transcript_batches(source, source.compute())


def test_arrow_vocabulary_contains_only_observed_values():
    # The same dictionary gains an observed gene only in a later batch.
    dictionary = pa.array(["b", "a", "unused"])
    indices = [[0] * 128 + [None], [1, 0], [1]]
    batches = []
    for codes in indices:
        genes = pa.DictionaryArray.from_arrays(pa.array(codes, pa.int32()), dictionary)
        xy = pa.array(np.zeros(len(codes), np.float32))
        batches.append(pa.record_batch([xy, xy, genes], names=["x", "y", "gene"]))

    source, names = _transcript_source(
        ds.dataset(pa.Table.from_batches(batches)), "gene", np.float32
    )
    assert names == ["a", "b"]
    for _ in range(2):
        np.testing.assert_array_equal(
            np.concatenate([ids for _, ids in source()]), [1] * 128 + [-1, 0, 1, 0]
        )


def test_from_spatialdata_polygons_roundtrip():
    sdata = _tiny_sdata()
    polys = cs.io.from_spatialdata(sdata, "cells")

    assert polys.num_polygons == 2
    assert polys.num_rings == 2
    assert polys.num_points == 10

    aabbs = cp.asnumpy(polys.ensure_aabbs())
    assert np.allclose(aabbs, [[-1, -1, 1, 1], [9, 9, 11, 11]])


@pytest.mark.parametrize("categorical", [False, True])
def test_transcript_partitions_share_eager_gene_codes(categorical):
    genes = pd.Series(["z", None, "a"], dtype="string")
    if categorical:
        genes = genes.astype(pd.CategoricalDtype(["z", "unused", "a"]))
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6], "gene": genes})
    points = dd.from_pandas(frame, npartitions=3)
    if categorical:
        points = points.assign(gene=points.gene.cat.as_unknown())
    _check_transcript_batches(points, frame)


def test_transcripts_from_spatialdata_categorical_gene_ids():
    sdata = _tiny_sdata()
    tx = cs.io.transcripts_from_spatialdata(sdata, "transcripts")

    assert tx.xy.shape == (6, 2)
    assert tx.gene_ids is not None
    assert tx.gene_names == ["GENE_A", "GENE_B", "GENE_C", "GENE_Z"]

    gene_ids_host = cp.asnumpy(tx.gene_ids).tolist()
    decoded = [tx.gene_names[i] for i in gene_ids_host]
    assert decoded == ["GENE_A", "GENE_A", "GENE_B", "GENE_C", "GENE_A", "GENE_Z"]


def test_spatialdata_end_to_end_aggregate():
    sdata = _tiny_sdata()
    polys = cs.io.from_spatialdata(sdata, "cells")
    tx = cs.io.transcripts_from_spatialdata(sdata, "transcripts")

    csr = cs.tl.aggregate_to_cells(
        [(tx.xy, tx.gene_ids)], polys, num_genes=len(tx.gene_names)
    )
    streamed = cs.tl.aggregate_to_cells(sdata.points["transcripts"], polys)
    assert streamed.gene_names == tx.gene_names
    for field in ("indptr", "indices", "data"):
        cp.testing.assert_array_equal(getattr(streamed, field), getattr(csr, field))

    # Cell 0 contains 3 transcripts: 2× GENE_A (gene 0), 1× GENE_B (gene 1)
    # Cell 1 contains 2 transcripts: 1× GENE_C (gene 2), 1× GENE_A (gene 0)
    # Last transcript (GENE_Z at 100,100) is unassigned and should be dropped.
    dense = cp.asnumpy(csr.to_cupy_csr().toarray())
    expected = np.array(
        [
            [2, 1, 0, 0],  # cell 0
            [1, 0, 1, 0],  # cell 1
        ],
        dtype=np.float32,
    )
    assert np.array_equal(dense, expected)


def test_from_spatialdata_accepts_multipolygon():
    from shapely.geometry import MultiPolygon

    gdf = gpd.GeoDataFrame(
        {"id": [0]},
        geometry=[MultiPolygon([_square_geom(0, 0, 1), _square_geom(5, 5, 1)])],
    )
    shapes = sd.models.ShapesModel.parse(gdf)
    sdata = sd.SpatialData(shapes={"cells": shapes})
    polys = cs.io.from_spatialdata(sdata, "cells")

    assert polys.num_polygons == 1
    assert polys.num_rings == 2
    points = cp.asarray([[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]], dtype=cp.float32)
    ids = cs.tl.assign_points(points, polys)
    assert ids.tolist() == [0, 0, -1]


def test_transcripts_from_spatialdata_missing_gene_column_raises(tmp_path):
    df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0], "gene": ["A", "B"]})
    # SpatialData PointsModel without feature_key (defaults to "feature_name").
    sdata = sd.SpatialData(points={"tx": sd.models.PointsModel.parse(df)})
    with pytest.raises(ValueError, match=r"feature_name.*available columns.*gene"):
        cs.io.transcripts_from_spatialdata(sdata, "tx")

    # Eager pandas frame and explicit typo.
    with pytest.raises(ValueError, match=r"typo.*available columns.*gene"):
        cs.io.transcripts_from_spatialdata({"tx": df}, "tx", gene_column="typo")

    # Parquet-backed Dask frame raises before reading.
    path = tmp_path / "tx.parquet"
    df.to_parquet(path)
    ddf = dd.read_parquet(path)
    with pytest.raises(ValueError, match=r"feature_name.*available columns.*gene"):
        cs.io.transcripts_from_spatialdata({"tx": ddf}, "tx")

    # Passing gene_column=None explicitly skips gene labels without warning.
    for frame in (sdata["tx"], df, ddf):
        tx = cs.io.transcripts_from_spatialdata({"tx": frame}, "tx", gene_column=None)
        assert tx.xy.shape == (2, 2)
        assert tx.gene_ids is None
        assert tx.gene_names is None


def test_transcripts_from_spatialdata_uses_feature_key_metadata():
    df = pd.DataFrame(
        {
            "x": [0.0, 0.5],
            "y": [0.0, 0.5],
            "gene": ["A", "B"],
            "feature_name": ["X", "Y"],
        }
    )
    points = sd.models.PointsModel.parse(df, feature_key="gene")
    cells = gpd.GeoDataFrame({"cell_id": [0]}, geometry=[_square_geom(0, 0, 1.0)])
    sdata = sd.SpatialData(
        shapes={"cells": sd.models.ShapesModel.parse(cells)},
        points={"tx": points},
    )

    tx = cs.io.transcripts_from_spatialdata(sdata, "tx")
    assert tx.gene_names == ["A", "B"]

    # Explicit gene_column overrides feature_key metadata.
    explicit = cs.io.transcripts_from_spatialdata(
        sdata, "tx", gene_column="feature_name"
    )
    assert explicit.gene_names == ["X", "Y"]

    # aggregate_to_cells also picks up feature_key by default.
    polys = cs.io.from_spatialdata(sdata, "cells")
    csr = cs.tl.aggregate_to_cells(sdata["tx"], polys)
    assert csr.gene_names == ["A", "B"]
    assert csr.data.tolist() == [1, 1]


@pytest.mark.parametrize("backend", ["pandas", "dask", "parquet"])
def test_transcripts_from_spatialdata_warns_on_missing_gene_labels(tmp_path, backend):
    df = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": [0.0, 1.0, 2.0, 3.0],
            "feature_name": ["A", None, "B", None],
        }
    )
    if backend == "pandas":
        pts = df
    elif backend == "dask":
        pts = dd.from_pandas(df, npartitions=2)
    else:
        path = tmp_path / "missing.parquet"
        df.to_parquet(path, row_group_size=2)
        pts = dd.read_parquet(path)

    with pytest.warns(UserWarning, match=r"2 transcripts with missing gene labels"):
        tx = cs.io.transcripts_from_spatialdata({"tx": pts}, "tx")
    assert tx.gene_names == ["A", "B"]
    assert tx.gene_ids.get().tolist() == [0, -1, 1, -1]

    # Clean data emits no warning.
    clean = df.dropna().reset_index(drop=True)
    clean_pts = (
        clean
        if backend == "pandas"
        else dd.from_pandas(clean, npartitions=2)
        if backend == "dask"
        else (
            clean.to_parquet(tmp_path / "clean.parquet"),
            dd.read_parquet(tmp_path / "clean.parquet"),
        )[1]
    )
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        cs.io.transcripts_from_spatialdata({"tx": clean_pts}, "tx")
    assert not [w for w in caught if "missing gene" in str(w.message)]
