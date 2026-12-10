# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
gpd = pytest.importorskip("geopandas")
pa = pytest.importorskip("pyarrow")

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon

import cuspa as cs


def test_batches_dataset_and_scanner_read_projected_xy_in_order():
    import pyarrow.dataset as ds

    table = pa.table({"y_location": [1, 2, 3], "x_location": [0, 7, 3]})
    points = ds.dataset(table).filter(ds.field("x_location") < 5)
    polys = cs.io.from_geopandas(
        gpd.GeoDataFrame(geometry=[Polygon([(-1, 0), (1, 0), (1, 2), (-1, 2)])])
    )
    for source in (points.to_batches(), points, points.scanner()):
        np.testing.assert_array_equal(cs.tl.assign_points(source, polys), [0, -1])


@pytest.mark.parametrize("fmt", ["parquet", "ipc"])
def test_file_dataset_coordinates_preserve_partitions_and_filters(tmp_path, fmt):
    import pyarrow.dataset as ds

    from cuspa.io._points import host_points

    table = pa.table({"x": [2.0, None, 3.0, 1.0, 4.0], "y": [9, 7, 8, 5, 6]})
    ds.write_dataset(
        table, tmp_path, format=fmt, partitioning=["y"], partitioning_flavor="hive"
    )
    dataset = ds.dataset(tmp_path, format=fmt, partitioning="hive")
    for source in (dataset, dataset.filter(ds.field("y") > 6)):
        expected = source.to_table(columns=["x", "y"]).to_pandas().to_numpy()
        got = list(host_points(source, rows=2, dtype=np.float64))
        np.testing.assert_array_equal(np.concatenate(got), expected)


def test_arrow_dataset_fallback_transcript_source_handles_filters_schemas_and_memory(
    tmp_path,
):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from cuspa.io._points import _row_groups
    from cuspa.io._spatialdata import _transcript_source

    genes = pa.array((["B", None, "A"] * 10), pa.large_string())
    x = pa.array(np.arange(len(genes), dtype=np.float32))
    y = pa.array(np.arange(len(genes), dtype=np.float32) * 2)
    table = pa.table({"x_location": x, "y_location": y, "raw_gene": genes})
    pq.write_table(table, tmp_path / "data.parquet", row_group_size=1)
    src = ds.dataset(tmp_path, format="parquet")

    def decode(dataset):
        batches, names = _transcript_source(dataset, "raw_gene", np.float32)
        xy, ids = zip(*batches(), strict=True)
        return (
            np.concatenate(xy, axis=0),
            names,
            [None if i < 0 else names[i] for i in np.concatenate(ids)],
        )

    xy_all, names_all, decoded_all = decode(src)
    assert names_all == ["A", "B"]
    assert decoded_all == genes.to_pylist()
    np.testing.assert_array_equal(xy_all[:, 0], x.to_numpy())

    filtered = src.filter(ds.field("raw_gene") == "B")
    _, names_b, decoded_b = decode(filtered)
    assert names_b == ["B"]
    assert decoded_b == ["B"] * 10

    # A changed logical schema and a custom format fall back cleanly.
    custom = ds.ParquetFileFormat(
        default_fragment_scan_options=ds.ParquetFragmentScanOptions(pre_buffer=False)
    )
    for other in (
        src.replace_schema(src.schema.append(pa.field("missing", pa.int8()))),
        ds.dataset(tmp_path, format=custom),
    ):
        assert _row_groups(other, "raw_gene") is None
        _, names_o, decoded_o = decode(other)
        assert names_o == ["A", "B"]
        assert decoded_o == genes.to_pylist()

    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    fmt = ds.ParquetFileFormat()
    frag = fmt.make_fragment(pa.BufferReader(buf.getvalue()))
    memory = ds.FileSystemDataset([frag], frag.physical_schema, fmt)
    assert _row_groups(memory, "raw_gene") is None
    _, names_m, decoded_m = decode(memory)
    assert names_m == ["A", "B"]
    assert decoded_m == genes.to_pylist()


def test_from_geopandas_polygon_with_hole():
    gdf = gpd.GeoDataFrame(
        geometry=[
            Polygon(
                [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)],
                holes=[[(1, 1), (1, 2), (2, 2), (1, 1)]],
            )
        ]
    )

    polys = cs.io.from_geopandas(gdf)
    assert polys.num_polygons == 1
    assert polys.num_rings == 2

    points = cp.asarray([[0.5, 0.5], [1.25, 1.25], [5.0, 5.0]], dtype=cp.float32)
    ids = cs.tl.assign_points(points, polys)
    assert ids.tolist() == [0, -1, -1]


def test_from_geopandas_multipolygon_keeps_one_row_per_geometry():
    gdf = gpd.GeoDataFrame(
        geometry=[
            MultiPolygon(
                [
                    Polygon([(0, 0), (2, 0), (2, 2), (0, 0)]),
                    Polygon([(10, 10), (12, 10), (12, 12), (10, 10)]),
                ]
            )
        ]
    )

    polys = cs.io.from_geopandas(gdf)
    assert polys.num_polygons == 1
    assert polys.num_rings == 2

    points = cp.asarray([[0.5, 0.25], [10.5, 10.25], [5.0, 5.0]], dtype=cp.float32)
    ids = cs.tl.assign_points(points, polys)
    assert ids.tolist() == [0, 0, -1]


def test_from_geoarrow_accepts_geodataframe_arrow_table():
    gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]),
            Polygon([(10, 10), (11, 10), (11, 11), (10, 10)]),
        ],
    )
    table = pa.table(
        gdf.to_arrow(geometry_encoding="geoarrow", interleaved=True, include_z=False)
    )

    polys = cs.io.from_geoarrow(table)
    assert polys.num_polygons == 2
    assert polys.num_rings == 2
    assert polys.num_points == 8

    aabbs = cp.asnumpy(polys.ensure_aabbs())
    assert np.allclose(aabbs, [[0, 0, 1, 1], [10, 10, 11, 11]])


def test_from_geoarrow_accepts_geoseries_arrow_array():
    geos = gpd.GeoSeries([Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])])
    array = pa.array(
        geos.to_arrow(geometry_encoding="geoarrow", interleaved=False, include_z=False)
    )

    polys = cs.io.from_geoarrow(array)
    assert polys.num_polygons == 1
    assert polys.num_rings == 1
    assert polys.num_points == 4


def test_from_geoarrow_normalizes_sliced_array_offsets():
    geos = gpd.GeoSeries(
        [
            Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]),
            Polygon([(10, 10), (11, 10), (11, 11), (10, 10)]),
        ]
    )
    array = pa.array(
        geos.to_arrow(geometry_encoding="geoarrow", interleaved=True, include_z=False)
    ).slice(1, 1)

    polys = cs.io.from_geoarrow(array)
    assert polys.num_polygons == 1
    assert polys.num_rings == 1
    assert cp.asnumpy(polys.ensure_aabbs()).tolist() == [[10.0, 10.0, 11.0, 11.0]]


def test_from_geoarrow_rejects_wkb_encoding():
    gdf = gpd.GeoDataFrame(geometry=[Point(0, 0)])
    table = pa.table(gdf.to_arrow())
    with pytest.raises(TypeError, match="GeoArrow WKB"):
        cs.io.from_geoarrow(table)
