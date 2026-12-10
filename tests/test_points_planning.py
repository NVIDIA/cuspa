# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Parquet row-group planning and fallback readers."""

from __future__ import annotations

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from cuspa.io import _points
from cuspa.io._points import _row_groups, host_points
from cuspa.io._spatialdata import _transcript_source


def _write_points(
    directory, *, coord_dtype="float32", quality_col="qv", with_flag=True
):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 60
    data = {
        "x": rng.uniform(0.0, 100.0, n).astype(coord_dtype),
        "y": rng.uniform(0.0, 100.0, n).astype(coord_dtype),
        quality_col: np.where(np.arange(n) % 3 == 0, 15.0, 25.0).astype("float32"),
        "feature_name": pa.array(
            [
                None if i % 7 == 0 else ("NegControl_1" if i % 5 == 0 else f"G{i % 4}")
                for i in range(n)
            ],
            type=pa.string(),
        ),
    }
    if with_flag:
        data["is_gene"] = np.arange(n) % 2 == 0
    table = pa.table(data)
    for part, (start, stop) in enumerate([(0, 30), (30, 60)]):
        pq.write_table(
            table.slice(start, stop - start),
            directory / f"part-{part}.parquet",
            row_group_size=15,
        )
    return directory


def _read_plan(plan):
    tables = [plan.read(i) for i in range(len(plan.pieces))]
    if not tables:
        return np.empty((0, 2), dtype=plan.dtype), []
    xy = np.concatenate([np.column_stack((t["x"], t["y"])) for t in tables], axis=0)
    genes = [g for t in tables for g in t["gene"].to_pylist()] if plan.gene else None
    return xy, genes


def _assert_plan_matches_frame(frame, gene_column="feature_name"):
    plan = _row_groups(frame, gene_column)
    assert plan is not None
    xy, genes = _read_plan(plan)
    expected = frame.compute()
    np.testing.assert_array_equal(xy[:, 0], expected["x"].to_numpy())
    np.testing.assert_array_equal(xy[:, 1], expected["y"].to_numpy())
    if gene_column is not None:
        exp_genes = [None if pd.isna(v) else str(v) for v in expected[gene_column]]
        assert genes == exp_genes


def test_atera_benchmark_fast_paths_plan_row_groups(tmp_path):
    ffpe_dir = _write_points(tmp_path / "ffpe", quality_col="qv", with_flag=True)
    ff_dir = _write_points(
        tmp_path / "ff", quality_col="quality_score", with_flag=False
    )

    with dask.config.set(scheduler="synchronous"):
        ffpe = dd.read_parquet(ffpe_dir, split_row_groups=True)
        ff = dd.read_parquet(ff_dir, split_row_groups=True)

        # Raw, filtered (FFPE & breast FF), scaled, prefix, isin, equality
        for frame in (
            ffpe,
            ffpe[(ffpe["qv"] >= 20) & ffpe["is_gene"]],
            ff,
            ff[ff["quality_score"] >= 20],
            ffpe.assign(x=ffpe["x"] * 0.2125, y=ffpe["y"] * 0.2125),
            ffpe[ffpe["feature_name"].str.startswith("NegControl")],
            ffpe[~ffpe["feature_name"].str.startswith("NegControl")],
            ffpe[ffpe["feature_name"].isin(["G0", "G2"])],
            ffpe[~ffpe["feature_name"].isin(["G0", "G2"])],
            ffpe[ffpe["feature_name"] == "G1"],
            ffpe[ffpe["feature_name"] != "G1"],
        ):
            _assert_plan_matches_frame(frame, "feature_name")
            _assert_plan_matches_frame(frame, None)

        # Arrow dataset fast paths (raw, filtered FFPE, filtered FF, prefix cast)
        ffpe_ds = ds.dataset(ffpe_dir, format="parquet")
        ff_ds = ds.dataset(ff_dir, format="parquet")
        for dataset in (
            ffpe_ds,
            ffpe_ds.filter((ds.field("qv") >= 20) & ds.field("is_gene")),
            ffpe_ds.filter(
                ~pc.starts_with(ds.field("feature_name").cast("string"), "NegControl")
            ),
            ff_ds,
            ff_ds.filter(ds.field("quality_score") >= 20),
        ):
            plan = _row_groups(dataset, "feature_name")
            assert plan is not None
            xy, genes = _read_plan(plan)
            expected = dataset.to_table()
            np.testing.assert_array_equal(xy[:, 0], expected["x"].to_numpy())
            np.testing.assert_array_equal(xy[:, 1], expected["y"].to_numpy())
            assert genes == expected["feature_name"].to_pylist()


@pytest.mark.parametrize("convert_string", [True, False])
def test_string_dtype_masks_match_pandas_with_nulls(tmp_path, convert_string):
    path = _write_points(tmp_path / f"str_{convert_string}")
    with dask.config.set(
        {"scheduler": "synchronous", "dataframe.convert-string": convert_string}
    ):
        frame = dd.read_parquet(path, split_row_groups=True)
        for masked in (
            frame[frame["feature_name"].str.startswith("Neg")],
            frame[~frame["feature_name"].str.startswith("Neg")],
            frame[~frame["feature_name"].str.startswith("Neg") & (frame["qv"] >= 20)],
            frame[frame["feature_name"].str.startswith("Neg") | frame["is_gene"]],
            frame[frame["feature_name"].isin(["G0", "G3"])],
            frame[~frame["feature_name"].isin(["G0", "G3"])],
            frame[frame["feature_name"] == "G1"],
            frame[frame["feature_name"] != "G1"],
            frame[~(frame["feature_name"] == "G1")],
            frame[(frame["feature_name"] != "G1") & frame["is_gene"]],
        ):
            _assert_plan_matches_frame(masked, "feature_name")


def test_numexpr_guard_for_filtered_and_scaled_frames(tmp_path, monkeypatch):
    f32_dir = _write_points(tmp_path / "f32", coord_dtype="float32")
    f64_dir = _write_points(tmp_path / "f64", coord_dtype="float64")
    with dask.config.set(scheduler="synchronous"):
        f32 = dd.read_parquet(f32_dir, split_row_groups=True)
        f64 = dd.read_parquet(f64_dir, split_row_groups=True)

        # With use_numexpr=True when numexpr is inactive, both filtered and scaled plan.
        monkeypatch.setattr(_points, "_pandas_uses_numexpr", lambda: False)
        with pd.option_context("compute.use_numexpr", True):
            _assert_plan_matches_frame(f32[(f32["qv"] >= 20) & f32["is_gene"]])
            _assert_plan_matches_frame(f32.assign(x=f32["x"] * 2.0, y=f32["y"] * 0.5))
            _assert_plan_matches_frame(f64.assign(x=f64["x"] * 2.0, y=f64["y"] * 0.5))

        # When numexpr IS active: filtered and float64-scaled still plan,
        # while float32-scaled falls back (numexpr promotes float32 * scalar).
        monkeypatch.setattr(_points, "_pandas_uses_numexpr", lambda: True)
        _assert_plan_matches_frame(f32[(f32["qv"] >= 20) & f32["is_gene"]])
        _assert_plan_matches_frame(f64.assign(x=f64["x"] * 2.0, y=f64["y"] * 0.5))
        assert _row_groups(f32.assign(x=f32["x"] * 2.0, y=f32["y"] * 0.5)) is None


def test_unsupported_dask_graphs_return_none_without_crashing(tmp_path):
    path = _write_points(tmp_path / "unsupported")
    with dask.config.set(scheduler="synchronous"):
        frame = dd.read_parquet(path, split_row_groups=True)

        # Unsupported Isin operand (1-partition Dask Series, pd.Series, non-string list, 2-D ndarray)
        one_part = frame.partitions[0]["feature_name"]
        assert _row_groups(frame[frame["feature_name"].isin(one_part)]) is None
        assert _row_groups(frame[frame["feature_name"].isin(pd.Series(["G0"]))]) is None
        assert _row_groups(frame[frame["feature_name"].isin(["G0", None])]) is None
        assert (
            _row_groups(frame[frame["feature_name"].isin(np.array([["G0"]]))]) is None
        )

        # Unsupported startswith args/kwargs
        assert (
            _row_groups(frame[frame["feature_name"].str.startswith(("G0", "G1"))])
            is None
        )
        assert (
            _row_groups(frame[frame["feature_name"].str.startswith("G0", na=False)])
            is None
        )

        # Non-finite / overflow scalars
        assert _row_groups(frame.assign(x=frame["x"] * float("inf"))) is None
        assert _row_groups(frame.assign(x=frame["x"] * float("nan"))) is None

        # Unrecognized custom expr object
        class _FakeFrame:
            expr = object()
            dtypes = frame.dtypes

            def get_partition(self, i):
                return frame.get_partition(i)

        assert _row_groups(_FakeFrame()) is None


def test_io_and_corrupt_file_errors_are_not_swallowed(tmp_path):
    # Deleted file after opening Dask frame -> OSError / FileNotFoundError propagates.
    deleted_dir = _write_points(tmp_path / "deleted")
    frame = dd.read_parquet(deleted_dir, split_row_groups=True)
    for file in deleted_dir.glob("*.parquet"):
        file.unlink()
    with pytest.raises(OSError):
        _row_groups(frame, "feature_name")

    # Deleted file after opening Arrow dataset with gene_column -> OSError propagates.
    deleted_ds_dir = _write_points(tmp_path / "deleted_ds")
    dataset = ds.dataset(deleted_ds_dir, format="parquet")
    for file in deleted_ds_dir.glob("*.parquet"):
        file.unlink()
    with pytest.raises(OSError):
        _row_groups(dataset, "feature_name")

    # Corrupt Parquet file -> ArrowInvalid / OSError propagates (not masked as None).
    corrupt_dir = _write_points(tmp_path / "corrupt")
    corrupt_frame = dd.read_parquet(corrupt_dir, split_row_groups=True)
    next(corrupt_dir.glob("*.parquet")).write_bytes(b"NOT_PARQUET")
    with pytest.raises((OSError, pa.ArrowInvalid)):
        _row_groups(corrupt_frame, "feature_name")


def test_fallback_host_points_and_transcript_source_parity(tmp_path):
    path = _write_points(tmp_path / "parity")
    with dask.config.set(scheduler="synchronous"):
        frame = dd.read_parquet(path, split_row_groups=True)
        filtered_frame = frame[(frame["qv"] >= 20) & frame["is_gene"]]
        dataset = ds.dataset(path, format="parquet")
        filtered_ds = dataset.filter((ds.field("qv") >= 20) & ds.field("is_gene"))

        for source, expected in [
            (frame, frame.compute()),
            (filtered_frame, filtered_frame.compute()),
            (dataset, dataset.to_table().to_pandas()),
            (filtered_ds, filtered_ds.to_table().to_pandas()),
        ]:
            blocks = list(host_points(source, rows=7, dtype=np.float32))
            xy = np.concatenate(blocks, axis=0)
            np.testing.assert_array_equal(xy[:, 0], expected["x"].to_numpy())
            np.testing.assert_array_equal(xy[:, 1], expected["y"].to_numpy())

            batches, names = _transcript_source(source, "feature_name", np.float32)
            expected_cat = expected["feature_name"].astype("category")
            assert names == list(expected_cat.cat.categories)
            for _ in range(2):
                tx_xy, tx_ids = zip(*batches(), strict=True)
                np.testing.assert_array_equal(np.concatenate(tx_xy, axis=0), xy)
                np.testing.assert_array_equal(
                    np.concatenate(tx_ids), expected_cat.cat.codes.to_numpy()
                )
