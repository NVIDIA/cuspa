# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Parquet row-group planning and fallback readers."""

from __future__ import annotations

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from cuspa.io import _points
from cuspa.io._points import _row_groups


def _source(directory, dtype="float32", *, arrow=False):
    """Two files with two row groups each, including null names in every group."""
    directory.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    rows = np.arange(60)
    names = np.array([f"G{i % 4}" for i in rows], object)
    names[::5] = "NegControl_1"
    names[::7] = None
    table = pa.table(
        {
            "x": rng.uniform(0, 100, len(rows)).astype(dtype),
            "y": rng.uniform(0, 100, len(rows)).astype(dtype),
            "qv": np.where(rows % 3 == 0, 15, 25).astype("float32"),
            "feature_name": names,
            "is_gene": rows % 2 == 0,
        }
    )
    for i in range(2):
        pq.write_table(
            table.slice(30 * i, 30), directory / f"{i}.parquet", row_group_size=15
        )
    if arrow:
        return ds.dataset(directory, format="parquet")
    return dd.read_parquet(directory, split_row_groups=True)


def _assert_plan_matches_frame(frame):
    plan = _row_groups(frame, "feature_name")
    assert plan is not None
    actual = pa.concat_tables([plan.read(i) for i in range(len(plan.pieces))])
    expected = frame.compute()
    for axis in ("x", "y"):
        np.testing.assert_array_equal(actual[axis], expected[axis])
    assert actual["gene"].to_pylist() == [
        None if pd.isna(g) else str(g) for g in expected.feature_name
    ]


@pytest.mark.parametrize("convert_string", [True, False])
def test_string_dtype_masks_match_pandas_with_nulls(tmp_path, convert_string):
    with dask.config.set(
        {"scheduler": "synchronous", "dataframe.convert-string": convert_string}
    ):
        frame = _source(tmp_path)
        gene = frame.feature_name
        negative = gene.str.startswith("Neg")
        listed = gene.isin(["G0", "G3"])
        for mask in (
            negative,
            ~negative,
            ~negative & (frame.qv >= 20),
            negative | frame.is_gene,
            listed,
            ~listed,
            gene == "G1",
            gene != "G1",
            ~(gene == "G1"),
            (gene != "G1") & frame.is_gene,
        ):
            _assert_plan_matches_frame(frame[mask])


@pytest.mark.parametrize("active", [False, True])
def test_numexpr_guard_for_filtered_and_scaled_frames(tmp_path, monkeypatch, active):
    # The pandas option can be on even when numexpr is inactive.
    monkeypatch.setattr(_points, "_pandas_uses_numexpr", lambda: active)
    with (
        dask.config.set(scheduler="synchronous"),
        pd.option_context("compute.use_numexpr", True),
    ):
        f32 = _source(tmp_path / "f32")
        f64 = _source(tmp_path / "f64", "float64")
        _assert_plan_matches_frame(f32[(f32.qv >= 20) & f32.is_gene])
        _assert_plan_matches_frame(f64.assign(x=f64.x * 2.0, y=f64.y * 0.5))
        scaled = f32.assign(x=f32.x * 2.0, y=f32.y * 0.5)
        if active:  # numexpr promotes float32 times a scalar.
            assert _row_groups(scaled) is None
        else:
            _assert_plan_matches_frame(scaled)


def test_unsupported_dask_graphs_return_none_without_crashing(tmp_path):
    with dask.config.set(scheduler="synchronous"):
        frame = _source(tmp_path)
        gene = frame.feature_name
        for values in (
            frame.partitions[0].feature_name,
            pd.Series(["G0"]),
            ["G0", None],
            np.array([["G0"]]),
        ):
            assert _row_groups(frame[gene.isin(values)]) is None
        assert _row_groups(frame[gene.str.startswith(("G0", "G1"))]) is None
        assert _row_groups(frame[gene.str.startswith("G0", na=False)]) is None
        for factor in (float("inf"), float("nan")):
            assert _row_groups(frame.assign(x=frame.x * factor)) is None

        class UnknownExpression:
            expr = object()
            dtypes = frame.dtypes
            get_partition = frame.get_partition

        assert _row_groups(UnknownExpression()) is None


@pytest.mark.parametrize("case", ["deleted-frame", "deleted-dataset", "corrupt-frame"])
def test_io_and_corrupt_file_errors_are_not_swallowed(tmp_path, case):
    points = _source(tmp_path, arrow=case == "deleted-dataset")
    if case == "corrupt-frame":
        next(tmp_path.glob("*.parquet")).write_bytes(b"NOT_PARQUET")
        error = (OSError, pa.ArrowInvalid)
    else:
        for file in tmp_path.glob("*.parquet"):
            file.unlink()
        error = OSError
    with pytest.raises(error):
        _row_groups(points, "feature_name")
