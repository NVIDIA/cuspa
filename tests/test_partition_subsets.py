# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The loader returns the frame computed in memory when Dask miscounts its rows."""

from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")
dd = pytest.importorskip("dask.dataframe")

import numpy as np
import pandas as pd

import cuspa as cs
from cuspa.io import _spatialdata

ROWS = (30, 50, 40)
NAMES = np.array(["b", "d", "a", "c", "e"])


def _write(directory, categorical=False):
    rng = np.random.default_rng(5)
    for part, rows in enumerate(ROWS):
        # Later files hold names that earlier ones lack, and some rows have none.
        genes = NAMES[rng.integers(0, part + 3, rows)].astype(object)
        genes[rng.choice(rows, 3, replace=False)] = None
        gene = pd.array(genes, dtype="string")
        if categorical:
            gene = pd.Categorical(genes, NAMES[: part + 3][::-1])
        frame = pd.DataFrame(
            {
                "x": rng.uniform(-1, 11, rows).astype(np.float32),
                "y": rng.uniform(-1, 11, rows).astype(np.float32),
                "gene": gene,
                "qv": rng.uniform(0, 40, rows),
            }
        )
        frame.to_parquet(directory / f"part-{part}.parquet", row_group_size=20)
    return dd.read_parquet(directory)


def _load(points, gene="gene"):
    return cs.io.transcripts_from_spatialdata(
        {"points": points}, "points", gene_column=gene
    )


def _assert_same(loaded, expected):
    assert loaded.gene_names == expected.gene_names
    assert loaded.xy.dtype == expected.xy.dtype
    assert loaded.xy.shape == expected.xy.shape
    cp.testing.assert_array_equal(loaded.xy, expected.xy)
    if expected.gene_ids is None:
        assert loaded.gene_ids is None
    else:
        cp.testing.assert_array_equal(loaded.gene_ids, expected.gene_ids)


@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("selection", [[1, 2], [2, 0], [0, 2], [2, 2, 0], [0, 1], [1]])
def test_transcripts_of_selected_partitions_match_the_computed_frame(
    tmp_path, categorical, selection
):
    points = _write(tmp_path, categorical)
    # Dask sizes a selection of Parquet partitions from the file footers and
    # applies the selection to them twice: files 1 and 2 count as file 2 alone.
    subset = points.partitions[selection]
    expected = subset.compute()
    assert len(expected) == sum(ROWS[part] for part in selection)
    _assert_same(_load(subset), _load(expected))
    _assert_same(_load(subset, gene=None), _load(expected, gene=None))
    # The count is as wrong behind a column selection and a renamed column.
    edited = subset[["y", "x", "gene"]].rename(columns={"gene": "name"})
    _assert_same(_load(edited, gene="name"), _load(edited.compute(), gene="name"))


@pytest.mark.parametrize("rows", [-1, 1])
def test_transcripts_fall_back_to_the_computed_frame(tmp_path, monkeypatch, rows):
    points = _write(tmp_path)
    points = points[points.qv > 5]
    expected = _load(points.compute())
    source = _spatialdata._transcript_source

    def other_rows(*args):
        batches, names = source(*args)

        def changed():
            # Partitions that hold a row less or more than the frame counts.
            for xy, ids in batches():
                keep = np.arange(len(xy) + rows).clip(max=len(xy) - 1)
                yield xy[keep], ids[keep]

        return changed, names

    monkeypatch.setattr(_spatialdata, "_transcript_source", other_rows)
    _assert_same(_load(points), expected)
