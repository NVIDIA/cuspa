# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared point fixtures, reference results and reader fault injection."""

from __future__ import annotations

import collections
import contextlib
import threading
import types

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

import cuspa as cs
from cuspa.io import _points, _spatialdata, _staging
from cuspa.tl import _aggregate, _assign

ROW_GROUPS, GAVE_UP, HOST, BATCHES = "row groups", "gave up", "host", "batches"
STAGED = (
    (_aggregate, "_aggregate_staged"),
    (_assign, "_staged"),
    (_spatialdata, "_staged_transcripts"),
)
STARTS = (
    (_assign, "_assignment_batches", BATCHES),
    (_assign, "_overlap_batches", BATCHES),
    (_spatialdata, "_transcript_source", BATCHES),
    (_spatialdata, "_partition_transcripts", BATCHES),
    (_aggregate, "_aggregate_partitions", BATCHES),
    (_aggregate, "_staged_host", HOST),
)


def full(*args, **kwargs):
    raise MemoryError("no room on the device for the counts")


# Force multiple batches, reductions and pair pages with a small input.
SMALL = (
    (_staging, "_BATCH_ROWS", 100),
    (_staging, "_SLOT_BYTES", 1),
    (_staging, "_PAIRS_BYTES", 4096),
    (_aggregate, "_STAGED_BATCHES", 2),
)
OUTGROWN = (*SMALL, (_aggregate, "_fold", full))
# Exercise the planner's cutoffs with seven groups of at most 700 rows.
GIANT = ((_points, "_GROUP_ROWS", 600),)
MANY = ((_points, "_MANY_GROUPS", 4), (_points, "_PARTITION_GROUPS", 2))
AMPLE = (*MANY, (_points, "_SMALL_GROUP", 700))
NAMES = (*MANY, (_points, "_SMALL_GROUP", 2800))


def resize(patch, sizes):
    """Read with ``sizes``, each (module, name, value), until ``patch`` is undone."""
    for module, name, size in sizes:
        patch.setattr(module, name, size)


@contextlib.contextmanager
def watch(fault=None, at=0.0, baseline=None):
    """Track reader selection, injected failures and surviving workers.

    Fail at a fraction of the baseline's calls to the selected operation.
    Device exhaustion persists until the staged read ends. A page failure
    affects just one allocation.
    """
    trace = types.SimpleNamespace(seen=[], met=0, left=0, counts=collections.Counter())
    trace.inside = trace.planned = False
    target = "allocation" if fault in ("memory", "page", "runtime") else fault

    def should_fail(kind):
        if (
            not trace.inside and kind != "thread"
        ):  # Filter planning also starts threads.
            return False
        trace.counts[kind] += 1
        if kind != target:
            return False
        nth = 1 + int(at * (baseline.counts[kind] - 1))
        count = trace.counts[kind]
        failing = count >= nth if fault in ("memory", "runtime") else count == nth
        trace.met += failing
        return failing

    def plan(*args, inner=_points._row_groups, **kwargs):
        made = inner(*args, **kwargs)
        trace.planned = made is not None
        return made

    def staged(inner):
        def read(*args, **kwargs):
            trace.inside = True
            threads = threading.active_count()
            try:
                result = inner(*args, **kwargs)
            except (MemoryError, _staging.Unreadable):
                trace.seen.append(GAVE_UP)
                raise
            finally:
                trace.inside = False
                trace.left += threading.active_count() - threads
            if result is not None or trace.planned:
                trace.seen.append(GAVE_UP if result is None else ROW_GROUPS)
            return result

        return read

    def step(inner, start=None, kind=None, error=MemoryError):
        def call(*args, **kwargs):
            if start:
                trace.seen.append(start)
            if kind and should_fail(kind):
                raise error(f"can't start new {kind}")
            return inner(*args, **kwargs)

        return call

    def decode(self, i, columns=None, inner=_points.RowGroups.read, **kwargs):
        table = inner(self, i, columns, **kwargs)
        # A read of ``columns`` is of a filter, while the plan is made.
        if columns is None and i == int(at * (len(self.rows) - 1)):
            trace.met += 1
            if fault == "decode":
                raise OSError("a row group that does not decode")
            return table.slice(1)
        return table

    def allocate(size, inner=cp.cuda.get_allocator()):
        # Skip small, nondeterministic allocations for gene flags.
        if size >= 64 and should_fail("allocation"):
            if fault == "runtime":
                raise cp.cuda.runtime.CUDARuntimeError(2)
            raise cp.cuda.memory.OutOfMemoryError(size, 0, 0)
        return inner(size)

    def empty(*args, inner=np.empty, **kwargs):
        if trace.planned and not (trace.inside or trace.met):
            trace.met = 1
            raise MemoryError("no host memory for the labels of a plan")
        return inner(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch, cp.cuda.using_allocator(allocate):
        patch.setattr(_points, "_row_groups", plan)
        if fault in ("decode", "rewritten"):
            patch.setattr(_points.RowGroups, "read", decode)
        if fault == "labels":
            patch.setattr(np, "empty", empty)
        for module, name in STAGED:
            patch.setattr(module, name, staged(getattr(module, name)))
        for module, name, start in STARTS:
            patch.setattr(module, name, step(getattr(module, name), start))
        for kind, name in (("merge", "_merge_csr"), ("batch", "_aggregate_one_batch")):
            patch.setattr(_aggregate, name, step(getattr(_aggregate, name), kind=kind))
        start = step(threading.Thread.start, kind="thread", error=RuntimeError)
        patch.setattr(threading.Thread, "start", start)
        yield trace


def _polygons(dtype=cp.float32):
    """Return the squares [0, 10]^2 and [20, 30]^2."""
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]])
    return cs.Polygons(
        cp.asarray([0, 1, 2], cp.int32),
        cp.asarray([0, 5, 10], cp.int32),
        cp.asarray(np.concatenate([square, square + 20]), dtype),
    )


def _table(rows=2400, genes=("a", "b", "c", "d")):
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 30, (rows, 2)).astype(np.float32)
    return pd.DataFrame(
        {
            "x": xy[:, 0],
            "y": xy[:, 1],
            "qv": rng.uniform(0, 40, rows).astype(np.float32),
            "feature_name": np.asarray(genes, object)[
                rng.integers(0, len(genes), rows)
            ],
            "cell": rng.integers(0, 40, rows),
            **{f"extra{i}": rng.random(rows) for i in range(8)},
        }
    )


def _labels(frame):
    """Label the rows of a pandas frame without cuspa."""
    x, y = frame["x"].to_numpy(), frame["y"].to_numpy()
    low = (x > 0) & (x < 10) & (y > 0) & (y < 10)
    high = (x > 20) & (x < 30) & (y > 20) & (y < 30)
    return np.where(low, 0, np.where(high, 1, -1))


def _load(points, **options):
    return cs.io.transcripts_from_spatialdata({"t": points}, "t", **options)


def _assert_transcripts(tx, expected):
    np.testing.assert_array_equal(tx.xy.get(), expected[["x", "y"]])
    named = [tx.gene_names[i] if i >= 0 else None for i in tx.gene_ids.get()]
    assert named == [None if pd.isna(g) else g for g in expected["feature_name"]]


def _assert_queries(frame, expected):
    polygons = _polygons()
    labels = _labels(expected)
    inside = np.flatnonzero(labels >= 0)
    np.testing.assert_array_equal(cs.tl.assign_points(frame, polygons), labels)
    pairs = cs.tl.overlap_pairs(frame, polygons)
    np.testing.assert_array_equal(pairs, np.column_stack((inside, labels[inside])))


def _assert_counts(frame, expected):
    """Compare the counts of a lazy frame with the rows that it computes to."""
    labels = _labels(expected)
    csr = cs.tl.aggregate_to_cells(frame, _polygons())
    for cell in range(2):
        counts = expected["feature_name"].astype(object)[labels == cell].value_counts()
        row = slice(csr.indptr[cell], csr.indptr[cell + 1])
        names = [csr.gene_names[i] for i in csr.indices[row]]
        assert dict(zip(names, csr.data[row], strict=True)) == counts.to_dict()
