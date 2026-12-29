# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The private names of cuspa that the reader tests use, and no others.

No public call tells who read the points, makes a read by row group fail on
its way, or has a few thousand rows cross a batch.
"""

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

# What a watch lists: a read by row group that gave the result, one that gave
# up, a start of the counts in host memory within such a read, and a read in
# the bounded batches, which take every lazy source.
ROW_GROUPS, GAVE_UP, HOST, AS_BEFORE = "row groups", "gave up", "host", "as before"
STAGED = (
    (_aggregate, "_aggregate_staged"),
    (_assign, "_staged"),
    (_spatialdata, "_staged_transcripts"),
)
STARTS = (
    (_assign, "_assignment_batches", AS_BEFORE),
    (_assign, "_overlap_batches", AS_BEFORE),
    (_spatialdata, "_transcript_source", AS_BEFORE),
    (_spatialdata, "_partition_transcripts", AS_BEFORE),
    (_aggregate, "_aggregate_partitions", AS_BEFORE),
    (_aggregate, "_staged_host", HOST),
)


def full(*args, **kwargs):
    """Find no room on the device, as the merges of a matrix that outgrows it."""
    raise MemoryError("no room on the device for the counts")


# Sizes at which a few thousand rows are many batches, several reductions of
# the counts, more batches than slots and many pages of pairs. And the same
# where the counts outgrow the device, and are made in host memory.
SMALL = (
    (_staging, "_BATCH_ROWS", 100),
    (_staging, "_SLOT_BYTES", 1),
    (_staging, "_PAIRS_BYTES", 4096),
    (_aggregate, "_STAGED_BATCHES", 2),
)
OUTGROWN = (*SMALL, (_aggregate, "_fold", full))
# Limits of a plan at which a row group of 700 rows is too large to decode
# whole, and seven row groups, not four, are too many small ones to scan one by
# one: in a dataset, and in a frame of fewer than four partitions. Rows allow one
# more: as many as four small row groups hold, or as one holds with names read.
GIANT = ((_points, "_GROUP_ROWS", 600),)
MANY = ((_points, "_MANY_GROUPS", 4), (_points, "_PARTITION_GROUPS", 2))
AMPLE = (*MANY, (_points, "_SMALL_GROUP", 700))
NAMES = (*MANY, (_points, "_SMALL_GROUP", 2800))


def resize(patch, sizes):
    """Read with ``sizes``, each (module, name, value), until ``patch`` is undone."""
    for module, name, size in sizes:
        patch.setattr(module, name, size)


@contextlib.contextmanager
def watch(fault=None, at=0.0, of=None):
    """Tell who reads the points in the block, and make a read by row group fail.

    Yields a namespace. Its ``seen`` lists ROW_GROUPS, GAVE_UP, HOST and
    AS_BEFORE as the readers end or start, ``counts`` the occasions of each
    fault inside the reads by row group, and of a thread in the whole call,
    ``met`` the failures made and ``left`` the threads that outlive such a
    read. ``fault`` names what fails, at the fraction ``at`` of its occasions
    in ``of``, the namespace of the same call without a fault:

    - "decode": the worker that decodes that row group of the plan raises;
    - "rewritten": the same worker finds a row less than the plan states;
    - "memory": the device has no memory from that allocation of the read on;
    - "runtime": the same, as CuPy reports it without a memory pool;
    - "page": that allocation alone finds no memory;
    - "merge", "batch", "thread": that merge of counts or reduction of a batch
      of rows finds no room on the device, or that thread does not start;
    - "labels": the host has no memory for the labels of a plan.
    """
    told = types.SimpleNamespace(seen=[], met=0, left=0, counts=collections.Counter())
    told.inside = told.planned = False

    def occasion(kind):
        """Count an occasion of ``kind``; return whether it is the one to fail."""
        inside = told.inside or kind == "thread"  # the plan of a filter starts threads
        told.counts[kind] += inside
        if kind != fault or not inside:
            return False
        nth, count = 1 + int(at * (of.counts[kind] - 1)), told.counts[kind]
        failing = count >= nth if kind in ("memory", "runtime") else count == nth
        told.met += failing
        return failing

    def plan(*args, inner=_points._row_groups, **kwargs):
        """Plan as cuspa does, and note whether a plan is made."""
        made = inner(*args, **kwargs)
        told.planned = made is not None
        return made

    def staged(inner):
        """Return the read by row group ``inner``, which lists how it ends."""

        def read(*args, **kwargs):
            """Read by row group, and list whether the read gives the result."""
            told.inside = True
            threads = threading.active_count()
            try:
                result = inner(*args, **kwargs)
            except (MemoryError, _staging.Unreadable):
                told.seen.append(GAVE_UP)
                raise
            finally:
                told.inside = False
                told.left += threading.active_count() - threads
            if result is not None or told.planned:
                told.seen.append(GAVE_UP if result is None else ROW_GROUPS)
            return result

        return read

    def step(inner, start=None, kind=None, error=MemoryError):
        """Return ``inner``, which lists ``start`` first, or fails as ``fault`` says."""

        def call(*args, **kwargs):
            """List the start of a reader, or find no room or no thread for a step."""
            if start:
                told.seen.append(start)
            if kind and occasion(kind):
                raise error(f"can't start new {kind}")
            return inner(*args, **kwargs)

        return call

    def decode(self, i, columns=None, inner=_points.RowGroups.read, **kwargs):
        """Read a row group of a plan, or fail as ``fault`` says."""
        table = inner(self, i, columns, **kwargs)
        # A read of ``columns`` is of a filter, while the plan is made.
        fails = fault in ("decode", "rewritten") and columns is None
        if fails and i == int(at * (len(self.rows) - 1)):
            told.met += 1
            if fault == "decode":
                raise OSError("a row group that does not decode")
            return table.slice(1)
        return table

    def allocate(size, inner=cp.cuda.get_allocator()):
        """Allocate device memory, or find none as ``fault`` says."""
        # The flags of the names, of fewer bytes, grow at no fixed occasion.
        if size >= 64 and (occasion("memory") or occasion("page")):
            raise cp.cuda.memory.OutOfMemoryError(size, 0, 0)
        if size >= 64 and occasion("runtime"):
            raise cp.cuda.runtime.CUDARuntimeError(2)  # no memory, as CUDA numbers it
        return inner(size)

    def empty(*args, inner=np.empty, **kwargs):
        """Allocate host memory, or find none for the labels of a plan."""
        if fault == "labels" and told.planned and not (told.inside or told.met):
            told.met = 1
            raise MemoryError("no host memory for the labels of a plan")
        return inner(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch, cp.cuda.using_allocator(allocate):
        patch.setattr(_points, "_row_groups", plan)
        patch.setattr(_points.RowGroups, "read", decode)
        patch.setattr(np, "empty", empty)
        for module, name in STAGED:
            patch.setattr(module, name, staged(getattr(module, name)))
        for module, name, start in STARTS:
            patch.setattr(module, name, step(getattr(module, name), start))
        for kind, name in (("merge", "_merge_csr"), ("batch", "_aggregate_one_batch")):
            patch.setattr(_aggregate, name, step(getattr(_aggregate, name), kind=kind))
        start = step(threading.Thread.start, kind="thread", error=RuntimeError)
        patch.setattr(threading.Thread, "start", start)
        yield told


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


def _assert_counts(frame, expected):
    """Compare the counts of a lazy frame with the rows that it computes to."""
    labels = _labels(expected)
    csr = cs.tl.aggregate_to_cells(frame, _polygons())
    for cell in range(2):
        counts = expected["feature_name"].astype(object)[labels == cell].value_counts()
        row = slice(csr.indptr[cell], csr.indptr[cell + 1])
        names = [csr.gene_names[i] for i in csr.indices[row]]
        assert dict(zip(names, csr.data[row], strict=True)) == counts.to_dict()
