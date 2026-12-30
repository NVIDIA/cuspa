# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare Dask and Arrow queries with eager results, including fallback paths."""

from __future__ import annotations

import contextlib
import functools
import json
import sys
from unittest.mock import Mock

import _readers
import numpy as np
import pytest
from _readers import BATCHES, GAVE_UP, HOST, ROW_GROUPS

cp = pytest.importorskip("cupy")
pa = pytest.importorskip("pyarrow")
dd = pytest.importorskip("dask.dataframe")

import dask
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

import cuspa as cs
from cuspa._memory import _collect_host
from cuspa.io import _staging
from cuspa.io._points import RowGroups, host_points

CELLS, ROWS = 12, np.arange(2800)
SIZES = ((500, 300), (200, 600, 400), (700, 100))  # the rows of 7 row groups, 3 files
ONE = (sum(SIZES, ()),)  # the same row groups in one file
GAPS = ((0,), (500, 0, 300), (), (200, 600, 400), (700, 100))  # files and a group empty
LONG = ((100,) * 48,)  # a batch each: more than a read holds slots or reads ahead
MANY = ((250,),) * 10 + ((300,),)  # Dask and Arrow list part.10 at other places
GENES = [f"gene{i:02d}" for i in range(31)]
LISTED = ["gene03", "gene08", "gene15", "absent"]
# Names that sort apart by code point, by UTF-16 unit and by length, and no name.
ODD = {"gene07": chr(0xE9), "gene14": chr(0xFFFF), "gene21": chr(0x10000), "gene28": ""}
ODD |= {"gene02": "Gene02", "gene09": "gene9"}
SOME = ROWS % 23 == 5  # the rows without a value, in the kinds that have such rows
CATEGORIES = pa.dictionary(pa.int32(), pa.string())
put = lambda t, name, values: t.set_column(t.column_names.index(name), name, values)


def columns():
    """Mix groups above and below QV 20, with six gene names per group."""
    rng = np.random.default_rng(11)
    group = np.repeat(np.arange(7), ONE[0])
    picks = rng.integers(0, 6, len(ROWS))
    gene = np.asarray(GENES, object)[(7 * group + picks) % len(GENES)]
    gene[rng.choice(len(ROWS), 90, replace=False)] = None
    quality = np.where(group % 5 == 0, 5, np.where(group % 5 == 1, 35, ROWS % 41))
    quality = quality.astype("float32")
    quality[(group % 5 > 1) & (ROWS % 19 == 3)] = 20.3
    xy = rng.uniform(-1, [CELLS, 1], (len(ROWS), 2)).astype("float32")
    held = [xy[:, 0], xy[:, 1], pa.array(gene, pa.string()), quality]
    held += [ROWS % 7 != 0, ROWS.astype("int32"), (ROWS % 8) * 5.0]
    return pa.table(held, ["x", "y", "gene", "qv", "is_gene", "depth", "score"])


def cast(**types):
    """Perturb promoted values so conversion back to float32 loses precision."""

    def edit(table):
        for name, kind in types.items():
            held = table[name].cast(kind)
            table = put(table, name, pc.add(held, 1e-7) if kind == "float64" else held)
        return table

    return edit


def without(name, value=None, where=SOME):
    fill = lambda column: pc.if_else(where, pa.scalar(value, column.type), column)
    return lambda table: put(table, name, fill(table[name]))


def kind(edit=lambda table: table, last=lambda piece: piece, sizes=SIZES, **options):
    """Apply edits to all rows or only to the last file."""
    name, after = options.pop("name", "part-{}.parquet"), options.pop("after", None)
    return edit, last, sizes, name, after, options


def noise(path):
    """Corrupt one coordinate chunk while keeping its footer readable."""
    meta = pq.ParquetFile(path).metadata
    chunk = meta.row_group(0).column(meta.schema.names.index("x"))
    with path.open("r+b") as file:
        file.seek(chunk.dictionary_page_offset or chunk.data_page_offset)
        file.write(b"\xff" * chunk.total_compressed_size)


def told(table, names=(), **meta):
    """Override pandas metadata without changing the physical columns."""
    table = by_pandas(table)
    meta = table.schema.pandas_metadata | meta
    for column in meta["columns"]:
        column["name"] = dict(names).get(column["name"], column["name"])
    return table.replace_schema_metadata({"pandas": json.dumps(meta)})


by_pandas = lambda table: pa.Table.from_pandas(table.to_pandas(), preserve_index=False)
ranged = lambda t: pa.Table.from_pandas(t.to_pandas().rename_axis("row"))
unsorted = lambda t: pa.Table.from_pandas(t.to_pandas().set_index("score"))
BYTES = {"name": None, "pandas_type": "bytes", "numpy_type": "object"}
oddly = lambda names: pa.array([ODD.get(name, name) for name in names.to_pylist()])
located = lambda t: t.rename_columns({"x": "x_location", "y": "y_location"})
# Twenty row groups of six names, then every name: the names outgrow their flags.
long = lambda t: pa.concat_tables([t.slice(0, 100)] * 20 + [t])
KINDS = {
    "text": kind(),  # names on dictionary pages, as the writer makes them
    "pages": kind(use_dictionary=False),  # names on plain pages
    "large": kind(cast(gene=pa.large_string())),
    "odd-names": kind(lambda t: put(t, "gene", oddly(t["gene"]))),
    "null-names": kind(without("gene", where=ROWS // 200 == 4)),  # a row group of none
    "unnamed": kind(lambda t: t.rename_columns({"gene": "feature_name"})),  # no "gene"
    "category": kind(lambda t: by_pandas(cast(gene=CATEGORIES)(t))),  # of pandas
    "dictionary": kind(cast(gene=CATEGORIES)),  # of Arrow, which says less
    "double": kind(cast(x="float64", y="float64")),
    "located": kind(located, sizes=ONE),
    "nan-qv": kind(without("qv", float("nan"))),
    "null-qv": kind(without("qv"), write_statistics=False),  # and no footer says so
    "null-x": kind(without("x")),
    "whole-x": kind(lambda t: put(t, "x", pc.bit_wise_and(t["depth"], 7))),  # integers
    "on-edge": kind(lambda t: put(t, "x", pc.round(t["x"]))),  # of squares of side 2
    "null-flag": kind(without("is_gene", where=SOME & (ROWS >= 1500))),
    "gaps": kind(sizes=GAPS),
    "many": kind(sizes=MANY, name="part.{}.parquet"),
    "hive": kind(name="batch={}/part.parquet"),  # the directory of a file is a key
    "long": kind(long, sizes=LONG),
    "mixed-x": kind(last=cast(x="float64")),  # the last file is not like the others
    "mixed-gene": kind(last=cast(gene=CATEGORIES)),
    "mixed-qv": kind(last=cast(qv="float64")),
    "noise": kind(after=noise),
    # Metadata of pandas that a row group read alone does not follow: labels of
    # x and y, a name of the row numbers, and labels and an index of the last file.
    "relabelled": kind(functools.partial(told, names={"x": "y", "y": "x"})),
    "ranged": kind(ranged, sizes=ONE),
    "late-bytes": kind(last=functools.partial(told, column_indexes=[BYTES])),
    "late-index": kind(last=functools.partial(told, index_columns=["cell"])),
    "unsorted": kind(unsorted),  # an index that Dask finds no divisions of
}


def written(root, kind):
    """Write each Parquet layout once per test session."""
    directory = root / kind
    if not directory.exists():
        edit, last, sizes, name, after, options = KINDS[kind]
        table, start = edit(columns()), 0
        for part, groups in enumerate(sizes):
            piece, path = table.slice(start, sum(groups)), directory / name.format(part)
            piece = last(piece) if part == len(sizes) - 1 else piece
            path.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetWriter(path, piece.schema, **options) as file:
                for stop, n in zip(np.cumsum(groups), groups):
                    file.write_table(piece.slice(stop - n, n))
            start += sum(groups)
        if after:
            after(path)
    return directory


@pytest.fixture(scope="session")
def files(tmp_path_factory):
    return functools.partial(written, tmp_path_factory.mktemp("points"))


@pytest.fixture(autouse=True)
def on_the_calling_thread():
    """Keep worker counts deterministic and allow Dask scaling plans."""
    with (
        dask.config.set(scheduler="synchronous"),
        pd.option_context("compute.use_numexpr", False),
    ):
        yield


def parsed(directory, **more):
    sd = pytest.importorskip("spatialdata")
    points = dd.read_parquet(directory, split_row_groups=2)
    axes = {"x": "x_location", "y": "y_location"}
    points = sd.models.PointsModel.parse(points, coordinates=axes, sort=False, **more)
    return sd.SpatialData(points={"points": points}).points["points"]


def element(directory):
    sd = pytest.importorskip("spatialdata")
    store = directory.with_suffix(".zarr")
    if not store.exists():
        points = sd.models.PointsModel.parse(by_group(directory))
        sd.SpatialData(points={"points": points}).write(store)
    return sd.read_zarr(store).points["points"]


def subsets(directory):
    """A dataset of every other row group of each file."""
    d = ds.dataset(directory, format="parquet")
    pieces = [
        f.subset(row_group_ids=list(range(0, f.num_row_groups, 2)))
        for f in d.get_fragments()
    ]
    return ds.FileSystemDataset(pieces, d.schema, d.format, d.filesystem)


paths = lambda directory: sorted(str(path) for path in directory.iterdir())
by_group = lambda path, **read: dd.read_parquet(path, split_row_groups=True, **read)
ENCODED = ds.ParquetFileFormat(dictionary_columns=["gene"])
rooted = lambda path: pa.fs.SubTreeFileSystem(str(path), pa.fs.LocalFileSystem())
FRAMES = {  # how the files of a kind are opened as a frame of Dask
    "split": by_group,
    "whole": dd.read_parquet,
    "paired": lambda path: dd.read_parquet(path, split_row_groups=2),
    "merged": lambda p: dd.read_parquet(p, split_row_groups=3, aggregate_files=True),
    "listed": lambda path: by_group(paths(path)[::-1]),  # the last file first
    "one": lambda path: by_group(paths(path)[-1]),
    "twice": lambda path: dd.read_parquet(paths(path)[:2] * 2, split_row_groups=2),
    "parsed": parsed,
    "keyed": functools.partial(parsed, feature_key="gene"),  # names as categories
    "element": element,
    "nullable": functools.partial(dd.read_parquet, dtype_backend="numpy_nullable"),
    "arrow": functools.partial(dd.read_parquet, dtype_backend="pyarrow"),
    "pruned": functools.partial(by_group, filters=[("qv", ">=", 20)]),
    "indexed": lambda p: dd.read_parquet(p, index="depth", calculate_divisions=True),
    "divided": functools.partial(dd.read_parquet, calculate_divisions=True),
    "arrow-files": functools.partial(dd.read_parquet, filesystem="arrow"),
}
DATASETS = {  # and as a dataset of Arrow
    "directory": lambda path: ds.dataset(path, format="parquet"),
    "files": lambda path: ds.dataset(paths(path)[::-1], format="parquet"),
    "file": lambda path: ds.dataset(paths(path)[-1], format="parquet"),
    "repeated": lambda path: ds.dataset(paths(path)[:2] * 2, format="parquet"),
    "subsets": subsets,
    "encoded": lambda path: ds.dataset(path, format=ENCODED),  # names as dictionaries
    "hive": lambda path: ds.dataset(path, partitioning="hive"),  # the key a column
    "rooted": lambda path: ds.dataset("", filesystem=rooted(path)),  # not the local one
}
OPEN = FRAMES | DATASETS


def either(column, *values):
    """Return a mask of a column that equals one of the values, a test for each."""
    mask = column == values[0]
    for value in values[1:]:
        mask = mask | (column == value)
    return mask


keep = lambda mask: lambda p: p[mask(p)]
times = lambda c, d=None: lambda p: p.assign(x=p.x * c, y=p.y * (d or c))
good = keep(lambda p: p.is_gene & (p.qv >= 20))
stated = lambda p, names: p.assign(gene=p.gene.astype(pd.CategoricalDtype(names)))
MASKS = {  # masks of stored columns that Arrow answers as pandas does
    "flag": lambda p: p.is_gene,
    "not": lambda p: ~p.is_gene,
    "policy": lambda p: p.is_gene & (p.qv >= 20),
    "either": lambda p: ~p.is_gene | (p.qv >= 30),
    "nested": lambda p: ~(p.is_gene & ~(p.qv >= 20)) | ((p.depth < 600) & p.is_gene),
    "not-ge": lambda p: ~(p.qv >= 20),
    "ne": lambda p: p.qv != 5,
    "int-left": lambda p: 20 <= p.qv,
    "float-held": lambda p: p.qv > 20.5,
    "box": lambda p: (p.x > 2.5) & (p.y <= 0.25),
    "int-cut": lambda p: (p.depth > 900) & (p.depth <= 1700),
    "equal": lambda p: p.qv == 35,
    "listed": lambda p: p.gene.isin(LISTED),
    "not-listed": lambda p: ~p.gene.isin(LISTED),
    "starts": lambda p: p.gene.str.startswith("gene1"),
    "not-starts": lambda p: ~p.gene.str.startswith("gene1"),
    "not-starts-policy": lambda p: ~p.gene.str.startswith("gene0") & (p.qv >= 20),
    "nothing": lambda p: p.depth < 0,
    "sixteen": lambda p: ~either(p.qv, *range(5, 13)),  # steps: the most of a mask
}
NEAR_MASKS = {  # their neighbours, which pandas answers in its own way
    "float-unheld": lambda p: p.qv >= 20.3,
    "numpy-double": lambda p: p.qv >= np.float64(20.3),
    "int-float": lambda p: p.depth >= 999.5,
    "int-beyond": lambda p: p.depth < 2**40,
    "listed-none": lambda p: p.gene.isin([*LISTED, None]),
    "listed-bytes": lambda p: ~p.gene.isin([b"gene03", "gene08"]),
    "starts-na": lambda p: ~p.gene.str.startswith("gene1", na=False),
    "starts-any": lambda p: p.gene.str.startswith(("gene1", "gene2")),
    "ends": lambda p: p.gene.str.endswith("7"),
    "differs": lambda p: p.gene != "gene07",
    "isna": lambda p: p.gene.isna(),
    "two-columns": lambda p: p.qv > p.score,
    "computed": lambda p: p.qv * 2 >= 40,
    "other-frame": lambda p: p.assign(is_gene=~p.is_gene).is_gene,
    "seventeen": lambda p: either(p.qv, *range(5, 14)),
}
STEPS = {  # the frame as it is, and x and y times a number
    "plain": lambda p: p,
    "times-one": times(1.0),
    "times-two": times(2, 0.5),
    "times-tenth": times(0.1),
    "times-left": lambda p: p.assign(y=2 * p.y, x=0.1 * p.x),  # and y first
    "times-x": lambda p: p.assign(x=p.x * 0.1),
    "times-y": lambda p: p.assign(y=p.y * 0.5),
}
NEAR_STEPS = {  # other coordinates that a frame computes, two steps, any other step
    "times-numpy": times(np.float64(0.1), np.float32(2)),
    "swapped": lambda p: p.assign(x=p.y * 2, y=p.x * 0.5),
    "times-huge": times(1e39),
    "divided": lambda p: p.assign(x=p.x / 3, y=p.y / 3),
    "affine": lambda p: p.assign(x=p.x * 0.5 + 1, y=p.y * 0.5 - 0.25),
    "product": lambda p: p.assign(x=3.0 * (0.1 * p.x), y=p.y * 0.1 * 3.0),
    "of-the-other": lambda p: p.assign(x=p.y * 6 + 6, y=p.x / 12 - 0.5),
    "other-column": lambda p: p.assign(x=p.x * 0.5, qv=p.qv * 2),
    "from-another": lambda p: p.assign(x=p.assign(x=p.x + 1).x * 0.5),
    "two-filters": lambda p: keep(lambda q: q.qv >= 20)(p[p.is_gene]),
    "scale-of-filter": lambda p: times(0.5)(good(p)),
    "filter-of-scaled-x": lambda p: keep(lambda q: q.x > 2)(times(0.5)(p)),
    "columns": lambda p: p[["y", "gene", "x"]],
    "columns-filter": lambda p: keep(lambda q: q.qv >= 20)(p[["x", "y", "gene", "qv"]]),
    "loc": lambda p: p.loc[p.qv >= 20, ["x", "y", "gene"]],
    "renamed": lambda p: keep(lambda r: r.q >= 20)(p.rename(columns={"qv": "q"})),
    "renamed-axes": lambda p: p.rename(columns={"x": "y", "y": "x"}),
    "repartitioned": lambda p: p.repartition(npartitions=2),
    "categories": lambda p: stated(p, GENES),
    "categories-filter": lambda p: good(stated(p, GENES[::-1])),
    "picked": lambda p: p.partitions[[2, 0, 1]],
    "reversed": lambda p: p.map_partitions(lambda part: part.iloc[::-1]),
}
REFUSED = {  # steps that pandas or a call refuses, for the rows in memory too
    "unaligned": keep(lambda p: p.repartition(npartitions=2).is_gene),
    "xy-alone": lambda p: p[["x", "y"]],
}
FRAME = {name: keep(mask) for name, mask in (MASKS | NEAR_MASKS).items()}
FRAME |= STEPS | NEAR_STEPS | REFUSED
QV, FLAG, NAME, DEPTH = (pc.field(name) for name in ("qv", "is_gene", "gene", "depth"))
field = lambda d, at: pc.field(d.schema.names[at])  # x first, however it is named
DATA = {  # Dataset.filter: comparisons, lists, text kernels, null tests
    "plain": lambda d: d,
    "policy": lambda d: d.filter(FLAG & (QV >= 20)),
    "not-ge": lambda d: d.filter(~(QV >= 20)),
    "ne": lambda d: d.filter(QV != 5),
    "float-unheld": lambda d: d.filter(QV >= 20.3),
    "listed": lambda d: d.filter(NAME.isin(LISTED)),
    "not-listed": lambda d: d.filter(~NAME.isin(LISTED)),
    "not-starts": lambda d: d.filter(~pc.starts_with(NAME, "gene1")),
    "starts-cast": lambda d: d.filter(~pc.starts_with(NAME.cast("string"), "gene1")),
    "differs": lambda d: d.filter(NAME != "gene07"),
    "null": lambda d: d.filter(NAME.is_null()),
    "chained": lambda d: d.filter(QV >= 20).filter(FLAG),
    "of-x": lambda d: d.filter(field(d, 0) > 2.5),
    "of-last": lambda d: d.filter(field(d, -1) > 0),  # the key of a directory
    "nothing": lambda d: d.filter(DEPTH < 0),
    "union": lambda d: ds.dataset([d, d]),
    "in-memory": lambda d: ds.dataset(d.to_table()),
}


def polygons(dtype="float32", cells=CELLS, half=0.6):
    """Overlapping squares, repeating after the twelfth cell."""
    centers = cp.arange(cells, dtype=dtype) % CELLS
    corners = cp.asarray([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype=dtype)
    xy = half * corners[None] + cp.stack([centers, 0 * centers], axis=1)[:, None]
    offsets = cp.arange(cells + 1, dtype=cp.int32)
    return cs.Polygons(offsets, 5 * offsets, cp.ascontiguousarray(xy.reshape(-1, 2)))


def load(points, polys, dtype):
    return _readers._load(points, gene_column="gene", dtype=dtype)


def query_options(points, polys):
    """Check boundary handling, first-match labels and caller-owned output."""
    labels, on = cs.tl.assign_points, {"predicate": "intersects"}
    out = np.full(len(labels(points, polys)), -7, np.int32)
    with pytest.raises(ValueError):  # an array of one row more is refused
        labels(points, polys, out=np.empty(len(out) + 1, np.int32))
    both = cs.tl.overlap_pairs(points, polys, return_labels=True, **on)
    expected = cs.tl.overlap_pairs(points, polys, **on), labels(points, polys, **on)
    same(both, expected, "overlap_pairs with labels")
    assert labels(points, polys, out=out) is out
    return *both, out


own = lambda f: lambda *a, **k: f(*a, **k, stream=cp.cuda.get_current_stream().ptr)
CALLS = {  # the public calls as ``call(points, polygons)``, on the caller's stream
    "aggregate": own(functools.partial(cs.tl.aggregate_to_cells, gene_column="gene")),
    "assign": own(cs.tl.assign_points),
    "overlap": own(cs.tl.overlap_pairs),
    "both": own(functools.partial(cs.tl.overlap_pairs, return_labels=True)),
    "load32": functools.partial(load, dtype="float32"),
    "load64": functools.partial(load, dtype="float64"),
    "options": query_options,
}
XY, LOADS = ("aggregate", "assign", "overlap"), ("load32", "load64")
# Assignment and the loader check both row order and gene codes.
ROW_CHECKS = ("assign", "load64")


def computed(source):
    """Materialize an independent reference with plain column names and strings."""
    if hasattr(source, "compute"):
        return source.compute()
    table = source.to_table()
    names = [name.removesuffix("_location") for name in table.column_names]
    types = table.schema.types
    types = [t.value_type if pa.types.is_dictionary(t) else t for t in types]
    table = table.rename_columns(names).cast(pa.schema(list(zip(names, types))))
    return table.to_pandas()


def parts(r):
    if isinstance(r, cs.tl.CSRMatrix):
        r = (r.indptr, r.indices, r.data, r.shape, r.gene_names)
    r = r if isinstance(r, tuple) else (r,)
    return [p if hasattr(p, "dtype") or p is None else list(p) for p in r]


def same(got, want, call):
    """Assert that two results of one public call are equal, dtypes included."""
    for a, b in zip(parts(got), parts(want), strict=True):
        assert type(a) is type(b), f"{call}: {type(a)}, not {type(b)}"
        assert getattr(a, "dtype", None) == getattr(b, "dtype", None), call
        a, b = (x.get() if isinstance(x, cp.ndarray) else x for x in (a, b))
        np.testing.assert_equal(a, b, err_msg=call)


@contextlib.contextmanager
def room(limit):
    """Temporarily cap memory above the current pool usage."""
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    original = pool.get_limit()
    pool.set_limit(size=limit and pool.used_bytes() + limit)
    try:
        yield
    finally:
        pool.set_limit(size=original)


def check(source, raises=(), limit=0, only=(), grid=None, **squares):
    """Check selected calls against the eager result or exception type."""
    cp.get_default_memory_pool().free_all_blocks()  # the squares share no old block
    sizes = {key: squares.pop(key) for key in [*squares] if key.startswith("num")}
    polys = polygons(**squares)
    polys.ensure_index(nx=grid, ny=grid)
    rows = functools.cache(lambda: computed(source))
    calls = CALLS | {"aggregate": functools.partial(CALLS["aggregate"], **sizes)}
    names = only or (XY + LOADS if hasattr(source, "get_partition") else XY)
    with room(limit):
        for name in names:
            if name in raises:
                with pytest.raises(Exception) as error:
                    calls[name](rows(), polys)
                with pytest.raises(error.type) as actual:
                    calls[name](source, polys)
                assert actual.type is error.type, name
            else:
                expected = calls[name](rows(), polys)
                same(calls[name](source, polys), expected, name)


def cases(kinds, ways, steps="", tag="", **options):
    """Expand file layouts, source constructors and transformations into pytest cases."""
    for kind in kinds.split():
        for how in ways.split():
            known = DATA if how in DATASETS else FRAME
            for name in steps.split() or DATA:
                id = "-".join(filter(None, [kind, how, name, tag]))
                yield pytest.param(kind, how, known[name], options, id=id)


def table(rows):
    assert len({row.id for row in rows}) == len(rows), "duplicate case"
    return pytest.mark.parametrize("kind,how,step,options", rows)


near = functools.partial(cases, only=ROW_CHECKS)
READ, NEAR = " ".join(STEPS | MASKS), " ".join(NEAR_STEPS | NEAR_MASKS)
GENE_FILTERS = "not-listed not-starts"
NAMED, TESTED = f"plain policy {GENE_FILTERS}", "plain policy not-ge ne nested"
MOVED, FEW = "plain policy times-tenth", "plain policy"
PLAINLY = {"dataframe.convert-string": False}
EVERY, COUNTS = tuple(CALLS), ("aggregate",)
CROWDED = {"cells": 150, "half": 1.7, "grid": 1, "only": ("overlap",)}
EDGE = {"half": 1.0, "only": ("options",)}
HOSTED = {"sizes": _readers.OUTGROWN, "only": COUNTS}  # the counts in host memory
RESULTS = [  # at the small sizes, and some in one batch, as cuspa ships them
    *cases("text", "split", READ),
    *cases("text", "split", "policy", "one-batch", sizes=()),
    *near("text", "whole", NEAR),
    *near("text", "whole", "unaligned", raises=EVERY),
    *cases("text unnamed", "whole", "xy-alone", raises=COUNTS),
    *cases("unnamed", "split directory", FEW, raises=COUNTS),
    *cases("located", "parsed", MOVED + " times-two not-listed not-starts box"),
    *near("located", "parsed", "times-numpy affine swapped other-frame"),
    *near("located", "keyed", NAMED + " times-tenth"),
    *cases("pages large odd-names null-names", "split", NAMED),
    *cases("category", "whole", NAMED + " not-ge ne equal times-tenth"),
    *cases("category", "paired listed one", "policy not-listed"),
    *cases("category", "whole", FEW + " not-listed", "host", **HOSTED),
    *near("mixed-gene", "whole", FEW + " not-listed"),
    # A frame lists no category of an Arrow dictionary without pandas metadata.
    *cases("dictionary", "whole", "not-listed"),
    *cases("mixed-gene", "whole", "not-starts", only=("assign", "overlap")),
    *cases("nan-qv", "split", TESTED + " equal"),
    *cases("null-flag", "split", "plain not-ge ne equal"),
    *near("null-flag", "whole", "policy nested"),
    *near("null-flag", "whole", "flag", raises=EVERY),
    *near("null-qv mixed-qv", "whole", TESTED + " equal"),
    *cases("double null-x", "split", MOVED),
    *near("double null-x", "whole", "times-numpy affine"),
    *near("mixed-x", "whole", MOVED + " affine"),
    *cases("on-edge", "split directory", FEW, "edge", **EDGE),
    *cases("on-edge", "split directory", FEW, "edge-one-batch", sizes=(), **EDGE),
    *cases("long", "whole", FEW + " not-listed times-tenth"),
    *cases("long", "directory", "not-listed"),
    # Cross the 64-candidate mask and pair page boundaries.
    *cases("text", "split directory", FEW, "crowded", **CROWDED),
    *cases("long", "directory", "plain", "crowded", **CROWDED),
    *cases("text long", "directory", "plain", "host-crowded", **(CROWDED | HOSTED)),
    *cases("text long", "split directory", "policy", "apart", half=1e-6),
    *cases(
        "pages odd-names null-names", "split directory", GENE_FILTERS, "host", **HOSTED
    ),
    *cases("gaps long double large", "whole directory", "policy", "host", **HOSTED),
    *cases("text", "one", "policy", "host-fewer", num_genes=7, raises=COUNTS, **HOSTED),
    # A row group that does not decode: every call raises as the rows do.
    *cases("noise", "split directory", "plain", raises=EVERY),
    # Files that pandas labels otherwise or does not read, and an unsorted index.
    *near("relabelled", "whole", "policy times-tenth"),
    *near("ranged late-bytes late-index", "whole", "policy", raises=ROW_CHECKS),
    *near("unsorted", "divided", "policy times-tenth"),
    *cases("hive", "hive", FEW + " of-last"),
    *cases("gaps", "split", NAMED + " not-ge ne times-tenth int-cut equal"),
    *cases("many", "split", MOVED),
    *cases("text", "whole paired listed one element", "not-listed times-tenth"),
    *near("text", "nullable arrow", NAMED + " times-tenth"),
    *near("text", "merged pruned indexed arrow-files", "policy"),
    # Repeated files must stay in Dask partition order.
    *cases("text", "twice", FEW),
    *cases("many gaps", "whole listed", FEW),
    *near("mixed-x mixed-gene mixed-qv", "listed", FEW),
    *near("null-flag null-qv", "nullable arrow", "policy not-ge"),
    *near("nan-qv", "pruned", "plain ne"),
    *cases("text double", "split", MOVED, "float64", dtype="float64"),
    *near("text double", "whole", "affine", "float64", dtype="float64"),
    *cases("text double", "directory", FEW, "float64", dtype="float64"),
    *cases("text", "split directory", FEW, "wide-stream", half=3.0, stream=1),
    *cases("text", "split", FEW, "str", config=PLAINLY),
    *near("text", "whole", "not-listed starts isna", "str", config=PLAINLY),
    *cases("text", "whole directory", FEW, "tight", limit=1 << 12, raises=LOADS),
    *cases("text", "split", MOVED, "short", limit=1 << 20),
    *cases("text", "split directory", "policy", "sized", num_cells=15, num_genes=25),
    *cases("text", "split directory", "policy", "fewer", num_genes=7, raises=COUNTS),
    *cases("text", "split directory", "policy", "wider", num_genes=40, raises=COUNTS),
    *cases("text", "split directory", "policy", "small", num_cells=5, raises=COUNTS),
    *cases("text", "directory"),
    *cases("located double mixed-x null-x whole-x", "directory", "of-x"),
    # Vary each schema with filters on the affected columns. The plain text
    # fixture above already exercises all Arrow expressions.
    *cases("nan-qv null-qv mixed-qv", "directory", "policy not-ge ne"),
    *cases("null-flag double located mixed-x null-x", "directory", "policy"),
    *cases("many gaps hive", "directory", FEW),
    *cases("ranged late-bytes late-index unsorted", "directory", "plain"),
    *cases(
        "pages large odd-names null-names mixed-gene",
        "directory",
        "not-listed null not-starts",
    ),
    *cases("category dictionary", "directory", "policy not-listed null"),
    *cases("category dictionary", "directory", "not-starts", raises=XY),
    *cases("text", "file repeated", "plain not-listed null not-starts"),
    *cases("text", "files subsets encoded", "policy not-listed"),
    *cases("text", "encoded", "not-starts", raises=XY),
    *cases("many gaps mixed-x mixed-gene mixed-qv", "files subsets", "policy"),
    *cases("mixed-gene", "files", "not-starts", raises=XY),
]


@pytest.mark.filterwarnings("ignore:(Boolean Series key|The index of the dataframe)")
@pytest.mark.filterwarnings("ignore:ExternalStream is deprecated")  # of CuPy
@table(RESULTS)
def test_lazy_points_answer_as_their_rows(files, monkeypatch, kind, how, step, options):
    opts = options.copy()
    _readers.resize(monkeypatch, opts.pop("sizes", _readers.SMALL))
    stream = cp.cuda.Stream(null=not opts.pop("stream", False))
    with dask.config.set(opts.pop("config", {})), stream:
        check(step(OPEN[how](files(kind))), **opts)


def test_the_polygons_hold_part_of_the_points(files):
    """The fixtures must include misses, unique hits and overlapping squares."""
    rows, polys = computed(OPEN["split"](files("text"))), polygons()
    labels, pairs = CALLS["assign"](rows, polys), CALLS["overlap"](rows, polys)
    assert 0 < (labels >= 0).sum() < min(len(labels), len(pairs))


def test_rows_in_memory_need_no_arrow(files, monkeypatch):
    rows, polys = computed(OPEN["whole"](files("category"))), polygons()
    want = {name: CALLS[name](rows, polys) for name in XY}
    for name in tuple(sys.modules):
        if name.split(".")[0] == "pyarrow":
            monkeypatch.setitem(sys.modules, name, None)
    for name in XY:
        same(CALLS[name](rows, polys), want[name], name)


# Check which path produced the answer at the default batch size.
staged = functools.partial(cases, reader=ROW_GROUPS)
fallback = functools.partial(cases, reader=BATCHES)
READERS = [
    # Check defaults, capped device memory and Parquet layouts.
    *staged("text", "element directory rooted", FEW),
    *staged("text", "element directory", "plain", "capped", limit=1 << 26),
    *staged("text", "merged", "plain"),  # pieces of two files
    *staged("text", "element", "times-one not-starts not-listed"),
    *staged("text", "split whole listed", "nested times-left"),
    *staged("text", "whole", "starts listed equal differs sixteen"),
    *staged("text", "directory", "listed differs starts-cast"),
    *staged("located", "parsed", MOVED),
    *staged("double large pages gaps many", "paired directory", FEW),
    *staged("null-x", "whole directory", FEW),  # x missing in rows
    *staged("text", "files subsets", "not-listed null chained"),
    *staged("category dictionary", "directory", "plain"),
    # Dask expressions or reader settings that require partition reads.
    *fallback("text", "whole", "two-filters scale-of-filter affine divided"),
    *fallback("text", "whole", "times-numpy times-huge swapped columns seventeen"),
    *fallback("text", "whole", "float-unheld numpy-double int-float ends"),
    *fallback("text", "whole", "starts-na listed-none two-columns categories"),
    *fallback("text", "nullable arrow pruned indexed", "plain"),
    *fallback("located", "keyed", "plain"),
    # Files that are not alike, a tested number that is missing, x in integers.
    *fallback("mixed-x mixed-gene", "whole directory", "policy"),
    *fallback("null-qv", "whole", "policy"),
    *fallback("whole-x", "directory", FEW),
    *fallback("text", "encoded", FEW),
    *fallback("hive", "hive", FEW),
    *fallback("text", "directory", "union in-memory nothing"),
    # Planner thresholds depend on group size, partition count and gene loading.
    *fallback("text", "whole directory", "plain", "giant", sizes=_readers.GIANT),
    *fallback("text", "directory", "plain policy", "many", sizes=_readers.MANY),
    *fallback("text", "whole", "policy times-two", "many", sizes=_readers.MANY),
    *staged("text", "whole subsets", "plain", "many", sizes=_readers.MANY),
    *staged("text", "split", "plain policy", "many", sizes=_readers.MANY),
    *staged("text", "whole", "policy", "ample", sizes=_readers.AMPLE),
    *fallback("text", "whole", "policy", sizes=_readers.NAMES, named=ROW_GROUPS),
    # Dictionary and categorical columns.
    *staged("category dictionary", "whole split", FEW),
    *staged("category", "element", "plain not-listed equal"),
    *fallback("category", "whole", "not-starts"),
    # Filtering on gene text forces a fallback only for calls that load names.
    *staged("text", "directory", "not-starts", named=BATCHES),
]


@pytest.mark.filterwarnings("ignore:(Boolean Series key|The index of the dataframe)")
@table(READERS)
def test_who_reads_the_points(files, monkeypatch, kind, how, step, options):
    _readers.resize(monkeypatch, options.get("sizes", ()))
    source = step(OPEN[how](files(kind)))
    rows = computed(source)
    for name in (*XY, "load32") if hasattr(source, "get_partition") else XY:
        named = name in ("aggregate", "load32")
        stated = options.get("named", options["reader"]) if named else options["reader"]
        polys = polygons()
        with _readers.watch() as watch, room(options.get("limit", 0)):
            got = CALLS[name](source, polys)
        assert watch.seen == [stated], name
        assert name == "load32" or polys.index is not None, f"{name}: no index"
        same(got, CALLS[name](rows, polys), name)


# Expected reader transitions after injected failures.
HANDED, STAYED, GIVEN = [GAVE_UP, BATCHES], [ROW_GROUPS], (*XY, "both", "filled")
ONCE, TWICE = [HOST, *STAYED], [HOST, HOST, *STAYED]
NO_ROOM, ANY, LOADER = [HANDED, [HOST, HOST, *HANDED]], (*GIVEN, "load32"), ("load32",)
FAULTS = {
    "decode-first": ("decode", 0.0, ANY, [HANDED]),
    "decode-middle": ("decode", 0.5, ANY, [HANDED]),
    "decode-last": ("decode", 1.0, ANY, [HANDED]),
    "rewritten": ("rewritten", 0.5, ANY, [HANDED]),
    "memory-first": ("memory", 0.0, GIVEN, NO_ROOM),
    "memory-middle": ("memory", 0.5, ANY, NO_ROOM),
    "memory-late": ("memory", 0.9, ANY, NO_ROOM),
    "memory-last": ("memory", 1.0, ANY, NO_ROOM),
    "runtime-middle": ("runtime", 0.5, ANY, NO_ROOM),
    # A page of pairs without room ends the read: it is not halved for every batch.
    "page-last": ("page", 1.0, ("overlap", "both"), [HANDED]),
    "labels": ("labels", 0.0, ("assign", "both"), [[BATCHES]]),
    # Any reader needs the arrays of the transcripts, and threads: the call raises.
    "result": ("memory", 0.0, LOADER, [[GAVE_UP, "OutOfMemoryError"]]),
    "thread": ("thread", 0.0, ANY, [["RuntimeError"]]),
    # A merge or a batch without room on the device leaves the counts to host
    # memory, two batches a step. One without room there leaves one a step.
    "merge-first": ("merge", 0.0, COUNTS, [ONCE]),
    "merge-last": ("merge", 1.0, COUNTS, [ONCE]),
    "batch-first": ("batch", 0.0, COUNTS, [ONCE]),
    "batch-last": ("batch", 1.0, COUNTS, [ONCE]),
    "host-batch-middle": ("batch", 0.5, COUNTS, [TWICE]),
    "host-batch-last": ("batch", 1.0, COUNTS, [TWICE]),
    "host-decode": ("decode", 1.0, COUNTS, [[HOST, *HANDED]]),
    "host-memory": ("memory", 0.5, COUNTS, [[HOST, HOST, *HANDED]]),
}


def failure_cases():
    # Exercise every fault once, and repeat mid-read failures on scaled,
    # filtered and multi-page inputs.
    for scenario in FAULTS:
        case = functools.partial(cases, tag=scenario, fault=scenario)
        yield from case("text", "whole", "policy")
        if scenario in (
            "thread",
            "decode-middle",
            "memory-late",
            "page-last",
            "host-decode",
            "host-memory",
        ):
            yield from case("text", "whole", "times-tenth")
            yield from case("text", "directory", "not-listed")
            yield from case("long", "directory", "plain")


@table(list(failure_cases()))
def test_reader_recovery(files, monkeypatch, kind, how, step, options):
    scenario = options["fault"]
    host = scenario.startswith("host-")
    _readers.resize(monkeypatch, _readers.OUTGROWN if host else _readers.SMALL)
    fault, at, names, outcomes = FAULTS[scenario]
    source, polys = step(OPEN[how](files(kind))), polygons()
    rows = computed(source)

    def filled(points, polys):
        """The labels in an array of the caller, which the call returns."""
        out = np.full(len(rows), -7, np.int32)
        assert cs.tl.assign_points(points, polys, out=out) is out
        return out

    calls = CALLS | {"filled": filled}
    for name in names:
        if name == "load32" and how in DATASETS:
            continue
        want = calls[name](rows, polys)
        with _readers.watch() as whole:
            same(calls[name](source, polys), want, name)
        stays = ONCE if host else STAYED
        assert whole.seen == stays and not whole.left, f"{name}: {whole.seen}"
        with _readers.watch(fault, at, whole) as failed:
            try:
                same(calls[name](source, polys), want, name)
            except (MemoryError, RuntimeError) as error:
                failed.seen.append(type(error).__name__)
        assert failed.met and failed.seen in outcomes, f"{name}: {failed.seen}"
        assert not failed.left, f"{name}: {failed.left} workers outlive their read"


@pytest.mark.parametrize("source", ["whole", "directory"])
def test_filter_planning_out_of_memory_uses_bounded_reader(files, monkeypatch, source):
    read = RowGroups.read
    failures = []

    def limited(self, i, columns=None, **kwargs):
        if columns is not None and "keep" in columns and i == 1:
            failures.append(i)
            raise pa.ArrowMemoryError("no room for the filter mask")
        return read(self, i, columns, **kwargs)

    monkeypatch.setattr(RowGroups, "read", limited)
    points = OPEN[source](files("text"))
    check(good(points) if source == "whole" else DATA["policy"](points))
    assert failures


def test_collect_host_unknown_size_coerces_dtype_and_non_contiguous():
    a = np.arange(6, dtype=np.int64)[::2]  # non-C-contiguous + wrong dtype
    b = np.array([[10, 20], [30, 40]], dtype=np.int32)[:, 1]  # non-contiguous
    got = _collect_host([a, np.empty(0, np.int32), b], np.int32)
    assert got.dtype == np.int32
    np.testing.assert_array_equal(got, np.array([0, 2, 4, 20, 40], dtype=np.int32))


def test_encode_null_dictionary_entries_map_to_minus_one():
    dictionary = pa.array(["A", None, "B"], type=pa.string())
    indices = pa.array([0, 1, 2, None, 1], type=pa.int32())
    chunked = pa.chunked_array([pa.DictionaryArray.from_arrays(indices, dictionary)])
    names = _staging.NameTable()
    codes = np.empty(len(chunked), np.int32)
    parts = _staging._encode(names, chunked, codes)
    assert names.names() == ["A", "B"]
    assert len(parts) == 1
    lut = parts[0][1]
    assert lut.tolist() == [0, -1, 1]
    assert codes.tolist() == [0, 1, 2, -1, 1]


def test_host_pairs_zero_pairs_closes_mmap():
    pairs = _staging.HostPairs(Mock(), 10)
    mapping = pairs._map
    assert not mapping.closed
    out = pairs.finish()
    assert out.shape == (0, 2) and out.dtype == np.int64
    assert mapping.closed


def test_host_points_accepts_pyarrow_table():
    table = pa.table({"x": [1.0, 2.5, 3.0], "y": [4.0, 5.5, 6.0]})
    blocks = list(host_points(table, rows=2, dtype=np.float32))
    coords = np.concatenate(blocks, axis=0)
    assert coords.dtype == np.float32
    np.testing.assert_allclose(coords, [[1.0, 4.0], [2.5, 5.5], [3.0, 6.0]])
