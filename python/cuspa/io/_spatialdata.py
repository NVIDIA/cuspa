# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpatialData ↔ cuspa adapters."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from ._geoarrow import from_geopandas
from ._points import (
    _computed,
    _is_dask,
    _parquet_source,
    _partitions,
    _settled,
    _steps,
    _string_gene,
)

if TYPE_CHECKING:
    from .._types import Polygons


class Transcripts(NamedTuple):
    """Transcript coordinates and gene metadata from SpatialData.

    Attributes
    ----------
    xy
        Device tensor of shape ``(N, 2)``.
    gene_ids
        Optional device ``int32[N]`` of gene indices (from a categorical
        encoding of ``gene_column``), or ``None`` if no gene column.
    gene_names
        List of gene names in category order, so ``gene_names[gene_ids[i]]``
        recovers the original string. ``None`` if no gene column.
    """

    xy: Any
    gene_ids: Any | None
    gene_names: list[str] | None


def _require_cupy() -> Any:
    try:
        import cupy as cp
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "cuspa.io adapters need cupy for the GPU transfer. "
            "Install the CuPy package matching your CUDA runtime."
        ) from e
    return cp


def from_spatialdata(sdata: Any, shape_key: str, *, dtype: Any = None) -> Polygons:
    """Convert a SpatialData ShapesModel element to :class:`Polygons`.

    Parameters
    ----------
    sdata
        A ``spatialdata.SpatialData`` object.
    shape_key
        Name of a shapes element. ``sdata[shape_key]`` must be a GeoDataFrame
        whose ``geometry`` column contains Shapely ``Polygon`` geometries.
    dtype
        Floating-point dtype for the coordinate tensor. Defaults to
        ``cupy.float32``.

    Returns
    -------
    :class:`cuspa.Polygons`
    """
    cp = _require_cupy()
    if dtype is None:
        dtype = cp.float32

    gdf = sdata[shape_key]
    if not hasattr(gdf, "geometry"):
        raise TypeError(
            f"sdata[{shape_key!r}] is not a shapes element (expected a GeoDataFrame)"
        )

    return from_geopandas(gdf, dtype=dtype)


def _as_genes(column):
    """Return a gene column with an Arrow dictionary as pandas categories."""
    import pandas as pd

    if isinstance(column.dtype, pd.ArrowDtype):
        import pyarrow as pa

        if pa.types.is_dictionary(column.dtype.pyarrow_dtype):
            return column.astype("category")
    return column


def _encoded(part, gene_column, dtype):
    """Return the coordinates of a pandas frame, and its genes as codes of names.

    Returns ``(xy, codes, genes)``, where the genes are as of :func:`_listed`.
    """
    import numpy as np
    import pandas as pd

    xy = np.empty((len(part), 2), dtype=dtype)
    xy[:, 0], xy[:, 1] = part["x"], part["y"]
    if gene_column is None:
        return xy, None, None
    genes = _as_genes(part[gene_column])
    held = pd.Categorical(genes)
    return xy, held.codes.astype(np.int32, copy=False), _listed(genes, held)


def _listed(genes, held):
    """Return the names of a gene column, the places of those that occur, and its kind.

    The kind tells whether the column lists its names. They are then all of the
    list, in its order.
    """
    import numpy as np
    import pandas as pd

    counts = np.bincount(held.codes.astype(np.int64) + 1, minlength=1)
    categorical = isinstance(genes.dtype, pd.CategoricalDtype)
    return held.categories, counts[1:].nonzero()[0], categorical


class _Names:
    """Genes of partitions that each number their own names."""

    def __init__(self):
        self._ids = {}  # by name, in the order in which the partitions list them
        self._used = set()
        self._text = False
        self._last = None

    def __len__(self):
        return len(self._ids)

    def add(self, names, used, categorical):
        """Take the genes of a partition; return the id of each of its names."""
        import numpy as np

        if self._last is None or not names.equals(self._last[0]):
            ids = [self._ids.setdefault(name, len(self._ids)) for name in names]
            self._last = names, np.asarray(ids, np.int32)
        ids = self._last[1]
        self._text |= not categorical
        self._used.update(ids[used])
        return ids

    def finish(self):
        """Return the names of the result, and the place of each id among them."""
        import numpy as np
        import pandas as pd

        names = pd.Index(list(self._ids))
        if not self._text:
            # Listed names keep their order, also those that no row has.
            return names, np.arange(len(names), dtype=np.int32)
        # Next to partitions of text, the names that occur count, as in one of text.
        used = names[sorted(self._used)]
        names = pd.Categorical(used).categories
        return names, names.get_indexer(list(self._ids)).astype(np.int32)


def _gene_categories(frame, column):
    # The categories that Dask states may be those of the first partition alone,
    # or none. A frame, as Dask fails to read one column after categorize().
    found = _Names()
    for genes in _partitions(frame, (column,), partial(_part_genes, column=column)):
        found.add(*genes)
    return found.finish()[0]


def _part_genes(part, column):
    import pandas as pd

    genes = _as_genes(part[column])
    return _listed(genes, pd.Categorical(genes))


def _transcript_source(pts, gene_column, dtype):
    import numpy as np

    dtype = np.dtype(np.float32 if dtype is None else dtype)
    if callable(getattr(pts, "scanner", None)):
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.dataset as ds

        from ._points import _point_columns, _read_batches

        if not _string_gene(pts.schema, gene_column):
            raise ValueError(
                f"Arrow points must contain string gene column {gene_column!r}"
            )
        source = _point_columns(pts.schema)
        projection = {
            "x": ds.field(source["x"]),
            "y": ds.field(source["y"]),
            gene_column: ds.field(gene_column),
        }
        seen = set()
        for batch in _read_batches(pts, [gene_column], 1 << 20):
            genes = batch[gene_column]
            if pa.types.is_dictionary(genes.type):
                dictionary = genes.dictionary
                if len(dictionary) <= len(seen) and seen.issuperset(
                    dictionary.to_numpy(zero_copy_only=False)
                ):
                    continue
                # A dictionary can include unused entries. Confirm which IDs occur.
                values = pc.take(dictionary, pc.unique(genes.indices))
            else:
                values = pc.unique(genes)
            seen.update(values.drop_null().to_numpy(zero_copy_only=False))
        names = sorted(seen)
        vocabulary = pa.array(names, type=pa.string())

        def batches():
            for batch in _read_batches(pts, projection, 1 << 20):
                genes = batch[gene_column]
                if not pa.types.is_dictionary(genes.type):
                    genes = genes.dictionary_encode()
                lookup = pc.index_in(
                    genes.dictionary.cast(pa.string()), value_set=vocabulary
                )
                ids = pc.take(lookup, genes.indices)
                unknown = pc.and_(pc.is_null(lookup), pc.is_valid(genes.dictionary))
                if pc.any(pc.take(unknown, genes.indices)).as_py():
                    raise ValueError("genes changed while reading the dataset")
                if ids.null_count:
                    ids = pc.fill_null(ids, -1)
                xy = np.empty((len(batch), 2), dtype=dtype)
                xy[:, 0], xy[:, 1] = batch["x"], batch["y"]
                yield xy, ids.to_numpy(zero_copy_only=False)

        return batches, names

    columns = ["x", "y"]
    if "x" not in pts.columns or "y" not in pts.columns:
        raise ValueError("points must have 'x' and 'y' columns")
    categories = None
    if gene_column is not None and gene_column in pts.columns:
        categories = _gene_categories(pts, gene_column)
        if gene_column not in columns:
            columns.append(gene_column)
    encode = partial(
        _encoded, gene_column=None if categories is None else gene_column, dtype=dtype
    )

    def batches():
        for xy, codes, genes in _partitions(pts, columns, encode):
            ids = None
            if categories is not None:
                table = categories.get_indexer(genes[0]).astype(np.int32)
                ids = _renumbered(codes, table)
                if ((ids < 0) & (codes >= 0)).any():
                    raise ValueError(
                        "genes changed between two reads of the points frame, "
                        "as in a random step without a seed: call persist() first"
                    )
            for start in range(0, max(1, len(xy)), 1 << 20):
                rows = slice(start, start + (1 << 20))
                yield xy[rows], None if ids is None else ids[rows]

    return batches, None if categories is None else [str(x) for x in categories]


def _staged_transcripts(points, gene_column, cp, dtype):
    """Load Parquet-backed points by row group into device arrays of their size.

    Returns None where no plan says how, a batch finds no room on the device or
    a row group does not decode: the frame is then read as before.
    """
    import numpy as np

    from .. import _core
    from ._points import _row_groups
    from ._staging import Stage, Unreadable

    floats = np.dtype(dtype) in (np.float32, np.float64)
    plan = _row_groups(points, gene_column) if floats else None
    if plan is None:
        return None
    start = 0
    names = None
    # Every read needs these arrays: a device without room for them says so here.
    xy = cp.empty((sum(plan.rows), 2), dtype)
    ids = cp.empty(len(xy), cp.int32) if plan.gene else None
    try:
        with Stage(plan, cp, names=_core.NameTable() if plan.gene else None) as stage:
            for (x, y, *codes), parts in stage.columns():
                stop = start + len(x)
                # The device writes every row into its place in the result.
                _core.pack_xy(x, y, xy[start:stop], stage.stream.ptr)
                if codes:
                    stage.gene_ids(codes[0], parts, ids[start:stop])
                start = stop
            if ids is not None:
                names, rank = stage.genes()
                # In place: a second array of the ids may not fit the device.
                # A missing gene, -1, takes the entry appended for it.
                cp.take(cp.asarray(np.append(rank, np.int32(-1))), ids, out=ids)
    except (MemoryError, Unreadable):
        return None
    return Transcripts(xy, ids, names)


def _partition_transcripts(points, gene_column, cp, dtype):
    """Load points by partition, computing each once."""
    import numpy as np

    columns = tuple(dict.fromkeys(("x", "y", gene_column or "x")))
    encode = partial(_encoded, gene_column=gene_column, dtype=np.dtype(dtype))
    if _parquet_source(points) is not None:
        rows = len(points["x"])  # Files state their length.
        parts = _partitions(points, columns, encode)
    else:
        # Dask counts the rows of any other frame by computing it, and fails to
        # under some filters.
        parts = list(_partitions(points, columns, encode, together=True))
        rows = sum(len(part[0]) for part in parts)
    xy = cp.empty((rows, 2), dtype=dtype)
    ids = None if gene_column is None else cp.empty(rows, dtype=cp.int32)
    found = _Names()
    stop = 0
    for coords, codes, genes in parts:
        start, stop = stop, stop + len(coords)
        if stop > rows:
            break
        xy[start:stop].set(coords)
        if ids is not None:
            ids[start:stop].set(_renumbered(codes, found.add(*genes)))
    if stop != rows:
        raise ValueError("number of points changed while reading the points frame")
    if ids is None:
        return Transcripts(xy, None, None)
    names, places = found.finish()
    if (places != np.arange(len(places))).any():
        # In place: a second array of the ids may not fit the device.
        cp.take(cp.asarray(np.append(places, np.int32(-1))), ids, out=ids)
    return Transcripts(xy, ids, [str(name) for name in names])


def _renumbered(codes, table):
    """Return the entry of ``table`` for each code, and -1 for a missing gene."""
    import numpy as np

    if (table == np.arange(len(table))).all():
        return codes
    # The code -1 takes the entry appended for it.
    return np.append(table, np.int32(-1))[codes]


def transcripts_from_spatialdata(
    sdata: Any,
    points_key: str,
    *,
    gene_column: str | None = "feature_name",
    dtype: Any = None,
) -> Transcripts:
    """Extract an (xy, gene_ids, gene_names) triple from a SpatialData points element.

    Parameters
    ----------
    sdata
        A ``spatialdata.SpatialData`` object.
    points_key
        Name of a points element. ``sdata[points_key]`` is a
        ``dask.dataframe.DataFrame`` with at least ``x`` and ``y`` columns.
    gene_column
        Column name holding the per-transcript gene label. Values are encoded
        as a categorical and emitted as ``int32`` codes suitable for
        :func:`cuspa.tl.aggregate_to_cells`. Set to ``None`` to skip.
    dtype
        Floating-point dtype for the xy tensor. Defaults to ``cupy.float32``.

    Returns
    -------
    :class:`Transcripts`

    Notes
    -----
    Where the files allow, points read from Parquet into ``float32`` or
    ``float64`` are decoded by row group on worker threads, also under one row
    filter or with scaled coordinates, where a gene column that is read is text.
    Other points read from Parquet, such as those with a categorical gene column,
    are read once, a few partitions at a time. The columns of any other frame are
    computed once and held in host memory meanwhile.
    """
    cp = _require_cupy()
    if dtype is None:
        dtype = cp.float32

    pts = sdata[points_key]
    if _is_dask(pts) and not len(pts.columns):
        pts = _settled(pts, ())
    if _is_dask(pts):
        # Parquet-backed points are read by row group where a plan says how:
        # before Dask counts the rows, for which it computes a filtered frame once.
        gene = (
            gene_column
            if gene_column is not None and gene_column in pts.columns
            else None
        )
        staged = _staged_transcripts(pts, gene, cp, dtype)
        if staged is not None:
            return staged
        if {"x", "y"} <= set(pts.columns):
            if _steps(pts) != "whole":
                return _partition_transcripts(pts, gene, cp, dtype)
            columns = dict.fromkeys(("x", "y") if gene is None else ("x", "y", gene))
            pts = _computed(pts, tuple(columns))
        batches, names = _transcript_source(pts, gene_column, dtype)
        xy = cp.empty((len(pts["x"]), 2), dtype=dtype)
        ids = None if names is None else cp.empty(len(xy), dtype=cp.int32)
        stop = 0
        for coords, codes in batches():
            start, stop = stop, stop + len(coords)
            if stop > len(xy):
                raise ValueError(
                    "number of points changed while reading the points frame"
                )
            xy[start:stop].set(coords)
            if ids is not None:
                ids[start:stop].set(codes)
        if stop != len(xy):
            raise ValueError("number of points changed while reading the points frame")
        return Transcripts(xy, ids, names)
    if callable(getattr(pts, "compute", None)):
        pts = pts.compute()

    if "x" not in pts.columns or "y" not in pts.columns:
        raise ValueError(
            f"sdata[{points_key!r}] must have 'x' and 'y' columns; got {list(pts.columns)}"
        )

    xy_host = pts[["x", "y"]].to_numpy()
    xy = cp.ascontiguousarray(cp.asarray(xy_host, dtype=dtype))

    if gene_column is None or gene_column not in pts.columns:
        return Transcripts(xy=xy, gene_ids=None, gene_names=None)

    col = pts[gene_column]
    # Stable int32 encoding via pandas categorical.
    if str(col.dtype) == "category":
        cat = col
    else:
        cat = col.astype("category")
    codes = cat.cat.codes.to_numpy().astype("int32", copy=False)
    gene_ids = cp.asarray(codes)
    gene_names = [str(x) for x in cat.cat.categories]
    return Transcripts(xy=xy, gene_ids=gene_ids, gene_names=gene_names)
