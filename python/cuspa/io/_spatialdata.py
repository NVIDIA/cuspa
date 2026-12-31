# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpatialData ↔ cuspa adapters."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from ._geoarrow import from_geopandas
from ._points import (
    _is_dask,
    _parquet_source,
    _partitions,
    _settled,
    _steps,
    _string_gene,
)

if TYPE_CHECKING:
    from types import EllipsisType

    from .._types import Polygons


class Transcripts(NamedTuple):
    """Transcript coordinates and gene metadata from SpatialData.

    Attributes
    ----------
    xy
        Device tensor of shape ``(N, 2)``.
    gene_ids
        Optional device ``int32[N]`` of gene indices (from a categorical
        encoding of ``gene_column``), or ``None`` if ``gene_column=None``.
        Transcripts with missing gene labels are encoded as ``-1`` and ignored
        by :func:`cuspa.tl.aggregate_to_cells`.
    gene_names
        List of gene names in category order, so ``gene_names[gene_ids[i]]``
        recovers the original string for non-negative ``gene_ids[i]``.
        ``None`` if ``gene_column=None``.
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

    if not isinstance(column.dtype, pd.ArrowDtype):
        return column
    import numpy as np
    import pyarrow as pa

    dtype = column.dtype.pyarrow_dtype
    if not pa.types.is_dictionary(dtype):
        return column

    # Arrow cannot unify dictionaries with null entries, and pandas may ask
    # for a zero-copy view of nullable indices. Remap only the dictionaries,
    # keeping unused names in declaration order across chunks.
    names = {}
    codes = np.empty(len(column), np.int32)
    start = 0
    for chunk in column.array.__arrow_array__().iterchunks():
        lookup = pa.array(
            [
                -1 if pd.isna(name) else names.setdefault(name, len(names))
                for name in chunk.dictionary.to_pylist()
            ],
            type=pa.int32(),
        )
        stop = start + len(chunk)
        codes[start:stop] = lookup.take(chunk.indices).fill_null(-1).to_numpy()
        start = stop
    genes = pd.Categorical.from_codes(
        codes, categories=list(names), ordered=dtype.ordered
    )
    return pd.Series(genes, index=column.index, name=column.name)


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

    dtype = np.dtype(dtype)
    if callable(getattr(pts, "scanner", None)):
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.dataset as ds

        from ._points import _point_columns, _read_batches

        if not _string_gene(pts.schema, gene_column):
            raise ValueError(
                f"Arrow points must contain string gene column {gene_column!r}"
            )

        def strings(values):
            # Some Arrow versions cannot take from a string_view array or
            # return an empty string for a null in unique(). Convert only the
            # values of a dictionary, keeping its indices and nulls intact.
            if hasattr(pa, "string_view") and values.type == pa.string_view():
                try:
                    return values.cast(pa.string())
                except pa.ArrowNotImplementedError:  # PyArrow 16 and 17
                    return pa.array(values.to_pylist(), pa.string())
            return values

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
                dictionary = strings(genes.dictionary)
                if len(dictionary) <= len(seen) and seen.issuperset(
                    dictionary.to_numpy(zero_copy_only=False)
                ):
                    continue
                # A dictionary can include unused entries. Confirm which IDs occur.
                values = pc.take(dictionary, pc.unique(genes.indices))
            else:
                values = pc.unique(strings(genes))
            seen.update(values.drop_null().to_numpy(zero_copy_only=False))
        names = sorted(seen)
        vocabulary = pa.array(names, type=pa.string())

        def batches():
            for batch in _read_batches(pts, projection, 1 << 20):
                genes = batch[gene_column]
                if not pa.types.is_dictionary(genes.type):
                    genes = strings(genes).dictionary_encode()
                dictionary = strings(genes.dictionary).cast(pa.string())
                lookup = pc.index_in(dictionary, value_set=vocabulary)
                ids = pc.take(lookup, genes.indices)
                unknown = pc.and_(pc.is_null(lookup), pc.is_valid(dictionary))
                if pc.any(pc.take(unknown, genes.indices)).as_py():
                    raise ValueError("genes changed while reading the dataset")
                if ids.null_count:
                    ids = pc.fill_null(ids, -1)
                xy = np.empty((len(batch), 2), dtype=dtype)
                xy[:, 0], xy[:, 1] = batch["x"], batch["y"]
                yield xy, ids.to_numpy(zero_copy_only=False)

        return batches, names

    if "x" not in pts.columns or "y" not in pts.columns:
        raise ValueError("points must have 'x' and 'y' columns")
    categories = _gene_categories(pts, gene_column)
    columns = tuple(dict.fromkeys(("x", "y", gene_column)))
    encode = partial(_encoded, gene_column=gene_column, dtype=dtype)

    def batches():
        for xy, codes, genes in _partitions(pts, columns, encode):
            table = categories.get_indexer(genes[0]).astype(np.int32)
            ids = _renumbered(codes, table)
            if ((ids < 0) & (codes >= 0)).any():
                raise ValueError(
                    "genes changed between two reads of the points frame, "
                    "as in a random step without a seed: call persist() first"
                )
            for start in range(0, max(1, len(xy)), 1 << 20):
                rows = slice(start, start + (1 << 20))
                yield xy[rows], ids[rows]

    return batches, [str(x) for x in categories]


def _default_gene_column(points: Any) -> str:
    """Return SpatialData's ``feature_key`` metadata if present, else ``'feature_name'``."""
    attrs = getattr(points, "attrs", None)
    if isinstance(attrs, Mapping):
        sd_attrs = attrs.get("spatialdata_attrs")
        if isinstance(sd_attrs, Mapping):
            key = sd_attrs.get("feature_key")
            if isinstance(key, str):
                return key
    return "feature_name"


def _staged_transcripts(points, gene_column, cp, dtype):
    """Load Parquet-backed points by row group into device arrays of their size.

    Returns None where no plan says how, a batch finds no room on the device or
    a row group does not decode: the frame is then read as before.
    """
    import numpy as np

    from ._points import _row_groups
    from ._staging import NameTable, Stage, Unreadable

    floats = np.dtype(dtype) in (np.float32, np.float64)
    plan = _row_groups(points, gene_column) if floats else None
    if plan is None:
        return None
    # One kernel: assigning the two columns takes two, and longer.
    interleave = cp.ElementwiseKernel(
        "S x, S y", "raw T xy", "xy[2 * i] = x; xy[2 * i + 1] = y;", "cuspa_interleave"
    )
    start = 0
    names = None
    # Every read needs these arrays: a device without room for them says so here.
    xy = cp.empty((sum(plan.rows), 2), dtype)
    ids = cp.empty(len(xy), cp.int32) if plan.gene else None
    try:
        with Stage(plan, cp, names=NameTable() if plan.gene else None) as stage:
            for (x, y, *codes), parts in stage.columns():
                stop = start + len(x)
                # The device writes every row into its place in the result.
                interleave(x, y, xy[start:stop])
                if codes:
                    stage.gene_ids(codes[0], parts, ids[start:stop])
                start = stop
            if ids is not None:
                names, rank = stage.genes()
                # In place: a second array of the ids may not fit the device.
                # A missing gene, -1, takes the entry appended for it.
                cp.take(cp.asarray(np.append(rank, np.int32(-1))), ids, out=ids)
            missing = stage.missing
    except (MemoryError, Unreadable):
        return None
    return Transcripts(xy, ids, names), missing


def _partition_transcripts(points, gene_column, cp, dtype):
    """Size the device output before uploading the encoded partitions."""
    import numpy as np

    columns = ("x", "y")
    if gene_column is not None and gene_column not in columns:
        columns += (gene_column,)
    encode = partial(_encoded, gene_column=gene_column, dtype=np.dtype(dtype))
    parts = _partitions(points, columns, encode)
    if _parquet_source(points) is not None:
        rows = len(points["x"])  # Files state their length.
    elif _steps(points) == "rows":
        # Count in bounded groups with the same projection as the upload.
        # Parquet metadata can rename x and y, so reading x alone may fail.
        rows = sum(_partitions(points, columns, len))
    else:
        # Arbitrary transforms (e.g. sampling) may give different rows on replay.
        parts = list(parts)
        rows = sum(len(part[0]) for part in parts)
    xy = cp.empty((rows, 2), dtype=dtype)
    ids = None if gene_column is None else cp.empty(rows, dtype=cp.int32)
    found = _Names()
    stop = 0
    missing = 0
    for coords, codes, genes in parts:
        start, stop = stop, stop + len(coords)
        if stop > rows:
            break
        xy[start:stop].set(coords)
        if ids is not None:
            missing += int((codes < 0).sum())
            ids[start:stop].set(_renumbered(codes, found.add(*genes)))
    if stop != rows:
        raise ValueError("number of points changed while reading the points frame")
    if ids is None:
        return Transcripts(xy, None, None), 0
    names, places = found.finish()
    if (places != np.arange(len(places))).any():
        # In place: a second array of the ids may not fit the device.
        cp.take(cp.asarray(np.append(places, np.int32(-1))), ids, out=ids)
    return Transcripts(xy, ids, [str(name) for name in names]), missing


def _renumbered(codes, table):
    """Return the entry of ``table`` for each code, and -1 for a missing gene."""
    import numpy as np

    if (table == np.arange(len(table))).all():
        return codes
    # The code -1 takes the entry appended for it.
    return np.append(table, np.int32(-1))[codes]


def _warn_missing_genes(missing: int, points_key: str, gene_column: str) -> None:
    if missing:
        warnings.warn(
            f"sdata[{points_key!r}][{gene_column!r}] contains {missing} "
            f"transcript{'s' if missing != 1 else ''} with missing gene labels "
            "(encoded as gene_id -1 and ignored by aggregate_to_cells).",
            UserWarning,
            stacklevel=3,
        )


def transcripts_from_spatialdata(
    sdata: Any,
    points_key: str,
    *,
    gene_column: str | None | EllipsisType = ...,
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
        Column name holding the per-transcript gene label. By default, uses
        ``sdata[points_key].attrs["spatialdata_attrs"]["feature_key"]`` when
        present, falling back to ``"feature_name"``. Values are encoded as a
        categorical and emitted as ``int32`` codes suitable for
        :func:`cuspa.tl.aggregate_to_cells`; missing values are encoded as
        ``-1`` (with a ``UserWarning`` reporting how many were missing) and
        ignored during aggregation. Set to ``None`` to skip loading gene
        labels.
    dtype
        Floating-point dtype for the xy tensor. Defaults to ``cupy.float32``.

    Returns
    -------
    :class:`Transcripts`

    Raises
    ------
    ValueError
        If ``x`` or ``y`` is missing, or if ``gene_column`` is not ``None``
        and the column does not exist in ``sdata[points_key]``.

    Notes
    -----
    Where the files allow, points read from Parquet into ``float32`` or
    ``float64`` are decoded by row group on worker threads, also under one row
    filter or with scaled coordinates, where a gene column that is read is text or
    categories of text. Other row-wise Parquet reads use bounded groups of
    partitions and may count rows before loading them. For other transforms
    cuSpa holds the computed columns in host memory to avoid recomputation.
    """
    cp = _require_cupy()
    if dtype is None:
        dtype = cp.float32

    pts = sdata[points_key]
    gene = _default_gene_column(pts) if gene_column is ... else gene_column
    if _is_dask(pts) and not len(pts.columns):
        pts = _settled(pts, ())
    if _is_dask(pts):
        if not {"x", "y"} <= set(pts.columns):
            raise ValueError(
                f"sdata[{points_key!r}] must have 'x' and 'y' columns; "
                f"got {list(pts.columns)}"
            )
        if gene is not None and gene not in pts.columns:
            raise ValueError(
                f"sdata[{points_key!r}] has no gene column {gene!r}; "
                f"available columns: {list(pts.columns)}. "
                "Pass gene_column=None to skip loading gene labels."
            )
        # Parquet-backed points are read by row group where a plan says how:
        # before Dask counts the rows, for which it computes a filtered frame once.
        staged = _staged_transcripts(pts, gene, cp, dtype)
        if staged is not None:
            result, missing = staged
        else:
            result, missing = _partition_transcripts(pts, gene, cp, dtype)
        if gene is not None:
            _warn_missing_genes(missing, points_key, gene)
        return result
    if callable(getattr(pts, "compute", None)):
        pts = pts.compute()

    if "x" not in pts.columns or "y" not in pts.columns:
        raise ValueError(
            f"sdata[{points_key!r}] must have 'x' and 'y' columns; got {list(pts.columns)}"
        )
    if gene is not None and gene not in pts.columns:
        raise ValueError(
            f"sdata[{points_key!r}] has no gene column {gene!r}; "
            f"available columns: {list(pts.columns)}. "
            "Pass gene_column=None to skip loading gene labels."
        )

    xy_host = pts[["x", "y"]].to_numpy()
    xy = cp.ascontiguousarray(cp.asarray(xy_host, dtype=dtype))

    if gene is None:
        return Transcripts(xy=xy, gene_ids=None, gene_names=None)

    col = _as_genes(pts[gene])
    # Stable int32 encoding via pandas categorical.
    if str(col.dtype) == "category":
        cat = col
    else:
        cat = col.astype("category")
    codes = cat.cat.codes.to_numpy().astype("int32", copy=False)
    _warn_missing_genes(int((codes < 0).sum()), points_key, gene)
    gene_ids = cp.asarray(codes)
    gene_names = [str(x) for x in cat.cat.categories]
    return Transcripts(xy=xy, gene_ids=gene_ids, gene_names=gene_names)
