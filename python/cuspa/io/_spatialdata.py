# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpatialData ↔ cuspa adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from ._geoarrow import from_geopandas
from ._points import (
    _NOT_TEXT,
    _frame_names,
    _gene_kind,
    _name_kind,
    _one_of_each,
    _ordered_map,
    _parquet_scan,
    _partitions,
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


_GROUP_ROWS = 1 << 23


def _gene_categories(frame, name):
    """Return the categories of a gene column and whether its frame states them."""
    import numpy as np
    import pandas as pd

    series = frame[name]
    categorical = isinstance(series.dtype, pd.CategoricalDtype)
    known = categorical and getattr(series.cat, "known", True)
    # Dask calls the categories of an Arrow dictionary without pandas metadata
    # known and lists none, so an empty list is no answer.
    if known and len(series.dtype.categories):
        return series.dtype.categories, True
    listed, used, kinds = {}, {}, set()
    # The column is selected as a frame, as the batches select theirs: Dask
    # moves the selection of a series below an edit such as
    # fillna({name: ...}), which then no longer applies to it.
    for categories, values, kind in _partitions(frame, [name], _PartitionNames(name)):
        if categories is not None:
            listed.update(dict.fromkeys(categories))
        else:
            # Dask can declare a categorical and compute an Arrow dictionary.
            categorical = False
        # A category that no row has is a name only among categoricals: a
        # frame of text can still compute a categorical partition.
        used.update(dict.fromkeys(values))
        kinds.add(kind)
        del categories, values
    # Categorical partitions retain declared order, including unused categories.
    if categorical:
        return pd.Index(listed), False
    labels = list(used)
    # A partition without rows is no part of the frame that Dask computes.
    kinds.discard(None)
    if len(kinds) > 1 and all(kind.kind in "iuf" for kind in kinds):
        # pandas reads the integers of a partition as floats where a row has
        # none, and the computed frame holds the numbers of its partitions as
        # the type that holds them all: an integer is a float there, and is
        # named as one, whichever partitions hold it.
        labels = np.array(labels, np.result_type(*kinds))
    return pd.Categorical(labels).categories, False


class _PartitionNames:
    """The categories a partition lists for a gene column, or None for a
    column of another kind, the values its rows hold, and the type of the
    numbers that NumPy holds for it: that of objects for any other column,
    and None for a partition without rows."""

    def __init__(self, name):
        self.name = name

    def __call__(self, part):
        import numpy as np
        import pandas as pd

        # Dask states the columns of its first file, and a later file can
        # hold one of them twice: only its rows show that.
        _one_of_each(part.columns, (self.name,))
        part = part[self.name]
        categorical = isinstance(part.dtype, pd.CategoricalDtype)
        kind = None
        if len(part):
            # A nullable column and an Arrow column name the NumPy numbers
            # that they give for theirs.
            kind = getattr(part.dtype, "numpy_dtype", part.dtype)
            numbers = isinstance(kind, np.dtype) and kind.kind in "iuf"
            kind = kind if numbers else np.dtype(object)
        return (part.cat.categories if categorical else None), _occurring(part), kind


def _occurring(part):
    """Return the values that the rows of a column hold, bar the missing."""
    kind = getattr(part.dtype, "pyarrow_dtype", None)
    if kind is not None:
        import pyarrow as pa
        import pyarrow.compute as pc

        if pa.types.is_dictionary(kind):
            # pyarrow unites the dictionaries of the chunks of a column behind
            # the indices of one, which the entries of all can outgrow: its
            # unique() then names other entries, or reads past them. Each
            # chunk names the entries its own rows use. A column of one chunk
            # arrives as that chunk.
            column = pa.array(part.array)
            # Chunks that follow one another with one dictionary, as the
            # batches of an Arrow file do, name its entries once between
            # them: each on its own would copy the names it uses.
            runs = []
            for chunk in getattr(column, "chunks", [column]):
                if not runs or not chunk.dictionary.equals(runs[-1][0]):
                    runs.append((chunk.dictionary, []))
                runs[-1][1].append(chunk.indices)
            used = [
                pc.take(entries, pc.unique(pa.chunked_array(codes)))
                for entries, codes in runs
            ]
            used = pc.unique(pa.chunked_array(used, kind.value_type))
            return _checked(used).drop_null().to_pylist()
    column = _arrow_text(part)
    if column is not None:
        import pyarrow.compute as pc

        # The values in the order the rows first have them, as below, without
        # a copy of the rows that hold one.
        return _checked(pc.unique(column)).drop_null().to_pylist()
    return part.dropna().unique()


def _arrow_text(part):
    """Return the Arrow column of a pandas column of text, or None."""
    kind = getattr(part.dtype, "pyarrow_dtype", None)
    if kind is None and getattr(part.dtype, "storage", None) != "pyarrow":
        return None
    import pyarrow as pa

    try:
        column = pa.array(part.array)
    except Exception:  # noqa: BLE001
        return None
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        return column
    return None


def _utf8(names):
    """Say whether names that Arrow types as text are text.

    Arrow does not check the text it reads from Parquet. It matches a name
    that is no UTF-8 with no other, and calls it an "Unknown error" once
    Python is to hold it.
    """
    import pyarrow as pa

    try:
        names.validate(full=True)
    except pa.ArrowInvalid:
        return False
    return True


def _checked(names):
    """Return names that Arrow types as text, or raise as the name table does."""
    if not _utf8(names):
        # The readers of row groups refuse the name with this.
        raise ValueError("names must be valid UTF-8")
    return names


def _labels(values):
    """Return the labels of a gene column as a pandas Categorical."""
    import pandas as pd

    try:
        return pd.Categorical(values)
    except Exception:
        kind = getattr(values.dtype, "pyarrow_dtype", None)
        if kind is not None:
            import pyarrow as pa

            if pa.types.is_dictionary(kind):
                # pandas takes the codes of an Arrow dictionary for its own,
                # which they are not with nulls among them or with an entry
                # that is null or repeats another, and every entry for a
                # category, which one that is no UTF-8 cannot be. The values
                # the codes stand for are labels as any.
                return _labels(values.astype(pd.ArrowDtype(kind.value_type)))
        # pandas passes on the "Unknown error" that Arrow makes of a name
        # that is no UTF-8. The readers of files say what is wrong with it,
        # and so does this one, of a column that Arrow holds as text.
        column = _arrow_text(values)
        if column is not None:
            _checked(column)
        raise


class _Unlisted(ValueError):
    """Rows hold a gene label that is none of the names they are numbered among."""


def _check_labels(name, labels, ids, stated):
    """Raise if rows of ``labels`` have a label that their ``ids`` lost."""
    import numpy as np
    import pandas as pd

    lost = np.unique(labels.codes[(ids < 0) & (labels.codes >= 0)])
    # pandas takes NaN for a value in an Arrow-backed float column and for a
    # missing one everywhere else. It names no gene in either.
    if all(pd.isna(label) for label in labels.categories[lost]):
        return
    if stated:
        # Dask trusts the categories a frame declares.
        raise _Unlisted(
            f"{name!r} holds values outside the categories its frame declares; "
            ".cat.as_unknown() makes cuSpa read the categories from the data"
        )
    raise _Unlisted(
        f"{name!r} holds labels that an earlier read of its frame did not; "
        "persist or compute the frame so that it gives the same rows each time"
    )


def _text(genes, *, listed=False):
    """Read gene names held as bytes as the UTF-8 text they are, or raise.

    Unless every name a dictionary lists counts (``listed``), one that cannot
    be read is cut down to the names its rows have, as the staged readers do.
    """
    import pyarrow as pa

    kind = genes.type
    try:
        if pa.types.is_dictionary(kind):
            if _name_kind(kind.value_type) == "bytes":
                try:
                    return genes.cast(pa.dictionary(kind.index_type, pa.string()))
                except pa.ArrowInvalid:
                    if listed:
                        raise
                    # A name that is not text may belong to rows that a row
                    # filter left out, or to none: it is no name of these points.
                    return genes.dictionary_decode().cast(pa.string())
        elif _name_kind(kind) == "bytes":
            return genes.cast(pa.string())
    except pa.ArrowInvalid as error:
        # Arrow reports an "Invalid UTF8 payload", of no column.
        raise ValueError(_NOT_TEXT) from error
    return genes


def _names(labels):
    """Name gene labels. Labels that are all bytes are named by their text."""
    labels = list(labels)
    if labels and all(isinstance(label, bytes) for label in labels):
        try:
            return [label.decode() for label in labels]
        except UnicodeDecodeError as error:
            raise ValueError(_NOT_TEXT) from error
    return [str(label) for label in labels]


def _arrow_transcripts(scan, gene_column, dtype, *, declared=False, names=None):
    """Batches of an Arrow scan with gene codes, and the names of the codes.

    The names are the sorted values that occur. With ``declared`` they are the
    entries of the dictionaries in the order the batches list them, used or
    not, which is how pandas unites the categories of the partitions. A frame
    that states its categories gives them as ``names``: a value that is none
    of them has no code, like a missing one.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    stated = names is not None
    seen, listed, last = set(), {}, None
    for batch in () if stated else scan([gene_column]):
        genes = _text(batch[gene_column], listed=declared)
        if declared:
            entries = genes.dictionary_encode().dictionary
            # The batches of a row group repeat its dictionary.
            if last is None or not entries.equals(last):
                last = entries
                listed.update(dict.fromkeys(_checked(last).drop_null().to_pylist()))
            continue
        if pa.types.is_dictionary(genes.type):
            dictionary = genes.dictionary
            # An entry that is no text was not seen: its rows say below
            # whether it is a name.
            if (
                len(dictionary) <= len(seen)
                and _utf8(dictionary)
                and seen.issuperset(dictionary.to_numpy(zero_copy_only=False))
            ):
                continue
            # A dictionary can include unused entries. Confirm which IDs occur.
            values = pc.take(dictionary, pc.unique(genes.indices))
        else:
            values = pc.unique(genes)
        seen.update(_checked(values).drop_null().to_numpy(zero_copy_only=False))
    if not stated:
        names = list(listed) if declared else sorted(seen)
    vocabulary = pa.array(names, type=pa.string())

    def groups():
        # Larger GPU batches need fewer uploads, sorts and merges.
        from contextlib import closing

        with closing(scan(["x", "y", gene_column])) as batches:
            group, rows = [], 0
            for batch in batches:
                group.append(batch)
                rows += len(batch)
                if rows >= _GROUP_ROWS:
                    yield group
                    group, rows = [], 0
            if group:
                yield group

    def pack(group):
        rows = sum(len(batch) for batch in group)
        xy, ids = np.empty((rows, 2), dtype=dtype), np.empty(rows, np.int32)
        stop = 0
        for batch in group:
            start, stop = stop, stop + len(batch)
            genes = _text(batch[gene_column], listed=declared).dictionary_encode()
            lookup = pc.index_in(genes.dictionary, value_set=vocabulary)
            if stated and lookup.null_count != genes.dictionary.null_count:
                # A value that is none of the stated names has no code. Text
                # that is no UTF-8 is no value: Dask cannot compute its rows,
                # and no first pass has refused it here. An entry that no row
                # has is no name of these points.
                if not _utf8(genes.dictionary):
                    _checked(pc.take(genes.dictionary, pc.unique(genes.indices)))
            if not stated and lookup.null_count != genes.dictionary.null_count:
                # The first pass listed every entry, or every one in use.
                unlisted = pc.and_(pc.is_null(lookup), pc.is_valid(genes.dictionary))
                if declared or pc.any(pc.take(unlisted, genes.indices)).as_py():
                    raise ValueError(f"{gene_column!r} changed while reading its files")
            codes = pc.take(lookup, genes.indices)
            if codes.null_count:
                codes = pc.fill_null(codes, -1)
            xy[start:stop, 0], xy[start:stop, 1] = batch["x"], batch["y"]
            ids[start:stop] = codes
        return xy, ids

    # Decoding is already threaded. Pack the decoded batches in parallel too.
    return lambda: _ordered_map(pack, groups()), names


def _transcript_source(pts, gene_column, dtype):
    import numpy as np

    dtype = np.dtype(np.float32 if dtype is None else dtype)
    if callable(getattr(pts, "scanner", None)):
        import pyarrow.dataset as ds

        from ._points import _dataset_batches, _point_columns

        if _gene_kind(pts.schema, gene_column) is None:
            # Two columns of the name are no column of text to read.
            _one_of_each(pts.schema.names, (gene_column,))
            raise ValueError(
                f"Arrow points must contain string gene column {gene_column!r}"
            )
        source = _point_columns(pts.schema)
        source[gene_column] = gene_column

        def scan(columns):
            projection = {name: ds.field(source[name]) for name in columns}
            return _dataset_batches(pts, projection, 1 << 20, dictionary=gene_column)

        return _arrow_transcripts(scan, gene_column, dtype)

    import pandas as pd

    columns = ["x", "y"]
    if "x" not in pts.columns or "y" not in pts.columns:
        raise ValueError("points must have 'x' and 'y' columns")
    _one_of_each(pts.columns)
    categories, stated = None, False
    if gene_column is not None and gene_column in pts.columns:
        kind, declared, stated = pts.dtypes[gene_column], False, None
        if isinstance(kind, pd.Series):
            raise ValueError(f"points have more than one {gene_column!r} column")
        if isinstance(kind, pd.CategoricalDtype):
            # Categories that Dask knows are the frame's to state, and are read
            # from the files where the frame sets them over the column of its
            # files. The others are the dictionaries of its files, as for the
            # staged readers: SpatialData stores a feature key this way.
            holds = "text" if hasattr(pts, "get_partition") else None
            if getattr(pts[gene_column].cat, "known", True) and len(kind.categories):
                stated = list(kind.categories)
            else:
                declared = True
        else:
            holds = _frame_names(kind)
        if holds is not None:
            scan = _parquet_scan(pts, dictionary=gene_column, holds=holds)
            if scan is not None and scan.categories == stated:
                return _arrow_transcripts(
                    lambda cols: scan(cols, 1 << 20),
                    gene_column,
                    dtype,
                    declared=declared,
                    names=stated,
                )
        categories, stated = _gene_categories(pts, gene_column)
        if gene_column not in columns:
            columns.append(gene_column)

    pack = _PartitionBatches(gene_column, categories, stated, dtype)

    def batches(*, widen=True):
        if hasattr(pts, "get_partition"):
            parts = _partitions(pts, columns, pack)
        else:
            # No task computes a frame in memory, and none packs it: each of
            # its batches is packed as it is handed over, not all beside it.
            parts = (
                pack(frame.iloc[start : start + (1 << 20)])
                for frame in _partitions(pts, columns)
                for start in range(0, max(1, len(frame)), 1 << 20)
            )
        for packed in parts:
            while packed:
                if isinstance(packed[0], _Unlisted):
                    # Labels that are no categories raise at the turn of their
                    # batch, not in the task that met them: a reader that ends
                    # at an earlier batch does not come to them. The error
                    # keeps none of the batches that wait behind it.
                    parts.close()
                    raise packed.pop(0)
                # Neither the list nor this call keeps a batch that is handed
                # over.
                yield pack.widened(*packed.pop(0)) if widen else packed.pop(0)

    # A reader that lets every batch wait before it hands the first one on
    # takes them as they are packed. It asks the pack to widen each at its
    # turn, and how the partitions held their gene labels.
    batches.pack = pack
    return batches, None if categories is None else _names(categories)


class _PartitionBatches:
    """Pack a partition into batches of coordinates and of the ids of its
    gene labels among ``categories``, if there are any.

    The batches of the partitions that are computed together wait in host
    memory as they are packed here. Coordinates that both columns hold as
    floats narrower than ``dtype`` are packed as the wider of the two: each is
    the same number in ``dtype``, which the reader makes of a batch as it
    hands it over. A batch with a label that is no category ends the batches,
    as the error to raise in its place.

    ``text`` says whether every partition packed so far held its gene labels
    as text. A frame that states text can compute categories, the entries of
    an Arrow dictionary or numbers for a partition: Dask types it by its first
    file, and reads each file as the file holds the column.
    """

    def __init__(self, gene_column, categories, stated, dtype):
        self.gene_column, self.categories = gene_column, categories
        self.stated, self.dtype = stated, dtype
        # Categories that are text, as Arrow holds the text of a column.
        self.vocabulary = {}
        self.text = True

    def _names(self, kind):
        """Return the categories as Arrow text of a kind, or None."""
        if kind not in self.vocabulary:
            import pyarrow as pa

            names = None
            if all(type(name) is str for name in self.categories):
                try:
                    names = pa.array(list(self.categories), kind)
                except Exception:  # noqa: BLE001
                    names = None
            self.vocabulary[kind] = names
        return self.vocabulary[kind]

    def widened(self, xy, ids):
        """Return a packed batch with its coordinates as ``dtype`` holds them."""
        return xy.astype(self.dtype, copy=False), ids

    def __call__(self, frame):
        import numpy as np

        # The rows of a partition can hold a column twice that the frame
        # states once.
        _one_of_each(frame.columns, ("x", "y", self.gene_column))
        if self.categories is not None:
            if not _holds_text(frame[self.gene_column].dtype):
                self.text = False
        batches = []
        dtype = np.dtype(self.dtype)
        kinds = [getattr(frame[name], "dtype", None) for name in ("x", "y")]
        # A nullable column and an Arrow column name the NumPy floats that
        # they give for theirs, with NaN for a missing one.
        kinds = [getattr(kind, "numpy_dtype", kind) for kind in kinds]
        if dtype.kind == "f" and all(
            isinstance(kind, np.dtype) and kind.kind == "f" for kind in kinds
        ):
            wider = max(kinds, key=lambda kind: kind.itemsize)
            if wider.itemsize < dtype.itemsize:
                dtype = wider
        for start in range(0, max(1, len(frame)), 1 << 20):
            part = frame.iloc[start : start + (1 << 20)]
            xy = np.empty((len(part), 2), dtype=dtype)
            xy[:, 0], xy[:, 1] = part["x"], part["y"]
            ids = None
            if self.categories is not None:
                ids = self._text_ids(part[self.gene_column])
            if ids is None and self.categories is not None:
                labels = _labels(part[self.gene_column])
                gene = labels.set_categories(self.categories)
                ids = gene.codes.astype(np.int32, copy=False)
                # set_categories drops every other value silently.
                if np.count_nonzero(ids < 0) != np.count_nonzero(labels.codes < 0):
                    try:
                        _check_labels(self.gene_column, labels, ids, self.stated)
                    except _Unlisted as error:
                        # The batches before this one are handed over first,
                        # those of the partitions computed with it included.
                        # The error keeps none of the calls it has passed.
                        batches.append(error.with_traceback(None))
                        return batches
            batches.append((xy, ids))
        return batches

    def _text_ids(self, part):
        """Return the ids of a column of Arrow text whose every value is a
        category or missing, or None for any other column.

        pandas sorts the values of a batch to number them and numbers them
        again among the categories. Arrow looks each value up among the
        categories, which it hashes once for the batch, whatever chunks hold
        its rows: the rows of as many row groups as pandas has read, or of
        as many partitions as a repartition has joined.
        """
        column = _arrow_text(part)
        if column is None:
            return None
        names = self._names(column.type)
        if names is None:
            return None
        import numpy as np
        import pyarrow as pa
        import pyarrow.compute as pc

        codes = pc.index_in(column, value_set=names)
        if codes.null_count != column.null_count:
            # A value that is no category: pandas says which, and what of it.
            return None
        if codes.null_count:
            codes = pc.fill_null(codes, pa.scalar(-1, codes.type))
        ids = np.empty(len(column), np.int32)
        ids[:] = codes
        return ids


def _staged_transcripts(pts, gene_column, dtype):
    """Read Parquet-backed points by row group into device arrays.

    Worker threads decode the row groups into page-locked memory, and the
    device packs the coordinates and names the genes of each batch as it
    arrives, so the files are read once. Returns None for points whose files
    are not their rows, for a frame of the filters of ``_stacked`` whose rows
    the loader of partitions does not count as the masks do, and for a read
    that runs out of memory beside its result.
    """
    import cupy as cp
    import numpy as np

    from ..tl._assign import _out_of_memory
    from ._points import _row_groups

    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        return None
    if gene_column is not None and gene_column not in pts.columns:
        gene_column = None
    rows = []

    def counted():
        # The loader of partitions computes a frame whose rows it cannot
        # count, and names the genes of a dictionary column as that frame
        # does. A frame that it counts it reads by partition, and names as
        # the dictionaries of the files do, which are the names of this read.
        # The rows are counted before the plan reads its masks, the tested
        # columns of every row group: a frame that is left to that loader is
        # read for its partitions alone. Dask plans the count on this thread,
        # also where the plan was kept for the stack of this thread: Dask
        # plans many a mask on less stack than it is taken to need, and
        # without the count the names of the plan are not proven to be those
        # of the loader.
        rows.append(_counted(pts)[0])
        return rows[0] is not None

    try:
        plan = _row_groups(pts, gene_column, stacked=counted)
    except Exception as error:
        # The slower reader plans without the masks of a row filter.
        if not _out_of_memory(error):
            raise
        return None
    if plan is None:
        return None
    total = sum(plan.rows)
    if plan.stacked and rows != [total]:
        # A count of other rows than the masks keep proves no names: the
        # loader of partitions decides what such a frame holds.
        return None
    # Every reader loads into arrays of this size. A device without room for
    # them says so here, before a slower reader reads the files to learn it.
    xy = cp.empty((total, 2), dtype)
    ids = cp.empty(total, cp.int32) if plan.gene else None
    try:
        return _staged_read(plan, xy, ids)
    except Exception as error:
        # The batches of the staged reader take device memory beside the
        # result. The slower reader takes the result alone.
        if not _out_of_memory(error):
            raise
        return None


def _staged_read(plan, xy, ids):
    """Fill the result of a staged load with the row groups of its plan."""
    import cupy as cp
    import numpy as np

    from .. import _core
    from ..tl._aggregate import _canonical_genes, _Declared, _lookups
    from ._staging import CallerStream, Stage, Uploads, Vocabulary

    vocabulary = Vocabulary()
    stated = plan.categories
    if stated is not None:
        # The stated names take the first ids in their order. map_codes drops
        # an id past the flags it is given, as set_categories drops a value
        # that is none of the categories.
        vocabulary.seed(stated)
    declared = _Declared() if plan.declared else None
    seen = cp.zeros(len(vocabulary), cp.uint8)
    queue = cp.cuda.Stream.null
    # The arrays above are chunks of the caller's stream, which the default
    # stream writes: the caller's ends its work first, and is current after.
    with (
        CallerStream(cp),
        queue,
        Stage(plan, cp, vocabulary=vocabulary) as stage,
        Uploads(stage) as sent,
    ):
        rows = stage.rows
        columns = [cp.empty(rows, plan.dtype), cp.empty(rows, plan.dtype)]
        if plan.gene:
            columns.append(cp.empty(rows, cp.int32))
        start = 0
        for slot, count, segments in stage.batches():
            stop = start + count
            # The kernels of the batch before still read the columns.
            queue.synchronize()
            targets = [column[:count] for column in columns]
            sent.send(slot, zip(targets, (slot.x, slot.y, slot.codes), strict=False))
            sent.finish()
            if declared is not None:
                for _, table in segments:
                    declared.add(table)
            if count:
                _core.pack_xy(targets[0], targets[1], xy[start:stop], 0)
            if count and plan.gene:
                if stated is None and len(vocabulary) > len(seen):
                    grown = cp.zeros(2 * len(vocabulary), cp.uint8)
                    grown[: len(seen)] = seen
                    seen = grown
                bounds, tables = _lookups(segments)
                bounds = cp.asarray(bounds)
                _core.map_codes(
                    targets[2],
                    bounds[0],
                    bounds[1],
                    cp.asarray(tables),
                    ids[start:stop],
                    seen,
                    0,
                )
            start = stop
        queue.synchronize()
    if not plan.gene:
        return Transcripts(xy, None, None)
    names = vocabulary.names()
    if stated is not None:
        return Transcripts(xy, ids, names[: len(stated)])
    if declared is not None:
        names, rank, order = declared.genes(names)
    else:
        names, rank, order = _canonical_genes(names, seen[: len(names)].get())
    if order != list(range(len(rank))):
        # The ids of the read become those of the names in their final order.
        # A missing name, -1, takes the entry past the last.
        table = cp.asarray(np.append(rank, np.int32(-1)))
        cp.take(table, ids, out=ids)
    return Transcripts(xy, ids, names)


def _counted(pts):
    """Return the rows that Dask counts in a frame, or None where it cannot,
    and whether the count stopped at the recursion limit."""
    import sys

    # An error that the caller handles while it loads becomes the context of
    # any raised here. It is the caller's, as are the errors behind it, with
    # the calls they have passed: a task may raise any of them once more.
    handled = _held(sys.exception())
    try:
        column = pts["x"]
        if _masked_by_other_rows(pts, column):
            # The rows of each partition of the column, which Dask plans as
            # it plans the frame.
            return int(column.reduction(len, sum).compute()), False
        return len(column), False
    except Exception as error:  # noqa: BLE001
        # Dask computes frames that it cannot size.
        deep = isinstance(error, RecursionError)
        _let_go(error, handled)
        return None, deep


def _masked_by_other_rows(pts, column):
    """Say whether Dask plans the count of a frame with a mask of other rows
    than the mask filters.

    Dask plans the count of a frame apart from the frame. Of filters one
    above another it makes one filter of the index, by all their masks, and
    can leave the mask of an upper filter made of the rows that the filters
    below it keep. pandas pairs the rows of such masks by their labels: where
    a partition holds a label more than once, every row of the label with
    every other. Files that number their rows from zero each are such a
    partition where Dask reads several of them as one, as it does where few
    of their columns are read. The mask grows by as many times with each
    filter: Dask fails to count a frame of a few filters for it, and runs out
    of host memory for one of more.

    A frame with fewer than two filters has none to join. For any other the
    count is asked for its plan, as Dask simplifies it before anything else:
    a filter there that takes its mask from other filters than its rows is
    one of these.
    """
    try:
        if sum(map(_filters, pts.expr.walk())) < 2:
            return False
        from dask.dataframe.dask_expr._reductions import Len

        return any(
            _filters_behind(step.frame) != _filters_behind(step.predicate)
            for step in Len(column.expr).simplify().walk()
            if _filters(step)
        )
    except Exception:  # noqa: BLE001
        # A frame without steps, or with steps that are not laid out as Dask
        # lays them out here, is asked for its own count.
        return False


def _filters(step):
    """Say whether a step of a Dask frame keeps the rows that a mask marks."""
    return type(step).__name__ in ("Filter", "FilterAlign")


def _filters_behind(step):
    """Name the filters that the rows of a step of a Dask frame come from: the
    first on each way down from the step. A single value of a whole frame
    brings no rows."""
    found, steps, asked = set(), [step], set()
    while steps:
        step = steps.pop()
        # A step is asked once, however many steps read it.
        if step._name in asked or step.ndim == 0:
            continue
        asked.add(step._name)
        if _filters(step):
            found.add(step._name)
        else:
            steps += step.dependencies()
    return found


def _read_ahead(pts, gene_column, batches):
    """Read the batches of a Dask frame whose rows Dask cannot count.

    Dask plans the count of a frame apart from the frame, and fails to plan
    it for frames that it computes: for one of several partitions that
    renames a column and then filters its rows by another. Where Dask plans
    the partitions of the columns that are read row by row, the batches are
    read before the device makes room for them. They say how many rows there
    are, and wait in host memory, packed, where the frame computed in memory
    would hold every column of every row.

    Any other frame is left to the frame computed in memory. So is one whose
    gene labels are not text, in the frame as it states them or in a partition
    as it is read: a file can hold as a dictionary what the first file of its
    frame holds as text. The computed frame lists categories, and the
    entries of an Arrow dictionary, as its partitions with rows list them,
    and names a number as the column of all its rows holds it: pandas reads
    the integers of a partition as floats where a row has none, and so every
    integer of the frame that holds that partition. So is a frame with a
    label that is none of the names its batches are numbered among: the
    computed frame says what the names are. So is one whose plan or whose
    batches fail: Dask plans and computes a selection of columns apart from
    the frame, and the computed frame raises what is the frame's to raise.

    Returns the rows and a function that hands the batches over, each once,
    or None and ``batches``.
    """
    import sys

    from ._points import _planned, _row_wise

    dask = sys.modules.get("dask")
    # A lazy frame that is not Dask's is asked for no selection.
    if dask is None or not dask.is_dask_collection(pts):
        return None, batches
    columns = ["x", "y"]
    if gene_column is not None and gene_column in pts.columns:
        if not _holds_text(pts.dtypes[gene_column]):
            return None, batches
        if gene_column not in columns:
            columns.append(gene_column)
    # The batches of partitions wait as they are packed, with coordinates
    # that can be narrower than the call. Those of a scan are packed as wide
    # as the call, and have no pack to ask.
    pack = getattr(batches, "pack", None)
    # An error that the caller handles is the caller's, as for the count.
    handled = _held(sys.exception())
    try:
        read = pts[columns]
        if not _row_wise(read) or _planned(read) is None:
            return None, batches
        held = list(batches() if pack is None else batches(widen=False))
        if pack is not None and not pack.text:
            # The batches are numbered among the sorted labels of a frame of
            # text, and a partition held its labels otherwise.
            return None, batches
    except Exception as error:  # noqa: BLE001
        # Dask walks a mask as deep as it is nested to plan a selection, and
        # reads the files of some frames with every column and with no
        # fewer: the frame as it stands may still compute. The load goes on
        # without the error, which keeps none of the batches that were read.
        _let_go(error, handled)
        return None, batches
    rows = sum(len(coords) for coords, _ in held)
    held.reverse()

    def handed():
        try:
            while held:
                # Neither the list nor this call keeps a batch that is handed
                # over, or the narrow coordinates it waited as.
                yield held.pop() if pack is None else pack.widened(*held.pop())
        finally:
            # A host without the memory to widen a batch ends the read. Its
            # error keeps this call, and an emptied call still keeps its
            # function, with the list: the list keeps none of the batches
            # that wait behind the one in hand.
            del held[:]

    return rows, handed


def _holds_text(kind):
    """Say whether a pandas dtype holds text, as pandas or as Arrow holds it."""
    import pandas as pd

    entries = getattr(kind, "pyarrow_dtype", None)
    if entries is None:
        return isinstance(kind, pd.StringDtype)
    return _name_kind(entries) == "text"


def _held(error):
    """List an error and the errors behind it with what a raise changes.

    An error that is raised once more takes the calls it passes in front of
    the calls it had passed, and the error it is raised during in place of
    the one before: each is listed, by its id, with both as they are.
    """
    held, errors = {}, [error]
    while errors:
        raised = errors.pop()
        if raised is None or id(raised) in held:
            continue
        held[id(raised)] = raised, raised.__traceback__, raised.__context__
        errors += [raised.__cause__, raised.__context__]
        if isinstance(raised, BaseExceptionGroup):
            errors += raised.exceptions
    return held


def _let_go(error, kept=None):
    """Empty the calls that an error has passed, so that it ends when dropped.

    Dask leaves the error of a task among the variables of the calls that ran
    the task. The error holds those calls and, through them, every call above:
    the load that goes on without it, and its caller, with what they read from
    here on, until the cycle is collected. The calls that have ended give up
    their variables, and with them the error. The error it was raised from
    and the one it was raised during are emptied likewise, with the members
    of a group, and theirs.

    Whoever was handed one of these errors may keep it past the load, and the
    calls an error has passed lead to their callers, emptied or not: to the
    load and its caller, where the error passed a call of their thread. Each
    of these errors gives up the calls it has passed. The error of the count
    gives up the error it was raised during, and each of the others one that
    is the caller's: Python names the error that a thread handles as the
    context of the errors raised in that thread meanwhile.

    ``kept`` lists the errors that were the caller's before, as ``_held``
    does. None of the calls they had passed is emptied. One that a task
    raised once more gives up the calls it has passed since, and each is
    left with the calls and the context it had: the caller may raise it
    again, from where it was.

    A call that has not ended keeps its error past this: one in a thread
    that is yet to return from the task, or one that a generator hides. An
    error that none of these names is not found. A traceback that is kept
    apart from its error, as the record of a logger keeps it, cannot be cut:
    where it lists a call of the thread of the load, it holds the calls above
    that one, the caller of the load among them, for as long as it is kept.

    The load goes on without the error of the count. A task that raises one
    error at every run raises it again when the frame is computed, with the
    calls of that run.
    """
    import inspect

    paused = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
    kept = kept or {}
    seen, errors, found = set(), [error], []
    for _, trace, _ in kept.values():
        while trace is not None:
            seen.add(id(trace.tb_frame))
            trace = trace.tb_next
    while errors:
        raised = errors.pop()
        if raised is None or id(raised) in seen:
            continue
        seen.add(id(raised))
        found.append(raised)
        trace = raised.__traceback__
        while trace is not None:
            frame = trace.tb_frame
            while frame is not None and id(frame) not in seen:
                seen.add(id(frame))
                # Emptied, a generator that waits for its next turn ends: none
                # is emptied. One that waits has no call above it, and one
                # that has ended keeps the calls above it before Python 3.13.
                if not frame.f_code.co_flags & paused:
                    try:
                        frame.clear()
                    except RuntimeError:
                        # A call that still runs, as do the calls above it.
                        break
                frame = frame.f_back
            trace = trace.tb_next
        errors += [raised.__cause__, raised.__context__]
        if isinstance(raised, BaseExceptionGroup):
            errors += raised.exceptions
    # Python sets the calls an error has passed and the error it was raised
    # during past a class that takes no new value for them, as these do.
    set_trace, set_context = (
        vars(BaseException)[name].__set__ for name in ("__traceback__", "__context__")
    )
    # Not before every call is emptied: an id stands for one error, or for one
    # call, while that one is alive, and an error ends the calls it gives up.
    for raised in found:
        if id(raised) not in kept:
            set_trace(raised, None)
            if raised is error or id(raised.__context__) in kept:
                set_context(raised, None)
    for raised, trace, context in kept.values():
        set_trace(raised, trace)
        set_context(raised, context)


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

    Raises
    ------
    ValueError
        If the gene column of a Dask frame holds values outside the categories
        the frame declares, or labels that an earlier read of the frame did
        not hold. If the points hold ``x``, ``y`` or the gene column more than
        once, or a gene name that is not UTF-8.

    Notes
    -----
    Parquet-backed points are read by row group, with the columns of a batch
    on the device beside the result. A read that runs out of GPU or host
    memory is repeated in bounded batches, which read the files again and
    hold the result alone on the device.

    The current CuPy stream stays current. A read by row group waits for the
    work queued on that stream before it writes the result.
    """
    from .._memory import _Released

    cp = _require_cupy()
    if dtype is None:
        dtype = cp.float32

    pts = sdata[points_key]
    if hasattr(pts, "get_partition"):
        # Whoever keeps the error of a read by row group keeps none of its
        # memory: the stage, the columns of a batch and the result so far.
        with _Released():
            staged = _staged_transcripts(pts, gene_column, dtype)
        if staged is not None:
            return staged
        # This thread lists the names and packs the batches of one partition
        # after another where a frame is read as it computes, and where its
        # tasks are not known to run on threads of this process. The rest of
        # a group waits meanwhile, with every column of a frame that is read
        # as it computes. Whoever keeps an error of the names, or an
        # interrupt of the batches that are read ahead, keeps neither the
        # partitions that waited nor the columns that were selected from the
        # one in hand.
        with _Released():
            batches, names = _transcript_source(pts, gene_column, dtype)
            rows, deep = _counted(pts)
            # Dask stops the count of a mask that is nested as deep as the
            # recursion limit, at times before it has gone far down the stack
            # of this thread. To plan a selection of columns it walks the mask
            # anew, down that stack as far as the limit lets it, and a small
            # stack ends before: such a frame is left to the frame computed in
            # memory, which may still compute as it stands.
            if rows is None and not deep:
                rows, batches = _read_ahead(pts, gene_column, batches)
        if rows is not None:
            xy = ids = None
            stop = 0
            try:
                # A device with room for the points may have none for the genes.
                xy = cp.empty((rows, 2), dtype=dtype)
                if names is not None:
                    ids = cp.empty(rows, dtype=cp.int32)
                # As above, for an error of the batches that this thread
                # packs or widens as it hands them over.
                with _Released():
                    for coords, codes in batches():
                        start, stop = stop, stop + len(coords)
                        if stop > rows:
                            break
                        xy[start:stop].set(coords)
                        if ids is not None:
                            ids[start:stop].set(codes)
            except BaseException:
                # Dask leaves the error of a task among the variables of the
                # calls that ran it, and the error holds this call until that
                # cycle is collected: the points go with the read that failed,
                # and so do the batch in hand and the batches that wait.
                del xy, ids
                coords = codes = batches = None
                raise
            if stop == rows:
                return Transcripts(xy, ids, names)
            del xy, ids
        # Dask counted other rows than its partitions hold: it sizes a frame of
        # Parquet files from their footers and applies a selection of partitions
        # to them twice. The frame computed in memory decides, with every column,
        # because Dask sorts a selection of columns of such a frame differently.
        # So it does where Dask counts no rows and the batches are not read
        # ahead.
    # The error of a count that failed has given up the calls it passed, and
    # holds this call no longer. A traceback that was taken of it before still
    # does, for as long as anyone keeps it, a handler in its log records, say,
    # where the error passed a call of this thread. The computed frame and the
    # points read from it are the variables of a call that it does not hold.
    # An error of that call leaves them behind: whoever keeps it keeps neither
    # the computed frame nor the points that the device had room for.
    with _Released():
        if hasattr(pts, "compute"):
            return _frame_transcripts(pts.compute(), points_key, gene_column, dtype)
        return _frame_transcripts(pts, points_key, gene_column, dtype)


def _frame_transcripts(pts, points_key, gene_column, dtype):
    """Load the points of a frame in host memory."""
    cp = _require_cupy()
    if "x" not in pts.columns or "y" not in pts.columns:
        raise ValueError(
            f"sdata[{points_key!r}] must have 'x' and 'y' columns; got {list(pts.columns)}"
        )

    # A frame that holds a column twice is refused before its points are on
    # the device.
    _one_of_each(pts.columns, ("x", "y", gene_column))

    import numpy as np

    # pandas hands the coordinates over column by column, and the device keeps
    # the order of an array it is given whole: put in rows there, the points
    # would be held twice. The host puts them in rows, a bounded batch at a
    # time, as it does for the reader of partitions: each column on its own,
    # because pandas joins columns of a nullable dtype as objects, among which
    # a missing value is no number. A column alone gives NaN for it. A column
    # that NumPy holds is read as its array, which NumPy casts as it copies:
    # of a Series it asks an array of the cast values first.
    x, y = (
        c.to_numpy() if isinstance(getattr(c, "dtype", None), np.dtype) else c.iloc
        for c in (pts["x"], pts["y"])
    )
    step = 1 << 20
    xy = cp.empty((len(pts), 2), dtype=dtype)
    batch = np.empty((min(len(pts), step), 2), dtype=xy.dtype)
    for start in range(0, len(pts), step):
        stop = min(start + step, len(pts))
        rows = batch[: stop - start]
        rows[:, 0], rows[:, 1] = x[start:stop], y[start:stop]
        xy[start:stop].set(rows)

    if gene_column is None or gene_column not in pts.columns:
        return Transcripts(xy=xy, gene_ids=None, gene_names=None)

    col = pts[gene_column]
    # Stable int32 encoding via pandas categorical.
    labels = col.array if str(col.dtype) == "category" else _labels(col)
    try:
        names = _names(labels.categories)
    except ValueError:
        kind = getattr(col.dtype, "pyarrow_dtype", None)
        if kind is None:
            raise
        import pandas as pd
        import pyarrow as pa

        if not pa.types.is_dictionary(kind):
            raise
        # pandas takes the entries of an Arrow dictionary for categories. One
        # that is no text may belong to no row: the labels are then those the
        # rows have, as in every other reader.
        labels = pd.Categorical(col.astype(pd.ArrowDtype(kind.value_type)))
        names = _names(labels.categories)
    gene_ids = cp.asarray(labels.codes.astype("int32", copy=False))
    return Transcripts(xy=xy, gene_ids=gene_ids, gene_names=names)
