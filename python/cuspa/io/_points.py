# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import NamedTuple

import numpy as np


def _partitions(frame):
    if hasattr(frame, "get_partition"):
        return (frame.get_partition(i).compute() for i in range(frame.npartitions))
    return (frame,)


def _string_gene(schema, name):
    import pyarrow as pa

    if name not in schema.names:
        return False
    field = schema.field(name).type
    if pa.types.is_dictionary(field):
        field = field.value_type
    return pa.types.is_string(field) or pa.types.is_large_string(field)


def _parquet_scan(frame, dictionary=None):
    """Project validated Dask Parquet reads in their original partition order."""
    expr = getattr(frame, "expr", None)
    aliases = {}
    # PointsModel.parse renames the projected x/y columns and assigns the
    # other columns from the same read. Other transforms use Dask.
    if type(expr).__module__ == "dask.dataframe.dask_expr._expr":
        try:
            from dask.dataframe.dask_expr._expr import Assign, ColumnsSetter, Projection
        except ImportError:
            return None

        sources = []
        while type(expr) is Assign:
            if len(expr.operands) != 3:
                return None
            expr, name, series = expr.operands
            if (
                type(series) is not Projection
                or name in ("x", "y")
                or series.operands[1] != name
            ):
                return None
            sources.append(series.operands[0])
        if type(expr) is not ColumnsSetter:
            return None
        projection, renamed = expr.operands
        if type(projection) is not Projection or renamed != ["x", "y"]:
            return None
        expr, physical = projection.operands
        if any(source is not expr for source in sources):
            return None
        if not isinstance(physical, list) or len(physical) != len(renamed):
            return None
        aliases = dict(zip(renamed, physical, strict=True))
    parquet = "dask.dataframe.dask_expr.io.parquet"
    if type(expr).__module__ != parquet or type(expr).__name__ != "ReadParquetFSSpec":
        return None
    options = dict(zip(expr._parameters, expr.operands, strict=False))
    overrides = ("filters", "_partitions", "categories", "index")
    dtypes = [frame.dtypes.get(k) for k in ("x", "y")]
    if (
        options.get("engine") != "pyarrow"
        or options.get("kwargs") not in ({}, {"dtype_backend": None})
        or any(k not in options or options[k] is not None for k in overrides)
        or any(str(t) not in ("float32", "float64") for t in dtypes)
    ):
        return None
    info = getattr(expr, "_dataset_info", None)
    match info, getattr(expr, "_plan", None):
        case {"ds": ds, "partition_names": []}, {"parts": [*parts]} if ds is not None:
            import pyarrow.dataset as arrow

            fmt, fs = ds.format, ds.filesystem
            if dictionary is not None:
                fmt = arrow.ParquetFileFormat(
                    read_options=arrow.ParquetReadOptions(
                        dictionary_columns=[dictionary]
                    )
                )
            sources, fragments = {}, []
            # A partition that Dask fills by bytes or across files lists its pieces.
            for part in (p for q in parts for p in (q if isinstance(q, list) else [q])):
                match part:
                    case {"piece": (str() as path, groups, None | [])} if (
                        len(part) == 1
                    ):
                        if groups is not None and not isinstance(groups, list):
                            return None
                        # Arrow reads the row groups of a subset in file order,
                        # each once: Dask reads them as they are listed.
                        if groups and groups != sorted(set(groups) - {None}):
                            return None
                    case _:
                        return None
                if path not in sources:
                    sources[path] = fmt.make_fragment(path, filesystem=fs)
                    if dictionary and not _string_gene(
                        sources[path].physical_schema, dictionary
                    ):
                        return None
                fragment = sources[path]
                fragments.append(
                    fragment
                    if groups is None
                    else fragment.subset(row_group_ids=groups)
                )

            def scan(columns, rows):
                if aliases:
                    columns = {
                        name: arrow.field(aliases.get(name, name)) for name in columns
                    }
                return _scan_fragments(fragments, columns, rows)

            # The read by row group takes the same files, and the read itself.
            scan.fragments, scan.aliases, scan.expr = fragments, aliases, expr
            return scan if fragments else None


def _point_columns(schema):
    result = {}
    for axis in ("x", "y"):
        field = axis if axis in schema.names else f"{axis}_location"
        if field not in schema.names:
            raise ValueError(f"point table has no {axis!r} or {field!r} column")
        result[axis] = field
    return result


def _read_batches(source, columns, rows, **options):
    return source.to_batches(
        columns=columns,
        batch_size=min(rows, 1 << 20),
        batch_readahead=1,
        fragment_readahead=2,
        **options,
    )


def _scan_fragments(fragments, columns, rows, *, dataset=None, dictionary=None):
    from itertools import batched, groupby

    import pyarrow as pa
    import pyarrow.dataset as ds

    # Keep Arrow's compressed prefetch bounded even on a single large Parquet file.
    def pieces():
        for fragment in fragments:
            schema = dataset.schema if dataset is not None else fragment.physical_schema
            row_groups = fragment.row_groups
            if row_groups is None:
                yield schema, fragment
                continue
            if (
                dictionary is not None
                and fragment.filesystem is not None
                and fragment.format.equals(dataset.format)
                and schema.equals(fragment.physical_schema)
            ):
                fmt, name = dictionary
                fragment = fmt.make_fragment(
                    fragment.path,
                    fragment.filesystem,
                    fragment.partition_expression,
                    [r.id for r in row_groups],
                )
                field = schema.field(name)
                schema = schema.set(
                    schema.get_field_index(name),
                    field.with_type(pa.dictionary(pa.int32(), field.type)),
                )
            if len(row_groups) <= 8:
                yield schema, fragment
            else:
                for part in batched(row_groups, 8):
                    yield schema, fragment.subset(row_group_ids=[r.id for r in part])

    for group in batched(pieces(), 12 if len(columns) == 1 else 3):
        for (schema, fmt), same_schema in groupby(
            group, key=lambda p: (p[0], p[1].format)
        ):
            files = [f for _, f in same_schema]
            first = files[0]
            source = ds.FileSystemDataset(
                files,
                schema,
                fmt,
                first.filesystem,
                root_partition=getattr(dataset, "partition_expression", None),
            )
            yield from _read_batches(source, columns, rows)


def _dataset_batches(dataset, columns, rows, *, dictionary=None):
    import pyarrow as pa
    import pyarrow.dataset as ds

    if isinstance(dataset, ds.FileSystemDataset) and isinstance(
        dataset.format, ds.ParquetFileFormat
    ):
        default = ds.ParquetFileFormat()
        plain = dataset.format.equals(default)
        if dictionary is not None:
            try:
                fragments = dataset.get_fragments()
            except ValueError:
                # Arrow applies the original dataset's filter or projection.
                pass
            else:
                encoding = None
                if plain and dictionary in dataset.schema.names:
                    field = dataset.schema.field(dictionary)
                    if pa.types.is_string(field.type) or pa.types.is_large_string(
                        field.type
                    ):
                        fmt = ds.ParquetFileFormat(
                            read_options=ds.ParquetReadOptions(
                                dictionary_columns=[dictionary]
                            )
                        )
                        encoding = fmt, dictionary
                return _scan_fragments(
                    fragments, columns, rows, dataset=dataset, dictionary=encoding
                )
        if plain and "fragment_scan_options" not in getattr(
            dataset, "_scan_options", {}
        ):
            return _read_batches(
                dataset,
                columns,
                rows,
                fragment_scan_options=ds.ParquetFragmentScanOptions(pre_buffer=False),
            )
    return _read_batches(dataset, columns, rows)


def _prefetch_one(batches):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    with closing(batches), ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(next, batches, None)
        while (batch := future.result()) is not None:
            future = pool.submit(next, batches, None)
            yield batch


def host_points(points, *, rows, dtype, buffers=None):
    """Yield contiguous XY slices in polygon precision, in source order."""
    if hasattr(points, "get_partition"):
        scan = _parquet_scan(points)
        if scan is None:
            batches = _partitions(points[["x", "y"]])
        else:
            batches = scan(["x", "y"], rows)
    elif hasattr(points, "scanner"):
        batches = _dataset_batches(
            points, list(_point_columns(points.schema).values()), rows
        )
    elif hasattr(points, "to_batches"):
        batches = points.to_batches()
    elif isinstance(points, np.ndarray) or hasattr(points, "columns"):
        batches = (points,)
    else:
        batches = points
    for batch in batches:
        yield from _slices(batch, rows, dtype, buffers)
        del batch  # Release the live partition before computing the next.


def _slices(batch, rows, dtype, buffers):
    array = isinstance(batch, np.ndarray)
    if array:
        if batch.ndim == 1 and batch.size % 2 == 0:
            batch = batch.reshape(-1, 2)
        if batch.ndim != 2 or batch.shape[1] != 2:
            raise ValueError("expected (N, 2) coordinates or a flat interleaved array")
        if batch.dtype.kind not in "fiu":
            raise TypeError("point coordinates must be numeric")
    else:
        try:
            columns = (
                _point_columns(batch.schema).values()
                if hasattr(batch, "schema")
                else ("x", "y")
            )
            x, y = (batch[k] for k in columns)
        except (KeyError, TypeError) as exc:
            raise ValueError("point tables must contain 'x' and 'y' columns") from exc
        x, y = getattr(x, "iloc", x), getattr(y, "iloc", y)
    for start in range(0, len(batch), rows):
        n = min(rows, len(batch) - start)
        xy = np.empty((n, 2), dtype=dtype) if buffers is None else next(buffers)[:n]
        if array:
            xy[:] = batch[start : start + n]
        else:
            xy[:, 0], xy[:, 1] = x[start : start + n], y[start : start + n]
        yield xy


# A row group is decoded whole into page-locked memory: a larger one is read as before.
_GROUP_ROWS = 1 << 24
# Each row group costs a scan of its own. Those of a dataset are many beyond
# the first number, and small below the second in rows on average.
_MANY_GROUPS = 1024
_SMALL_GROUP = 4096
# A frame computes a partition for about as much as this many such scans.
_PARTITION_GROUPS = 32
# The steps of a frame that are read by row group, with the parameters that
# Dask must give each.
_STEPS = {
    **dict.fromkeys(
        ("And", "Or", "LT", "LE", "GT", "GE", "EQ", "NE", "Mul"), ["left", "right"]
    ),
    "Invert": ["frame"],
    "Projection": ["frame", "columns"],
    "Isin": ["frame", "values"],
    "FunctionMap": ["frame", "accessor", "attr", "args", "kwargs"],
}
# The most steps of a row filter that is translated: the translation recurses
# over them, and so does Arrow on the stack of a worker thread.
_MASK_SIZE = 16


class RowGroups(NamedTuple):
    """Row groups of Parquet-backed points that threads decode independently."""

    pieces: list  # one fragment per row group, in source order
    rows: list  # the rows that each gives
    masks: list | None  # per row group the rows a filter keeps, None for all
    columns: dict  # x, y and gene as Arrow expressions of the stored columns
    dtype: np.dtype  # of x and y as stored
    gene: bool  # whether a gene column is read

    def read(self, i, columns=None):
        """Read row group ``i``: x, y and gene, or ``columns`` of all its rows."""
        from pyarrow import dataset, fs

        mask = None if columns or self.masks is None else self.masks[i]
        # A local file needs no read-ahead: Arrow's holds a copy of the stored bytes.
        ahead = not isinstance(self.pieces[i].filesystem, fs.LocalFileSystem)
        # One batch per row group: Arrow copies the dictionary into every batch.
        table = self.pieces[i].to_table(
            columns=columns or self.columns,
            batch_size=self.rows[i] if mask is None else len(mask),
            use_threads=False,
            fragment_scan_options=dataset.ParquetFragmentScanOptions(pre_buffer=ahead),
        )
        return table if mask is None else table.filter(mask)


def _arrow(step, frame, known, columns, steps):
    """Translate a row filter or a scaled column of ``frame`` for Arrow, or None.

    Arrow gives what pandas gives for these steps over columns of ``frame``:
    a boolean column; a column of numbers compared with a number its type
    holds; a float column times a number; a column of Dask's nullable strings
    under ``isin(names)`` or ``str.startswith(text)``; and tests joined with
    ``&``, ``|`` and ``~``. ``known`` holds the stored names, the schema of
    the files and the dtypes of the frame. ``columns`` takes the stored name
    of each number or boolean column that a step reads: pandas and Arrow
    answer its test alike only where no value is missing. ``steps`` is an
    ``itertools.count`` of the steps met. A value that Arrow does not take, or
    a name that the files hold twice, raises: pandas says what is wrong with it.
    """
    import operator
    from importlib.util import find_spec

    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from dask.dataframe.dask_expr import _accessor, _expr

    name = type(step).__name__
    operands = list(getattr(step, "operands", ()))
    kind = getattr(_accessor if name == "FunctionMap" else _expr, name, None)
    if (
        next(steps) >= _MASK_SIZE
        or type(step) is not kind
        or list(getattr(kind, "_parameters", ())) != _STEPS.get(name)
        or len(operands) != len(_STEPS[name])
    ):
        return None
    if name in ("And", "Or", "Invert"):
        sides = [_arrow(side, frame, known, columns, steps) for side in operands]
        if any(side is None for side in sides):
            return None
        if name == "Invert":
            return ~sides[0]
        return sides[0] & sides[1] if name == "And" else sides[0] | sides[1]
    if name == "Mul" and not isinstance(operands[0], _expr.Expr):
        operands.reverse()  # The number stands on either side of the column.
    # Every other step is of one column of this very frame: pandas matches
    # the rows of any other frame by their labels.
    column = step if name == "Projection" else operands[0]
    if type(column) is not _expr.Projection or column.operands[0] is not frame:
        return None
    aliases, schema, dtypes = known
    label = column.operands[1]
    if type(label) is not str or label not in dtypes:
        return None
    stored = aliases.get(label, label)
    dtype = dtypes[label]
    held = schema.field(stored).type
    field = ds.field(stored)
    value = operands[-1]
    if isinstance(dtype, np.dtype) and dtype == held.to_pandas_dtype():
        columns.append(stored)
        if name == "Projection":
            return field if pa.types.is_boolean(held) else None
        # A boolean is no number here.
        if type(value) not in (int, float) or dtype.kind not in "iuf":
            return None
        # pandas compares 64-bit integers with a float as floats, which do
        # not hold every one of them.
        if type(value) is float and dtype.kind != "f" and dtype.itemsize > 4:
            return None
        if name == "Mul":
            # pandas multiplies a float column by a Python number in the dtype
            # of the column, and so does Arrow by a scalar of its type.
            # numexpr types the number otherwise.
            numexpr = pd.get_option("compute.use_numexpr") and find_spec("numexpr")
            if dtype.kind != "f" or numexpr:
                return None
            if abs(value) <= float(np.finfo(dtype).max):
                return field * pa.scalar(dtype.type(value))
        # pandas and Arrow promote a column and a number differently. They
        # compare the same two numbers where the column's type holds it.
        elif (number := pa.scalar(value, held)).as_py() == value:
            return getattr(operator, name.lower())(field, number)
    # A test of a missing name is missing, and the filter drops its row, in
    # pandas as in Arrow. A missing name is in no list.
    elif (
        isinstance(dtype, pd.StringDtype)
        and dtype.storage == "pyarrow"
        and dtype.na_value is pd.NA
        and held in (pa.string(), pa.large_string())
    ):
        # A gene column is read as a dictionary. The tests are of its names.
        field = field.cast(pa.string())
        if name == "Isin":
            # Dask keeps a list, tuple, set or array of plain values as one
            # piece of data. Anything else is left to pandas.
            (node,) = dict(value.operands[0].dask).values()
            names = node.value
            if type(names) in (list, tuple, set, frozenset, np.ndarray) and all(
                type(entry) in (str, np.str_) for entry in names
            ):
                return field.isin(pa.array(list(names), pa.string()))
        elif name == "FunctionMap" and operands[1:3] == ["str", "startswith"]:
            # One text and no option: pandas also takes several, and ``na``.
            (prefix,) = operands[3]
            if type(prefix) is str and value == {}:
                return pc.starts_with(field, prefix)
    return None


def _row_masks(plan, keep, tested):
    """Evaluate a row filter on every row group; return the plan of the kept rows.

    ``tested`` names the columns that the filter of a frame tests as numbers
    or booleans: pandas and Arrow answer alike only where none of their
    values is missing. One that is, or a filter that is not boolean, raises.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa
    import pyarrow.dataset as ds

    base_columns = {"keep": keep}

    def _unchecked_tested(i):
        """Return tested column names whose null-freeness is not proven by statistics."""
        if not tested:
            return ()
        piece = plan.pieces[i]
        meta = piece.metadata
        rg_info = piece.row_groups
        if meta is None or not rg_info or len(rg_info) != 1:
            return tested
        rg = meta.row_group(rg_info[0].id)
        names = meta.schema.names
        if len(names) != rg.num_columns:
            return tested
        name_to_idx = {}
        for idx, col_name in enumerate(names):
            name_to_idx[col_name] = None if col_name in name_to_idx else idx
        need = []
        for name in tested:
            idx = name_to_idx.get(name)
            if idx is None:
                need.append(name)
                continue
            chunk = rg.column(idx)
            if chunk.is_stats_set and chunk.statistics.has_null_count:
                if chunk.statistics.null_count:
                    raise TypeError("the row filter does not say which rows it keeps")
            else:
                need.append(name)
        return need

    def mask(i):
        """The rows that row group ``i`` keeps."""
        unchecked = _unchecked_tested(i)
        if unchecked:
            columns = base_columns | {
                f"tested {name}": ds.field(name) for name in unchecked
            }
        else:
            columns = base_columns
        keep_col, *rest = plan.read(i, columns).columns
        boolean = pa.types.is_boolean(keep_col.type) and len(keep_col) == plan.rows[i]
        if not boolean or any(column.null_count for column in rest):
            raise TypeError("the row filter does not say which rows it keeps")
        return keep_col.combine_chunks()

    with ThreadPoolExecutor(max(1, pa.cpu_count())) as pool:
        masks = list(pool.map(mask, range(len(plan.rows))))
    # A row group from which no row stays is not read, whatever it holds.
    kept = [i for i, mask in enumerate(masks) if mask.true_count]
    pieces = [plan.pieces[i] for i in kept]
    rows = [masks[i].true_count for i in kept]
    # A mask of billions of rows is large: none where every row stays.
    masks = [None if masks[i].true_count == len(masks[i]) else masks[i] for i in kept]
    return plan._replace(pieces=pieces, rows=rows, masks=masks)


def _row_groups(points, gene_column=None):
    """Plan a read by row group of Parquet-backed points, or return None.

    A plan is made for a plain Parquet dataset of Arrow, also under
    ``Dataset.filter``, and for a Dask frame that reads Parquet as
    :func:`_parquet_scan` takes it, also under one row filter or with x and y
    scaled, as :func:`_arrow` translates them. Any other source, and any of
    these that :func:`_planned` turns down, whose files do not open or whose
    filter Arrow does not evaluate, has no plan and is read as before. That is
    decided here: of the points, only the columns of a row filter are read
    for it, on threads. Where a thread cannot start, that error is raised.
    """
    dataset = callable(getattr(points, "scanner", None))
    if not dataset and not hasattr(points, "get_partition"):
        # A pandas frame has no files behind it and may come without pyarrow.
        return None
    try:
        return _planned(points, gene_column, dataset=dataset)
    except Exception as error:
        if str(error).startswith("can't start new"):
            raise  # The bounded batches need threads too, and may not answer without.
        return None  # The scan or pandas says what is wrong.


def _planned(points, gene_column, *, dataset):
    """Make the plan of :func:`_row_groups`, which answers what is raised here."""
    from itertools import count

    import pyarrow as pa
    import pyarrow.dataset as ds

    keep = None
    tested = []
    scale = {}
    if dataset:
        # A dataset with reading options of its own is left to its scan.
        plain = ds.ParquetFileFormat()
        if not isinstance(points, ds.FileSystemDataset) or points.format != plain:
            return None
        schema = points.schema
        source = _point_columns(schema)
        if gene_column is not None and not _string_gene(schema, gene_column):
            return None
        # Dataset.filter keeps its expression, the only scan option such a dataset
        # carries, and the fragments it applies to out of the public interface.
        if getattr(points, "_scan_options", None):
            ((option, keep),) = points._scan_options.items()
            if option != "filter" or not isinstance(keep, ds.Expression):
                return None
            # As a scan does, leave out the row groups that statistics rule out.
            held = points._get_fragments(None)
            fragments = [f.subset(filter=keep, schema=schema) for f in held]
        else:
            fragments = list(points.get_fragments())
        # A row group read alone does not know what a partition guarantees.
        whole = ds.scalar(True)  # noqa: FBT003 - Arrow takes the value by position
        if not all(f.partition_expression.equals(whole) for f in (points, *fragments)):
            return None
        if gene_column is not None:
            # The names are read as the codes of each row group's dictionary.
            options = ds.ParquetReadOptions(dictionary_columns=[gene_column])
            fmt = ds.ParquetFileFormat(read_options=options)
            fresh = []
            for fragment in fragments:
                again = fmt.make_fragment(fragment.path, fragment.filesystem)
                # A file written again since the dataset read it is left to the
                # scan of the dataset, which reports it.
                if not again.metadata.equals(fragment.metadata):
                    return None
                # A subset reads its row groups in file order.
                ids = [group.id for group in fragment.row_groups]
                fresh.append(again.subset(row_group_ids=ids))
            fragments = fresh
    else:
        import pandas as pd

        expr = getattr(points, "expr", None)
        mask = None
        below = points
        if type(expr).__module__ == "dask.dataframe.dask_expr._expr":
            from dask.dataframe.dask_expr import _expr, new_collection

            # One step above the read: a row filter, or x and y assigned.
            if type(expr) is _expr.Filter and len(expr.operands) == 2:
                expr, mask = expr.operands
            elif type(expr) is _expr.Assign and len(expr.operands) in (3, 5):
                pairs = dict(zip(expr.operands[1::2], expr.operands[2::2], strict=True))
                if pairs.keys() <= {"x", "y"}:
                    expr, scale = expr.operands[0], pairs
            below = new_collection(expr)
        # Only text is read as codes. The frame names any other gene by its categories.
        dtypes = points.dtypes
        gene = dtypes.get(gene_column)
        if gene_column is not None and not isinstance(gene, pd.StringDtype):
            return None
        scan = _parquet_scan(below, dictionary=gene_column)
        if scan is None:
            return None
        fragments = scan.fragments
        source = {axis: scan.aliases.get(axis, axis) for axis in "xy"}
        schema = fragments[0].metadata.schema.to_arrow_schema()
        known = scan.aliases, schema, dtypes
        if mask is not None:
            # Dask moves no filter into such a read: pandas tests every row.
            if getattr(type(scan.expr), "_filter_passthrough", 1) is not False:
                return None
            keep = _arrow(mask, expr, known, tested, count())
            if keep is None:
                return None
        for axis, value in scale.items():
            # Each of x and y is its own stored column times a number.
            factors = []
            scale[axis] = _arrow(value, expr, known, factors, count())
            if scale[axis] is None or factors != [source[axis]]:
                return None

    pieces, rows = [], []
    for fragment in fragments:
        # The scan of a dataset casts a file that differs from its schema, and
        # pandas reads each file as it is. What a file states counts here, not
        # the dictionary that its names are read as.
        stated = fragment.metadata.schema.to_arrow_schema()
        if not stated.equals(schema):
            return None
        # pandas labels the columns and the rows as the metadata of a file
        # says. A row group read alone gives the frame that Dask computes
        # where every column goes by its stored name under labels of text,
        # and the rows are numbered without a name or labelled by stored columns.
        meta = (not dataset and stated.pandas_metadata) or {}
        index = meta.get("index_columns", ())
        levels = meta.get("column_indexes", ())
        for column in meta.get("columns", ()):
            if column.get("field_name", column["name"]) not in (column["name"], *index):
                return None
        for key in index:
            ok = key in stated.names if type(key) is str else key.get("name") is None
            if not ok:
                return None
        if any(level.get("pandas_type") != "unicode" for level in levels):
            return None
        for group in fragment.row_groups:
            if group.num_rows > _GROUP_ROWS:
                return None
            # Arrow reads no batch of a row group without rows.
            if group.num_rows:
                pieces.append((fragment, group.id))
                rows.append(group.num_rows)
    # A source of many small row groups is read faster as before: a dataset
    # in one scan, and a filtered or scaled frame by its partitions, where
    # pandas reads a row the faster without its name.
    if dataset:
        small = len(rows) > _MANY_GROUPS and sum(rows) < _SMALL_GROUP * len(rows)
    else:
        rate = _SMALL_GROUP * (1 if gene_column else 4)
        small = len(rows) > _PARTITION_GROUPS * len(fragments) + sum(rows) // rate
    if small and (dataset or keep is not None or scale):
        return None
    pieces = [fragment.subset(row_group_ids=[i]) for fragment, i in pieces]
    # x and y are float columns of one type: Arrow raises for a name held twice.
    kind, other = (schema.field(source[axis]).type for axis in "xy")
    if kind != other or kind not in (pa.float32(), pa.float64()):
        return None
    dtype = np.dtype(kind.to_pandas_dtype())
    # A coordinate of a frame, scaled or not, is of the type the files hold.
    if not dataset and any(points.dtypes[axis] != dtype for axis in "xy"):
        return None
    columns = {axis: ds.field(source[axis]) for axis in "xy"} | scale
    if gene_column is not None:
        columns["gene"] = ds.field(gene_column)
    plan = RowGroups(pieces, rows, None, columns, dtype, gene_column is not None)
    return plan if keep is None else _row_masks(plan, keep, sorted(set(tested)))
