# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from itertools import batched
from typing import Any, NamedTuple

import numpy as np


def _pandas(frame):
    """Return a cuDF frame as pandas, and anything else as it is."""
    convert = getattr(frame, "to_pandas", None)
    # An Arrow table converts too, but its columns are read as they are.
    return convert() if callable(convert) and hasattr(frame, "iloc") else frame


def _is_dask(points):
    """Tell a Dask frame, not a frame with a column of the name of its method."""
    return callable(getattr(points, "get_partition", None))


# Partitions of files that Dask reads side by side, and that host memory holds.
_PARTITIONS_AT_ONCE = 8
# The steps of a Dask frame that give each row from that row alone. Dask may leave
# out columns before them. Before any other step that changes the rows, their
# order or their partitions, or Dask fails.
_ROW_STEPS = (
    *("Projection", "Filter", "Assign", "ColumnsSetter", "RenameFrame", "AsType"),
    *("Binop", "Unaryop", "Isin", "Between", "IsNa", "NotNull", "Abs", "Round"),
    *("Clip", "PropertyMap", "FunctionMap", "ArrowStringConversion"),
)
# The steps, next to Dask's blockwise ones, whose partitions are computed one at a
# time for the cost of the partitions that they are made of.
_PARTITION_STEPS = {
    *("Repartition", "RepartitionToFewer", "RepartitionToMore", "RepartitionSize"),
    *("RepartitionDivisions", "RepartitionFreq", "Partitions", "Concat"),
    *("FromGraph", "DelayedsExpr", "_DelayedExpr"),
}


def _steps(frame):
    """Say how the partitions of a Dask frame are computed.

    "rows": each row from that row alone, "partitions": one by one, or "whole":
    together, as for a sort or a merge, where one alone costs as much as all.
    """
    expr, api = getattr(frame, "expr", None), _dask_api()
    if expr is None or api is None:
        return "partitions"
    _expr, accessor, parquet, _ = api
    kinds = [getattr(_expr, name, None) for name in _ROW_STEPS]
    kinds += [getattr(accessor, name, None) for name in _ROW_STEPS]
    kinds = tuple(kind for kind in kinds if kind is not None)
    steps = list(expr.walk())
    # Dask reads a file by one of these. The one through Arrow's filesystem joins
    # small files, which changes the answer of a step where their types differ.
    read = getattr(parquet, "ReadParquetFSSpec", ())

    def rowwise(step):
        # A delayed task or a user callback may change the rows on replay.
        if type(step).__name__ == "_DelayedExpr":
            return _dask_delayed_value(step) is not None
        if isinstance(step, getattr(accessor, "FunctionMap", ())):
            return not any(map(callable, (*step.args, *step.kwargs.values())))
        return isinstance(step, (*kinds, read))

    if type(expr) is getattr(parquet, "ReadParquetPyarrowFS", None) or all(
        map(rowwise, steps)
    ):
        return "rows"
    blockwise = getattr(_expr, "Blockwise", ())
    if all(
        isinstance(step, blockwise) or type(step).__name__ in _PARTITION_STEPS
        for step in steps
    ):
        return "partitions"
    return "whole"


def _select(part, columns):
    """Return ``columns`` of a computed frame."""
    missing = [name for name in columns if name not in part.columns]
    if missing:
        raise ValueError(f"point tables must contain {missing[0]!r} columns")
    return part[list(columns)]


def _delayed(frame, columns):
    """Return ``columns`` of the partitions of a Dask frame, as ``compute()`` makes them.

    Not ``get_partition(i)``: a partition computed as the only one of its frame
    takes the random state and the number of the first. And not of
    ``frame[columns]``, but for steps on single rows: Dask sorts, splits and joins
    partitions by what it reads of them.
    """
    if _steps(frame) == "rows" and set(columns) <= set(frame.columns):
        # Unlike compute(), do not join the small files of so few columns: this
        # changes the answer of a step where the files differ in their types.
        return frame[list(columns)].simplify().to_delayed(optimize_graph=False)
    from dask import delayed

    select = delayed(_select, pure=False)
    return [select(part, columns) for part in frame.to_delayed()]


def _partition_groups(parts):
    """Keep outputs sharing a Dask task in the same compute call, in row order.

    Splitting a partition after a random transformation must split one result.
    Follow each task's dependencies once, extending the group of its first
    consumer whenever another partition also needs it. Shared literals are safe.
    """
    from dask.core import get_dependencies, istask

    first = {}
    last = list(range(len(parts)))
    for i, part in enumerate(parts):
        pending = [part.key]
        while pending:
            key = pending.pop()
            if key in first:
                last[first[key]] = i
                continue
            if istask(part.dask[key]):
                first[key] = i
            pending.extend(get_dependencies(part.dask, key))

    start = end = 0
    for i, limit in enumerate(last):
        end = max(end, limit)
        if i == end:
            yield parts[start : i + 1]
            start = i + 1


def _partitions(frame, columns, convert=None):
    """Yield ``columns`` of a frame as pandas, partition by partition.

    ``convert`` is called on each, for files on the threads that read them, and on
    a million rows at a time of a frame that is in memory as a whole.
    """
    steps = _steps(frame) if _is_dask(frame) else None
    if steps in (None, "whole"):
        read = _select if steps is None else _computed
        part = _pandas(read(frame, columns))
        step = max(1, len(part)) if convert is None else 1 << 20
        for start in range(0, max(1, len(part)), step):
            piece = part.iloc[start : start + step]
            yield piece if convert is None else convert(piece)
        return
    import dask

    parts = _delayed(frame, columns)
    if steps == "rows":
        groups = batched(parts, _PARTITIONS_AT_ONCE)
    else:
        groups = _partition_groups(parts)
    task = dask.delayed(_converted, pure=False)
    for group in groups:
        tasks = [task(convert, part) for part in group]
        done = list(dask.compute(*tasks))
        while done:
            yield done.pop(0)  # Held by the caller alone.


def _converted(convert, part):
    part = _pandas(part)
    return part if convert is None else convert(part)


def _computed(frame, columns):
    """Return ``columns`` of a Dask frame as pandas, each partition computed once."""
    # Only compute() itself gives its order of the rows that a sort finds equal.
    return _pandas(_select(frame.compute(), columns))


def _settled(frame, columns):
    """Compute a Dask frame that is costly to read by partition, or twice.

    So is one of which Dask lists no columns, as under some filters: only the
    computed frame tells them.
    """
    if not _is_dask(frame):
        return frame
    if not len(frame.columns):
        return _pandas(frame.compute())
    if set(columns) <= set(frame.columns) and _steps(frame) == "whole":
        return _computed(frame, columns)
    return frame


def _string_gene(schema, name):
    import pyarrow as pa

    if name not in schema.names:
        return False
    field = schema.field(name).type
    if pa.types.is_dictionary(field):
        field = field.value_type
    return (
        pa.types.is_string(field)
        or pa.types.is_large_string(field)
        or (hasattr(pa, "string_view") and field == pa.string_view())
    )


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


def host_points(points, *, rows, dtype, buffers=None):
    """Yield contiguous XY slices in polygon precision, in source order."""
    if _is_dask(points):
        if len(points.columns):
            _select(points, ("x", "y"))  # Name a missing column before any work.
        batches = _partitions(points, ("x", "y"))
    elif callable(getattr(points, "scanner", None)):
        batches = _read_batches(
            points, list(_point_columns(points.schema).values()), rows
        )
    elif callable(getattr(points, "to_batches", None)):
        batches = points.to_batches()
    elif isinstance(points, np.ndarray):
        if points.ndim == 1 and points.size % 2 == 0:
            points = points.reshape(-1, 2)
        batches = (points,)
    elif hasattr(points, "columns"):
        batches = (points,)
    else:
        batches = points
    for batch in batches:
        yield from _slices(batch, rows, dtype, buffers)
        del batch  # Release the live partition before computing the next.


def _slices(batch, rows, dtype, buffers):
    array = isinstance(batch, np.ndarray)
    if array:
        if batch.ndim == 1:
            # Two such arrays are x and y as often as two interleaved batches.
            raise ValueError(
                "a batch is an (N, 2) array or a table with 'x' and 'y' columns, "
                "not a one-dimensional array: stack x and y with numpy.stack"
            )
        if batch.ndim != 2 or batch.shape[1] != 2:
            raise ValueError("expected (N, 2) coordinates")
        if batch.dtype.kind not in "fiu":
            raise TypeError("point coordinates must be numeric")
        total = len(batch)
    else:
        batch = _pandas(batch)
        try:
            columns = (
                _point_columns(batch.schema).values()
                if hasattr(batch, "schema") and not hasattr(batch, "iloc")
                else ("x", "y")
            )
            x, y = (batch[k] for k in columns)
        except (KeyError, TypeError) as exc:
            raise ValueError("point tables must contain 'x' and 'y' columns") from exc
        # The length of a dict of columns is the number of its columns.
        total = len(x)
        if len(y) != total:
            raise ValueError("point columns 'x' and 'y' must have the same length")
        x, y = getattr(x, "iloc", x), getattr(y, "iloc", y)
    for start in range(0, total, rows):
        n = min(rows, total - start)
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


class _Unsupported(Exception):
    """Source or expression that cannot be planned by row group."""


class _ParquetSource(NamedTuple):
    """Parquet fragments and coordinate aliases discovered from a Dask frame."""

    fragments: list
    aliases: dict[str, str]
    expr: Any


def _dask_api():
    """Return Dask's internal expression modules when available, else None."""
    try:
        from dask.dataframe.dask_expr import _accessor, _expr, new_collection
        from dask.dataframe.dask_expr.io import parquet
    except ImportError:
        return None
    return _expr, _accessor, parquet, new_collection


def _ops(node, cls, arity=None):
    """Return ``node.operands`` when ``type(node) is cls`` and arity matches."""
    if cls is None or type(node) is not cls:
        return None
    ops = getattr(node, "operands", None)
    if ops is None or (arity is not None and len(ops) != arity):
        return None
    return ops


def _dask_delayed_value(expr):
    """Extract a single literal payload from a dask-expr ``_DelayedExpr``, or None."""
    operands = getattr(expr, "operands", ())
    if type(expr).__name__ != "_DelayedExpr" or len(operands) != 1:
        return None
    graph = getattr(operands[0], "dask", None)
    if graph is None:
        return None
    try:
        items = list(dict(graph).values())
    except TypeError:
        return None
    return items[0].value if len(items) == 1 and hasattr(items[0], "value") else None


def _pandas_uses_numexpr() -> bool:
    """Return whether pandas evaluates numeric ops through numexpr."""
    import pandas as pd

    if not pd.get_option("compute.use_numexpr"):
        return False
    try:
        from pandas.core.computation import expressions
    except ImportError:
        from importlib.util import find_spec

        return find_spec("numexpr") is not None
    return bool(getattr(expressions, "USE_NUMEXPR", False))


def _string_null_mode(dtype):
    """Return ``'na'``, ``'nan'``, ``'object'``, or None for a text column dtype."""
    import pandas as pd

    if dtype == np.dtype("object"):
        return "object"
    if isinstance(dtype, pd.StringDtype):
        if dtype.na_value is pd.NA:
            return "na"
        if isinstance(dtype.na_value, float) and np.isnan(dtype.na_value):
            return "nan"
    return None


def _unwrap_dask_step(points):
    """Unwrap one outer Filter or x/y Assign step on a Dask frame."""
    expr = getattr(points, "expr", None)
    api = _dask_api()
    if expr is None or api is None:
        return points, expr, None, {}
    _expr, _, _, new_collection = api
    base = getattr(_expr, "Expr", None)
    if base is None or not isinstance(expr, base):
        return points, expr, None, {}
    if (ops := _ops(expr, getattr(_expr, "Filter", None), 2)) is not None:
        inner, mask, scale = ops[0], ops[1], {}
    elif (ops := _ops(expr, getattr(_expr, "Assign", None))) is not None and len(
        ops
    ) in (3, 5):
        pairs = dict(zip(ops[1::2], ops[2::2], strict=True))
        if not pairs.keys() <= {"x", "y"}:
            return points, expr, None, {}
        inner, mask, scale = ops[0], None, pairs
    else:
        return points, expr, None, {}
    if not isinstance(inner, base):
        return points, expr, None, {}
    return new_collection(inner), inner, mask, scale


def _parquet_source(frame, *, dictionary=None) -> _ParquetSource | None:
    """Discover Parquet fragments and coordinate aliases for a Dask Parquet frame."""
    expr = getattr(frame, "expr", None)
    api = _dask_api()
    if expr is None or api is None:
        return None
    _expr, _, parquet, _ = api
    assign_cls = getattr(_expr, "Assign", None)
    setter_cls = getattr(_expr, "ColumnsSetter", None)
    proj_cls = getattr(_expr, "Projection", None)
    read_cls = getattr(parquet, "ReadParquetFSSpec", None)
    if None in (assign_cls, setter_cls, proj_cls, read_cls):
        return None

    aliases = {}
    # PointsModel.parse renames the projected x/y columns and assigns the
    # other columns from the same read. Other transforms use Dask.
    if type(expr) in (assign_cls, setter_cls):
        sources = []
        while (ops := _ops(expr, assign_cls, 3)) is not None:
            expr, name, series = ops
            sops = _ops(series, proj_cls, 2)
            # A comparison with an Index or an array has no single answer.
            label = None if sops is None else sops[1]
            if type(label) is not str or name in ("x", "y") or label != name:
                return None
            sources.append(sops[0])
        sops = _ops(expr, setter_cls, 2)
        if sops is None or list(sops[1]) != ["x", "y"]:
            return None
        pops = _ops(sops[0], proj_cls, 2)
        if pops is None or any(s is not pops[0] for s in sources):
            return None
        expr, physical = pops
        if not isinstance(physical, list) or len(physical) != 2:
            return None
        aliases = dict(zip(("x", "y"), physical, strict=True))

    if type(expr) is not read_cls:
        return None
    params = getattr(expr, "_parameters", None)
    operands = getattr(expr, "operands", None)
    if not params or operands is None:
        return None
    options = dict(zip(params, operands, strict=False))
    overrides = ("filters", "_partitions", "categories", "index")
    dtypes = [frame.dtypes.get(k) for k in ("x", "y")]
    if (
        options.get("engine") != "pyarrow"
        or options.get("kwargs") not in ({}, {"dtype_backend": None})
        or any(k not in options or options[k] is not None for k in overrides)
        or any(str(t) not in ("float32", "float64") for t in dtypes)
    ):
        return None
    match getattr(expr, "_dataset_info", None), getattr(expr, "_plan", None):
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
            return _ParquetSource(fragments, aliases, expr) if fragments else None
        case _:
            return None


class RowGroups(NamedTuple):
    """Row groups of Parquet-backed points that threads decode independently."""

    pieces: list  # one fragment per row group, in source order
    rows: list  # the rows that each gives
    masks: list | None  # per row group the rows a filter keeps, None for all
    columns: dict  # x, y and gene as Arrow expressions of the stored columns
    dtype: np.dtype  # of x and y as stored
    gene: bool  # whether a gene column is read
    listed: bool = False  # whether every name of the dictionaries counts as a gene

    def read(self, i, columns=None, *, filtered=True):
        """Read group ``i``, leaving its mask to the caller if ``filtered=False``."""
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
        if mask is None or not filtered:
            return table
        if not self.listed:
            return table.filter(mask)
        # The names count of the chunks too from which the filter keeps no row.
        import pyarrow as pa

        kept, start = [], 0
        for chunk in table["gene"].chunks:
            kept.append(chunk.filter(mask.slice(start, len(chunk))))
            start += len(chunk)
        others = {k: table[k].filter(mask) for k in table.column_names if k != "gene"}
        return pa.table(others | {"gene": pa.chunked_array(kept, table["gene"].type)})


def _arrow(step, frame, known, columns, steps):
    """Translate a row filter or a scaled column of ``frame`` for Arrow, or None.

    Arrow gives what pandas gives for these steps over columns of ``frame``:
    a boolean column; a column of numbers compared with a number its type
    holds; a float column times a number; a string or categorical column under
    ``isin(names)``, ``==`` / ``!=``, or (for ``StringDtype``)
    ``str.startswith(text)``; and tests joined with ``&``, ``|`` and ``~``. ``known`` holds the stored names,
    the schema of the files and the dtypes of the frame. ``columns`` takes the
    stored name of each column whose null handling needs checking. ``steps`` is an
    ``itertools.count`` of the steps met.
    """
    import operator

    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    api = _dask_api()
    if api is None:
        return None
    _expr, _accessor, _, _ = api

    name = type(step).__name__
    operands = list(getattr(step, "operands", ()))
    kind = getattr(_accessor if name == "FunctionMap" else _expr, name, None)
    if (
        next(steps) >= _MASK_SIZE
        or kind is None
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
    col_ops = _ops(step if name == "Projection" else operands[0], _expr.Projection, 2)
    if col_ops is None or col_ops[0] is not frame:
        return None
    aliases, schema, dtypes = known
    label = col_ops[1]
    if type(label) is not str or label not in dtypes:
        return None
    stored = aliases.get(label, label)
    indices = schema.get_all_field_indices(stored)
    if len(indices) != 1:
        return None
    dtype = dtypes[label]
    held = schema.field(indices[0]).type
    field = ds.field(stored)
    value = operands[-1]

    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        try:
            held_dtype = held.to_pandas_dtype()
        except (NotImplementedError, TypeError):
            return None
        if dtype != held_dtype:
            return None
        columns.append(stored)
        if name == "Projection":
            return field if pa.types.is_boolean(held) else None
        if type(value) not in (int, float) or dtype.kind not in "iuf":
            return None
        # pandas compares 64-bit integers with a float as floats, which do
        # not hold every one of them.
        if type(value) is float and dtype.kind != "f" and dtype.itemsize > 4:
            return None
        if name == "Mul":
            # pandas multiplies a float column by a Python number in the dtype
            # of the column; active numexpr promotes float32 * Python scalar.
            if dtype.kind != "f" or (dtype == np.float32 and _pandas_uses_numexpr()):
                return None
            if not np.isfinite(value) or abs(value) > float(np.finfo(dtype).max):
                return None
            return field * pa.scalar(dtype.type(value))
        if name not in ("LT", "LE", "GT", "GE", "EQ", "NE"):
            return None
        # pandas and Arrow promote a column and a number differently. They
        # compare the same two numbers where the column's type holds it.
        try:
            number = pa.scalar(value, held)
        except (OverflowError, pa.ArrowInvalid, pa.ArrowTypeError):
            return None
        if number.as_py() == value:
            return getattr(operator, name.lower())(field, number)
        return None

    # String column: match pandas 2/3 null semantics for StringDtype and object.
    # Categories of text are tested as text: a missing one equals no name.
    categorical = isinstance(dtype, pd.CategoricalDtype)
    if categorical and pa.types.is_dictionary(held):
        held = held.value_type
    mode = "category" if categorical else _string_null_mode(dtype)
    if mode is not None and held in (pa.string(), pa.large_string()):
        # A gene column is read as a dictionary. The tests are of its names.
        field = field.cast(pa.string())
        if name == "Isin":
            names = _dask_delayed_value(value)
            if (
                type(names) in (list, tuple, set, frozenset, np.ndarray)
                and not (isinstance(names, np.ndarray) and names.ndim != 1)
                and all(type(entry) in (str, np.str_) for entry in names)
            ):
                return field.isin(pa.array(list(names), pa.string()))
        elif (
            mode in ("na", "nan")
            and name == "FunctionMap"
            and operands[1:3] == ["str", "startswith"]
        ):
            args = operands[3]
            if (
                isinstance(args, tuple)
                and len(args) == 1
                and type(args[0]) is str
                and value == {}
            ):
                columns.append(stored)
                expr = pc.starts_with(field, args[0])
                return expr if mode == "na" else pc.coalesce(expr, False)
        elif name in ("EQ", "NE") and type(value) is str:
            columns.append(stored)
            expr = field == value if name == "EQ" else field != value
            return expr if mode == "na" else pc.coalesce(expr, name == "NE")
    return None


def _row_masks(plan, keep, tested):
    """Evaluate a row filter on every row group; return the plan of the kept rows.

    ``tested`` names the columns that the filter of a frame tests as numbers
    or booleans: pandas and Arrow answer alike only where none of their
    values is missing. One that is, or a filter that is not boolean or has no
    matching Arrow kernel, raises :class:`_Unsupported`.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa
    import pyarrow.dataset as ds

    columns = {"keep": keep} | {f"tested {name}": ds.field(name) for name in tested}

    def mask(i):
        """The rows that row group ``i`` keeps."""
        try:
            table = plan.read(i, columns)
        except (pa.ArrowNotImplementedError, pa.ArrowTypeError, OSError) as exc:
            # Arrow reports an encoding that it cannot read as a dictionary in a
            # plain OSError. The next reader meets any other, and reports it.
            raise _Unsupported("Arrow cannot evaluate the row filter") from exc
        keep_col, *rest = table.columns
        boolean = pa.types.is_boolean(keep_col.type) and len(keep_col) == plan.rows[i]
        if not boolean or any(column.null_count for column in rest):
            raise _Unsupported("the row filter does not say which rows it keeps")
        values = (
            keep_col.chunk(0) if keep_col.num_chunks == 1 else keep_col.combine_chunks()
        )
        # Count on the decoding worker, before the bitmap leaves its cache.
        n = values.true_count
        return n, None if n == len(values) else values

    with ThreadPoolExecutor(max(1, pa.cpu_count())) as pool:
        results = list(pool.map(mask, range(len(plan.rows))))
    # A row group from which no row stays is not read, but for the names it lists.
    kept = [i for i, (n, _) in enumerate(results) if n]
    if plan.listed:
        if not kept:
            raise _Unsupported("the row filter keeps no row")
        kept = range(len(results))
    pieces = [plan.pieces[i] for i in kept]
    rows = [results[i][0] for i in kept]
    masks = [results[i][1] for i in kept]
    return plan._replace(pieces=pieces, rows=rows, masks=masks)


def _row_groups(points, gene_column=None):
    """Plan a read by row group of Parquet-backed points, or return None.

    A plan is made for a plain Parquet dataset of Arrow, also under
    ``Dataset.filter``, and for a Dask frame that reads Parquet as
    :func:`_parquet_source` takes it, also under one row filter or with x and y
    scaled, as :func:`_arrow` translates them. Unsupported sources or
    expressions and insufficient memory for the plan return ``None`` so the
    caller can read Dask partitions or Arrow batches. An ``OSError`` evaluating
    a filter also falls back to the reader of the same files. Other I/O,
    corrupt-file, and thread-creation errors propagate.
    """
    dataset = callable(getattr(points, "scanner", None))
    if not dataset and not _is_dask(points):
        # A pandas frame has no files behind it and may come without pyarrow.
        return None
    try:
        return _planned(points, gene_column, dataset=dataset)
    except (_Unsupported, MemoryError):
        return None


def _planned(points, gene_column, *, dataset):
    """Make the plan of :func:`_row_groups`, raising :class:`_Unsupported`."""
    from itertools import count

    import pyarrow as pa
    import pyarrow.dataset as ds

    keep = None
    tested = []
    scale = {}
    listed = False
    if dataset:
        # A dataset with reading options of its own is left to its scan.
        plain = ds.ParquetFileFormat()
        if not isinstance(points, ds.FileSystemDataset) or points.format != plain:
            return None
        schema = points.schema
        try:
            source = _point_columns(schema)
        except ValueError:
            return None
        if gene_column is not None and not _string_gene(schema, gene_column):
            return None
        # Dataset.filter keeps its expression, the only scan option such a dataset
        # carries, and the fragments it applies to out of the public interface.
        scan_options = getattr(points, "_scan_options", None)
        if scan_options:
            if not isinstance(scan_options, dict) or len(scan_options) != 1:
                return None
            ((option, keep),) = scan_options.items()
            get_fragments = getattr(points, "_get_fragments", None)
            if (
                option != "filter"
                or not isinstance(keep, ds.Expression)
                or not callable(get_fragments)
            ):
                return None
            # As a scan does, leave out the row groups that statistics rule out.
            held = get_fragments(None)
            try:
                fragments = [f.subset(filter=keep, schema=schema) for f in held]
            except (pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                raise _Unsupported("Arrow cannot bind dataset filter") from exc
        else:
            fragments = list(points.get_fragments())
        # A row group read alone does not know what a partition guarantees.
        whole = ds.scalar(True)  # noqa: FBT003 - Arrow takes the value by position
        if not all(f.partition_expression.equals(whole) for f in (points, *fragments)):
            return None
        fmt = plain
        if gene_column is not None:
            # The names are read as the codes of each row group's dictionary.
            options = ds.ParquetReadOptions(dictionary_columns=[gene_column])
            fmt = ds.ParquetFileFormat(read_options=options)
        fresh = []
        for fragment in fragments:
            if fragment.filesystem is None:
                return None
            again = fmt.make_fragment(fragment.path, fragment.filesystem)
            # A file written again since the dataset read it is left to the scan
            # of the dataset, which reports it. So is one that a plain format does
            # not open: a format hides the keys of encrypted files, and is equal
            # to one without them.
            try:
                same = again.metadata.equals(fragment.metadata)
            except FileNotFoundError:
                raise
            except OSError:
                return None
            if not same:
                return None
            # A subset reads its row groups in file order.
            ids = [group.id for group in fragment.row_groups]
            fresh.append(again.subset(row_group_ids=ids))
        fragments = fresh
    else:
        import pandas as pd

        below, expr, mask, scale = _unwrap_dask_step(points)
        # Text and categories of text are read as codes. The categories of a
        # partition are the dictionaries of its row groups, in their order.
        dtypes = points.dtypes
        gene = dtypes.get(gene_column)
        listed = isinstance(gene, pd.CategoricalDtype)
        if gene_column is not None and not (listed or isinstance(gene, pd.StringDtype)):
            return None
        discovered = _parquet_source(below, dictionary=gene_column)
        if discovered is None:
            return None
        fragments = discovered.fragments
        source = {axis: discovered.aliases.get(axis, axis) for axis in "xy"}
        schema = fragments[0].metadata.schema.to_arrow_schema()
        if listed and not pa.types.is_dictionary(schema.field(gene_column).type):
            return None
        known = discovered.aliases, schema, dtypes
        if mask is not None:
            # Dask moves no filter into such a read: pandas tests every row.
            if getattr(type(discovered.expr), "_filter_passthrough", None) is not False:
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

    tested = set(tested)
    text = {name for name in tested if _string_gene(schema, name)}
    text_types = None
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
        # Arrow schema equality ignores pandas metadata. A nullable string
        # propagates NA in comparisons where a str or object gives a boolean.
        # The mask translated from the frame's dtype must fit every file.
        current_types = {}
        for column in meta.get("columns", ()):
            col_name = column.get("name")
            if column.get("field_name", col_name) not in (col_name, *index):
                return None
            if col_name in text:
                current_types[col_name] = column.get("numpy_type")
        if text_types is None:
            text_types = current_types
        elif current_types != text_types:
            return None
        for key in index:
            ok = (
                key in stated.names
                if type(key) is str
                else isinstance(key, dict) and key.get("name") is None
            )
            if not ok:
                return None
        if any(
            not isinstance(level, dict) or level.get("pandas_type") != "unicode"
            for level in levels
        ):
            return None
        for group in fragment.row_groups:
            if group.num_rows > _GROUP_ROWS:
                return None
            # Arrow reads no batch of a row group without rows.
            if group.num_rows:
                pieces.append((fragment, group.id))
                rows.append(group.num_rows)
            elif listed:
                return None  # Its names are listed all the same.
    if listed and not rows:
        return None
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
    # x and y are float columns of one type and uniquely named in the schema.
    if any(len(schema.get_all_field_indices(source[axis])) != 1 for axis in "xy"):
        return None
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
    gene = gene_column is not None
    plan = RowGroups(pieces, rows, None, columns, dtype, gene, listed)
    return plan if keep is None else _row_masks(plan, keep, sorted(tested - text))
