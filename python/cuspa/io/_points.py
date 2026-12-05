# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextvars
import numbers
import uuid

import numpy as np

# Partitions of a Dask frame computed in one call. Dask reads them on as many
# threads, and as many are in host memory at a time, beside the ones that a
# repartition has cut from the same rows as the last of them.
_PARTITIONS = 8


# Steps of a Dask frame that give each row from that row alone: selections,
# renames and casts of columns, tests, edits and replacements of values,
# filters, and selections of partitions as they are. Dask calls more steps
# element-wise than these. The others hand a partition to a function or an
# expression (eval, combine, case_when), number the rows of a partition
# (reset_index, index), go by the values of a partition in a way that is not
# known here, or are gone from every frame that Dask has simplified, as a drop
# of columns is.
# The cast of frame.categorize() is row-wise too and is left out: Dask cannot
# select columns below a categorize() that two steps read, and for a
# repartitioned one says so only when it computes a partition.
_ROW_WISE = {
    "Abs",
    "Apply",
    "ArrowStringConversion",
    "AsType",
    "AsUnknown",
    "Assign",
    "Between",
    "Clip",
    "ColumnsSetter",
    "DropnaFrame",
    "DropnaSeries",
    "Fillna",
    "Filter",
    "FunctionMap",
    "IsNa",
    "Isin",
    "Loc",
    "Map",
    "Mask",
    "NotNull",
    "Partitions",
    "Projection",
    "Query",
    "RenameFrame",
    "RenameSeries",
    "Repartition",
    "Replace",
    "Round",
    "SplitMap",
    "ToFrame",
    "ToNumeric",
    "UFuncElemwise",
    "Where",
}
# Arithmetic, comparisons and logic, of two operands or of one.
_OPERATORS = {"Binop", "Unaryop"}
# Steps that keep some of the rows they are given, or give them to other
# partitions. What is made of such a step has its rows, and not the rows of
# the frame below it.
_ROW_CHOICES = {
    "DropnaFrame",
    "DropnaSeries",
    "Filter",
    "Loc",
    "Partitions",
    "Query",
    "Repartition",
}
# Steps that seed partition ``i`` with its ``i``-th random state. Dask lets
# neither reach the test of the steps below as an element-wise one: a sample
# is none, and a random split sits below a step that is none. The names
# guard a Dask that marks them element-wise.
_SEEDED = {"Sample", "Split"}


def _row_wise(frame):
    """Say whether a Dask frame gives every row from that row alone.

    Dask reads such a frame in any partitions it likes: one that selects few
    columns of its files reads several files as one partition, and a partition
    that is selected on its own is partition 0. Neither changes a row of such
    a frame. Any other step can go by the rows that share a partition, by the
    number of the partition, or by a value of the whole frame: a mapped
    function, an expression that pandas evaluates, a sample, a window, a
    cumulative sum, a quantile, a new index, a selection by index label, a
    join. The steps that only make columns the frame does not keep are left
    out, as Dask leaves them out.

    A value of the whole frame is refused even where no partition changes it
    in exact arithmetic. Dask computes it over the partitions it reads, which
    are other partitions once a frame selects few columns: a sum or a mean of
    floats follows them to its last digit, so that a mask at a mean can keep
    other rows, and a minimum that is zero can take the other sign.

    The index labels of a partition are no part of a row: a file numbers its
    rows from zero, and Arrow's filesystem numbers the rows of the files it
    joins. A frame that matches rows by label is refused: one that renames
    the labels of a column, one that is given a pandas series or frame for a
    value, and one whose step is given operands of other rows.
    """
    try:
        simplify = frame.expr.simplify
    except AttributeError:
        # A frame without expressions selects a partition from the whole graph.
        # A lazy frame that is not Dask's may keep anything under their name,
        # and has only its partitions to give.
        return True
    except Exception:  # noqa: BLE001
        return False
    try:
        simplified = simplify()
        steps = list(simplified.walk())
    except Exception:  # noqa: BLE001
        # A frame Dask cannot simplify is read as it computes.
        return False
    for step in steps:
        kind = type(step)
        if "dask_expr" not in kind.__module__:
            return False
        bases = {base.__name__ for base in kind.__mro__}
        if bases & _SEEDED:
            return False
        # A mapped function may ask for the number of its partition.
        if hasattr(kind, "_has_partition_info") and step._has_partition_info:
            return False
        # A read gives the rows of its files or of its frame.
        if not step.dependencies():
            continue
        if not (kind.__name__ in _ROW_WISE or bases & _OPERATORS):
            return False
        try:
            if _labelled(step) or not _own_rows(step, frame):
                return False
        except Exception:  # noqa: BLE001
            # A step that is not built as the ones known here.
            return False
    try:
        # A frame that is not Dask's may be walked to no step at all.
        return not steps or _same_rows(simplified)
    except Exception:  # noqa: BLE001
        # An expression that is not built as the ones known here.
        return False


def _own_rows(step, frame):
    """Say whether a step of a row-wise kind is given no more than its rows.

    pandas hands a function a whole partition where the function is a
    condition or a replacement, where it is applied by name or not by row,
    and a row with its index label where it is applied to a frame. A query
    can call a method of a column and name the index, which Dask numbers by
    partition. A cast to a categorical without categories lists the values of
    its partition, which only shows in a column whose categories the frame
    leaves to its partitions. Categories that are stated as a rename are
    given to those of the partition, the first to its first. Dask makes one
    kind of step of whatever it is handed as an element-wise function and
    hands that function the partition: only a ufunc of NumPy is known to take
    each value alone, and an array beside its columns is placed by position
    in the partition. A series whose labels a mapper renames is matched by
    them to the frame it is assigned to. A mapping that fills or rounds names
    the columns of a frame and the index labels of a column. A mapping that
    the mapping of a frame holds for a column fills that column by label, and
    Dask hands the mapping of a frame to a column that it selects below the
    step. A replacement and a conversion to numbers can retype the partitions
    they change, see :func:`_replaced_as_typed`.
    """
    name = type(step).__name__
    if name == "RenameSeries":
        # A name is no mapper: it leaves the labels of the rows.
        index = step.operand("index")
        return not (callable(index) or hasattr(index, "keys"))
    if name in ("Fillna", "Round"):
        given = step.operand("value" if name == "Fillna" else "decimals")
        if not hasattr(given, "keys"):
            return True
        # pandas hands a column of the frame what the mapping holds for it.
        return step.frame.ndim == 2 and not any(
            hasattr(value, "keys") for value in given.values()
        )
    if name == "UFuncElemwise":
        columns = {id(operand) for operand in step.dependencies()}
        beside = [value for value in step.args if id(value) not in columns]
        beside.extend(step.operand("kwargs").values())
        return isinstance(step.operand("func"), np.ufunc) and all(
            np.ndim(value) == 0 for value in beside
        )
    if name in ("Where", "Mask"):
        return not (callable(step.operand("cond")) or callable(step.operand("other")))
    if name == "Apply":
        return (
            step.frame.ndim == 1
            and callable(step.operand("function"))
            and not {"by_row", "axis"} & set(step.operand("kwargs"))
        )
    if name == "Map":
        # Other rows are looked up in the partition of a lazy mapping.
        return len(step.dependencies()) == 1
    if name in ("FunctionMap", "SplitMap"):
        accessor, method = step.operand("accessor"), step.operand("attr")
        if accessor == "str":
            return True
        if (accessor, method) != ("cat", "set_categories"):
            return False
        # Names look up the value of a row. As a rename, the third argument,
        # they take the places of the categories that the partition lists.
        args, kwargs = step.operand("args"), step.operand("kwargs")
        rename = args[2] if len(args) > 2 else kwargs.get("rename", False)
        return rename is False
    if name == "Query":
        return not step.operand("expr_kwargs") and _plain_test(
            step.operand("_expr"), step.frame.columns
        )
    if name == "AsType":
        return not (_categorizes(step.operand("dtypes")) and _unlisted(frame))
    if name == "Replace":
        # A lazy operand is a second frame.
        return len(step.dependencies()) == 1 and _replaced_as_typed(step)
    if name == "ToNumeric":
        # Numbers that are not narrowed are left as they are. Text is read,
        # and numbers are narrowed, as far as the values of a partition allow.
        kind = step.frame._meta.dtype
        return (
            step.operand("downcast") is None
            and isinstance(kind, np.dtype)
            and kind.kind in "biuf"
        )
    return True


def _replaced_as_typed(step):
    """Say whether a replacement leaves every column in the type it has.

    pandas retypes a column that cannot hold a new value where a row takes
    it, which is in some partitions and not in others: the steps behind it
    then compute in one type here and in another there. It replaces
    categories by the categories of a partition, and before pandas 3 gave a
    value without a replacement the value of the row above. A replacement is
    taken where the step states its values, as values, as ``{old: new}`` or,
    for the columns of a frame, as ``{column: {old: new}}``, and every column
    keeps its type whatever its rows hold, see :func:`_kept`.
    """
    old, new = step.operand("to_replace"), step.operand("value")
    if step.operand("regex") is not False:
        return False
    if step.frame.ndim == 2:
        names, kinds = list(step.frame.columns), list(step.frame._meta.dtypes)
    else:
        names, kinds = [None], [step.frame._meta.dtype]
    if new is not type(step)._defaults["value"]:
        olds = old if isinstance(old, (list, tuple)) else [old]
        news = new if isinstance(new, (list, tuple)) else [new] * len(olds)
        if len(olds) != len(news):
            return False
        pairs = list(zip(olds, news, strict=True))
    elif not isinstance(old, dict):
        # No value is stated beside the old ones.
        return False
    elif (
        step.frame.ndim == 2
        and old
        and all(isinstance(named, dict) for named in old.values())
    ):
        # pandas leaves the columns alone that the step does not name.
        return all(
            _kept(kind, *pair)
            for name, kind in zip(names, kinds, strict=True)
            for pair in old.get(name, {}).items()
        )
    else:
        pairs = list(old.items())
    return all(_kept(kind, *pair) for kind in kinds for pair in pairs)


def _kept(kind, old, new):
    """Say whether a column keeps its type where ``new`` replaces ``old``.

    A column keeps the type of a value that it holds. pandas leaves a column
    alone that cannot hold the old value, whatever value is to replace it:
    text is no value of a column of numbers or of truths, and a number is
    none of a column of text, whose missing value NaN is.
    """
    import pandas as pd

    if _holds(kind, new):
        return True
    if not (new is None or isinstance(new, (str, int, float, np.generic))):
        # A mapping or a list in the place of a value is no value.
        return False
    if isinstance(kind, pd.StringDtype):
        return _number(old) and old == old
    return isinstance(kind, np.dtype) and kind.kind in "biuf" and type(old) is str


def _holds(kind, value):
    """Say whether a column of numbers or of text holds a value as it is typed."""
    import pandas as pd

    if isinstance(kind, pd.StringDtype):
        return type(value) is str
    if not (_number(value) and isinstance(kind, np.dtype) and kind.kind in "iuf"):
        return False
    try:
        with np.errstate(all="ignore"):
            if kind.kind == "f":
                return bool(value != value or float(kind.type(value)) == value)
            return bool(int(kind.type(value)) == value)
    except (OverflowError, ValueError):
        # A value that is no integer, or one out of range.
        return False


def _number(value):
    """Say whether a value is a number, and no truth or span of time."""
    kinds = (int, float, np.integer, np.floating)
    return isinstance(value, kinds) and not isinstance(value, (bool, np.timedelta64))


def _labelled(step):
    """Say whether a step is given a plain value that has rows of its own.

    pandas matches a series or a frame that is given as a bound, a filling
    value or an argument to the rows of a partition by index label, alone or
    within lists, tuples and dicts: Dask keeps the arguments of a function in
    a dict. The mapping of ``map`` is looked up by value, and the ``meta`` of
    a function describes what it returns.
    """
    import pandas as pd

    kind = type(step)
    names = list(kind._parameters)
    pending, seen = [], set()
    for position, operand in enumerate(step.operands):
        name = names[position] if position < len(names) else None
        if name != "meta" and not (name == "arg" and kind.__name__ == "Map"):
            pending.append(operand)
    while pending:
        value = pending.pop()
        if isinstance(value, (dict, list, tuple)):
            # A list may hold itself.
            if id(value) not in seen:
                seen.add(id(value))
                pending.extend(value.values() if isinstance(value, dict) else value)
        elif isinstance(value, (pd.Series, pd.DataFrame)):
            return True
    return False


def _same_rows(root):
    """Say whether every step of an expression is given operands of the same rows.

    pandas matches the operands of a step by index label wherever their
    labels differ: a column and the frame it is assigned to, the sides of an
    operator, a column and its condition, its bounds or its filling value.
    Operands of the same rows have the same labels in any partition, and are
    matched row by row. Dask asks less of them: a column of the rows that a
    filter keeps passes beside the frame below the filter, and a frame of one
    partition passes beside any frame once ``isin`` has tested it. Such
    operands are matched by the labels of a partition, which are other labels
    in the partitions of a selection.

    The rows of a step are those of the read it is made of, or of the last
    step that chose among them. A mask chooses the same rows of every column
    it is given, and a repartition to a number of partitions joins or splits
    them alike. A ``dropna`` and a query choose by the values of the columns
    they test: the same rows wherever those values are known for the same,
    see :func:`_tested`. The values of ``isin`` are no rows, and a selection
    of every partition chooses none.

    Dask selects the only partition of a frame for the frame and not for the
    columns beside it, which it hands whole to every partition. The rows that
    a step of such a frame keeps are then chosen twice, by two steps: they
    are known for the same rows where one mask chooses them, or one test of
    the same values, and are refused where the steps go by values that are
    not known for the same, where one is above a repartition and one below
    it, or where Dask has made one mask of two, the second tested on the rows
    that the first keeps.
    """
    rows = {}
    pending = [root]
    while pending:
        step = pending[-1]
        below = step.dependencies()
        unknown = [operand for operand in below if operand._name not in rows]
        if unknown:
            pending.extend(unknown)
            continue
        pending.pop()
        kind = type(step).__name__
        if kind == "Isin":
            below = [step.frame]
        given = {rows[operand._name] for operand in below}
        if len(given) > 1:
            return False
        if not given:
            rows[step._name] = _read_rows(step)
        elif kind in ("Filter", "Loc"):
            rows[step._name] = (given.pop(), step.operands[1]._name)
        elif kind == "Partitions" and _in_turn(step.operand("partitions"), step.frame):
            rows[step._name] = given.pop()
        elif kind == "Repartition" and type(step.operand("new_partitions")) is int:
            rows[step._name] = (given.pop(), step.operand("new_partitions"))
        elif kind in ("DropnaFrame", "Query"):
            tested = _tested(step)
            rows[step._name] = step._name if tested is None else (given.pop(), tested)
        elif kind in _ROW_CHOICES:
            rows[step._name] = step._name
        else:
            rows[step._name] = given.pop()
    return True


def _tested(step):
    """Name what a ``dropna`` or a query tests of the rows it is given, or
    None where the values it tests are not known.

    Two steps of a name keep the same rows of the rows they are both given. A
    ``dropna`` tests the columns it names, or every column, and the columns
    that a query names are among those of its frame.
    """
    kind = type(step).__name__
    if kind == "Query":
        named, how = None, step.operand("_expr")
    else:
        named = step.operand("subset")
        how = [step.operand("how"), step.operand("thresh")]
    if named is None:
        named = list(step.frame.columns)
    elif not isinstance(named, (list, tuple)):
        return None
    held = [_held(step.frame, name) for name in named]
    return None if None in held else str([kind, held, how])


def _held(frame, name):
    """Name the values that a frame holds in a column, or None where no name
    is known for them.

    They are those of the column of the read, whichever of its rows and
    columns the steps above it select, or of the expression that is assigned
    to the name. Rows given the same hold the same values under one name.
    """
    while frame.dependencies():
        kind = type(frame).__name__
        if kind == "Assign":
            names, values = frame.operands[1::2], frame.operands[2::2]
            if name in names:
                # The last of the values that are assigned to the name.
                value = values[len(names) - 1 - names[::-1].index(name)]
                return getattr(value, "_name", None)
        elif kind == "ColumnsSetter":
            # Names given to the columns, the first to the first.
            named = list(frame.operand("columns"))
            if named.count(name) != 1:
                return None
            name = frame.frame.columns[named.index(name)]
        elif not (kind == "Projection" or kind in _ROW_CHOICES):
            return None
        frame = frame.frame
    return ("read", name)


def _read_rows(read):
    """Name the rows of a read, whichever of their columns it reads.

    Dask writes the columns that a step needs into the read it is made of,
    and a selection of partitions too. A read of every partition, each in
    turn, has the rows and the labels of the read they are selected from. A
    read that is given a test of its rows is another: Arrow numbers the rows
    that it keeps.
    """
    names = type(read)._parameters
    whole = {"columns": None, "_series": False}
    whole = {name: value for name, value in whole.items() if name in names}
    chosen = read.operand("_partitions") if "_partitions" in names else None
    if chosen is not None:
        every = read.substitute_parameters({"_partitions": None})
        if _in_turn(chosen, every):
            whole["_partitions"] = None
    return read.substitute_parameters(whole)._name


def _in_turn(chosen, frame):
    """Say whether partitions are every partition of a frame, each in turn."""
    return list(chosen) == list(range(frame.npartitions))


def _plain_test(text, columns):
    """Say whether a query tests each row by the values of its columns alone."""
    import ast

    plain = (
        ast.Expression,
        ast.BoolOp,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.Constant,
        ast.expr_context,
        ast.boolop,
        ast.operator,
        ast.unaryop,
        ast.cmpop,
    )
    try:
        nodes = list(ast.walk(ast.parse(text, mode="eval")))
    except Exception:  # noqa: BLE001
        # Text that is not one expression of Python: a local variable, a
        # quoted name, an assignment.
        return False
    for node in nodes:
        if isinstance(node, ast.Name):
            # Any other name is the index, or a variable.
            if node.id not in columns:
                return False
        elif isinstance(node, (ast.List, ast.Tuple)):
            if not all(isinstance(item, ast.Constant) for item in node.elts):
                return False
        elif isinstance(node, ast.Compare):
            # ``a in b`` looks for a row among the rows of the partition.
            for test, right in zip(node.ops, node.comparators, strict=True):
                listed = isinstance(right, (ast.List, ast.Tuple))
                if isinstance(test, (ast.In, ast.NotIn)) and not listed:
                    return False
        elif not isinstance(node, plain):
            return False
    return True


def _categorizes(dtypes):
    """Say whether a cast makes categories of the values of a partition."""
    import pandas as pd

    kinds = dtypes.values() if hasattr(dtypes, "values") else [dtypes]
    return any(
        isinstance(pd.api.types.pandas_dtype(kind), pd.CategoricalDtype)
        and getattr(kind, "categories", None) is None
        for kind in kinds
    )


def _unlisted(frame):
    """Say whether a column of a Dask frame leaves its categories to the rows."""
    import pandas as pd
    from dask.dataframe.utils import UNKNOWN_CATEGORIES

    return any(
        isinstance(kind, pd.CategoricalDtype)
        and (not len(kind.categories) or UNKNOWN_CATEGORIES in kind.categories)
        for kind in frame.dtypes
    )


def _partitions(frame, columns, convert=None):
    """Yield ``columns`` of a frame, by partition for a lazy one.

    ``convert`` is a function of one partition, and what it returns is what
    is yielded. Where Dask runs the tasks it has planned for a selection on
    threads of this process the function is one of them, so that a few
    partitions are converted at a time. A frame that is read as it computes
    is converted here, one partition after another.
    """
    if not hasattr(frame, "get_partition"):
        yield _converted(frame[columns], convert)
        return
    import sys

    selected = frame[columns]
    dask = sys.modules.get("dask")
    parts, select = None, None
    if _row_wise(selected) or _only_parts(frame, selected, dask):
        if dask is not None and dask.is_dask_collection(selected):
            try:
                parts = _planned(selected)
            except RecursionError:
                # Dask plans a selection anew, masks included, and a mask as
                # deep as it is nested: the frame as it stands may still
                # compute. No task has run: an error of the tasks is theirs,
                # and the frame would run them again, and read every column to
                # fail as they did.
                parts = None
        else:
            # A lazy frame that is not Dask's has only its partitions to give.
            computed = _computed_partitions(selected)
            try:
                first = [next(computed)]
            except StopIteration:
                return
            except RecursionError:
                if not hasattr(frame, "to_delayed"):
                    raise
            else:
                yield _converted(first.pop(), convert)
                # Neither loop keeps a partition that it has handed over.
                yield from computed if convert is None else map(convert, computed)
                return
    if parts is None:
        parts, select = _frame_partitions(frame), columns
    if dask is None:
        import dask
    task, in_task, values = None, None, None
    if select is not None or convert is not None:
        task = _PartitionTask(select, convert)
    if select is not None:
        # A frame that is read as it computes is handed to Dask as the tasks
        # it has, and its partitions are selected from and converted here.
        # Dask starts a thread for a task that is ready before the thread
        # that made it so is idle: with one more task for each partition its
        # pool grows to every thread it may have, and the partitions are read
        # on all of them in turn. Each thread keeps the memory it has read
        # with, which is much for partitions of every column.
        values = _single_values(getattr(parts, "plan", None), parts)
    elif task is not None:
        in_task = dask.delayed(task)
        # Dask names a call of such a task at random, and runs tasks that are
        # alike from the last name to the first. Named by their places from
        # the end, partitions that are planned alike are computed in the order
        # of their rows where one thread computes a group: a frame with more
        # than one fault reports the first of them there, on every read. The
        # names are those of this read alone.
        name, width = f"{type(task).__name__}-{uuid.uuid4().hex}", len(str(len(parts)))
    # A frame that is read as it computes is computed eight partitions at a
    # time, whatever they are cut from: each holds every column of its rows.
    plan = None if select is not None else getattr(parts, "plan", None)
    for start, stop in _groups(parts, plan):
        group, left = parts[start:stop], task
        if values is not None:
            group = values.computed(dask, group)
        else:
            # The program may have set another scheduler since the last group.
            if in_task is not None and _in_process(group):
                # A task of its own for each partition, on whichever thread
                # of Dask is free: it need not be the one that has computed
                # the partition.
                group = [
                    in_task(part, dask_key_name=f"{name}-{len(parts) - at:0{width}d}")
                    for at, part in enumerate(group, start)
                ]
                left = None
            group = _computed(dask, group)
        while group:
            # The group keeps no partition that is handed over.
            if left is None:
                yield group.pop(0)
            else:
                yield left(group.pop(0))


def _groups(parts, plan):
    """Return the bounds of the groups that partitions are computed in.

    A group is ``_PARTITIONS`` partitions. A repartition to a number of
    partitions cuts partitions that it is given into several, and a group
    that ends among those leaves the rest to the next group, which computes
    what they are cut from once more: where Dask has joined the files below
    the repartition, every row of several files for each group. Such a group
    ends with the partitions that are cut from what its last one is cut from.
    Dask holds those rows to compute that one. A group does not grow by what
    the partitions it has added are cut from, which could be the whole frame.

    ``plan`` is the frame as Dask has planned it for the tasks ``parts``, or
    None for partitions that are computed ``_PARTITIONS`` at a time, as are
    those of a plan that is not laid out as Dask lays it out here. The
    partitions that the repartitions of the plan are given are what tells: a
    task that partitions share otherwise, as the values of an ``isin``, is no
    rows of theirs.
    """
    count = len(parts)
    even = [
        (start, min(start + _PARTITIONS, count))
        for start in range(0, count, _PARTITIONS)
    ]
    if plan is None or count <= _PARTITIONS:
        return even
    try:
        from dask.core import get_dependencies
        from dask.utils import ensure_dict

        given = set()
        for step in plan.expr.walk():
            if type(step).__name__.startswith("Repartition"):
                given.update(step.frame.__dask_keys__())
        if not given:
            return even
        graph = ensure_dict(parts[0].dask)

        def cut_from(part):
            """Return the partitions given to a repartition that a partition
            is made of."""
            keys, seen = [part.key], set()
            while keys:
                key = keys.pop()
                if key not in seen:
                    seen.add(key)
                    keys.extend(get_dependencies(graph, key))
            return seen & given

        groups, start = [], 0
        while start < count:
            stop = min(start + _PARTITIONS, count)
            if stop < count:
                last = cut_from(parts[stop - 1])
                while stop < count and not last.isdisjoint(cut_from(parts[stop])):
                    stop += 1
            groups.append((start, stop))
            start = stop
        return groups
    except Exception:  # noqa: BLE001
        # A plan that is not laid out as Dask lays it out here.
        return even


def _only_parts(frame, selected, dask):
    """Say whether a lazy frame that is not Dask's has only its partitions to give.

    Such a frame may keep under the name Dask gives its expressions one of
    another library, which simplifies too, and to nothing that Dask walks. It
    is not row-wise for that, and where it lists no partitions that it computes
    as a whole there is no reading it as it computes. A selection that is
    Dask's, or that keeps steps of Dask's, is not read by partition here: the
    steps may go by their partitions.

    ``dask`` is the module, or None in a program that has not loaded it.
    """
    if hasattr(frame, "to_delayed"):
        return False
    if dask is None:
        return True
    try:
        kept = type(selected.expr).__module__
        return not ("dask" in kept or dask.is_dask_collection(selected))
    except Exception:  # noqa: BLE001
        return False


class _Tasks(list):
    """The partitions of a frame as tasks, with the frame as Dask has planned
    it for them."""

    def __init__(self, tasks, plan):
        super().__init__(tasks)
        self.plan = plan


def _frame_partitions(frame):
    """Return the partitions that frame.compute() concatenates, as tasks.

    A partition selected on its own, or of a selection of columns, can be
    another: no selection reaches below a step that goes by its partitions.
    The tasks of a frame that Dask plans state the plan they are made of.
    A frame that Dask joins below its last step is the one partition that
    the step makes of it, see :func:`_joined_first`. So is a frame whose
    own tasks Dask cannot list.
    """
    import sys

    dask = sys.modules.get("dask")
    try:
        steps = (
            dask is not None
            and dask.is_dask_collection(frame)
            and hasattr(frame, "expr")
            and hasattr(frame, "optimize")
        )
    except Exception:  # noqa: BLE001
        # A lazy frame that fails to give its steps lists its tasks.
        steps = False
    if not steps:
        # So does a lazy frame that is not Dask's. What it keeps under the
        # names of Dask's steps and of Dask's plan says nothing of the tasks
        # it lists: the plan may fail, or be one of other rows.
        return frame.to_delayed()
    stated, frame = frame, _joined_first(frame)
    if _counted_by_tasks(frame, unknown=False, values=True):
        # Dask computes rows of such a frame to count its partitions, or
        # those that a value of it is computed from, and keeps the count for
        # the plan it has made. The plan that frame.compute() runs is asked
        # for its tasks as it is: fused into fewer tasks it is another frame
        # to Dask, which computes the rows once more to count them. It plans
        # that count over the fused tasks, which name the steps they were
        # made of: it raises where the new plan has other steps, and where
        # it counts other partitions the value is that of other rows.
        plan = frame.optimize(fuse=False)
        return _Tasks(plan.to_delayed(optimize_graph=False), plan)
    # The plan that frame.to_delayed() makes and lists the tasks of.
    plan = frame.optimize()
    try:
        return _Tasks(plan.to_delayed(optimize_graph=False), plan)
    except Exception:
        if frame is not stated:
            # The plan of frame.compute() itself, whose error is the frame's.
            raise
    # Dask raises for the tasks of some frames that it computes. It counts
    # one partition that is repartitioned to one by every partition of the
    # read, see :func:`_counted_otherwise`, and plans a repartition to one
    # partition above a column computed of it as a join of those, where the
    # plan reads one. frame.compute() plans the frame as its repartition to
    # one partition, which is read here: an error of that plan is the
    # frame's to raise. No task has run for a plan that Dask does not count
    # by its tasks. One that it counts so is not planned once more: a task
    # that failed in the count would run again.
    plan = stated.repartition(npartitions=1).optimize()
    return _Tasks(plan.to_delayed(optimize_graph=False), plan)


def _joined_first(frame):
    """Return a frame as the one partition that frame.compute() makes of it
    where Dask joins the partitions below a step of the frame, else the frame.

    Dask computes a frame as its repartition to one partition, and plans the
    two as one. A sort that is the last step of a frame, alone or below row
    filters, is planned above the join: pandas sorts the one partition, and
    gives the same rows the same order each time, those that share the key
    among them. The partitions of the frame itself are sorted otherwise: by
    a shuffle, which gathers such rows in another order for each
    computation, or each on its own where Dask takes them for sorted. It
    asks that of the key column alone, which a repartition by size and a
    read of two wide files give as one partition: joined, the partitions of
    such a frame are in another order than the frame computes.
    """
    try:
        whole = frame.repartition(npartitions=1)
        plan, own = whole.expr.simplify(), frame.expr.simplify()
        if type(plan).__name__ == "Repartition" and plan.frame._name == own._name:
            # The join is the last step: it is given the partitions of the
            # frame as it stands.
            return frame
        return whole
    except Exception:  # noqa: BLE001
        # A frame that is not built as Dask builds its own, or that Dask
        # cannot simplify, has the partitions it lists.
        return frame


def _single_values(plan, parts):
    """Return the single values that the partitions of a frame are made of, to
    be computed once for a read, or None where there are none or the plan of
    the frame cannot be told.

    ``plan`` is the frame as Dask has planned it for the tasks ``parts``, or
    None. Another plan of the frame has other tasks. No task that ``parts``
    need gives a value in another plan of a frame that Dask counts by its
    tasks, and Dask computes the rows of such a frame once more for each
    plan it is asked for.
    """
    if plan is None or len(parts) <= _PARTITIONS:
        # One group computes each of its tasks once.
        return None
    try:
        from dask.utils import ensure_dict
        from pandas.api.types import is_scalar

        graph = parts[0].dask
        if any(part.dask is not graph for part in parts):
            return None
        (layer,) = parts[0].__dask_layers__()
        # What a step of the plan gives is all that the steps after it take
        # from it. A task within a step can stand for more than its value, as
        # the last task of a shuffle stands for the rows it has left on disk.
        # A step that states no single value may give anything of any size.
        single = set()
        for step in plan.expr.walk():
            if is_scalar(_stated(step)):
                single.update(step.__dask_keys__())
        values = _SingleValues(ensure_dict(graph, copy=True), layer, single)
        # The tasks are walked here as they are for each group.
        return values if values.needed([part.key for part in parts]) else None
    except Exception:  # noqa: BLE001
        # A plan that is not laid out as Dask lays it out here: each group
        # computes all that it needs.
        return None


def _stated(step):
    """Return what a step of a Dask frame says it gives, or the step for one
    that does not say."""
    try:
        return step._meta
    except Exception:  # noqa: BLE001
        return step


class _SingleValues:
    """The single values that the partitions of a frame are made of.

    Each group of partitions is computed on its own, and with it every task
    that its partitions need: a value of the whole frame, as the minimum in
    ``x - x.min()``, for each group, with a read of every file. The group that
    needs such a value first hands it back with its partitions, and the
    groups after it are given the value in place of its task. Rows that
    groups share are computed for each of them: kept, they could be the whole
    frame.
    """

    def __init__(self, graph, layer, single):
        self.graph, self.layer, self.single = graph, layer, single

    def needed(self, keys):
        """Return the single values that are not known and that the tasks of
        ``keys`` take as they are, in an order of their own."""
        from dask.core import get_dependencies

        needed, seen, tasks = [], set(), list(keys)
        while tasks:
            key = tasks.pop()
            if key in seen:
                continue
            seen.add(key)
            behind = get_dependencies(self.graph, key)
            if behind and key in self.single:
                # The tasks behind a value are the value's alone to need. A
                # value with none behind it is as good as known.
                needed.append(key)
            else:
                tasks += behind
        return needed

    def computed(self, dask, parts):
        """Return the partitions of a group, computed over the values that
        are known and with the values that the group is the first to need."""
        from dask.core import literal
        from dask.delayed import Delayed
        from dask.highlevelgraph import HighLevelGraph
        from pandas.api.types import is_scalar

        keys = [part.key for part in parts]
        asked = self.needed(keys)
        graph = HighLevelGraph.from_collections(self.layer, self.graph, dependencies=())
        tasks = [Delayed(key, graph, layer=self.layer) for key in keys + asked]
        group = _computed(dask, tasks)
        for key, value in zip(asked, group[len(keys) :], strict=True):
            self.single.discard(key)
            if is_scalar(value):
                # A task that only hands the value over, whatever it is.
                self.graph[key] = (literal(value),)
        del group[len(keys) :]
        return group


def _planned(selected):
    """Return the partitions of a row-wise selection of a Dask frame as tasks,
    or None for a selection whose partitions are not planned row by row, are
    counted by the tasks of the frame, are not the ones Dask counts, are
    planned as another frame than the selection states, or are planned
    neither at once nor one by one.

    Each is the partition that selected.get_partition(i) computes, so the rows
    are those of one such partition after another. Dask plans them here, for
    all the groups that are read: planned for each group, a frame of many
    files costs more to plan than to read. The columns that the frame drops
    above a repartition are left out below it, as Dask leaves them out of the
    frame it computes: see :func:`_selected_below_repartitions`.
    """
    # Dask runs the tasks of a frame that is repartitioned by size to count
    # its partitions, and once more for a plan whose tasks it fuses, which is
    # another frame to it. A task that fails in the count has run, and its
    # error is not the plan's. The frame as it stands is counted by the same
    # tasks or by fewer, and reads no more columns of its files: no selection
    # of columns reaches below a selection of such partitions. Of the steps
    # above the repartition it computes every column, selected or not.
    if _counted_by_tasks(selected):
        return None
    # Dask counts a selection of partitions that is repartitioned to as many
    # by the partitions of its files, selected or not: more of them than it
    # plans, the last of which have no plan, or fewer, which are not every
    # row.
    if _counted_otherwise(selected):
        return None
    count = selected.npartitions
    # Dask plans a selection of partitions as it plans the selection of one,
    # which is not always how it plans the frame they are selected from: an
    # assignment that brings rows with it, or that is aligned by a shuffle,
    # stays in the one and is dropped from the other. The plan that is read is
    # the one that has to be row-wise.
    every = selected.partitions[:]
    if not _row_wise(every):
        return None
    try:
        parts = _one_plan(every, count)
    except RecursionError:
        # Too deep for all the partitions is too deep for each: the caller
        # reads the frame as it computes.
        raise
    except Exception:  # noqa: BLE001
        # Dask raises for all the partitions of some frames that it plans
        # one by one, as for some partitions selected above a mask of a
        # repartitioned frame. A Dask that plans in other steps than the ones
        # taken here has none of them to take.
        parts = None
    if parts is not None and len(parts) == count:
        plan = getattr(parts, "plan", None)
        # A plan of another frame has none of the columns that are read: the
        # caller reads the frame as it computes.
        return parts if plan is None or _as_stated(plan, selected) else None
    # A plan of other partitions than the ones that are selected one by one,
    # or no plan at all: Dask plans each partition on its own.
    try:
        parts = []
        for i in range(count):
            alone = selected.get_partition(i)
            if not hasattr(alone, "expr"):
                # A frame without expressions has its tasks, and no plan.
                parts.append(alone.to_delayed()[0])
                continue
            # Dask writes a partition that is selected on its own anew too.
            # It is asked for the plan that alone.to_delayed() makes and for
            # the tasks of that plan: a partition is not planned twice.
            alone = alone.optimize()
            if not _as_stated(alone, selected):
                return None
            parts.append(alone.to_delayed(optimize_graph=False)[0])
        return parts
    except Exception:  # noqa: BLE001
        # A partition that Dask does not plan on its own either. No task has
        # run: the caller reads the frame as it computes, which raises what
        # is the frame's to raise.
        return None


def _as_stated(plan, selected):
    """Say whether a plan of Dask's gives the frame that a selection states:
    a frame of its kind, with its columns.

    Dask writes a selection of partitions anew before it plans one, and what
    it has written is not always the selection. It selects the only partition
    of a frame for the frame and not for its mask, and makes one filter of
    two that follow one another. Where the mask is a column of truths of rows
    that a filter below has kept, it can take the filter of the mask for one
    of the frame: the selection is then written as the column of truths,
    filtered by both masks, a series of as many rows as the frame has and
    none of its columns. A frame that replaces a column between the two
    filters is written so for a selection without that column. The selection
    states its own columns all the same, and the frame computes them.
    """
    try:
        planned, stated = plan._meta, selected._meta
        return type(planned) is type(stated) and list(planned.columns) == list(
            stated.columns
        )
    except Exception:  # noqa: BLE001
        # A plan or a selection that does not say what it gives.
        return False


def _one_plan(every, count):
    """Return every partition of a Dask frame as a task, all of one plan.

    Dask would tune the plan, and read several files as one partition where
    few of their columns are selected: other partitions than the ones it
    computes where each is selected on its own. In such a partition the files
    have met: a column that one of them holds in another type is cast before
    a mask tests it. Dask leaves the tuning out where a setting says so, and
    the settings are the program's, not a thread's. A read that turned the
    tuning off while it planned would turn it off for the plans of every
    other thread, and of two threads that set it at once, as spatialdata does
    to transform points, each would put back what the other had set. No
    setting is changed here, and no lock is held: the plan is made in the
    steps Dask makes it in, with the tuning kept to the steps below a
    repartition, and with the columns that the frame keeps above one
    selected below it. Dask may call a function of the frame while it plans, to
    learn the columns the function returns, and the function may read a frame
    of its own.
    """
    import dask

    if not hasattr(every, "expr"):
        # A frame without expressions has its tasks, and no plan to make.
        return every.to_delayed()
    plan = _selected_below_repartitions(every.expr)
    if dask.config.get("optimization.tune.active", True):
        plan = _tuned_below_repartitions(plan)
    plan = plan.lower_completely().simplify()
    # Dask makes one task of a partition, and plans the only partition of a
    # frame with a read of its file for a mask or a computed column and
    # another for the other columns. Left as tasks of their own they are read
    # at the same time, on threads of this process: other processes would
    # hand each other what they have read. A partition that a step makes of
    # several, as a repartition does of the files below it, is a task for
    # each of those, and they are computed at the same time as they are:
    # their steps left apart are many small tasks for Dask to hand out.
    if (
        count != 1
        or not _in_process([every])
        or any(step.npartitions != 1 for step in plan.walk())
    ):
        plan = plan.fuse()
    # The plan is made: Dask is asked for its tasks, and not to plan it again.
    planned = type(every)(plan)
    return _Tasks(planned.to_delayed(optimize_graph=False), planned)


def _selected_below_repartitions(every):
    """Return the simplified plan of every partition of a selection of a
    frame, with the columns that the frame keeps above each of its
    repartitions selected below it.

    Dask selects the columns of a frame below its repartitions. Of a
    selection of partitions it selects them above a repartition, and no
    further: a partition that is computed on its own reads every column of
    the files below that step, computes every column the frame assigns there
    and joins them all. It fails where one of them fails, as the frame does
    not, and the files meet below the step as they do for every column,
    which is not how they meet for the frame. Every partition of a
    repartition, in its order, is the repartition: the columns that the
    steps of the frame read of them are selected below it here, where each of
    those steps is a selection of columns and Dask plans as many partitions
    of the selected columns. The columns are the frame's, and not the ones
    that are read of it: a column that the frame keeps above a repartition is
    computed where the frame is, with the rows and the errors it brings. A
    plan without such a step, or one that is not laid out as Dask lays it out
    here, is returned as it is.
    """
    plan = every.simplify()

    def read(steps):
        # Each selection of partitions, with the steps that read it.
        found = {}
        for step in steps.walk():
            for below in step.dependencies():
                if type(below).__name__ == "Partitions":
                    found.setdefault(below._name, (below, []))[1].append(step)
        return found

    try:
        if all(type(step).__name__ != "Repartition" for step in plan.walk()):
            return plan
        own = plan
        if (
            type(every).__name__ == "Partitions"
            and type(every.frame).__name__ == "Projection"
        ):
            # The selection of the columns that are read is no step of the
            # frame.
            own = type(every)(every.frame.frame, *every.operands[1:]).simplify()
        taken, selected = read(plan), {}
        for name, (step, keeping) in read(own).items():
            reading = taken.get(name, (step, []))[1]
            given, chosen = step.frame, step.operand("partitions")
            if (
                not reading
                or type(given).__name__ != "Repartition"
                or any(type(one).__name__ != "Projection" for one in keeping + reading)
            ):
                continue
            # Any other selection is of the partitions as the frame cuts them.
            if list(chosen) != list(range(len(given.divisions) - 1)):
                continue
            kept = {column for one in keeping for column in one.columns}
            columns = [column for column in given.frame.columns if column in kept]
            if not columns or len(columns) == len(given.frame.columns):
                continue
            # Dask leaves out a repartition to as many partitions as it is
            # given, and the selection of the columns that are read then
            # reaches the steps below it: a column that is kept and not read
            # is left out there with the step that makes it. A value that is
            # assigned can fail or bring rows. A column of the files does
            # neither.
            unread = kept.difference(*(one.columns for one in reading))
            if any(type(_held(given.frame, column)) is not tuple for column in unread):
                continue
            few = type(given)(given.frame[columns], *given.operands[1:])
            # Dask makes the partitions of a frame with divisions by them,
            # and those need not be as many for the files it joins otherwise.
            if few.optimize(fuse=False).npartitions == len(chosen):
                selected[name] = type(step)(few, *step.operands[1:])
        if not selected:
            return plan
        return _made_anew(plan, lambda step: selected.get(step._name)).simplify()
    except Exception:  # noqa: BLE001
        # A plan that is not laid out as Dask lays it out here is read with
        # the columns that Dask selects for its partitions.
        return plan


def _tuned_below_repartitions(plan):
    """Return a simplified plan with the steps below each repartition tuned.

    A repartition to a number of partitions joins and splits the partitions
    it is given, and Dask gives it the ones it has tuned: the rows of
    selected.get_partition(i) come from files that have met below such a
    step. No selection of partitions reaches below it, so the steps below are
    the same for every partition, and are tuned here as Dask tunes them. The
    steps above are made anew of the tuned ones, see :func:`_made_anew`.
    """

    def tuned(step):
        if type(step).__name__ == "Repartition":
            return step.rewrite(kind="tune", rewritten={})
        return None

    return _made_anew(plan, tuned)


def _made_anew(plan, made):
    """Return a plan with the steps that ``made`` gives in place of its own.

    ``made`` returns the step that takes the place of a step, or None for a
    step that stays, whose steps below are then asked. The steps above a new
    step are made anew of the new ones, each once: Dask's own substitution of
    a step in a whole plan goes down every way that leads to the step, and a
    mask or a computed column of a frame reads the step below it twice.
    """
    done, steps = {}, [plan]
    while steps:
        step = steps[-1]
        if step._name in done:
            # A step is made once, however many steps read it.
            steps.pop()
            continue
        new = made(step)
        if new is not None:
            done[step._name] = new
            continue
        below = step.dependencies()
        unknown = [operand for operand in below if operand._name not in done]
        if unknown:
            steps.extend(unknown)
        elif all(done[operand._name] is operand for operand in below):
            done[step._name] = step
        else:
            places = {id(operand) for operand in below}
            done[step._name] = type(step)(
                *(
                    done[operand._name] if id(operand) in places else operand
                    for operand in step.operands
                )
            )
    return done[plan._name]


def _fuses_tasks(dask):
    """Say whether Dask is set to fuse the tasks of the plans it hands out.

    Set so, it computes a frame and raises for the tasks of the same frame:
    TypeError for the tasks of more than one partition in a call, and
    AttributeError for tasks it lists in its older form, as those of a
    repartitioned frame.
    """
    return bool(dask.config.get("optimization.fuse.delayed", False))


def _computed(dask, tasks):
    """Return what Dask computes the tasks of a group to, in their order.

    The tasks are those of a plan that is made. Dask takes the ones that a
    call needs out of the ones it is handed, and where it is set to fuse the
    tasks it hands out it fuses them first, and raises. Set so, it is handed
    the tasks that the group needs, to run as they are: that is all it makes
    of them where it fuses none, and all that frame.compute() makes of the
    tasks of a frame, set so or not. Its schedulers put every task they are
    handed in order, so the tasks of the other groups stay behind.
    """
    from dask.delayed import Delayed

    if not (_fuses_tasks(dask) and all(isinstance(task, Delayed) for task in tasks)):
        return list(dask.compute(*tasks))
    from dask.highlevelgraph import HighLevelGraph
    from dask.utils import ensure_dict

    keys = [task.key for task in tasks]
    graph = HighLevelGraph.merge(*(task.dask for task in tasks)).cull(set(keys))
    graph = ensure_dict(graph)
    tasks = [Delayed(key, graph) for key in keys]
    return list(dask.compute(*tasks, optimize_graph=False))


def _counted_by_tasks(frame, *, unknown=True, values=False):
    """Say whether Dask may compute rows of a frame to count its partitions.

    A step that makes partitions of a size makes as many as its rows take
    memory, which Dask learns from the tasks below it. A value of the whole
    frame is one partition, whatever partitions it is computed from: Dask
    counts none below it for the partitions of the frame, and counts them
    for the tasks of the value, which ``values`` asks about as well.
    ``unknown`` is the answer for a frame that cannot be asked.
    """
    try:
        if not hasattr(frame, "expr"):
            # A frame without expressions lists its partitions in its graph.
            return False
        steps, asked = [frame.expr], set()
        while steps:
            step = steps.pop()
            # A step is asked once, however many steps read it.
            if step._name in asked or (step.ndim == 0 and not values):
                continue
            asked.add(step._name)
            if (
                "partition_size" in type(step)._parameters
                and step.operand("partition_size") is not None
            ):
                return True
            steps += step.dependencies()
        return False
    except Exception:  # noqa: BLE001
        # A frame or a step that is not built as the ones known here.
        return unknown


def _counted_otherwise(frame):
    """Say whether Dask may count other partitions of a frame than it plans.

    Dask counts a frame by the divisions of its steps, and plans a
    repartition to a number of partitions to state its divisions. A
    repartition to as many partitions as it is given is no step of that
    plan, which is then the read below, and Dask states the divisions of
    every partition of its files, selected or not. Counted by them, a
    selection of partitions that is repartitioned to as many has more
    partitions than the frame computes, or fewer. The plan has the
    partitions that are computed. It is made once more for a step that
    states other divisions than the number it is to make, as does one that
    Dask makes fewer partitions of than that number, whose divisions are the
    plan's. The steps below a repartition state none of the divisions above
    it, and are not asked for theirs.
    """
    try:
        if not hasattr(frame, "expr"):
            # A frame without expressions lists its partitions in its graph.
            return False
        steps, asked = [frame.expr], set()
        while steps:
            step = steps.pop()
            # A step is asked once, however many steps read it.
            if step._name in asked or step.ndim == 0:
                continue
            asked.add(step._name)
            if type(step).__name__ != "Repartition":
                steps += step.dependencies()
            elif step.operand("new_partitions") is not None:
                stated = len(step.divisions) - 1
                if stated != step.npartitions and (
                    stated != step.optimize(fuse=False).npartitions
                ):
                    return True
        return False
    except Exception:  # noqa: BLE001
        # A frame or a step that is not built as the ones known here.
        return True


def _converted(part, convert):
    """Return what ``convert`` makes of a partition, or the partition."""
    return part if convert is None else convert(part)


class _PartitionTask:
    """Select columns of a computed partition, and convert what is selected."""

    def __init__(self, columns, convert):
        self.columns, self.convert = columns, convert

    def __call__(self, part):
        if self.columns is not None:
            part = part[self.columns]
        return _converted(part, self.convert)


def _in_process(parts):
    """Say whether Dask runs the tasks of ``parts`` on threads of this process.

    Another process has the modules and the memory of its own: it is handed
    the tasks of the frame alone, as it is for frame.compute(). So is any
    scheduler but the two of Dask that run their tasks here, and a pool that
    is not known to be one of threads: where they run a task is not the
    reader's to know.
    """
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing.pool import ThreadPool

    from dask import config, local, threaded
    from dask.base import get_scheduler

    try:
        scheduler = get_scheduler(collections=parts)
    except Exception:  # noqa: BLE001
        # Partitions that are not Dask's, or that name no scheduler between them.
        return False
    if scheduler is threaded.get:
        # The threaded scheduler submits its tasks to the pool that the
        # settings name, and asks no more of it: a pool of processes will do.
        pool = config.get("pool", None)
        return pool is None or isinstance(pool, (ThreadPoolExecutor, ThreadPool))
    return scheduler is local.get_sync


def _computed_partitions(frame):
    """Yield the partitions of a lazy frame in order, each computed on its own."""
    for i in range(frame.npartitions):
        yield frame.get_partition(i).compute()


def _name_kind(kind):
    """How an Arrow type holds names: as "text", as "bytes", or not at all."""
    import pyarrow as pa

    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "text"
    # Early Xenium releases wrote feature_name without the string annotation.
    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        return "bytes"
    return None


# What every reader says of a gene name in use that is bytes and no text.
_NOT_TEXT = "gene names held as bytes must be UTF-8"


def _gene_kind(schema, name):
    """How a column, or its dictionary, holds gene names. None if it has none."""
    import pyarrow as pa

    # A schema that holds the name twice does not say which column is meant,
    # and a call that names no gene column means none.
    field = _kind(schema, name) if isinstance(name, str) else None
    if field is None:
        return None
    if pa.types.is_dictionary(field):
        field = field.value_type
    return _name_kind(field)


def _kind(schema, name):
    """The type of the only field of this name, or None."""
    found = schema.get_all_field_indices(name)
    return schema.field(found[0]).type if len(found) == 1 else None


def _encoded(schema, name):
    """Whether the only column of this name is a dictionary, or None.

    None for a schema without the column, and for one that has it twice.
    """
    import pyarrow as pa

    kind = _kind(schema, name)
    return None if kind is None else pa.types.is_dictionary(kind)


def _frame_names(kind):
    """How a frame column that pandas does not call categorical holds names."""
    import pandas as pd

    if isinstance(kind, pd.StringDtype):
        return "text"
    if isinstance(kind, np.dtype):
        # Dask reads a binary column as bytes objects.
        return "bytes" if kind == np.dtype(object) else None
    if isinstance(kind, pd.ArrowDtype):
        import pyarrow as pa

        # The Arrow backend keeps a dictionary, which is no categorical to
        # pandas: its names are the values that occur, as for a string column.
        kind = kind.pyarrow_dtype
        if pa.types.is_dictionary(kind):
            kind = kind.value_type
        return _name_kind(kind)
    return None


# The frame dtypes of float columns under every dtype backend, with the Arrow
# type pandas reads each one from without changing a value.
_FLOATS = {
    "float32": "float",
    "Float32": "float",
    "float[pyarrow]": "float",
    "float64": "double",
    "Float64": "double",
    "double[pyarrow]": "double",
}
# A dtype backend changes the pandas container of a column, never its values.
_BACKENDS = [{}] + [{"dtype_backend": b} for b in (None, "pyarrow", "numpy_nullable")]


def _read_as_stored(schema, floats, others=(), tested=()):
    """Whether pandas reads these columns of a file as the file holds them.

    The pandas metadata of a file can give a column another name, and can
    name an extension dtype that pandas casts the column to. ``floats`` are
    the coordinate columns, whose values such a cast may change. ``tested``
    are the columns of a row filter, which compares as their dtype does.
    """
    try:
        import pandas as pd

        described = schema.pandas_metadata
        if not isinstance(described, dict):
            # Anything but a description of the columns fails in pandas.
            return b"pandas" not in (schema.metadata or {})
        for column in described.get("columns") or ():
            name = column.get("name")
            field = column.get("field_name", name)
            if field != name:
                if not {field, name}.isdisjoint([*floats, *others, *tested]):
                    return False
                continue
            if field in tested or field in floats:
                kind = pd.api.types.pandas_dtype(column["numpy_type"])
                # Arrow takes no notice of a NumPy dtype here.
                if isinstance(kind, np.dtype):
                    continue
                if field in tested or _FLOATS.get(str(kind)) != str(
                    schema.field(field).type
                ):
                    return False
    except (AttributeError, KeyError, TypeError, ValueError):
        # Metadata that pandas cannot read is for the reader of partitions
        # to report.
        return False
    return True


# The page encodings of a string column that Arrow decodes into a dictionary.
# It raises "Not yet implemented" for the others, the delta encodings that
# Parquet V2 writers choose for names too many for a dictionary page.
_DICTIONARY_PAGES = {"PLAIN", "PLAIN_DICTIONARY", "RLE_DICTIONARY", "RLE", "BIT_PACKED"}


def _dictionary_pages(row_groups, name):
    """Whether Arrow can read a string column of these row groups as a dictionary."""
    if not row_groups:
        return True
    first = row_groups[0].metadata
    columns = [
        i for i in range(first.num_columns) if first.column(i).path_in_schema == name
    ]
    return bool(columns) and all(
        _DICTIONARY_PAGES.issuperset(group.metadata.column(i).encodings)
        for group in row_groups
        for i in columns
    )


# The Dask expressions that leave the rows of a frame, their order and the
# columns they do not name as they were, with the parameters each must have.
# A filter leaves out rows and keeps the others as they were.
_ROW_STEPS = {
    "Projection": ["frame", "columns"],
    "Drop": ["frame", "columns", "errors"],
    "RenameFrame": ["frame", "columns"],
    "ColumnsSetter": ["frame", "columns"],
    "AsType": ["frame", "dtypes"],
    "Assign": ["frame"],
    "Filter": ["frame", "predicate"],
    "Loc": ["frame", "iindexer", "cindexer"],
}
_ACCESSOR = ["frame", "accessor", "attr", "args", "kwargs"]
# What Dask keeps of a NumPy function of columns, before its arguments.
_UFUNC = ["frame", "func", "meta", "transform_divisions", "kwargs"]
# The comparisons of a column with a value that a row filter may make.
_COMPARISONS = {
    "LT": "__lt__",
    "LE": "__le__",
    "GT": "__gt__",
    "GE": "__ge__",
    "EQ": "__eq__",
    "NE": "__ne__",
}
# The methods of the ``str`` accessor that a row filter may call, with the
# arguments each takes in their order and the kernel of Arrow that answers
# it. pandas answers them with the same kernels for text that Arrow holds.
_TEXT_TESTS = {
    "startswith": (("pat", "na"), "starts_with"),
    "endswith": (("pat", "na"), "ends_with"),
    "contains": (("pat", "case", "flags", "na", "regex"), "match_substring"),
}
# Marks the names that follow the columns a row filter tests.
_TESTED = object()
# The column tests the row filters of a staged frame may make between them.
# Dask keeps a mask that is used twice as one, and each use is a tree of its
# own here and in Arrow, so a few such steps make a mask of millions of tests.
_MASK_TESTS = 256
# The stack a thread must have for each ``&``, ``|`` and ``~`` that Arrow
# nests a test under. Arrow evaluates a mask by recursion, on about half of
# this for each, and ends the process where the stack does. It is given no
# ``~`` of a ``~``, so the tests of a frame nest one under fewer than two for
# each, and under fewer than three where they test text, which is two sides
# of a run: three quarters of a megabyte at the most. The megabytes that a
# platform gives a thread hold that, but a program may size the stacks of its
# threads, and glibc gives a thread the limit on the stack that the process
# started with.
_LEVEL_STACK = 2048
# What Arrow takes of the stack for each, and for a mask of none: the least
# that a mask is left to it on. It was measured to take up to 944 bytes for
# each and 11 to 13 kilobytes before the first, which the two cover from 17
# steps on. The least stack that Python sets for a thread holds fewer steps
# at ``_LEVEL_STACK``.
_LEVEL_TAKEN, _MASK_TAKEN = 976, 12 * 1024
# The stack that the thread that calls must have for each, to be left a frame
# that the stack of a new thread does not hold: Dask plans the frame on it,
# by recursion as well, on more than half of this for each step of a chain.
# Dask walks a mask as it is written, on less than half of this for each
# ``~``: two that cancel are steps of that thread, and none of Arrow's.
_LEVEL_PLAN = 2 * _LEVEL_STACK
# Marks the names that follow the columns a computed coordinate is made of.
_COMPUTED = object()
# The arithmetic a staged frame may compute a coordinate with: the Dask
# expressions of its steps, with the parameters each must have. A sum, a
# difference, a product, a quotient, a change of sign, an absolute value and
# a cast to floats are each rounded as IEEE 754 says, so NumPy gives a row
# the same bits wherever it stands in an array: in the partition that pandas
# computes, and in the row group that is computed here. Only of two NaNs
# that meet in one row does it hand on the one or the other by the place of
# the row, which :func:`_evaluated` looks for. Any other step is left to
# Dask. A power and a remainder go through routines that need not round the
# rows of a long array and those at its end alike, pandas mends a floor
# division where it divides by zero, and a cast to integers is not defined
# for a value that does not fit.
_ARITHMETIC = {
    "Add": ["left", "right"],
    "Sub": ["left", "right"],
    "Mul": ["left", "right"],
    "Div": ["left", "right"],
    "Neg": ["frame"],
    "Abs": ["frame"],
    "AsType": ["frame", "dtypes"],
}
# The steps the computed coordinates of a staged frame may take: those that
# its assignments are read as between them, a column that is computed itself
# counting once more for each use, and those of each coordinate with the
# steps of such columns in their place. Dask keeps a value that is used twice
# as one, and each use is computed anew here, so a few assignments make
# arithmetic of millions.
_COMPUTED_STEPS = 64
# What a table calls a stored column that it holds for a computed one.
_STORED = "stored "


class _Unstaged(MemoryError):
    """Rows of a computed coordinate that only the partitions of a frame give.

    The staged readers leave a read that runs out of memory to the reader of
    partitions, and this one with it.
    """


def _listed(held, nodes):
    """The values that an ``isin`` looks its column up in, or None.

    Dask keeps a list, a tuple, a set, an array, an index or a series of
    values as one piece of data, a list as the array NumPy makes of it. None
    for values that only Dask can compute, and for any other container:
    pandas reads the keys of a mapping and the letters of a text.
    """
    import pandas as pd

    kind = type(held)
    if kind is not getattr(nodes, "_DelayedExpr", None):
        return None
    if list(getattr(kind, "_parameters", ())) != ["obj"] or len(held.operands) != 1:
        return None
    try:
        delayed = held.operands[0]
        graph = dict(delayed.dask)
        (node,) = graph.values()
        if type(node).__name__ != "DataNode" or list(graph) != [delayed.key]:
            return None
        values = node.value
    except Exception:  # noqa: BLE001
        # A value that is not kept as the ones known here.
        return None
    if type(values) in (pd.Index, pd.RangeIndex, pd.Series):
        # pandas looks the column up in the array of an index or a series. An
        # array of text holds text or missing values, which are none.
        if isinstance(values.dtype, np.dtype):
            values = np.asarray(values)
        elif not isinstance(values.dtype, pd.StringDtype):
            return None
    elif type(values) is np.ndarray:
        if values.ndim != 1:
            return None
    elif type(values) not in (list, tuple, set, frozenset):
        return None
    if type(values) is np.ndarray:
        # pandas looks a column up in an array by the dtype of the two, one
        # of no values included: it has no table of half-width fractions, and
        # raises for those it cannot widen to the column. The arrays known
        # here hold truths, integers, fractions of 32 or 64 bits, text or
        # objects.
        kind = values.dtype
        if kind.kind not in "biuOU" and kind not in (np.float32, np.float64):
            return None
    try:
        return list(values)
    except Exception:  # noqa: BLE001
        return None


def _text_test(owner, method, args=None, kwargs=None):
    """Read a call of the ``str`` accessor as a test of plain text, or return None.

    The test is the method, its pattern, whether it ignores case, and the
    answer the call states for a missing value: True, False, or None where it
    leaves that to the dtype of the column. A pattern that is no text, a
    regular expression, flags and any other answer for a missing value are
    left to pandas.
    """
    if type(owner) is not str or owner != "str":
        return None
    if type(method) is not str or method not in _TEXT_TESTS:
        return None
    names = _TEXT_TESTS[method][0]
    if type(args) is not tuple or type(kwargs) is not dict or len(args) > len(names):
        return None
    given = dict(zip(names, args, strict=False))
    for name, value in kwargs.items():
        if name not in names or name in given:
            return None
        given[name] = value
    pattern, fill = given.get("pat"), given.get("na")
    case, flags = given.get("case", True), given.get("flags", 0)
    if type(pattern) is not str or ("na" in given and type(fill) is not bool):
        return None
    if type(case) is not bool or type(flags) is not int or flags:
        return None
    # pandas reads the pattern of ``contains`` as a regular expression unless
    # the call says that it is none.
    if method == "contains" and given.get("regex", True) is not False:
        return None
    try:
        pattern.encode()
    except UnicodeError:
        return None
    return method, pattern, not case, fill


def _row_test(mask, nodes, leaves, depth=0, cancelled=None, *, above=0):
    """Read the mask of a row filter as a tree of column tests, or return None.

    A mask compares columns with plain values, takes a column of booleans as
    it is, looks a column up in a list of values, tests a column for missing
    values or its text for a start, an end or a part, and joins such tests
    with ``&``, ``|`` and ``~``. Each column is added to ``leaves`` with the
    frame it is taken from, and stands in the tree by its position there. A
    list of any length is one test. A mask that would make ``leaves`` longer
    than ``_MASK_TESTS`` is given up at that test, or ``depth`` of ``&`` and
    ``|`` down, where only a mask of more tests has another. ``cancelled``,
    if it is given, is added for each column the number of ``~`` above the
    column that cancel in pairs, ``above`` of them above ``mask``. A ``~``
    that meets ``notnull`` is none of them, though the tree leaves it out as
    well: Dask writes ``isnull`` as the two, and the test for missing values
    that they make counts as ``isna`` does.
    """
    inverted = False
    while True:
        kind = type(mask)
        name = kind.__name__
        if name == "FunctionMap":
            # Dask keeps the calls of an accessor beside its other expressions.
            known = kind.__module__ == "dask.dataframe.dask_expr._accessor"
        else:
            known = kind is getattr(nodes, name, None)
        if not known:
            return None
        given = list(getattr(kind, "_parameters", ()))
        operands = list(getattr(mask, "operands", ()))
        if len(operands) != len(given):
            return None
        if name != "Invert" or given != ["frame"]:
            break
        # Two inversions are none, to pandas and to Arrow. They make no test,
        # so a mask of few tests can take any number of them: they are passed
        # one after another, and an odd number leaves one in the tree. Two
        # that cancel are counted: Dask walks them where it plans the mask.
        mask, inverted = operands[0], not inverted
        above += 0 if inverted else 2
    tree = None
    if name == "Projection":
        if given != _ROW_STEPS[name] or not isinstance(operands[1], str):
            return None
        if len(leaves) >= _MASK_TESTS:
            return None
        leaves.append(tuple(operands))
        if cancelled is not None:
            cancelled.append(above)
        tree = ("column", len(leaves) - 1)
    elif name in ("And", "Or") and given == ["left", "right"]:
        # Each of these above a test has a side with a test of its own.
        if depth >= _MASK_TESTS - 1:
            return None
        sides = []
        for side in operands:
            sides.append(
                _row_test(side, nodes, leaves, depth + 1, cancelled, above=above)
            )
            if sides[-1] is None:
                # The other side is not read: it may be the mask of too many
                # tests that this one was given up for.
                return None
        tree = (name, *sides)
    else:
        # Every other test is made of one column: the step, and what it states.
        step = stated = None
        if name in _COMPARISONS and given == ["left", "right"]:
            # Whether the value is a plain one is for ``_exact`` to tell.
            step, stated = ("compare", _COMPARISONS[name]), operands[1:]
        elif name == "Isin" and given == ["frame", "values"]:
            values = _listed(operands[1], nodes)
            if values is not None:
                step, stated = ("isin",), [values]
        elif name in ("IsNa", "NotNull") and given == ["frame"]:
            # A value is there where it is not missing: Arrow is given one
            # ``~`` for the two that a ``~`` of such a test would make.
            step, stated = ("missing",), []
            inverted = inverted != (name == "NotNull")
        elif name == "FunctionMap" and given == _ACCESSOR:
            stated = _text_test(*operands[1:])
            step = ("text",)
        if stated is None or type(operands[0]) is not nodes.Projection:
            return None
        column = _row_test(operands[0], nodes, leaves, depth, cancelled, above=above)
        if column is None:
            return None
        tree = (*step, column[1], *stated)
    if tree is None:
        return None
    return ("Invert", tree) if inverted else tree


def _nesting(trees):
    """The most ``&``, ``|`` and ``~`` that Arrow nests a test of a frame under.

    ``trees`` are the masks of its filters, the last applied first. A row
    passes every one, so each is joined with ``&`` to those before it. Arrow
    walks the mask as it is written, and then as it joins it: the sides of a
    run of ``&``, or of ``|``, anew, one after another from the first, however
    the masks nest them. The first two sides then lie under every further
    side of the run, and the last under one step: 256 tests joined in halves
    nest 8 deep and are walked 255 deep, as are those of filters that follow
    one another. A test counts the steps of the deeper walk, each ``~`` above
    it among them.

    A test of text is given to Arrow as two sides, the test and its answer
    for a missing value, joined by ``&`` or by ``|`` as the answer is, over a
    cast of the column to its text. The two count as sides of the run that
    the test is a side of, which holds for either step and for a test that
    stands alone, and the cast as one step more. A list and a test for
    missing values count as a test of text does: the trees do not tell what
    their columns hold.
    """
    # As they are written, the first two masks lie under every further ``&``,
    # and the last under one.
    sides = [(tree, len(trees) - max(at, 1)) for at, tree in enumerate(trees)]
    nested, runs = 0, [("And", sides, 0)]
    while runs:
        joint, sides, above = runs.pop()
        # A side that the step of the run joins is a part of the run. Each
        # side waits with the steps that the masks nest it under.
        ends = []
        while sides:
            side, written = sides.pop()
            if side[0] == joint:
                sides += [(part, written + 1) for part in side[1:]]
            elif _two_sided(*side):
                ends += [(side, written + 1)] * 2
            else:
                ends.append((side, written))
        # The sides are found from the last, which Arrow joins under one step.
        for found, (side, written) in enumerate(ends, 1):
            joined = above + min(found, len(ends) - 1)
            if side[0] in ("And", "Or"):
                runs.append((side[0], [(side, written)], joined))
            elif side[0] == "Invert":
                # A ``~`` ends the run above it: what it inverts is no side.
                inverted = [(part, written + 1) for part in side[1:]]
                runs.append((None, inverted, joined + 1))
            else:
                cast = _two_sided(*side)
                nested = max(nested, joined + cast, written + cast)
    return nested


def _two_sided(step, *stated):
    """Whether a column test is one of text, of a list or for missing values."""
    if step == "compare":
        return type(stated[-1]) is str
    return step in ("isin", "text", "missing")


def _any_two_sided(trees):
    """Whether a filter of a frame tests text, a list or missing values."""
    pending = list(trees)
    while pending:
        step, *stated = pending.pop()
        if step in ("And", "Or", "Invert"):
            pending += stated
        elif _two_sided(step, *stated):
            return True
    return False


def _stacked(trees):
    """Whether filters that follow one another test text, a list or missing values.

    Dask raises for the length of some frames whose filters follow one
    another. The loader of partitions computes a frame whose rows it cannot
    count, and names the genes of a dictionary column by the partitions that
    kept rows, so the dictionaries of the files prove its names only where it
    counts the rows. A frame whose filters only compare numbers is loaded as
    it was.
    """
    return len(trees) > 1 and _any_two_sided(trees)


def _exact(value, kind, dtype):
    """Return ``value`` as a scalar of the Arrow type ``kind``, or None.

    pandas compares a column with a value in NumPy or in numexpr, which
    promote the two differently. They and Arrow agree where the type of the
    column holds the value exactly: each then compares the same two numbers.
    ``dtype`` is what the frame reads the column as, which must be the NumPy
    form of ``kind``.
    """
    import pyarrow as pa

    try:
        if not isinstance(dtype, np.dtype) or dtype != kind.to_pandas_dtype():
            return None
    except (NotImplementedError, TypeError):
        return None
    if pa.types.is_boolean(kind):
        truth = isinstance(value, bool | np.bool_)
        return pa.scalar(bool(value), kind) if truth else None
    if isinstance(value, np.timedelta64):
        # NumPy derives a time span from its integers. pandas takes it for
        # no number: it equals none and differs from all.
        return None
    # A truth is no number here: its type is neither ``int`` nor a NumPy one.
    if pa.types.is_integer(kind):
        if isinstance(value, np.integer):
            # NumPy compares integers of mixed sign as floats.
            if np.result_type(dtype, value.dtype).kind not in "iu":
                return None
            value = int(value)
        elif type(value) is not int:
            return None
        limits = np.iinfo(dtype)
        return pa.scalar(value, kind) if limits.min <= value <= limits.max else None
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return None
    if isinstance(value, np.integer | np.float16 | np.float32 | np.float64):
        value = value.item()
    elif type(value) not in (int, float):
        return None
    try:
        with np.errstate(over="ignore"):
            held = dtype.type(value)
        if not np.isfinite(held):
            return None
        same = int(held) == value if isinstance(value, int) else float(held) == value
    except (OverflowError, ValueError):
        return None
    return pa.scalar(held.item(), kind) if same else None


def _text_form(kind, dtype):
    """How pandas answers the tests of a column of text, or None for any other.

    ``kind`` is the Arrow type the files hold the column as and ``dtype`` what
    the frame tests it as. "nullable" is the string dtype whose missing value
    is ``pd.NA``: a test of a missing value is missing, and a row filter drops
    the row. "plain" is the string dtype whose missing value is NaN, and
    "category" a categorical of text: a missing value equals nothing, differs
    from everything, and is in no list. pandas tests the two string dtypes
    with the kernels of Arrow where Arrow holds their text.
    """
    import pandas as pd
    import pyarrow as pa

    if isinstance(dtype, pd.CategoricalDtype):
        encoded = pa.types.is_dictionary(kind)
        return "category" if encoded and _name_kind(kind.value_type) == "text" else None
    if not isinstance(dtype, pd.StringDtype) or _name_kind(kind) != "text":
        return None
    if getattr(dtype, "storage", None) != "pyarrow":
        return None
    missing = getattr(dtype, "na_value", None)
    if missing is pd.NA:
        return "nullable"
    return "plain" if isinstance(missing, float) and missing != missing else None


def _text_held(schema, own, name, dtype, converted):
    """The type a file holds a tested column of text as, or None.

    None also where pandas may read the column of this file as another dtype
    than ``dtype``, which the frame tests it as. ``schema`` has the pandas
    metadata of the file and ``own`` the types it stores. Dask maps text to
    the nullable string dtype where ``converted`` is True, before pandas
    reads the metadata. Left to pandas, text is read as the dtype that the
    metadata names for the column, and as the default of pandas without one.
    A dictionary is a categorical under any index type. One that states an
    order is left to pandas: Dask raises where it joins the pieces of such a
    column whose dictionaries differ.
    """
    import pandas as pd
    import pyarrow as pa

    kind = _kind(own, name)
    if kind is None:
        return None
    if pa.types.is_dictionary(kind):
        if kind.ordered:
            return None
        kind = pa.dictionary(pa.int32(), kind.value_type)
    form = _text_form(kind, dtype)
    if form == "category":
        return kind
    if form == "nullable":
        return kind if converted is True else None
    if form != "plain" or converted is not False:
        return None
    try:
        # What pandas makes of text that no metadata describes, as of now.
        default = pa.schema([("text", kind)]).empty_table().to_pandas()["text"].dtype
        if type(default) is not type(dtype) or default != dtype:
            return None
        described = schema.pandas_metadata
        for column in (described or {}).get("columns") or ():
            if column.get("field_name", column.get("name")) != name:
                continue
            named = pd.api.types.pandas_dtype(column["numpy_type"])
            if not isinstance(named, np.dtype) and named != dtype:
                return None
    except Exception:  # noqa: BLE001
        # Metadata that pandas cannot read is for the reader of partitions
        # to report.
        return None
    return kind


def _filled(test, column, answer):
    """A test of ``column`` that answers ``answer`` where its value is missing."""
    return column.is_null() | test if answer else column.is_valid() & test


def _text_expression(step, stated, name, kind, form):
    """The Arrow expression of a test of the text column ``name``, or None.

    Returns the expression and the mask that pandas makes of the test. "arrow"
    and "masked" are its two nullable masks, of a comparison and of a text
    method, which keep a missing value missing. "filled" is the mask of a
    text method that answers for a missing value, and None a mask of plain
    booleans. ``kind`` and ``form`` are those of :func:`_text_form`.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    column = ds.field(name)
    plain = kind.value_type if pa.types.is_dictionary(kind) else kind
    # The plan reads a gene column as a dictionary where its pages allow, and
    # a categorical is one in the files. The tests are those of the values.
    text = column.cast(plain)
    try:
        if step == "compare":
            method, value = stated
            # pandas raises for a value that is no text, and a categorical
            # without an order only tells whether a value is equal.
            if type(value) is not str:
                return None
            if form == "category" and method not in ("__eq__", "__ne__"):
                return None
            test = getattr(text, method)(pa.scalar(value, plain))
            if form == "nullable":
                return test, "arrow"
            return _filled(test, column, method == "__ne__"), None
        if step == "isin":
            (values,) = stated
            # pandas leaves out the values that are no text, and takes a
            # missing one among them for the missing values of the column. It
            # looks up the text that a value holds, which a subclass of
            # ``str`` may print as another: an enumeration does.
            if not all(type(value) in (str, np.str_) for value in values):
                return None
            listed = pa.array([str.__str__(value) for value in values], plain)
            # A missing value is in no list of text, to pandas and to Arrow.
            return text.isin(listed), None
        # pandas tests the categories of a categorical with the methods of
        # Python, and answers for a missing value by the dtype that the
        # categories have, which the frame does not state.
        if step != "text" or form == "category":
            return None
        method, pattern, ignore_case, answer = stated
        kernel = getattr(pc, _TEXT_TESTS[method][1])
        test = kernel(text, pattern, ignore_case=ignore_case)
        if form == "nullable":
            if answer is None:
                return test, "masked"
            return _filled(test, column, answer), "filled"
        return _filled(test, column, bool(answer)), None
    except (pa.ArrowException, TypeError, ValueError):
        # Text that is not UTF-8, which pandas raises for.
        return None


def _stored_number(kind, dtype):
    """Whether a frame reads numbers or truths as the Arrow type ``kind`` holds them."""
    import pyarrow as pa

    try:
        if not isinstance(dtype, np.dtype) or dtype != kind.to_pandas_dtype():
            return False
    except (NotImplementedError, TypeError):
        return False
    return (
        pa.types.is_boolean(kind)
        or pa.types.is_integer(kind)
        or kind in (pa.float32(), pa.float64())
    )


def _row_filter_expression(tree, columns, kinds, whole=None, forms=None):
    """The Arrow expression of a tree of column tests, or None.

    ``columns`` lists the name each tested column has in the files and the
    dtype the frame reads it as, and ``kinds`` the Arrow type the files hold
    it as. None means that pandas and Arrow could keep different rows.
    ``whole`` is a set that takes the columns whose tests are those of pandas
    only where no value is missing, and ``forms`` a mapping that takes the
    text columns behind each mask of :func:`_text_expression` that is not
    one of plain booleans.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds

    whole = set() if whole is None else whole
    forms = {} if forms is None else forms
    # The steps wait in a list: a tree is deeper than the walk that made it,
    # and the caller may have no more calls left than that took.
    made, pending = [], [(tree, False)]
    while pending:
        (step, *rest), joins = pending.pop()
        if step in ("And", "Or", "Invert"):
            if not joins:
                # The sides are made first, the left one before the right.
                pending.append(((step, *rest), True))
                pending += [(side, False) for side in reversed(rest)]
            elif step == "Invert":
                made.append(~made.pop())
            else:
                right, left = made.pop(), made.pop()
                made.append(left & right if step == "And" else left | right)
            continue
        if step == "compare":
            method, leaf, value = rest
            stated = [method, value]
        else:
            leaf, *stated = rest
        name, dtype = columns[leaf]
        form = _text_form(kinds[name], dtype)
        if step == "missing":
            # pandas reads a missing number as NaN and a missing truth as
            # None, and takes both and a stored NaN for missing values.
            if form is None and not _stored_number(kinds[name], dtype):
                return None
            made.append(ds.field(name).is_null(nan_is_null=True))
        elif form is not None:
            test = _text_expression(step, stated, name, kinds[name], form)
            if test is None:
                return None
            if test[1] is not None:
                forms.setdefault(test[1], set()).add(name)
            made.append(test[0])
        elif step == "column":
            if not pa.types.is_boolean(kinds[name]) or dtype != np.dtype(bool):
                return None
            whole.add(name)
            made.append(ds.field(name))
        elif step == "compare":
            scalar = _exact(value, kinds[name], dtype)
            if scalar is None:
                return None
            is_truth = pa.types.is_boolean(kinds[name])
            if is_truth and method not in ("__eq__", "__ne__"):
                return None
            whole.add(name)
            made.append(getattr(ds.field(name), method)(scalar))
        elif step == "isin":
            # pandas answers with a nullable mask for a nullable column, a
            # list of no values included.
            if not _stored_number(kinds[name], dtype):
                return None
            held = [_exact(value, kinds[name], dtype) for value in stated[0]]
            if any(scalar is None for scalar in held):
                return None
            listed = [scalar.as_py() for scalar in held]
            if pa.types.is_floating(kinds[name]):
                # pandas reads a missing number as NaN, which is in no list.
                # It finds either zero in a list of the other, and Arrow
                # tells the two apart.
                if 0.0 in listed:
                    listed += [0.0, -0.0]
            else:
                whole.add(name)
            made.append(ds.field(name).isin(pa.array(listed, kinds[name])))
        else:
            return None
    return made.pop()


def _proven(method, value, bounds, nan):
    """What two bounds prove of a test of every value between them, or None.

    True where every such value passes the comparison with ``value``, and
    False where none does. ``nan`` says that the rows may hold NaN as well,
    which lies between no bounds: it differs from every value and passes no
    other test.
    """
    low, high = bounds
    outside = value < low or value > high
    alone = low == high == value
    if method == "__eq__":
        passed, failed = alone, outside
    elif method == "__ne__":
        passed, failed = outside, alone
    elif method == "__lt__":
        passed, failed = high < value, low >= value
    elif method == "__le__":
        passed, failed = high <= value, low > value
    elif method == "__gt__":
        passed, failed = low > value, high <= value
    elif method == "__ge__":
        passed, failed = low >= value, high < value
    else:
        return None
    if nan:
        differs = method == "__ne__"
        passed, failed = passed and differs, failed and not differs
    if passed:
        return True
    return False if failed else None


def _left_open(tree, columns, kinds, bounds, exact):
    """The tests of a tree that bounds leave open, or the truth they settle.

    ``tree``, ``columns`` and ``kinds`` are those that
    :func:`_row_filter_expression` takes, and ``bounds`` gives, for some of
    the columns, two values that every row of a piece lies between. A test
    they settle for all of its rows is left out of the tree that is returned,
    which names no column that only settled tests name. The result is True or
    False where they settle the tree, and None for a value that the type of
    its column does not hold. ``exact`` keeps the value of a test as its
    column holds it from one piece to the next: a tree is asked of many.
    """
    import pyarrow as pa

    # The steps wait in a list, as those of the expression do.
    made, pending = [], [(tree, False)]
    while pending:
        (step, *rest), joins = pending.pop()
        if step in ("column", "compare"):
            # A column of truths is true where it equals True.
            method, leaf, value = rest if step == "compare" else ("__eq__", *rest, True)
            name, dtype = columns[leaf]
            within, proven = bounds.get(name), None
            if within is not None:
                if step == "compare":
                    # A value equals one of another type, which a column may
                    # not hold as it holds this one.
                    key = leaf, type(value), value
                    if key not in exact:
                        scalar = _exact(value, kinds[name], dtype)
                        exact[key] = None if scalar is None else scalar.as_py()
                    value = exact[key]
                    if value is None:
                        return None
                nan = pa.types.is_floating(kinds[name])
                proven = _proven(method, value, within, nan)
            made.append((step, *rest) if proven is None else proven)
        elif step not in ("And", "Or", "Invert"):
            # Bounds settle no test of text, of a list or for a missing value.
            made.append((step, *rest))
        elif not joins:
            # The sides are made first, the left one before the right.
            pending.append(((step, *rest), True))
            pending += [(side, False) for side in reversed(rest)]
        elif step == "Invert":
            side = made.pop()
            if isinstance(side, bool):
                made.append(not side)
            else:
                # Two inversions are none, as in the masks of a frame: a
                # settled test may have stood between them.
                made.append(side[1] if side[0] == "Invert" else ("Invert", side))
        else:
            right, left = made.pop(), made.pop()
            # One side that is false settles an ``&``, and one that is true
            # an ``|``. The other truth leaves the step to the other side.
            settles = step == "Or"
            if left is settles or right is settles:
                made.append(settles)
            elif isinstance(left, bool):
                made.append(right)
            elif isinstance(right, bool):
                made.append(left)
            else:
                made.append((step, left, right))
    return made.pop()


def _thread_stack():
    """The stack a program has set for its new threads, or 0 for the platform's.

    ``threading.stack_size()`` does not tell: asked without a size, it sets
    the platform's.
    """
    try:
        import ctypes

        kind = ctypes.PYFUNCTYPE(ctypes.c_size_t)
        return kind(("PyThread_get_stacksize", ctypes.pythonapi))()
    except (ImportError, AttributeError):
        return 0


def _platform_stack(*, own=False):
    """The stack that the platform gives a thread, or 0 where it does not tell.

    The one of a thread of no stated size, or of the calling thread if
    ``own``. glibc gives a thread the limit on the stack that the process
    started with (``ulimit -s``), whatever the program has made of the limit
    since: the limit of now is how far the first thread grows.
    """
    try:
        import ctypes

        api = ctypes.pythonapi
        one = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
        two = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
        # More than the attributes of a thread take on any platform.
        attributes, size = ctypes.create_string_buffer(256), ctypes.c_size_t()
        if own:
            thread = ctypes.PYFUNCTYPE(ctypes.c_void_p)(("pthread_self", api))()
            failed = two(("pthread_getattr_np", api))(thread, attributes)
        else:
            failed = one(("pthread_getattr_default_np", api))(attributes)
        if failed:
            return 0
        try:
            stated = two(("pthread_attr_getstacksize", api))
            return 0 if stated(attributes, ctypes.byref(size)) else size.value
        finally:
            one(("pthread_attr_destroy", api))(attributes)
    except (ImportError, AttributeError):
        return 0


def _stack_holds(trees, columns, cancelled):
    """Whether Arrow is given the masks of a frame, for the stacks there are.

    The masks are evaluated on threads made for them, which have the stack
    that the program has set for its threads, or the one of the platform.
    Arrow nests a test under the steps that ``_nesting`` counts, and the test
    for missing values under one ``|`` for each further one of the ``columns``
    tested: such a stack holds them at ``_LEVEL_STACK`` for each step.

    A frame that is refused is read by partition, and Dask plans its masks on
    the thread that calls, which holds them at ``_LEVEL_PLAN`` for each step.
    Dask walks every ``~`` of a mask: the most that cancel above one test,
    ``cancelled``, are steps of that thread beside those of Arrow.
    A caller with less is no better off with Dask: its frame stays with Arrow
    down to the stack that Arrow takes. Below that no reader is sure of the
    mask, and the frame is refused: Dask may plan a mask that was joined in
    halves, or stop at the recursion limit, and the frame is then computed as
    it stands. A platform that does not tell a stack is taken to give
    megabytes, as it does the first thread of a program.
    """
    steps = max(_nesting(trees), columns - 1)
    stack = _thread_stack() or _platform_stack()
    if not stack or steps * _LEVEL_STACK <= stack:
        return True
    own = _platform_stack(own=True)
    if not own or (steps + cancelled) * _LEVEL_PLAN <= own:
        return False
    return _MASK_TAKEN + steps * _LEVEL_TAKEN <= stack


def _on_more_stack(call):
    """Make a call on a new thread where that has more stack than this one.

    Dask plans a frame by recursion, down every step of its masks, and ends
    the process where the stack of the thread that plans ends. A thread that
    was started with less stack than the program gives a new one hands the
    call to a new thread, which makes it in the context of this one: what the
    call returns or raises is returned or raised here. The first thread grows
    to the limit on the stack, which is what the platform gives a new thread.
    It is asked for its stack only where the program has set more than that
    for its threads: glibc reads the memory map of the process to tell.
    """
    import threading

    sized = _thread_stack()
    first = threading.current_thread() is threading.main_thread()
    if not first or (sized and sized > _platform_stack()):
        own = _platform_stack(own=True)
        if own and own < (sized or _platform_stack()):
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(1) as pool:
                return pool.submit(contextvars.copy_context().run, call).result()
    return call()


def _category_names(values):
    """Return the categories a frame states as text, or None."""
    import pandas as pd

    kinds = (list, tuple, np.ndarray, pd.Index, pd.api.extensions.ExtensionArray)
    if not isinstance(values, kinds):
        return None
    names = list(values)
    if not all(isinstance(name, str) for name in names):
        return None
    try:
        # The staged reader interns names as UTF-8.
        names = [str(name.encode().decode()) for name in names]
    except UnicodeError:
        return None
    return names if len(set(names)) == len(names) else None


def _statement(series, stated, accessor, astype):
    """Take what a frame states of a gene column off the value assigned to it.

    A frame states the categories of a column with ``.cat.set_categories(names)``,
    as PointsModel.parse does for a feature key and SpatialData for an element
    it writes, or with a cast to a dtype that lists them, as the Xenium reader
    of spatialdata-io does. Under a statement ``astype(str).astype("category")``
    makes a categorical of text, as the parser does. Values that are none of
    the stated names are missing ones. Returns the value under the statement,
    the names, and whether text was cast, or None for any other statement.
    """
    import pandas as pd

    cast = False
    if (
        type(series) is accessor
        and list(getattr(accessor, "_parameters", ())) == _ACCESSOR
        and len(series.operands) == len(_ACCESSOR)
    ):
        series, name, method, args, kwargs = series.operands
        # Nothing but names selects among the values: rename=True relabels them.
        if (name, method) != ("cat", "set_categories") or stated is not None:
            return None
        if type(args) is not tuple or len(args) != 1 or kwargs != {}:
            return None
        stated = _category_names(args[0])
        if stated is None:
            return None
    if type(series) is astype:
        if (
            list(getattr(astype, "_parameters", ())) != _ROW_STEPS["AsType"]
            or len(series.operands) != 2
        ):
            return None
        inner, kind = series.operands
        if isinstance(kind, pd.CategoricalDtype) and kind.categories is not None:
            if stated is not None:
                return None
            stated = _category_names(kind.categories)
            if stated is None:
                return None
            series = inner
        else:
            # A dtype with categories of its own also compares equal to
            # "category". Only stated categories make the cast one that the
            # files can answer for: its own are those of each partition.
            if type(kind) is not str or kind != "category" or stated is None:
                return None
            if type(inner) is not astype or len(inner.operands) != 2:
                return None
            series, kind = inner.operands
            if kind is not str:
                return None
            cast = True
    return series, stated, cast


_REPARTITION = ["frame", "new_partitions", "new_divisions", "force", "partition_size"]


def _moved(expr):
    """The frame below a repartition that keeps every row where it is.

    Dask joins and splits the partitions of a frame without divisions by
    position. Return ``(True, frame)`` for such a repartition,
    ``(True, None)`` for one that cuts by index value or that Dask would not
    compute, and ``(False, None)`` for any other expression.
    """
    kind = type(expr)
    if (
        kind.__module__ != "dask.dataframe.dask_expr._repartition"
        or kind.__name__ != "Repartition"
    ):
        return False, None
    names = list(getattr(kind, "_parameters", None) or ())
    operands = list(getattr(expr, "operands", None) or ())
    if (
        sorted(names) != sorted(_REPARTITION)
        or len(operands) < len(names)
        # DataFrame.repartition also passes its ``freq``.
        or any(extra is not None for extra in operands[len(names) :])
    ):
        return True, None
    options = dict(zip(names, operands, strict=False))
    count, size = options["new_partitions"], options["partition_size"]
    if options["new_divisions"] is not None or (count is None) == (size is None):
        return True, None
    try:
        if size is None:
            valid = type(count) is int and count > 0
        else:
            from dask.utils import parse_bytes

            size = parse_bytes(size) if isinstance(size, str) else int(size)
            valid = size > 0
    except (ImportError, TypeError, ValueError, OverflowError):
        valid = False
    return True, options["frame"] if valid else None


def _set_as_rows(value):
    """Whether pandas sets a plain value as the rows of a column, not as one value.

    pandas sets one value on every row a partition has. A range, a tuple, an
    array or a pandas object is a column: a partition of as many rows or of
    its labels takes it, and a partition without rows becomes one of the rows
    of the value, with nothing in its other columns.
    """
    try:
        from pandas.api.types import is_list_like

        return bool(is_list_like(value))
    except Exception:  # noqa: BLE001
        # A value that cannot be asked is not known to be one value.
        return True


def _row_ufunc(step, expression):
    """Say whether a NumPy function of columns gives a row for each row.

    Dask maps ``np.log1p(column)`` and ``np.hypot(x, y)`` over the partitions
    of their columns, as it maps any function, and calls the step none of its
    element-wise ones. A universal function of one result makes each value of
    the values at its place, and pandas gives the result the rows of the
    columns, as it does for ``x + y``. Dask wraps other functions the same
    way, which return the rows they like, and hands the function whatever
    else it was called with: an array or a list with a length of its own, a
    keyword. Only a universal function of columns, which the caller walks,
    and of plain numbers is taken, and only where it makes a column: Dask
    cannot compute a column of a frame that is made this way.
    """
    if list(getattr(type(step), "_parameters", ())) != _UFUNC:
        return False
    function = step.operand("func")
    return (
        isinstance(function, np.ufunc)
        and function.nout == 1
        and function.signature is None
        and not step.operand("kwargs")
        and step.ndim == 1
        and all(
            isinstance(argument, (expression, numbers.Number))
            for argument in step.operands[len(_UFUNC) :]
        )
    )


def _other_rows(value, frame, row_by_row, seen):
    """Whether an assigned value may have rows that ``frame`` has not.

    ``frame`` is the frame the value is assigned to: the frame a filter
    keeps, a read, or either repartitioned. A column made of it row by row
    has its rows, partition for partition. One number has no rows, and stands
    beside any. A column of the frame below a filter, of another read, of
    another filter or of the frame as it was before a repartition has rows of
    its own, and so has a step that is not made row by row: a reduction that
    keeps several rows, a function mapped over partitions other than a
    universal function of NumPy, a text that pandas evaluates, a comparison
    with a pandas object. ``row_by_row`` tells such a step from the others,
    and ``seen`` holds the expressions that the values asked before of the
    same frame have passed, which are walked once between them.
    """
    pending = [value]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        # One number, or a plain value that Dask holds as an expression. Dask
        # keeps a frame that is built a second time as the one it has.
        if node.ndim == 0 or node is frame:
            continue
        if not row_by_row(node):
            return True
        pending.extend(node.dependencies())
    return False


def _numexpr():
    """Whether pandas may hand the arithmetic of a long column to numexpr.

    pandas adds, subtracts, multiplies and divides columns of more than a
    million rows with numexpr where it is installed and
    ``compute.use_numexpr`` is set. numexpr types a number beside a column by
    rules of its own and computes with routines of its own, so the dtype and
    the last bits of a column then go by the partition a row is computed in,
    which a row group is not.
    """
    import sys
    from importlib.util import find_spec

    try:
        import pandas as pd

        if not pd.get_option("compute.use_numexpr"):
            return False
        return "numexpr" in sys.modules or find_spec("numexpr") is not None
    except Exception:  # noqa: BLE001
        # pandas or the import system cannot say.
        return True


def _plain_number(value):
    """Whether pandas takes a value beside a column for one number that is no NaN.

    A number of Python or a scalar of NumPy is one, and cannot change between
    the plan of a read and its rows, as an array of no dimension can.
    """
    if isinstance(value, np.timedelta64):
        # A time span, which NumPy derives from its integers.
        return False
    # A truth is no number here: its type is neither ``int`` nor a NumPy one.
    if not isinstance(value, np.integer | np.float32 | np.float64) and type(
        value
    ) not in (int, float):
        return False
    # Of two NaNs that meet in a row, the one NumPy hands on goes by where the
    # row stands in its array.
    return bool(value == value)


def _float_cast(kind):
    """Whether a cast makes a column the float32 or the float64 of NumPy."""
    try:
        import pandas as pd

        dtype = pd.api.types.pandas_dtype(kind)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(dtype, np.dtype) and dtype in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    )


def _arithmetic(value, nodes, leaves, limit):
    """Read an assigned value as arithmetic of columns and numbers, or return None.

    A value adds, subtracts, multiplies and divides columns and plain
    numbers, changes their sign, takes their absolute value and casts them
    to floats. Each column is added to ``leaves`` with the frame it is taken
    from, and stands in the steps by its position there. The steps come in
    the order a partition takes them: ("column", position) and
    ("value", number) put an operand down, and ("call", function, count)
    replaces the last ``count`` operands by what the function makes of them,
    which is the call that Dask makes for that step of a partition. A value
    of more than ``limit`` steps is given up.
    """
    import operator

    from dask.utils import M

    calls = {
        "Add": operator.add,
        "Sub": operator.sub,
        "Mul": operator.mul,
        "Div": operator.truediv,
        "Neg": operator.neg,
        "Abs": M.abs,
        "AsType": M.astype,
    }
    if not isinstance(value, nodes.Expr):
        return None
    numexpr = None
    steps, pending = [], [(value, False)]
    # The steps wait in a list: a value is as deep as the frame was built, and
    # the caller may have few calls left.
    while pending:
        node, read = pending.pop()
        kind = type(node)
        name = kind.__name__
        if read:
            steps.append(("call", calls[name], len(node.operands)))
        elif not isinstance(node, nodes.Expr):
            # A number or a dtype, which the step it stands in has passed.
            steps.append(("value", node))
        elif kind is not getattr(nodes, name, None):
            return None
        else:
            given = list(getattr(kind, "_parameters", ()))
            operands = list(getattr(node, "operands", ()))
            if len(operands) != len(given):
                return None
            if name == "Projection":
                if given != _ROW_STEPS[name] or not isinstance(operands[1], str):
                    return None
                leaves.append(tuple(operands))
                steps.append(("column", len(leaves) - 1))
            elif name in calls:
                # Dask hands a partition of each operand, and the numbers as
                # they are, to the function of the step.
                if (
                    given != _ARITHMETIC[name]
                    or kind.operation is not calls[name]
                    or kind._task is not nodes.Blockwise._task
                    or kind._keyword_only
                ):
                    return None
                plain = [side for side in operands if not isinstance(side, nodes.Expr)]
                if name == "AsType":
                    # A column, and the dtype it is cast to.
                    if len(plain) != 1 or plain[0] is not operands[1]:
                        return None
                    if not _float_cast(plain[0]):
                        return None
                elif len(plain) == len(operands):
                    return None
                elif not all(map(_plain_number, plain)):
                    return None
                elif len(operands) == 2:
                    if numexpr is None:
                        numexpr = _numexpr()
                    if numexpr:
                        return None
                # Dask multiplies the two numbers of a product of a product
                # before it reads a row, which rounds the rows otherwise than
                # the frame states. A step that Dask would write anew is not
                # the arithmetic it computes.
                if node._simplify_down() is not None:
                    return None
                pending.append((node, True))
                pending += [(side, False) for side in reversed(operands)]
            else:
                return None
        if len(steps) + len(pending) > limit:
            return None
    return steps


def _computes(value, nodes, accessor):
    """Whether a value assigned to a column may fail on the rows it is made of.

    A column of a frame is what it is. The arithmetic of :func:`_arithmetic`
    has a result for every number that NumPy holds, and what pandas refuses
    of it, a number too large for a dtype, say, it refuses of any row: Dask
    then builds no frame. A frame may state the categories of a column, as
    :func:`_statement` reads them: a value that is none of the names is a
    missing one, whatever text or category it was. It may leave them to the
    rows as well, of text or of what it casts to text, which every value has.
    Anything else is computed, and pandas may refuse a row of it.
    """
    import pandas as pd

    if type(value) is nodes.Projection:
        return False
    leaves = []
    if _arithmetic(value, nodes, leaves, _COMPUTED_STEPS) is not None:
        kinds = [
            getattr(getattr(source, "_meta", None), "dtypes", {}).get(column)
            for source, column in leaves
        ]
        if all(isinstance(kind, np.dtype) and kind.kind in "biuf" for kind in kinds):
            return False
    found = _statement(value, None, accessor, nodes.AsType)
    if found is None:
        # Categories that no name states: of text that the frame casts, as
        # PointsModel.parse makes them of a feature key, or of the column.
        found = _statement(value, (), accessor, nodes.AsType)
        cast = getattr(value, "operands", ())
        if (
            found is None
            and type(value) is nodes.AsType
            and len(cast) == 2
            and type(cast[1]) is str
            and cast[1] == "category"
        ):
            found = cast[0], (), False
    if found is None or found[1] is None or type(found[0]) is not nodes.Projection:
        return True
    if found[2]:
        # Text is made of any value.
        return False
    kind = getattr(getattr(found[0], "_meta", None), "dtype", None)
    return not isinstance(kind, pd.CategoricalDtype | pd.StringDtype)


def _joined_by_rows(frame):
    """Whether a column of a frame leaves its categories to the rows.

    Dask joins the partitions of such a column by the categories each one
    has, and fails where their dtypes differ: a partition of missing values
    has categories of no text. Stated categories are the same in every
    partition. A column that is read is joined as one that nobody reads.
    """
    import pandas as pd
    from dask.dataframe.utils import UNKNOWN_CATEGORIES

    return any(
        isinstance(kind, pd.CategoricalDtype)
        and (not len(kind.categories) or UNKNOWN_CATEGORIES in kind.categories)
        for kind in frame._meta.dtypes
    )


def _spliced(steps, computed, limit):
    """Put the arithmetic of each column that is computed itself in its place.

    ``computed`` holds the steps of such columns by their position. The
    steps of a coordinate then name stored columns only. None is returned for
    more than ``limit`` steps.
    """
    spliced, pending = [], list(reversed(steps))
    while pending:
        step = pending.pop()
        if step[0] == "column" and step[1] in computed:
            pending += reversed(computed[step[1]])
        else:
            spliced.append(step)
        if len(spliced) + len(pending) > limit:
            return None
    return spliced


def _evaluated(steps, columns):
    """Compute a column from stored ones as pandas computes it for a partition.

    ``columns`` holds the stored columns as NumPy arrays, which a partition
    holds as well. pandas makes each step of them with the call that Dask
    makes, so the dtype and the bits of the result are those of the frame.
    """
    import pandas as pd

    made = []
    for step, *rest in steps:
        if step == "column":
            made.append(pd.Series(columns[rest[0]], copy=False))
        elif step == "value":
            made.append(rest[0])
        else:
            function, count = rest
            sides = made[-count:]
            del made[-count:]
            if count == 2 and all(
                isinstance(side, pd.Series) and side.dtype.kind == "f" for side in sides
            ):
                left, right = (np.isnan(side.to_numpy()) for side in sides)
                if (left & right).any():
                    # Of two NaNs that meet in a row, the one NumPy hands on
                    # goes by where the row stands in its array. The reader
                    # of partitions has the array of each partition as Dask
                    # computes it on its own: that of the frame, unless Dask
                    # joins files for the frame that the reader keeps apart.
                    # The row is NaN there as well, with the sign and payload
                    # that its own partition gives it.
                    raise _Unstaged("two NaNs meet in a computed coordinate")
            made.append(function(*sides))
    return made.pop().to_numpy()


def _computed_dtype(steps, columns, kinds):
    """The float dtype pandas gives a computed coordinate, or None.

    ``columns`` holds the dtype that the frame reads each stored column as,
    and ``kinds`` the Arrow type that the files hold it as. None means that
    the frame does not compute with the numbers of its files, or that the
    result is no float32 and no float64 of NumPy.
    """
    import pyarrow as pa

    floats = (np.dtype(np.float32), np.dtype(np.float64))
    held = {}
    try:
        for name, dtype in columns.items():
            kind = kinds[name]
            numbers = (
                pa.types.is_integer(kind)
                or pa.types.is_boolean(kind)
                or kind in (pa.float32(), pa.float64())
            )
            if not (
                numbers
                and isinstance(dtype, np.dtype)
                and dtype == kind.to_pandas_dtype()
            ):
                return None
            held[name] = np.empty(0, dtype)
        # pandas goes by the dtypes alone, so no row is needed to ask it.
        dtype = _evaluated(steps, held).dtype
    except Exception:  # noqa: BLE001
        # Arithmetic that pandas refuses, as Dask would have for the frame.
        return None
    return dtype if dtype in floats else None


def _computed_columns(table, computed, dtype, names):
    """Replace the stored columns of a table by the columns computed from them.

    ``computed`` holds the steps of each computed column, ``dtype`` is what
    the plan stated for them, and ``names`` are the columns of the result.
    """
    import pyarrow as pa

    kind = pa.from_numpy_dtype(dtype)
    made = {name: [] for name in computed}
    for batch in table.to_batches():
        held = {}
        for name, column in zip(batch.schema.names, batch.columns, strict=True):
            if name.startswith(_STORED):
                held[name[len(_STORED) :]] = column.to_numpy(zero_copy_only=False)
        for name, steps in computed.items():
            values = _evaluated(steps, held)
            if values.dtype != dtype:
                raise _Unstaged("the rows of a computed column changed its dtype")
            made[name].append(pa.array(values, kind))
    made = {name: pa.chunked_array(chunks, kind) for name, chunks in made.items()}
    return pa.table(
        {name: made[name] if name in made else table.column(name) for name in names}
    )


def _mirrored(expr, wanted, gene=None):
    """Follow columns of a frame down to the expression whose rows it mirrors.

    Selecting, dropping and renaming columns, assigning or casting other
    columns, and repartitioning a frame without divisions keep the rows of a
    frame and the ``wanted`` columns. A filter keeps some of the rows, by a
    mask of the columns of the frame it filters. An assignment may compute a
    coordinate from columns of the frame, by the arithmetic that
    :func:`_arithmetic` reads. Return the expression under such steps, the
    name each wanted column has there, the categories the frame states for
    ``gene``, whether it cast the column from text for them, its row filters,
    and its computed coordinates, or None when a step computes one of the
    columns otherwise or cannot be read. The filters are the trees of
    :func:`_row_test`, of which a row passes every one, for each column they
    test the name it has under the steps and the dtype it is tested as,
    whether a repartition joins the partitions that one of them has filtered,
    and the most ``~`` above one test that cancel in pairs.
    The computed coordinates are the steps of each, which name the columns
    under the steps that they are made of, and the dtype each such column is
    computed with. A computed coordinate has no name under the steps. It is
    an assigned value as any other, and has the rows of the frame it is
    assigned to. Dask computes such a frame, and fails where a column that
    nobody reads fails: a frame that casts one beside a computed coordinate
    or computes one that :func:`_computes` cannot answer for is left to it,
    and so is one that repartitions a column, read or not, whose categories
    are those of its rows. A frame that filters by text, a list or missing
    values is left to Dask in the same cases.
    """
    try:
        import pandas as pd
        from dask.dataframe.dask_expr import _expr as nodes

        steps = {getattr(nodes, name): name for name in _ROW_STEPS if name != "Loc"}
        expression, projection, astype = nodes.Expr, nodes.Projection, nodes.AsType
        elementwise, evaluated = nodes.Elemwise, getattr(nodes, "Eval", ())
        operator, assign = nodes.Binop, nodes.Assign
        universal = getattr(nodes, "UFuncElemwise", None)
    except (ImportError, AttributeError):
        return None
    try:
        from dask.dataframe.dask_expr._indexing import Loc

        # ``frame.loc[mask]`` filters as ``frame[mask]`` does.
        steps[Loc] = "Loc"
    except ImportError:
        pass
    try:
        from dask.dataframe.dask_expr._accessor import FunctionMap as accessor
    except ImportError:
        # Without it no frame states its categories in a way known here.
        accessor = None

    names = {name: name for name in wanted}
    stated, cast, moved, joined = None, False, False, False
    # Columns assigned from an expression further down: (name, source, column).
    # The columns a filter tests are taken the same way.
    taken = []
    tests, leaves, kinds, cancelled = [], [], {}, []
    # The steps of each column that an assignment computes, and the columns
    # they are made of, which are taken as the columns of a mask are.
    computed, parts, spent = {}, [], 0
    # Whether a step computes or casts a column that nobody reads.
    beside = False
    # The values assigned above the step at hand, to columns read or not, each
    # with the number of repartitions above its assignment, and the
    # repartitions above the step.
    added, split = [], []
    # The columns assigned under a rename by position, from where there is
    # one down to a selection of columns by name.
    placed = None

    def row_by_row(step):
        if not isinstance(step, elementwise):
            # Dask maps a NumPy function of columns over their partitions.
            return type(step) is universal and _row_ufunc(step, expression)
        # Dask says of these steps that they keep the rows they are given.
        # It says so of ``eval`` too, whose text returns the rows it likes,
        # of an operator that is handed a pandas object, whose labels pandas
        # joins with those of each partition (``lt`` and the other comparison
        # methods take one as it is), and of an assignment of a plain value
        # that pandas sets as rows, or of a function, which pandas calls with
        # each partition.
        if isinstance(step, evaluated):
            return False
        if isinstance(step, operator):
            return not any(
                isinstance(side, pd.Series | pd.DataFrame) for side in step.operands
            )
        if isinstance(step, assign):
            return not any(
                not isinstance(value, expression)
                and (callable(value) or _set_as_rows(value))
                for value in step.operands[2::2]
            )
        return True

    def refilled(frame):
        # pandas gives a partition without rows the rows of a column assigned
        # to it, so a column that nobody reads brings back rows of its own,
        # with nothing in the other columns. Dask pairs the partitions of a
        # value with those of the frame it is assigned to by position, and a
        # repartition holds other rows in them than the frame below it. Each
        # value assigned above is asked of the frame it is assigned to: the
        # repartition next below its assignment, or ``frame``.
        walked = {}
        try:
            for value, above in added:
                below = split[above] if above < len(split) else frame
                seen = walked.setdefault(above, set())
                if _other_rows(value, below, row_by_row, seen):
                    return True
        except Exception:  # noqa: BLE001
            # A value that Dask cannot describe.
            return True
        return False

    while True:
        found = [name for name, source, _ in taken if source is expr]
        for name, source, column in taken:
            if source is expr:
                names[name] = column
        taken = [item for item in taken if item[1] is not expr]
        meta = getattr(expr, "_meta", None)
        columns = list(getattr(meta, "columns", ()))
        # One column answers to each name, or pandas hands back several.
        if getattr(meta, "ndim", 0) != 2 or any(
            columns.count(column) != 1 for column in names.values()
        ):
            return None
        for name in found:
            marked = type(name) is tuple and name[0] in (_TESTED, _COMPUTED)
            if marked and name not in kinds:
                # What pandas tests, and what it computes with, is the column
                # as this frame reads it.
                kinds[name] = meta.dtypes[names[name]]
        step = steps.get(type(expr))
        operands = getattr(expr, "operands", ())
        if step is None:
            repartition, frame = _moved(expr)
            if not repartition:
                break
            # A column taken from below a repartition has other partitions
            # than the frame it is assigned to.
            if frame is None or taken:
                return None
            try:
                # A repartition joins every column of the frame below it.
                beside = beside or _joined_by_rows(frame)
            except Exception:  # noqa: BLE001
                # A frame that Dask cannot describe, and nobody answers for.
                beside = True
            split.append(expr)
            expr, moved = frame, True
            continue
        expected = _ROW_STEPS[step]
        if (
            list(getattr(type(expr), "_parameters", ())) != expected
            or len(operands) < len(expected)
            or (len(operands) > len(expected) and step != "Assign")
        ):
            return None
        frame, *rest = operands
        before = list(getattr(getattr(frame, "_meta", None), "columns", ()))
        if step in ("Filter", "Loc"):
            # A column or a mask taken from below a filter has other rows
            # than the frame above it, which pandas matches by index label.
            # ``loc`` with a mask selects no columns of its own.
            if taken or (step == "Loc" and rest[1] is not None):
                return None
            # The filter empties partitions. A value that has the rows of
            # the frame it keeps has rows of every filter further down.
            if refilled(expr):
                return None
            added = []
            joined = joined or moved
            first = len(leaves)
            try:
                tree = _row_test(rest[0], nodes, leaves, 0, cancelled)
            except RecursionError:
                # The walk goes as deep as the ``&`` and ``|`` of the mask, and
                # the caller has not that many calls left. Dask may yet
                # compute the frame.
                return None
            if tree is None:
                return None
            tests.append(tree)
            for number, (source, column) in enumerate(leaves[first:], first):
                taken.append(((_TESTED, number), source, column))
        elif step == "Projection":
            if type(rest[0]) is not list or rest[0] != columns:
                return None
            if placed is not None:
                # Columns selected by name stand in the order of the list,
                # whatever order the frame below computes them in. Dask drops
                # a selection of every column in the order the frame states,
                # which it tells by the text of the two lists.
                try:
                    kept = str(rest[0]) != str(before)
                except Exception:  # noqa: BLE001
                    # Names without a text, which Dask cannot compare either.
                    return None
                if kept:
                    placed = None
        elif step == "AsType":
            if type(rest[0]) is not dict or any(
                column in rest[0] for column in names.values()
            ):
                return None
            beside = beside or bool(rest[0])
        elif step in ("RenameFrame", "ColumnsSetter"):
            if step == "ColumnsSetter":
                valid = isinstance(rest[0], list | tuple | pd.Index)
                renamed = list(rest[0]) if valid else None
                # These names go by the order the frame below computes its
                # columns in: see the assignments.
                placed = set() if placed is None else placed
            else:
                valid = type(rest[0]) is dict
                renamed = [rest[0].get(c, c) for c in before] if valid else None
            # Both rename by position, which the columns Dask states confirm.
            if renamed != columns or len(before) != len(columns):
                return None
            for name, column in names.items():
                names[name] = before[columns.index(column)]
        elif step == "Assign":
            # A plain value that is a function, or that pandas sets as rows
            # of its own, is not one value on every row the files hold.
            if len(rest) % 2 or any(
                not isinstance(value, expression)
                and (callable(value) or _set_as_rows(value))
                for value in rest[1::2]
            ):
                return None
            added += [
                (value, len(split))
                for value in rest[1::2]
                if isinstance(value, expression)
            ]
            # A later assignment of a name replaces an earlier one.
            assigned = dict(zip(rest[0::2], rest[1::2], strict=True))
            if placed is not None:
                # Dask computes two assignments as one where it can, with a
                # column that both name among those of the upper one. A
                # column that the lower one makes then stands behind the
                # others it makes: the frame computes its columns in another
                # order than it states, and a rename by position above gives
                # the names to other columns than pandas does.
                if any(key in placed and key not in before for key in assigned):
                    return None
                placed.update(assigned)
            # One number is what it is, and :func:`_computes` tells the
            # other values that are from those a frame computes, for a name
            # that is read or not. A name that an assignment further up
            # replaces is not read.
            read = list(names.values())
            try:
                beside = beside or any(
                    isinstance(value, expression)
                    and column not in read
                    and _computes(value, nodes, accessor)
                    for column, value in assigned.items()
                )
            except Exception:  # noqa: BLE001
                # A value that Dask cannot describe, and nobody answers for.
                beside = True
            for name, column in list(names.items()):
                if column not in assigned:
                    continue
                series = assigned[column]
                if name == gene and type(series) is not projection:
                    if cast or accessor is None:
                        # The cast of text is the last a frame may state.
                        return None
                    found = _statement(series, stated, accessor, astype)
                    if found is None:
                        return None
                    series, stated, cast = found
                # Only a column of an expression these steps lead to is the
                # same row for row; anything else is computed.
                source = getattr(series, "operands", ())
                if (
                    type(series) is projection
                    and list(getattr(projection, "_parameters", ()))
                    == _ROW_STEPS["Projection"]
                    and len(source) == 2
                    and isinstance(source[1], str)
                ):
                    taken.append((name, *source))
                    del names[name]
                    continue
                # A coordinate may be arithmetic of such columns, which the
                # reader of row groups computes as pandas does. The names of
                # genes are no numbers, and a mask is evaluated by Arrow,
                # which has the columns of the files alone.
                if name == gene or (type(name) is tuple and name[0] is _TESTED):
                    return None
                first = len(parts)
                try:
                    made = _arithmetic(series, nodes, parts, _COMPUTED_STEPS - spent)
                except Exception:  # noqa: BLE001
                    # A step that is not built as the ones known here.
                    return None
                if made is None:
                    return None
                computed[name], spent = made, spent + len(made)
                for number, origin in enumerate(parts[first:], first):
                    taken.append(((_COMPUTED, number), *origin))
                del names[name]
        expr = frame
    if taken or len(names) != len(wanted) + len(leaves) + len(parts) - len(computed):
        return None
    # A partition is without rows where no filter emptied it too: a file
    # without rows, a repartition into more partitions than rows.
    if refilled(expr):
        return None
    if moved:
        try:
            known = getattr(expr, "known_divisions", True)
        except Exception:  # noqa: BLE001
            # Dask cannot say, and cannot compute the frame either.
            return None
        # A frame that knows its divisions is repartitioned by index value.
        if known:
            return None
    keep = None
    if tests:
        tested = [(_TESTED, number) for number in range(len(leaves))]
        columns = [(names.pop(name), kinds.get(name)) for name in tested]
        keep = tests, columns, joined, max(cancelled)
    if beside and (computed or _any_two_sided(tests)):
        # The reader of row groups takes the steps of the columns it reads.
        # Dask takes every step it cannot leave out, and raises what a column
        # that nobody reads raises: a cast that its values refuse, say, below
        # a step that Dask selects no columns through. It joins the
        # partitions of a repartition too, which no reader of row groups
        # does. Such a frame is left to Dask where it computes a coordinate
        # or filters by text, a list or missing values.
        return None
    coordinates = None
    if computed:
        # A column that a coordinate is made of may be computed further down.
        below = {
            name[1]: made for name, made in computed.items() if type(name) is tuple
        }
        coordinates, columns = {}, {}
        for name in wanted:
            if name not in computed:
                continue
            made = _spliced(computed[name], below, _COMPUTED_STEPS)
            if made is None:
                return None
            for at, (step, *rest) in enumerate(made):
                if step != "column":
                    continue
                column = names[_COMPUTED, rest[0]]
                # One stored column has one dtype, whoever computes with it.
                dtype = kinds.get((_COMPUTED, rest[0]))
                if columns.setdefault(column, dtype) != dtype:
                    return None
                made[at] = (step, column)
            coordinates[name] = made
        for number in range(len(parts)):
            names.pop((_COMPUTED, number), None)
        coordinates = coordinates, columns
    return expr, names, stated, cast, keep, coordinates


def _no_nulls(fragment, column):
    """Whether the footer of a Parquet file says ``column`` has no missing value."""
    metadata = fragment.metadata
    schema = metadata.schema
    found = [i for i in range(len(schema)) if schema.column(i).path == column]
    if len(found) != 1:
        return False
    for group in range(metadata.num_row_groups):
        rows = metadata.row_group(group)
        # A row group without rows has no missing value, and no statistics.
        if not rows.num_rows:
            continue
        statistics = rows.column(found[0]).statistics
        if statistics is None or not statistics.has_null_count:
            return False
        if statistics.null_count:
            return False
    return True


def _joined(fragment, own, common, column):
    """Whether Dask joins the categories a file gives ``column`` to the others.

    ``own`` is the schema that the file states and ``common`` the one of its
    dataset. pandas joins categoricals of one kind and one order, and Arrow
    reads a row group without a value of the column as categories of no kind.
    """
    import pyarrow as pa

    kind, stated = _kind(own, column), _kind(common, column)
    if (
        kind is None
        or stated is None
        or not pa.types.is_dictionary(kind)
        or not pa.types.is_dictionary(stated)
        or kind.value_type != stated.value_type
        or kind.ordered != stated.ordered
    ):
        return False
    metadata = fragment.metadata
    schema = metadata.schema
    found = [i for i in range(len(schema)) if schema.column(i).path == column]
    if len(found) != 1:
        return False
    for group in range(metadata.num_row_groups):
        rows = metadata.row_group(group)
        # Dask joins a partition without rows to any other.
        if not rows.num_rows:
            continue
        statistics = rows.column(found[0]).statistics
        if statistics is None or not statistics.has_null_count:
            return False
        if statistics.null_count >= rows.num_rows:
            return False
    return True


def _stored_at(row_group, name):
    """The position of the only column of this name in a row group, or None."""
    found = [
        i
        for i in range(row_group.num_columns)
        if row_group.column(i).path_in_schema == name
    ]
    return found[0] if len(found) == 1 else None


def _bounds(row_groups, index, kind):
    """The least and the greatest value that footers state for a column, or None.

    ``index`` is the position of the column in ``row_groups``, and ``kind``
    the Arrow type it is read as. None unless the footer of every row group
    says that the column has no missing value there and gives two values of
    its type that the others lie between. NaN is none of them: a writer
    leaves it out of the two, so a column of floats may hold it beside them.
    """
    import pyarrow as pa

    if index is None:
        return None
    limits = None
    if pa.types.is_boolean(kind):
        held = bool
    elif pa.types.is_integer(kind):
        held, limits = int, np.iinfo(kind.to_pandas_dtype())
    elif kind in (pa.float32(), pa.float64()):
        held = float
    else:
        return None
    low = high = None
    try:
        for group in row_groups:
            statistics = group.metadata.column(index).statistics
            if (
                statistics is None
                or not statistics.has_null_count
                or statistics.null_count
                or not statistics.has_min_max
            ):
                return None
            least, most = statistics.min, statistics.max
            # A NaN is no bound, and neither is a value of another type.
            if type(least) is not held or type(most) is not held or not least <= most:
                return None
            if limits is not None and not limits.min <= least <= most <= limits.max:
                return None
            low = least if low is None else min(low, least)
            high = most if high is None else max(high, most)
    except (pa.ArrowException, NotImplementedError, TypeError, ValueError):
        # Statistics that Arrow cannot read prove nothing.
        return None
    return None if low is None else (low, high)


def _remaining_tests(trees, columns, kinds, keep, missing, *, whole):
    """Return the function that gives a piece the tests its footers leave.

    ``trees``, ``columns`` and ``kinds`` are the row filters of a frame as
    :func:`_row_filter_expression` takes them, and ``keep`` and ``missing``
    their expressions over every row. ``whole`` holds the columns that
    ``missing`` names: those whose tests do not answer for a missing value.
    The function returns the two expressions for a piece. Its ``keep`` is
    True or False where the bounds that the footers state settle the filters
    for every row of the piece, and otherwise tests only what they leave
    open. Its ``missing`` names the columns of ``whole`` whose footers do not
    rule out a missing value, and is None if there is none. A piece whose
    footers settle nothing has the expressions it was given.

    So has a piece whose open tests Arrow would nest deeper than it nests the
    tests of the frame. Arrow joins the sides of a run of ``&``, or of ``|``,
    anew: where a settled test stood between two runs, the sides of both make
    one run, whose first sides lie under more steps than :func:`_nesting`
    counted for the stack of the threads that evaluate the masks.
    """
    import pyarrow.dataset as ds

    names = list(dict.fromkeys(name for name, _ in columns))
    stored, made, exact = {}, {}, {}
    trees, held = list(trees), _nesting(trees)

    def left(bounds):
        within = {n: b for n, b in zip(names, bounds, strict=True) if b is not None}
        if not within:
            return keep, missing
        # A row passes every filter of the frame.
        test, parts = True, []
        for tree in trees:
            part = _left_open(tree, columns, kinds, within, exact)
            if part is None:
                return keep, missing
            if part is False:
                test, parts = False, []
                break
            if part is not True:
                parts.append(part)
        if parts == trees:
            # The bounds settle no test: the tests are those of the frame.
            test = keep
        elif parts and _nesting(parts) > held:
            return keep, missing
        else:
            for part in parts:
                part = _row_filter_expression(part, columns, kinds)
                if part is None:
                    return keep, missing
                test = part if test is True else test & part
        lost = None
        for name in names:
            if name in whole and name not in within:
                null = ds.field(name).is_null()
                lost = null if lost is None else lost | null
        return test, lost

    def remaining(piece):
        fragment = piece[1]
        row_groups = fragment.row_groups
        if not row_groups:
            return keep, missing
        # The row groups of a file hold their columns in one order.
        if fragment.path not in stored:
            first = row_groups[0].metadata
            stored[fragment.path] = [_stored_at(first, name) for name in names]
        bounds = tuple(
            _bounds(row_groups, index, kinds[name])
            for name, index in zip(names, stored[fragment.path], strict=True)
        )
        # Few bounds differ where a column is one value over many row groups.
        if bounds not in made:
            made[bounds] = left(bounds)
        return made[bounds]

    return remaining


def _parquet_scan(frame, dictionary=None, holds="text", *, filtered=False):
    """Project validated Dask Parquet reads in their original partition order.

    ``dictionary`` names a gene column to read as dictionary codes. Every file
    must hold it as ``holds`` says: a frame of text has no file of bytes, and
    a frame of bytes objects has no file of text. ``scan.categories`` lists
    the categories the frame states for that column, or is None when they are
    left to the files. With ``filtered`` the frame may leave out rows:
    ``scan.keep`` is then the Arrow expression of the rows it keeps and of
    the rows where a column is missing whose tests cannot answer for that,
    which is None for a frame without such a column. ``scan.keep`` is None for
    a frame of every row. The scan of a frame that leaves out rows cannot be
    called: the caller reads ``scan.fragments``, which hold every row, and
    applies ``scan.keep``.
    ``scan.remaining`` gives a piece of these fragments the part of
    ``scan.keep`` that the statistics of its row groups leave to evaluate.
    ``scan.joined`` says that the frame repartitions the rows it has kept, and
    ``scan.stacked`` that it has the filters of :func:`_stacked`.
    ``scan.dictionaries`` names the tested columns that pandas reads as
    categoricals, for :func:`_row_masks` to look at.
    With ``filtered`` the frame may also compute a coordinate from the
    numbers of its files: ``scan.computed`` then holds the steps of
    :func:`_arithmetic` for it, which name the stored columns, and
    ``scan.dtypes`` the float dtype that pandas gives it. Such a scan cannot
    be called either: the caller reads the stored columns, applies
    ``scan.keep`` to them and takes the steps of the rows that are kept.
    """
    expr = getattr(frame, "expr", None)
    wanted = dict.fromkeys(("x", "y") if dictionary is None else ("x", "y", dictionary))
    names, stated, cast, tests = {name: name for name in wanted}, None, False, None
    computed, inputs = {}, {}
    # PointsModel.parse renames the projected x/y columns and assigns the
    # other columns from the same read, and users select, drop, rename and
    # add columns, and filter rows by a quality or a region. Other transforms
    # of the rows or of these columns use Dask.
    steps = ("_expr", "_repartition", "_indexing")
    if type(expr).__module__ in [f"dask.dataframe.dask_expr.{step}" for step in steps]:
        mirrored = _mirrored(expr, wanted, dictionary)
        if mirrored is None:
            return None
        expr, names, stated, cast, tests, coordinates = mirrored
        if coordinates is not None:
            # Only the reader of row groups takes the steps of a coordinate.
            if not filtered:
                return None
            computed, inputs = coordinates
    parquet = "dask.dataframe.dask_expr.io.parquet"
    if type(expr).__module__ != parquet or type(expr).__name__ != "ReadParquetFSSpec":
        return None
    tested, texts = [], {}
    if tests is not None:
        # Dask moves no filter into this read, so pandas tests every row of
        # the files in their order.
        if (
            not filtered
            or getattr(type(expr), "_filter_passthrough", None) is not False
        ):
            return None
        tested = list(dict.fromkeys(column for column, _ in tests[1]))
        import pandas as pd

        # The dtype a column of text is tested as says how pandas answers for
        # a missing value, so every test of the column reads it as one dtype.
        for column, dtype in tests[1]:
            if isinstance(dtype, pd.StringDtype | pd.CategoricalDtype):
                if texts.setdefault(column, dtype) is not dtype and (
                    type(texts[column]) is not type(dtype) or texts[column] != dtype
                ):
                    return None
        # Arrow evaluates the masks by recursion, and ends the process where
        # the stack of its thread does.
        if not _stack_holds(tests[0], len(tested), tests[3]):
            return None
    options = dict(zip(expr._parameters, expr.operands, strict=False))
    overrides = ("filters", "_partitions", "categories")
    # ``index`` names the stored columns that become the index of the frame.
    # It selects no rows and changes no values, and no reader uses the index.
    index = options.get("index", True)
    if index is None or index is False:
        index = []
    elif isinstance(index, str):
        index = [index]
    if (
        not isinstance(index, list)
        or not all(isinstance(name, str) and name for name in index)
        or len(set(index)) != len(index)
        or not set(index).isdisjoint([*names.values(), *tested, *inputs])
    ):
        return None
    dtypes = [frame.dtypes.get(k) for k in ("x", "y")]
    if (
        options.get("engine") != "pyarrow"
        or options.get("kwargs") not in _BACKENDS
        or any(k not in options or options[k] is not None for k in overrides)
        or any(str(t) not in _FLOATS for t in dtypes)
    ):
        return None
    physical = list(getattr(expr, "columns", ()))
    if any(
        physical.count(column) != 1 for column in [*names.values(), *tested, *inputs]
    ):
        return None
    aliases = {name: column for name, column in names.items() if name != column}
    listed = False
    if dictionary is not None:
        import pandas as pd

        # A column that pandas calls categorical, without categories that the
        # frame states, has those that its files list.
        kind = frame.dtypes.get(dictionary)
        listed = stated is None and isinstance(kind, pd.CategoricalDtype)
        # The files know the gene column by the name the read gives it.
        dictionary = names[dictionary]
    # Dask types a frame by the schema of the dataset, and a file may lack a
    # column of it, hold as text a column that the read calls categorical, or
    # hold categories that Dask joins to no others. pandas has ``.cat`` for a
    # categorical alone, and Dask joins what the files of one task hold, and
    # the partitions of a frame that it computes whole, as the loader does
    # for a frame that it neither counts nor reads ahead. Dask also reads
    # every column of a file below a step that it selects no columns through,
    # such as names given by position. It raises for such a file where a
    # reader of row groups returns, and which reader would take the frame
    # otherwise, with which columns, is not known here. A frame that computes
    # a coordinate or filters by text, a list or missing values needs every
    # file to hold every column of the read, and the categorical ones as
    # dictionaries that Dask joins, also where the reader that would take it
    # leaves such a column out and returns.
    every, encoded = [], []
    if computed or (tests is not None and _any_two_sided(tests[0])):
        import pandas as pd

        read = getattr(getattr(expr, "_meta", None), "dtypes", None)
        if read is None:
            return None
        every = list(read.index)
        encoded = [
            name for name, kind in read.items() if isinstance(kind, pd.CategoricalDtype)
        ]
    info = getattr(expr, "_dataset_info", None)
    match info, getattr(expr, "_plan", None):
        case (
            {"ds": ds, "partition_names": [*keys]},
            # The plan Dask made is one without a filter, whatever the frame
            # states by now.
            {"parts": [*parts], "common_kwargs": {"filters": None, **reading}},
        ) if ds is not None:
            import pyarrow.dataset as arrow

            fmt, fs, common = ds.format, ds.filesystem, ds.schema
            # The columns read here, as the files name them. A computed
            # coordinate is read as the columns it is made of, which pandas
            # computes with as it compares the columns of a mask: by their
            # dtype, which must be the one the files hold.
            stored = [names[axis] for axis in ("x", "y") if axis in names]
            genes = [] if dictionary is None else [dictionary]
            tested = tested + [name for name in inputs if name not in tested]
            # A key=value directory anywhere in the path gives the frame a
            # column of that name, which stands in for the files' own.
            held = stored + genes + index + tested
            if any(not isinstance(key, str) or key in held for key in keys):
                return None
            # A frame that Dask may compute whole, or read with every column,
            # needs the other columns of the read of every file as well.
            held += [name for name in every if name not in held and name not in keys]
            # pandas reads a tested column of text as its metadata and Dask
            # have it, which the tests of text below answer for.
            named = genes + index + list(texts)
            numbers = [name for name in tested if name not in texts]
            # Dask reads a whole file below such directories through the
            # schema of the dataset, pandas metadata included: a _metadata
            # file can name or cast the columns as no file states.
            if keys and not _read_as_stored(common, stored, named, numbers):
                return None
            # The type every file holds a tested column as. Dask types the
            # frame by the schema of the dataset, so a column of text is
            # tested as the frame states where every file holds it as that
            # schema does.
            kinds = {}
            converted = reading.get("convert_string")
            for name, dtype in texts.items():
                kinds[name] = _text_held(common, common, name, dtype, converted)
                if kinds[name] is None:
                    return None
            if dictionary is not None:
                # Keep the frame's own Parquet options and add the dictionary read.
                options = fmt.read_options
                options.dictionary_columns = {dictionary}
                fmt = arrow.ParquetFileFormat(
                    read_options=options,
                    default_fragment_scan_options=fmt.default_fragment_scan_options,
                )
            sources, fragments = {}, []
            # A partition Dask filled by bytes or across files lists its pieces.
            # Dask reads any file of more than two blocks that way.
            pieces = [
                piece
                for part in parts
                for piece in (part if isinstance(part, list) else [part])
            ]
            for piece in pieces:
                match piece:
                    case {"piece": (str() as path, groups, values)} if len(piece) == 1:
                        # The values of the directories, one for each key.
                        if values is not None and not (
                            isinstance(values, list) and len(values) == len(keys)
                        ):
                            return None
                        if groups == [None]:
                            # Dask's name for a whole file once an index that
                            # does not ascend has ended its statistics.
                            groups = None
                        if groups is not None and not (
                            isinstance(groups, list)
                            and all(type(group) is int for group in groups)
                        ):
                            return None
                    case _:
                        return None
                if path not in sources:
                    sources[path] = fmt.make_fragment(path, filesystem=fs)
                    # Row-group subsets share this footer instead of rereading it.
                    sources[path].ensure_complete_metadata()
                    if dictionary is not None and not _dictionary_pages(
                        sources[path].row_groups, dictionary
                    ):
                        # Arrow reads these pages as strings, which the
                        # readers encode themselves.
                        sources[path] = ds.format.make_fragment(path, filesystem=fs)
                        sources[path].ensure_complete_metadata()
                    schema = sources[path].physical_schema
                    if dictionary is not None and holds != _gene_kind(
                        schema, dictionary
                    ):
                        return None
                    # Dask raises for a file without one of these columns.
                    if any(_kind(schema, name) is None for name in held):
                        return None
                    if not _read_as_stored(schema, stored, named, numbers):
                        return None
                    for name in numbers:
                        if kinds.setdefault(name, _kind(schema, name)) != _kind(
                            schema, name
                        ):
                            return None
                    own = None
                    if texts:
                        # The plan reads a gene column as a dictionary. The
                        # frame tests the column that the file states.
                        own = sources[path].metadata.schema.to_arrow_schema()
                        for name, dtype in texts.items():
                            if kinds[name] != _text_held(
                                schema, own, name, dtype, converted
                            ):
                                return None
                    # astype(str) leaves text as it is, but names a missing
                    # value in pandas before 3.
                    if cast and not _no_nulls(sources[path], dictionary):
                        return None
                    # pandas reads a missing number as NaN, and the integers
                    # and truths beside it as floats and objects.
                    if not all(_no_nulls(sources[path], name) for name in inputs):
                        return None
                    if listed:
                        # Dask types the frame by the schema of the dataset
                        # and reads a file of a plain directory as the file
                        # states its columns. A file of text below a schema of
                        # dictionaries computes to text, whose names are
                        # sorted: it lists no categories for the frame. A
                        # frame of text names its genes alike whoever reads
                        # it, as does one of Arrow dictionaries, and one that
                        # states its categories. So does pandas for a file
                        # of text that only its metadata calls categorical:
                        # it names the categories of a partition as they
                        # appear in it.
                        if own is None:
                            own = sources[path].metadata.schema.to_arrow_schema()
                        if not _encoded(own, dictionary):
                            return None
                    if encoded:
                        if own is None:
                            own = sources[path].metadata.schema.to_arrow_schema()
                        # A directory gives every file the column of its key.
                        if not all(
                            _joined(sources[path], own, common, name)
                            for name in encoded
                            if name not in keys
                        ):
                            return None
                    if keys:
                        # Dask reads a file below such directories through the
                        # schema of the dataset: it casts the columns that
                        # differ and fills the missing ones with nulls. The
                        # file is the frame only where it states the same.
                        if own is None:
                            own = sources[path].metadata.schema.to_arrow_schema()
                        for name in stored + genes + tested:
                            kind = _kind(own, name)
                            if kind is None or kind != _kind(common, name):
                                return None
                fragment = sources[path]
                if groups is None:
                    fragments.append(fragment)
                    continue
                # Arrow reads the row groups of a subset in file order, each
                # once. Dask reads them as listed: a file named twice can
                # repeat some, or start over, within one partition.
                runs = [[]]
                for group in groups:
                    if runs[-1] and group <= runs[-1][-1]:
                        runs.append([])
                    runs[-1].append(group)
                fragments.extend(fragment.subset(row_group_ids=run) for run in runs)

            made = {}
            if fragments:
                for axis, steps in computed.items():
                    made[axis] = _computed_dtype(steps, inputs, kinds)
                    # The frame states the dtype that pandas gave its meta.
                    if made[axis] is None or made[axis] != frame.dtypes.get(axis):
                        return None
            keep = remaining = None
            if tests is not None and fragments:
                whole, forms = set(), {}
                # A row passes every filter of the frame.
                for tree in tests[0]:
                    test = _row_filter_expression(tree, tests[1], kinds, whole, forms)
                    if test is None:
                        return None
                    keep = test if keep is None else keep & test
                # pandas joins the mask of a text method to the nullable
                # mask of a comparison where that is missing in no row, and
                # raises where it is. The mask of a comparison takes the
                # missing values of every mask that is joined to it, and
                # Dask joins the masks of filters that follow each other: a
                # frame with both kinds of mask has a missing value in none.
                methods = forms.get("masked", set()) | forms.get("filled", set())
                if methods and "arrow" in forms:
                    whole.update(forms["arrow"], forms.get("masked", ()))
                # pandas reads a missing value as NaN, or as None in a column
                # of another dtype than the frame states. A column whose
                # tests do not answer for that may have none in any row.
                missing = None
                for name in tested:
                    if name in whole:
                        absent = arrow.field(name).is_null()
                        missing = absent if missing is None else missing | absent
                keep = keep, missing
                remaining = _remaining_tests(
                    tests[0], tests[1], kinds, *keep, whole=whole
                )

            def scan(columns, rows):
                if keep is not None:
                    raise TypeError("a filtered frame is read by row group")
                if computed:
                    raise TypeError("a computed column is read by row group")
                # Only the validated columns mirror the files.
                columns = {name: names[name] for name in columns}
                if aliases:
                    columns = {
                        name: arrow.field(column) for name, column in columns.items()
                    }
                else:
                    columns = list(columns)
                return _scan_fragments(fragments, columns, rows)

            # Parquet footers give the row count without reading any column.
            def count_rows():
                return sum(g.num_rows for f in fragments for g in f.row_groups)

            scan.count_rows = count_rows
            scan.fragments, scan.aliases = fragments, aliases
            scan.categories, scan.keep = stated, keep
            scan.remaining = remaining
            scan.dictionaries = [
                name
                for name, dtype in texts.items()
                if _text_form(kinds[name], dtype) == "category"
            ]
            scan.joined = tests is not None and tests[2]
            scan.stacked = tests is not None and _stacked(tests[0])
            scan.computed, scan.dtypes = computed, made
            return scan if fragments else None


def _dataset_rows(dataset):
    """Count the rows a scan of an Arrow dataset yields, or None if only it can tell."""
    import pyarrow.dataset as ds

    if not isinstance(dataset, (ds.FileSystemDataset, ds.UnionDataset)):
        return dataset.count_rows()
    try:
        fragments = list(dataset.get_fragments())
    except ValueError:
        # Arrow applies the original dataset's filter or projection. Counting
        # what a filter keeps reads its columns, or trusts the footers.
        return None
    # Arrow reads the footers of many files side by side.
    rows = dataset.count_rows()
    parquet = [isinstance(f, ds.ParquetFileFragment) for f in fragments]
    if not any(parquet):
        return rows
    # The total in a Parquet footer leaves out the row groups a fragment
    # selects, and files that early fastparquet releases appended to state
    # the rows of their first write. The scan decodes the row groups.
    return sum(
        sum(g.num_rows for g in f.row_groups) if selected else f.count_rows()
        for f, selected in zip(fragments, parquet, strict=True)
    )


def _one_of_each(columns, names=("x", "y")):
    """Refuse points that hold a column of one of these names more than once.

    Two columns that answer to one name do not say which is meant: pandas
    hands over both, Arrow neither, and Dask reads one of them or both, as the
    frame was made. A name that is None names no column.
    """
    if getattr(columns, "is_unique", False):
        # The columns of a frame, which pandas has compared once.
        return
    held = list(columns)
    for name in names:
        if name is not None and held.count(name) > 1:
            raise ValueError(f"points have more than one {name!r} column")


def _point_columns(schema):
    result = {}
    for axis in ("x", "y"):
        field = axis if axis in schema.names else f"{axis}_location"
        if field not in schema.names:
            raise ValueError(f"point table has no {axis!r} or {field!r} column")
        result[axis] = field
    _one_of_each(schema.names, result.values())
    return result


def _read_batches(source, columns, rows, **options):
    return source.to_batches(
        columns=columns,
        batch_size=min(rows, 1 << 20),
        batch_readahead=4,
        fragment_readahead=8,
        **options,
    )


def _runs(row_groups, size, rows):
    """Split row groups into consecutive runs of ``size`` of them.

    With ``rows``, a run takes further row groups while it holds at most that
    many rows. A run ends where the row groups stop ascending: Arrow reads
    those of a subset in the order of the file.
    """
    run, total = [], 0
    for group in row_groups:
        count = group.num_rows
        if run and (
            group.id <= run[-1].id
            or (len(run) >= size and not (rows and total + count <= rows))
        ):
            yield run
            run, total = [], 0
        run.append(group)
        total += count
    if run:
        yield run


def _pieces(fragments, size, *, rows=0, dataset=None, dictionary=None):
    """Yield (schema, fragment, rows) for runs of at most ``size`` row groups.

    With ``rows``, small row groups that follow each other in a file share a
    run of at most that many rows.
    """
    import pyarrow as pa

    for fragment in fragments:
        schema = dataset.schema if dataset is not None else fragment.physical_schema
        row_groups = fragment.row_groups
        made = False
        if (
            dictionary is not None
            and fragment.filesystem is not None
            and fragment.format.equals(dataset.format)
            and schema.equals(fragment.physical_schema)
            and _dictionary_pages(row_groups, dictionary[1])
        ):
            fmt, name = dictionary
            # Arrow lists the row groups a fragment is made of as a set does,
            # which is not always the order they were given in.
            fragment = fmt.make_fragment(
                fragment.path,
                fragment.filesystem,
                fragment.partition_expression,
                [r.id for r in row_groups],
            )
            made = True
            field = schema.field(name)
            schema = schema.set(
                schema.get_field_index(name),
                field.with_type(pa.dictionary(pa.int32(), field.type)),
            )
        runs = list(_runs(row_groups, size, rows))
        if len(runs) <= 1 and not (made and runs):
            yield schema, fragment, sum(r.num_rows for r in row_groups)
        else:
            for part in runs:
                piece = fragment.subset(row_group_ids=[r.id for r in part])
                yield schema, piece, sum(r.num_rows for r in part)


def _scan_fragments(fragments, columns, rows, *, dataset=None, dictionary=None):
    from itertools import batched, groupby

    import pyarrow.dataset as ds

    # Keep Arrow's compressed prefetch bounded even on a single large Parquet file.
    pieces = _pieces(fragments, 8, dataset=dataset, dictionary=dictionary)
    for group in batched(pieces, 48):
        for (schema, fmt), same_schema in groupby(
            group, key=lambda p: (p[0], p[1].format)
        ):
            files = [f for _, f, _ in same_schema]
            first = files[0]
            source = ds.FileSystemDataset(
                files,
                schema,
                fmt,
                first.filesystem,
                root_partition=getattr(dataset, "partition_expression", None),
            )
            yield from _read_batches(source, columns, rows)


def _dictionary_format(dataset, name):
    """Return a format that reads a plain column of names as dictionary codes."""
    import pyarrow.dataset as ds

    if not dataset.format.equals(ds.ParquetFileFormat()):
        return None
    if name not in dataset.schema.names:
        return None
    if _name_kind(dataset.schema.field(name).type) is None:
        return None
    options = ds.ParquetReadOptions(dictionary_columns=[name])
    return ds.ParquetFileFormat(read_options=options), name


def _dataset_batches(dataset, columns, rows, *, dictionary=None):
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
                encoding = _dictionary_format(dataset, dictionary)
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


# A row group is decoded in one piece, so larger ones use the streaming scan.
_GROUP_ROWS = 1 << 24
# Every read has a setup cost, which thousands of small row groups would each
# pay. Those that follow each other in a file are read in runs of this many
# rows. Larger row groups are read one by one, as many at once as there are
# threads.
_RUN_ROWS = 1 << 17


class RowGroups:
    """Row groups of Parquet-backed points that threads can decode independently.

    ``read(i)`` returns piece ``i``, a row group or a run of small ones, as a
    table with ``x`` and ``y`` columns of ``dtype`` and, when ``gene`` is set,
    a ``gene`` column of names: strings, their UTF-8 bytes, or a dictionary of
    either.
    ``names`` limits the table to some of these columns. ``declared`` says that
    the gene names are the entries of the dictionaries in the order the files
    list them, as the categories of a categorical column are. ``categories``
    lists the gene names a frame states itself: a value that is none of them
    counts as missing. Otherwise the names are the sorted names that occur.
    masks holds, for a filtered dataset or frame, the rows of each piece
    that the filter keeps, or None for all of them. ``stacked`` says that the
    names are declared by a frame with the filters of :func:`_stacked`, which
    the loader of partitions names as the files do only where it counts the
    rows of the frame. ``computed`` holds, for a coordinate that a frame
    computes, the steps of :func:`_arithmetic` over the stored columns, which
    ``read`` takes for the rows that a piece keeps, in the context of the
    thread that made the plan.
    """

    def __init__(
        self,
        pieces,
        columns,
        dtype,
        options,
        *,
        declared=False,
        categories=None,
        masks=None,
        stacked=False,
        computed=None,
    ):
        self._pieces, self._columns, self._options = pieces, columns, options
        self._masks, self._computed = masks, computed or {}
        # Dask computes the partitions of a frame on threads of its own in the
        # context of the thread that asks for them, where NumPy keeps what a
        # cast does about a number that its dtype does not hold: it warns,
        # raises or does neither. The threads that read the pieces have
        # contexts of their own.
        self._context = contextvars.copy_context() if computed else None
        self.categories = categories
        self.rows = [rows for _, _, rows in pieces]
        self.dtype = dtype
        self.gene = "gene" in columns
        self.declared = declared
        self.stacked = stacked

    def read(self, i, names=None):
        schema, fragment, rows = self._pieces[i]
        columns, computed = self._columns, self._computed
        if names is not None:
            columns = {name: columns[name] for name in names if name in columns}
            computed = {name: computed[name] for name in names if name in computed}
        mask = None if self._masks is None else self._masks[i]
        if mask is not None and not rows and "gene" in columns:
            # Only the dictionaries are left of a piece that keeps no row.
            columns, computed = {"gene": columns["gene"]}, {}
        if computed:
            import pyarrow.dataset as ds

            # The columns of the read, in the order that was asked for.
            order = ("x", "y", "gene") if names is None else names
            order = [name for name in order if name in columns or name in computed]
            # The stored columns that the computed ones are made of.
            columns = dict(columns)
            for steps in computed.values():
                for step, *rest in steps:
                    if step == "column":
                        columns[_STORED + rest[0]] = ds.field(rest[0])
        # One batch per row group: Arrow copies the dictionary into every batch.
        table = fragment.to_table(
            schema=schema,
            columns=columns,
            batch_size=rows if mask is None else len(mask),
            use_threads=False,
            **self._options,
        )
        if computed:
            # pandas computes with the NaN it reads for a missing value, and
            # reads the integers and truths beside it as floats and objects:
            # a row that the mask drops changes how the others are computed.
            # A piece that keeps no row is not read, and its footer stands.
            for name in table.column_names:
                if name.startswith(_STORED) and table.column(name).null_count:
                    raise _Unstaged("a file has missing values its footer denies")
        if mask is not None:
            table = self._filtered(table, mask)
        if computed:
            # The mask is of the stored columns, and pandas computes a row
            # alike before a filter and after it. A context is entered by one
            # thread at a time, so each read has a copy.
            table = self._context.copy().run(
                _computed_columns, table, computed, self.dtype, order
            )
        return table

    def _filtered(self, table, mask):
        """The rows of a piece that its mask keeps."""
        if not self.declared or "gene" not in table.column_names:
            return table.filter(mask)
        import pyarrow as pa

        # Filtering a table drops the chunks that keep no row, and their
        # dictionaries with them: a row group lists its categories whether
        # the filter leaves it rows or not.
        genes, start = [], 0
        for chunk in table.column("gene").chunks:
            if not pa.types.is_dictionary(chunk.type):
                chunk = chunk.dictionary_encode()
            genes.append(chunk.filter(mask.slice(start, len(chunk))))
            start += len(chunk)
        return pa.table(
            {
                name: pa.chunked_array(genes)
                if name == "gene"
                else table.column(name).filter(mask)
                for name in table.column_names
            }
        )


def _row_filter(dataset):
    """Return the filter of a filtered dataset and its fragments, or None."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    # Dataset.filter keeps its expression, the only scan option a dataset
    # carries, and the fragments it applies to out of the public interface.
    options = getattr(dataset, "_scan_options", None)
    fragments = getattr(dataset, "_get_fragments", None)
    if not isinstance(options, dict) or list(options) != ["filter"]:
        return None
    keep = options["filter"]
    if not isinstance(keep, ds.Expression) or not callable(fragments):
        return None
    # A fragment read alone does not know what the dataset guarantees.
    unbound = ds.scalar(True)  # noqa: FBT003
    if not dataset.partition_expression.equals(unbound):
        return None
    try:
        # A scan leaves out the row groups that their statistics rule out,
        # which is not always what the filter says of their rows.
        return keep, [
            fragment.subset(filter=keep, schema=dataset.schema)
            for fragment in fragments(None)
        ]
    except (pa.ArrowException, OSError):
        return None


def _row_masks(pieces, keep, options, missing=None, *, remaining=None, dictionaries=()):
    """Evaluate keep on each piece as its dataset does, or return None.

    ``missing`` is an expression of the rows that no mask can stand for:
    None is returned if it holds for any row. ``remaining`` gives a piece the
    ``keep`` and ``missing`` that its footers leave to evaluate: a ``keep``
    that is True or False is the mask of every row of the piece, and a
    ``missing`` that is None holds for none. ``dictionaries`` names the
    tested columns that pandas reads as categoricals. None is returned where
    a row group has rows and no value of one, or lists text that is no UTF-8
    for it: pandas types the categories of such a piece as no text, and Dask
    raises where it joins the piece to others, or pandas where it reads it.
    No footer tells what text a dictionary lists, so these columns are read
    of every piece, and the rows are asked for both.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    held = {f"dictionary {number}": name for number, name in enumerate(dictionaries)}

    def mask(piece, left):
        schema, fragment, rows = piece
        test, lost = left
        columns = {} if isinstance(test, bool) else {"keep": test}
        if lost is not None:
            columns["missing"] = lost
        columns.update((label, ds.field(name)) for label, name in held.items())
        if not columns:
            # The footers say of every row what the columns would: no column
            # is read for a piece that a bounding box lies beside.
            return pa.repeat(test, rows)
        # Arrow reads the columns of the filter only.
        table = fragment.to_table(
            schema=schema,
            columns=columns,
            batch_size=rows,
            use_threads=False,
            **options,
        )
        if lost is not None and pc.any(table.column("missing")).as_py():
            return None
        if held:
            # Arrow reads each row group as a batch of its own, with the
            # dictionary of that row group.
            sizes = [group.num_rows for group in fragment.row_groups]
            sizes = [size for size in sizes if size]
        for label in held:
            chunks = [chunk for chunk in table.column(label).chunks if len(chunk)]
            if [len(chunk) for chunk in chunks] != sizes:
                return None
            for chunk in chunks:
                if not pa.types.is_dictionary(chunk.type):
                    return None
                if chunk.null_count == len(chunk):
                    return None
                # Raises for text that is no UTF-8.
                chunk.dictionary.validate(full=True)
        if isinstance(test, bool):
            return pa.repeat(test, table.num_rows)
        return table.column("keep").combine_chunks()

    try:
        # The footers are asked before the threads start: a thread that asks
        # them holds the interpreter, and the others would wait for it.
        left = [(keep, missing)] * len(pieces)
        if remaining is not None:
            left = [remaining(piece) for piece in pieces]
        with ThreadPoolExecutor(max(1, pa.cpu_count())) as pool:
            masks = list(pool.map(mask, pieces, left))
    except (pa.ArrowException, OSError):
        # The scan of the dataset reports what is wrong with the filter.
        return None
    if any(
        mask is None or not pa.types.is_boolean(mask.type) or len(mask) != rows
        for mask, (_, _, rows) in zip(masks, pieces, strict=True)
    ):
        return None
    return masks


def _row_groups(points, gene_column=None, *, stacked=None):
    """Plan row-group reads of a Parquet dataset or frame, or return None.

    ``stacked`` is a function that says whether the caller reads a plan that
    states ``stacked``. It is asked for the frame of such a plan before the
    masks are evaluated, which takes a read of the tested columns of every
    row group, and None is returned where it says no. Without it the plan is
    returned.
    """
    if not (
        callable(getattr(points, "scanner", None)) or hasattr(points, "get_partition")
    ):
        # A pandas frame has no files behind it and may come without pyarrow.
        return None
    import pyarrow as pa
    import pyarrow.dataset as ds
    from pyarrow.fs import LocalFileSystem

    options, declared, stated, keep, missing = {}, False, None, None, None
    remaining, dictionaries = None, ()
    computed, made = {}, {}
    # The fragments of a dataset. A frame has those of its scan.
    fragments, layered = None, False
    if callable(getattr(points, "scanner", None)):
        if not isinstance(points, ds.FileSystemDataset) or not isinstance(
            points.format, ds.ParquetFileFormat
        ):
            return None
        names = points.schema.names
        source = {a: a if a in names else f"{a}_location" for a in ("x", "y")}
        if gene_column is not None:
            # Bytes are read as UTF-8 names. The name table rejects any other.
            if _gene_kind(points.schema, gene_column) is None:
                return None
            source["gene"] = gene_column
        if any(name not in names for name in source.values()):
            return None
        try:
            fragments = list(points.get_fragments())
        except ValueError:
            # Arrow applies the original dataset's filter or projection.
            filtered = _row_filter(points)
            if filtered is None:
                return None
            keep, fragments = filtered
        encoding = None
        if gene_column is not None:
            encoding = _dictionary_format(points, gene_column)
        pieces = _pieces(
            fragments, 1, rows=_RUN_ROWS, dataset=points, dictionary=encoding
        )
        if points.format.equals(
            ds.ParquetFileFormat()
        ) and "fragment_scan_options" not in getattr(points, "_scan_options", {}):
            options = None
    elif hasattr(points, "get_partition"):
        holds = "text"
        if gene_column is not None:
            import pandas as pd

            if gene_column not in points.columns:
                return None
            kind = points.dtypes[gene_column]
            if isinstance(kind, pd.CategoricalDtype):
                # Categories that Dask knows are the frame's to state. They
                # are staged where the frame sets them over the column of its
                # files, as SpatialData does for a feature key it parses or
                # writes. The others are the dictionaries of its files, as for
                # the reader of partitions: SpatialData stores a feature key
                # this way.
                known = getattr(points[gene_column].cat, "known", True)
                if known and len(kind.categories):
                    stated = list(kind.categories)
                else:
                    declared = True
            else:
                holds = _frame_names(kind)
                if holds is None:
                    return None
        scan = _parquet_scan(points, dictionary=gene_column, holds=holds, filtered=True)
        # The scan found the categories that the frame's dtype lists, or none.
        if scan is None or (gene_column is not None and scan.categories != stated):
            return None
        if declared and scan.joined:
            # Dask joins partitions without the categories of those that a
            # filter left no row, so their names depend on the join.
            return None
        computed, made = scan.computed, scan.dtypes
        if computed:
            import dask

            # pandas computes a coordinate by the state of where it runs: a
            # cast by what its thread tells NumPy to do about a number that
            # the dtype does not hold, a sum by the options of its process.
            # The threads that Dask starts in this process run in the
            # context of the caller, which a read takes too. The threads of
            # a pool that the caller hands to Dask have contexts of their
            # own, and another process answers for itself.
            if not _in_process([points]) or dask.config.get("pool", None) is not None:
                return None
            try:
                # Dask plans a frame before it computes one, and there are
                # frames it cannot plan: one that takes a column from below a
                # rename, whose files it then reads in other partitions for
                # the column than for the frame. The partitions raise there
                # as the frame does, or read what Dask can still plan. Dask
                # plans as deep as the masks of the frame are nested, which
                # Arrow evaluates on threads made for them.
                _on_more_stack(points.expr.optimize)
            except Exception:  # noqa: BLE001
                return None
        source = {a: scan.aliases.get(a, a) for a in ("x", "y") if a not in computed}
        if gene_column is not None:
            source["gene"] = scan.aliases.get(gene_column, gene_column)
        pieces = _pieces(scan.fragments, 1, rows=_RUN_ROWS)
        options = None
        if scan.keep is not None:
            keep, missing = scan.keep
            remaining, dictionaries = scan.remaining, scan.dictionaries
        layered = declared and scan.stacked
    else:
        return None

    pieces = [piece for piece in pieces if piece[2]]
    kinds = set()
    for schema, fragment, rows in pieces:
        if rows > _GROUP_ROWS:
            return None
        kinds.update(schema.field(source[a]).type for a in ("x", "y") if a in source)
        if options is None and not isinstance(fragment.filesystem, LocalFileSystem):
            options = {}
    if options is None:
        # Local files decode fastest without Arrow's coalesced read-ahead.
        scan_options = ds.ParquetFragmentScanOptions(pre_buffer=False)
        options = {"fragment_scan_options": scan_options}
    if len(kinds) > 1 or not kinds <= {pa.float32(), pa.float64()}:
        return None
    dtype = np.dtype(np.float32 if kinds == {pa.float32()} else np.float64)
    if made:
        # A computed coordinate has the dtype that pandas gives it, and
        # shares the slots of a batch with the other one.
        dtypes = set(made.values())
        if len(dtypes) > 1 or (kinds and dtypes != {dtype}):
            return None
        dtype = dtypes.pop()
    columns = {name: ds.field(column) for name, column in source.items()}
    if layered and stacked is not None and not stacked():
        # The caller leaves this frame to another reader.
        return None
    masks = None
    if keep is not None:
        plain = pieces
        if fragments is not None:
            # The filter of a dataset sees the columns as the dataset declares
            # them, not the dictionary a gene column is decoded to. The filter
            # of a frame casts a gene column that it tests to its text.
            plain = _pieces(fragments, 1, rows=_RUN_ROWS, dataset=points)
            plain = [piece for piece in plain if piece[2]]
        masks = _row_masks(
            plain,
            keep,
            options,
            missing,
            remaining=remaining,
            dictionaries=dictionaries,
        )
        if masks is None:
            return None
        # A partition keeps its categories when a filter leaves it no row, so
        # a piece without rows still lists its dictionaries.
        kept = [
            (piece, mask)
            for piece, mask in zip(pieces, masks, strict=True)
            if mask.true_count or declared
        ]
        pieces = [(piece[0], piece[1], mask.true_count) for piece, mask in kept]
        # A null keeps no row, in the mask as in the filter.
        masks = [None if mask.true_count == len(mask) else mask for _, mask in kept]
    return RowGroups(
        pieces,
        columns,
        dtype,
        options,
        declared=declared,
        categories=stated,
        masks=masks,
        stacked=layered,
        computed=computed,
    )


def _ordered_map(function, items, *, workers=4):
    """Apply a GIL-releasing function on worker threads, keeping source order."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    with closing(items), ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(function, item))
            # A short window bounds host memory while the consumer is busy.
            if len(pending) > 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def host_points(points, *, rows, dtype, buffers=None):
    """Yield contiguous XY slices in polygon precision, in source order."""
    if hasattr(points, "get_partition"):
        scan = _parquet_scan(points)
        if scan is None:
            batches = _partitions(points, ["x", "y"])
        else:
            batches = scan(["x", "y"], rows)
    elif hasattr(points, "scanner"):
        batches = _dataset_batches(
            points, list(_point_columns(points.schema).values()), rows
        )
    elif isinstance(points, np.ndarray) or hasattr(points, "columns"):
        batches = (points,)
    elif hasattr(points, "to_batches"):
        batches = points.to_batches()
    else:
        batches = points
    try:
        names = getattr(points, "columns", None)
        if names is not None and hasattr(points, "get_partition"):
            # A lazy frame is told of the columns it states what a frame in
            # memory is told of its rows. Selecting them would raise the
            # KeyError of pandas for a missing one, and an error of that kind
            # raised later is a task's own. Of two that answer to one name,
            # a selection of Dask's can hand over either.
            if "x" not in names or "y" not in names:
                raise ValueError("point tables must contain 'x' and 'y' columns")
            _one_of_each(names)
        for batch in batches:
            yield from _slices(batch, rows, dtype, buffers)
            del batch  # Release the live partition before computing the next.
    finally:
        # An error of the source can hold this call until a collection, and
        # the buffers are the caller's to let go.
        del buffers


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
            if hasattr(batch, "schema"):
                columns = _point_columns(batch.schema).values()
            else:
                columns = ("x", "y")
                # The rows of a partition can hold a column twice that the
                # frame states once.
                _one_of_each(getattr(batch, "columns", ()))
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
