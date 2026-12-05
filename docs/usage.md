# Usage

## Point assignment

```python
import cuspa as cs

polygons = cs.io.from_geoarrow(geoarrow_table)
cell_ids = cs.tl.assign_points(points_xy, polygons)
```

`cell_ids` contains one `int32` label per point in input order. A value of
`-1` means the point was not assigned to a polygon. With CuPy polygons,
you can also pass NumPy coordinates, a SpatialData points frame, an Arrow
dataset, or Arrow record batches directly. These inputs return NumPy labels.
CuPy inputs also return NumPy labels if a label array would exceed available
GPU memory. Use `out=` to supply a label array.

`overlap_pairs(points, polygons)` returns every matching point and polygon.
Device results have two `int32` columns. Host inputs return a NumPy array with
two `int64` columns. CuPy inputs use the same host result above `2**31 - 1`
input points or when GPU memory runs short.

Whenever a CuPy input returns a NumPy result, cuSpa emits a `RuntimeWarning`.

## Transcript aggregation

`aggregate_to_cells` consumes an iterable of `(points_xy, gene_ids)` NumPy or CuPy
batches, a live points frame, or a PyArrow Dataset or Table. For example,
`cs.tl.aggregate_to_cells(dataset, polygons)` reads `x` and `y` (or
`x_location` and `y_location`) and sets `csr.gene_names` from the observed
values of `feature_name`. Use `gene_column=` for another string column. A
dataset narrowed with `dataset.filter(...)` is read by row group as well: the
filter is evaluated once over the row groups, and only the rows it keeps reach
the GPU. For in-memory coordinates and gene IDs, pass a single batch.

```python
csr = cs.tl.aggregate_to_cells(
    [(points_xy, gene_ids)],
    polygons,
    num_genes=num_genes,
)
```

cuSpa aggregates batches on the GPU while the counts and workspace fit.
A points frame, Arrow dataset or iterable of NumPy batches returns a NumPy-backed
CSR. CuPy batches return a device CSR while GPU memory permits. When GPU memory
runs short, cuSpa determines the size of the host CSR and fills its arrays on
a second pass. For a one-shot source, it retains the partial counts in host RAM.
Parquet-backed points and Arrow datasets start over with their row-group
reader: they read the gene column for its names, unless the frame states
them, and then the table for each of the two passes. Before that, the blocks
that CuPy's current memory pool and its default pool hold unused return to the
device, as do PyTorch's where it is loaded.

cuSpa reads the limit and the unused blocks of a CuPy memory pool where the
current allocator is the pool's own `malloc`. A pool behind another allocator,
such as a function that calls `pool.malloc`, is not seen: its limit is no part
of the memory cuSpa plans with, its blocks are returned only where it is the
default pool, and a count that runs out of such a pool can go on to bounded
batches where host memory would have held it.

A read by row group that runs out of host memory, for its plan as for its
buffers, or that cannot start a thread under a limit on the address space of
the process, is repeated in bounded batches, in `assign_points` and
`overlap_pairs` too. The batches start without the plan of that read and the
masks of its row filter.

Use `csr.to_cupy_csr()` or `csr.to_torch_sparse()` to create a framework-native
sparse matrix.

Counts use exact `int32` arithmetic and raise `OverflowError` past `2**31 - 1`.
`indptr` and `indices` switch to `int64` past `2**31 - 1` nonzeros. For
these matrices, use the raw arrays or `to_torch_sparse()`.

## SpatialData adapter

```python
import cuspa as cs

polygons = cs.io.from_spatialdata(sdata, "cell_boundaries")
csr = cs.tl.aggregate_to_cells(sdata.points["transcripts"], polygons)
```

The resulting `csr.gene_names` gives the column order: the categories of a
categorical gene column, which is how SpatialData stores a feature key, or the
sorted labels of a string column. cuSpa reads only the coordinates, the
requested gene column, the columns a row filter tests and the columns a
coordinate is computed from. A Parquet-backed frame is read once, by row
group. So is a frame that only selects, drops, renames or adds columns, is
repartitioned, or states the categories of its gene column with
`points.gene.cat.set_categories(names)` on a categorical column or with
`points.gene.astype(CategoricalDtype(names))`, as the elements of
`PointsModel.parse` do. A cast of the whole frame to stated categories,
`points.astype({"gene": CategoricalDtype(names)})`, is read by partition.

The categories a frame states are the columns of the result, in the order the
frame states them. pandas leaves an unordered categorical column as it is when
a cast lists the names it already has in another order: after
`points.gene.astype(CategoricalDtype(names))` over such a column the computed
frame lists the names as its files do, while Dask lists `names`, and so do
`csr.gene_names` and the names of `transcripts_from_spatialdata`. The counts
under each name are those of the computed frame.
`points.gene.cat.set_categories(names)` reorders the computed frame as well,
and after `points.gene.cat.as_unknown()` cuSpa lists the categories of the
data.

A frame that filters its rows by testing the columns of its files is read by
row group as well, for example a quality filter, a bounding box, or the names
of control probes to leave out, listed in `controls`:

```python
points = sdata.points["transcripts"]
kept = points[points.is_gene & (points.qv >= 20)]
kept = kept[~kept.feature_name.isin(controls)]
csr = cs.tl.aggregate_to_cells(kept, polygons)
```

The mask is evaluated once over the row groups, and only the rows it keeps
reach the GPU. This holds for masks built from `<`, `<=`, `>`, `>=`, `==` and
`!=` with a value that the column's type holds exactly, from boolean columns,
from `isin` with a list, tuple, set, array, index or series of such values,
from `isna`, `isnull` and `notnull`, and from `&`, `|` and `~`. A column of
numbers or booleans that a mask compares, takes as it is or looks up in a list
has no missing values, except a column of fractions that is looked up in a
list. A text column is compared with a string, looked up in strings, or tested
with `str.startswith`, `str.endswith` or `str.contains(..., regex=False)`,
with `case` and with `na=True` or `na=False`. It may have missing values: each
test answers for them as pandas does for the string dtype of the column,
Dask's nullable one or that of pandas. A categorical column is compared with
`==` and `!=`, looked up in strings and tested for missing values. A `str`
method of it is read by partition: the example lists the names of the feature
key, which a SpatialData store holds as a categorical column, and
`kept.feature_name.str.startswith("NegControl")` is read by row group where
the column is text.

Regular expressions, `flags`, other `str` methods, `isin` with values that
Dask computes, with a range or a mapping, with an array of more than one
dimension or with an index or a series of a nullable or a categorical dtype,
text that pandas holds as Python objects, and tests of any other column, such
as one of timestamps, of `float16` or of views of text, are read by partition.
So is `isin` of text with a value of a subclass of `str`, such as the member
of an enumeration, in a tuple, a set or an array of objects: pass plain
strings. So is `isin` of a `uint64` column with a list of plain
integers, which Dask hands to pandas as an array of `int64`: pass an array of
`uint64`. So is `isin` with an array whose dtype is none of booleans,
integers, `float32`, `float64`, text or objects: pandas raises for an array of
`float16` that it cannot widen to the column, an empty one included. A
categorical column that a mask tests is read by partition where it states an
order, where a row group has rows and no value of it, and where its dictionary
lists text that is not UTF-8: Dask or pandas raise for some of these frames.
Under Dask's nullable string dtype, a frame whose masks use both a `str`
method and a comparison of text is read by row group only where the compared
columns have no missing values, and neither have the columns of a `str` method
that states no `na`: pandas raises for some of these masks.

A frame whose masks make more than 256 tests, counting a part that a mask uses
twice as two and a list of any length as one, is read by partition. A
categorical gene column keeps the categories of the unfiltered frame. Where
several filters follow one another and test text, a list or missing values,
and the frame does not state the categories of that column,
`cs.io.transcripts_from_spatialdata` counts the rows of the frame first, as it
counts a frame that is read by partition, and loads the frame by row group
where the count gives the rows that the masks keep. Dask cannot count the rows
of some of these frames: such a frame is computed whole, as described below,
and lists the categories of the partitions that kept rows, as
`frame.compute()` does. One filter whose tests are joined by `&` is loaded by
row group without a count, and so is a frame whose gene column is text or
states its categories.

A test is not evaluated in a row group whose footer settles it for all its
rows. The footer has to state the least and the greatest value of the column
and that none is missing, and a mask that it settles whole, such as a bounding
box that lies beside the row group, reads no column there. Bounds settle no
test of text, of a list or for missing values: a row group is read for those,
and for the numbers that its footer leaves open. A categorical column that a
mask tests is read of every row group, since no footer tells that the text of
its dictionary is UTF-8. The bounds of a floating-point column say nothing of
NaN, which passes `!=` and no other test: they can show that no row of a row
group passes `qv >= 20`, and not that every row does. The footer is taken at
its word, as Arrow and Dask take it for the `filters=` of `read_parquet`: a
file whose footer states bounds that its rows exceed is read as its footer
says.

The stack of the threads that evaluate a mask adds a second limit, because
Arrow evaluates a mask by recursion on a new thread. cuSpa needs 2 KiB of that
stack for every step that a test lies under, and reads the frame by partition
when the stack is smaller. A `~` is a step, and a `~` of a `~` is none. The
parts that `&` joins, or `|`, are joined anew from the first, however the masks
nest them: the first two parts lie under one step for each further part, and
the last part under a single one. A test of text is two such parts, the test
and its answer for a missing value, and lies under one step more, the cast of
its column to text. A test of a list or for missing values is counted as one
of text, and `notnull` is such a test under a `~`. The filters of a frame, as
in `kept[kept.qv >= 30]`, are the parts of an `&`, the last filter first. A
test that its mask nests under more steps than that lies under those. A frame
whose masks test many columns needs 2 KiB for each column after the first
instead, if that is more. These threads have the stack that the program set with
`threading.stack_size(size)`, or else the one of the platform: on Linux the
limit on the stack that the program was started with (`ulimit -s`), whose usual
8 MiB hold any mask. With 128 KiB, for example, tests that lie under up to 64
steps are read by row group. The steps are those of the masks as the frame
states them: where the tests that a footer leaves open would lie under more,
as the parts of two `&` do once a footer settles the `|` between them, the row
group is tested with the whole mask.

Dask plans a frame that is read by partition on the thread that calls, on twice
the stack, and walks every `~` of a mask: for that thread a `~` of a `~` is two
steps. Where that thread has less than 4 KiB for each step, the frame keeps
the row-group reader, down to threads of about 1 KiB for each step and a dozen
more. On less, no reader is sure to hold the mask.
The rows that `cs.io.transcripts_from_spatialdata` counts first where several
filters follow one another, as above, are counted on the calling thread
whatever its stack: Dask plans many a mask on less than 4 KiB for each step,
and names the genes of some of these frames otherwise than the row-group
reader does. The thread that makes such a call needs 4 KiB for each step,
unless the tests are joined by `&` in one filter.

A frame that computes a coordinate from the numbers of its files is read by
row group too, for example a change of units, a flipped axis or an affine map:

```python
points = sdata.points["transcripts"]
microns = points.assign(x=points.x * 0.2125, y=points.y * 0.2125)
csr = cs.tl.aggregate_to_cells(microns, polygons)
```

cuSpa reads the stored columns and computes the coordinate of each row group
with the pandas operations that Dask runs on a partition, so its values and
its dtype are those of `frame.compute()`. This holds for `+`, `-`, `*`, `/`,
unary `-`, `abs` and `astype` to `float32` or `float64`, of integer, boolean,
`float32` and `float64` columns and of numbers of Python or NumPy that are not
NaN, where pandas gives both coordinates the same dtype, `float32` or
`float64`. The columns must hold no missing values, and their files must say
so in their footers, as files written by Arrow and pandas do by default. A row
filter may stand below or above the assignment, and tests stored columns only:
any mask that is read by row group above is applied to the columns as they are
read, and the coordinate is computed of the rows it keeps.

A frame is read by partition where a coordinate takes any other step, such as
a power, `%`, `//`, `round`, a method like `points.x.mul(2)` or a NumPy
function; where it multiplies a product by a number, as in
`2 * (0.5 * points.x)`, which Dask multiplies out before it reads a row; where
the assignments of the frame take more than 64 columns, numbers and operations
between them, counting each use of a column that is computed itself; and where
pandas is set to use numexpr, which Dask switches off when it is imported, and
numexpr is installed. Rows in which both sides of a `+`, `-`, `*` or `/` are
NaN are found as they are read, and the frame is then read again by partition.
NumPy hands on the NaN of the one side or of the other by where such a row
stands in its array, so the row has the NaN of its partition as Dask computes
it on its own: that of `frame.compute()`, unless Dask joins files for the
frame that a read by partition keeps apart, as it does where few of their
columns are read. The row is NaN either way, and only the sign and the payload
of the NaN can differ. A missing value that a footer denies has the frame read
again by partition as well, in any row of a row group that is read, whether a
filter keeps the row or not: pandas reads the integers and booleans beside a
missing value as floats and objects, and computes every row of the partition
with those. A row group that is not read, because a filter keeps none of its
rows, has its footer taken at its word, as for the bounds of a filter above:
its file is computed as one without a missing value.

pandas computes by the state of the thread and the process it runs in: a cast
warns of a number that `float32` does not hold, raises or does neither, as
`numpy.errstate` tells it. cuSpa computes a coordinate in the state of the
thread that calls it, as Dask does on the threads of its threaded and its
synchronous scheduler. Under any other scheduler, such as processes or a
cluster, and with a thread pool that is handed to Dask, a frame that computes a
coordinate is read by partition.

Dask plans a frame that computes a coordinate before the frame is read by row
group, as it plans one that is read by partition: by recursion, down the steps
of its masks and of the coordinate. It plans on a new thread where the program
gives a new thread more stack than the thread that calls has, and on the thread
that calls otherwise: the first thread of a program is taken to have at least
what the platform gives a thread. Where neither has 4 KiB for each step, no
reader is sure to hold the frame.

Dask computes a frame that computes a coordinate, with every column that it
cannot leave out, and such a frame fails where one of those columns fails. It
is therefore read by partition, or raises what Dask raises, where it casts
other columns with `points.astype({...})`, where it is repartitioned with a
categorical column whose categories it does not state, and where it assigns a
column that cuSpa does not read anything but a column, a number, arithmetic as
above of integer, boolean and float columns, stated categories, or the
categories of a text column. A frame that filters its rows by text, a list or
missing values is read by partition, or raises what Dask raises, in the same
three cases: Dask computes a column that nobody reads where the frame names
its columns by position, as in `frame.columns = names`, or filters with `loc`
above it, and a repartition joins the categories of the gene column. What the
files of either frame have to hold is said with the `_metadata` file below.

Any other frame, filtered or not, keeps the row-group reader when it is given
columns made row by row of its own: by arithmetic, by methods of its columns
or by a NumPy function of them such as `np.log1p(kept.qv)`, with plain numbers
and text, `isin` lists or single numbers of a frame such as
`points.qv.max()`.
Given any other column it is read by partition or as Dask computes it, as
described below, whether or not cuSpa reads that column: a column of the frame
below a filter, as in `kept.assign(raw=points.qv)`, or of the frame as it was
before a repartition, a reduction that keeps several rows, as the means of
several columns `kept[["x", "y"]].mean()` do, a cumulative sum, a function
mapped over partitions, which a reduction of each row such as
`kept[["x", "y"]].sum(axis=1)` is to Dask, `eval`, a comparison method that is
handed a pandas object, as in `kept.qv.lt(series)`, or a range, a tuple, an
array or a pandas object set as a column. pandas gives a partition without rows
the rows of such a column, and a file without rows or a repartition leaves
such partitions as a filter does.

A frame whose columns are named by position, as in `frame.columns = names`,
above two assignments of which the upper names a column that the lower made, is
read the same way: Dask computes the columns of such assignments in another
order than the frame states. Columns that are selected by name between the
naming and the assignments stand in the order of the selection, as the
coordinates that `PointsModel.parse` selects and names do, and such a frame
keeps the row-group reader.

Dask evaluates the mask of a frame that is read by partition, and walks it as
deep as it is nested. Tests joined one after another, as a loop of
`mask = mask & test` joins them, nest one level each, and at Python's default
recursion limit Dask raises `RecursionError` from about 160 levels, here as in
`frame.compute()`. Join the tests of a longer mask in halves, which nests
1,000 tests ten levels deep, or raise the limit with `sys.setrecursionlimit`:

```python
def join(masks):
    half = len(masks) // 2
    return masks[0] if not half else join(masks[:half]) & join(masks[half:])


kept = points[join([points.codeword_index != index for index in controls])]
```

A frame that computes a coordinate in any other way, its gene labels or its
mask, or reorders rows, is computed by Dask, eight partitions at a time: gene
labels whose categories the frame does not state need an initial gene-only
scan, and the eight largest neighbouring partitions the frame computes affect
host memory use. Dask plans such a read once, without a change to its
settings. A read by
partition reads each partition as Dask computes it on its own: files that Dask
would join where few of their columns are read stay apart, except below a
repartition to a number of partitions. That step is given the files as Dask
joins them. Where the frame selects columns above it, as in
`points.repartition(npartitions=8)[["x", "y", "gene"]]`, and each of them that
cuSpa does not read is a column of the files, the step is given those columns,
as it is where Dask computes the frame. Otherwise it is given every column,
and a column that Dask cannot compute can fail the call although cuSpa does
not read it. A repartition to more partitions cuts partitions that it is given
into several. Where cuSpa reads the frame by partition, those that are cut
from the same rows as the eighth of a group are computed with that group, and
wait in host memory with it: the next group would compute those rows once
more. Where Dask runs
its tasks on threads of the calling process, as it does by default, the gene
labels of a partition that cuSpa reads by partition are numbered by a task of
their own on one of those threads. With any other scheduler, such as Dask's
processes, and for a frame that is computed as Dask computes it, the calling
thread numbers them, one partition at a time. Dask's
`optimization.fuse.delayed` changes none of this: the tasks of a read are run
as they are planned, with the setting as without it, which is how
`frame.compute()` runs the tasks of a frame.
In `transcripts_from_spatialdata` and `aggregate_to_cells` the coordinates of
those partitions wait in host memory as the frame computes them where both
are floats narrower than the call works with, float32 for a `dtype` or
polygons of float64, and are widened as each batch of `2**20` rows is handed
over. `aggregate_to_cells` packs a frame in memory one such batch at a time.
Of the frames that Dask computes, cuSpa reads one by partition, selecting the
columns it reads, only where every step
behind them gives each row from that row alone: arithmetic and comparisons,
NumPy ufuncs, casts and edits of values, a `replace` that gives text for text
or a number that its column holds as it is typed, `to_numeric` of numbers
without a downcast, text methods, functions applied to one value at a time, row
filters, `dropna` and repartitions to a number of partitions. A frame with any
other step is computed as
Dask computes it, with all of its columns. Such steps are a function mapped
over partitions, `eval`, a `query` that calls a method or names the index, a
condition or a replacement given as a function, any other `replace` (of
categories, by a pattern, or by a value such as `None`, or `0.5` in a column of
integers, for which pandas retypes the partitions that hold the replaced
value), a `to_numeric` that reads text or narrows numbers, a function other
than a NumPy ufunc that Dask applies element-wise, `cat.set_categories` with
`rename=True`, `reset_index`, a cast to a categorical whose categories the
frame does not state afterwards, a sample, a window, a cumulative sum, a mean,
minimum or quantile of a column, a sort, `categorize`, a selection by index
label, a join, and a repartition by size, whose partitions Dask counts by
computing the frame. So is a selection of the partitions of a read that is
repartitioned to as many partitions as it has, as in
`points.partitions[2:9].repartition(npartitions=7)`, as it stands or with a
mask or a computed column: Dask counts every partition of the read for such a
frame, and not the ones that it computes. So is a step that pandas matches to
the rows by index label:
a pandas series or frame given as a bound, a filling value or an argument, a
mapping of labels that fills a column, also under the name of the column in
the mapping of a frame, a column whose index a function or a mapping renames,
and a column of other rows than the frame it is combined with, as in
`points.assign(x=points[mask].x)`.
Dask plans the only partition of a frame apart from the frame, and a frame of
one partition can then be computed as Dask computes it: where a mask or a
column is made of the rows that a `dropna` or a `query` keeps of a frame whose
values a step other than an assignment of columns has changed, a cast, a rename
or a `fillna`, as in `points.astype({"qv": "float32"}).dropna()`, where a mask
is made of the rows that another mask keeps, as in `kept[kept.qv > 20]`, where
a column is made of one column of a frame that `fillna` or `round` is given a
mapping for, as in `points.fillna({"qv": 0})`, and where a column is made of
the rows that a mask keeps in a frame that is repartitioned to one partition or
read through Arrow's filesystem. For these frames a column that Dask cannot
compute fails the call although cuSpa does not read it, and where the
coordinates and the gene are a small part of each row the read can take a few
times the time and many times the host memory of a read by partition. A
single value of the whole frame, such as a minimum or a mean, is computed once
for each pass over the frame, and the rows that a step such as a sort moves
between partitions once for every eight partitions. A frame whose last step is
a sort, alone or followed by row filters, is computed whole, as one partition
with every row in host memory: Dask joins the partitions of such a frame
before it sorts them, and sorts the partitions of the frame itself in another
way, which can leave them in another order, as it does above a repartition by
size. A frame that Dask computes and raises for the partitions of is computed
whole as well, as `frame.compute()` plans it, where Dask computes no rows to
plan it: one selected partition that is repartitioned to one, as in
`points.partitions[2:3].repartition(npartitions=1)`, then given a computed
column and repartitioned to one partition once more. Where another step
follows the sort, Dask gathers the rows that share a
sort key in an order that it does not keep from one computation to the next:
they can stand in another order in a read than in `frame.compute()`, and in
each read, as they do in two calls of `frame.compute()`. To pair what a read
returns with the rows of such a frame, sort by a key that no two rows share,
as in `points.sort_values(["cell_id", "transcript_id"])`, or compute the frame
once and pass the result. Pass
`frame[["x", "y", "feature_name"]]` to have such a frame computed as Dask
computes that selection, or compute a value of the whole frame first, as in
`low = points.x.min().compute()`, so that the step that uses it gives each row
from that row alone. Writing such a frame to Parquet or to a SpatialData store
and reading it back gives it the row-group reader.

`transcripts_from_spatialdata` reads the frames that are read by row group
above in the same way, into float32 or float64 coordinates. Where such a
frame filters no rows and computes no coordinate, three things leave it to
Arrow when a gene column is
read: files that store the coordinates in more than one width, a row group of
more than `2**24` rows, and another `dtype`. Arrow then scans the files once
for the gene names, unless the frame states them, and once for the table. Any
other frame is read by partition or as Dask computes it, as above, after a
row count that Dask computes on all of its scheduler threads. The rows of a
frame that filters its rows more than once are counted in the partitions of
its `x`, as Dask computes them, where Dask's own count would test the rows of
one filter with the mask of another. Such a count pairs every row of a
partition with every other row of the same index label, once more for each
filter, and labels repeat where Dask reads several Parquet files as one
partition: it fails for a few filters and takes all of host memory for more.
Dask cannot
count every frame that it computes: it fails for a frame of several partitions
that renames a column and then filters rows by another, and counts one that
filters before it renames. Where a frame that Dask cannot count is read by
partition with the columns that are selected, and the gene labels that are
read are text, its batches are read before the GPU makes room for them: they
say how many rows there are, and wait in host memory as the frame computes
them, twelve bytes a row for float32 coordinates and gene ids, in a call for
float64 as well. Any other frame that Dask cannot count is
computed whole, as `frame.compute()` gives it, with all of its columns and
all of its rows in host memory at once, not eight partitions at a time: one
whose gene labels are categories, the entries of an Arrow dictionary or
numbers names them as the computed frame does, and one whose batches fail to
read gives what the computed frame gives, or raises what it raises. A frame
that states text is such a frame where one of its partitions holds the labels
otherwise, as a file after the first can: Dask types a frame by its first
file.
A frame whose count stops at Python's recursion limit is computed the same
way: to plan a read by partition Dask would walk its mask that deep once more,
on the stack of the thread that calls.
So is a frame whose rows Dask counts otherwise than it computes them, as it
does a selection of the partitions of Parquet files, `points.partitions[1:5]`.
A gene label outside the categories its frame states raises `ValueError` where
Dask has counted the rows up to it, and is a name of the frame as it computes
where Dask has not. A read by row
group holds the columns of a batch on the GPU beside the result. One that runs
out of GPU or host memory, or cannot start a thread, is repeated in bounded
batches, which read the files again, by partition for a frame that filters
rows or computes a coordinate and when no gene column is read, and hold the
result alone.

A `_metadata` file, or a first file of another type than the rest, can type
the gene column of a frame as categorical while a file stores it as text.
Unless the frame states its categories, a call that reads the gene column
reads such a frame by partition: Dask computes text for that file, and
`csr.gene_names` are the sorted labels that occur. Dask raises for such a file
in more places: below `points.gene.cat.set_categories(names)`, which pandas
has for a categorical column alone, where it reads small files in one task and
joins what they hold, and where it computes the frame whole, as
`transcripts_from_spatialdata` does for a frame whose rows Dask cannot count
and whose batches it does not read first, as described above: one whose gene
labels are categories, for example. Where the frame is computed whole, Dask
raises as well for a file that lacks a column of the frame, and for
categories that it cannot join: dictionaries of text in one file and of bytes
in another, ordered beside unordered ones, and a row group without a value of
the column. For a file that lacks a column it raises in every call where the
frame names its columns by position, as in `frame.columns = names`, or filters
with `loc`: Dask reads every column of the files there. A frame that computes
a coordinate or filters by text, a list or missing values therefore keeps the
row-group reader only where every file holds every column of the frame, and
each column that the frame types as categorical, whether or not a call reads
it, as a dictionary of one kind and order with a value in every row group,
which the footers state. It is otherwise read by partition, also where Dask
leaves such a column out of what it reads, or raises what Dask raises.

Gene labels that are numbers are named as the computed frame holds them.
pandas reads the integers of a file as floats where a row has no label, and
the frame that Dask computes then holds every label as a float: the gene 3 is
named `3.0`, in the files without such a row as well. The names are those of
the integers, `3`, in one case. Dask reads several files as one partition
where few of their columns are read, and their labels are floats there before
a row filter is applied. Where the filter keeps no row of the file that has
such a row, the frame that Dask computes holds floats still, and a read by
partition, which reads the files apart, finds integers alone.

Points hold one column of each name that is read. A frame, table or dataset
that holds `x`, `y` or the gene column twice raises a `ValueError` that names
the column, in every call that reads it: a frame that states both columns, as
after `points.rename(columns={"z": "x"})`, and one whose later file holds a
column twice that its first file holds once. Where the frame itself reads such
a column of the later file, as a filter on it does, the call ends with Dask's
error instead. A lazy frame that lacks `x` or `y` raises `ValueError` as a
frame in memory does. A gene name in use that is not UTF-8 raises `ValueError`
too, in a column of text as in one of bytes, whether the rows are read by row
group, by a scan of the files, by partition or from a frame in memory. Where
Dask cannot compute the frame for such a name, a read by partition ends with
Dask's error. `transcripts_from_spatialdata` reads a missing coordinate of a
nullable column as NaN, as the other calls do, and no polygon holds such a
point.

## Buffer lifetime and streams

`Polygons` validates its buffers at construction and caches derived AABBs and a
uniform-grid index. Treat the buffers as immutable. After changing them in
place, call `polygons.clear_cache()` before the next query.

The optional `stream=` argument is a raw CUDA stream handle used by the native
kernels. Operations may synchronize it while sizing indexes or results. Keep
inputs alive and synchronize or use the same stream before consuming results
elsewhere.

`transcripts_from_spatialdata` takes no stream. It leaves the current CuPy
stream current, and a read by row group waits for the work queued on that
stream before it writes its arrays.

A call that fails gives up the memory of its read as the error leaves it. The
arrays on the GPU, the page-locked buffers and the partitions that were read
ahead do not wait for the error to be dropped, whether a handler, a log record
or an interactive session keeps it. The traceback keeps its lines, but the
calls of cuSpa that it lists may show no variables in a debugger, nor may the
call that handed a read to a thread as an interrupt arrived. What is not
cuSpa's stays as it is: an iterator of batches that the call was reading gives
its next batch, and the partitions that Dask computed beside a task that
failed are Dask's to release.

## Limits

Polygon, ring, and spatial-index offsets use signed 32-bit indices. The polygon
buffers and index must fit on the GPU. Complete host results require enough
host RAM for their arrays and working storage.
