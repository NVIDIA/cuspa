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

## Transcript aggregation

`aggregate_to_cells` consumes an iterable of `(points_xy, gene_ids)` NumPy or CuPy
batches, a live points frame, or a PyArrow Dataset. For example,
`cs.tl.aggregate_to_cells(dataset, polygons)` reads `x` and `y` (or
`x_location` and `y_location`) and sets `csr.gene_names` from the observed
values of `feature_name`. Use `gene_column=` for another string column. For
in-memory coordinates and gene IDs, pass a single batch.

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

The resulting `csr.gene_names` gives the column order. For a plain Parquet-backed
frame, cuSpa reads only coordinates and the requested gene column: by row group
where that column is text, as the next section describes. For a frame that is
read by partition, string gene labels require an initial gene-only scan to
establish the vocabulary, and the largest computed source partition affects
host memory use.

## Points in Parquet files

cuSpa reads points that are stored in Parquet files by row group. Worker
threads, as many as `pyarrow.cpu_count()`, decode the row groups into
page-locked memory while the GPU works on the batch before. Gene ids come from
the dictionary codes of each row group, without a scan for the names. In a
process that cannot start a thread, the call raises `RuntimeError`.
`assign_points`, `overlap_pairs` and `aggregate_to_cells` read these sources
that way:

- a Dask frame over Parquet files, such as `dask.dataframe.read_parquet(path)`
  or the points that SpatialData reads from a store or parses from such a
  frame: as it is, under one row filter, or with scaled coordinates;
- an Arrow dataset, `pyarrow.dataset.dataset(path, format="parquet")`: as it
  is, or under `Dataset.filter`.

`cs.io.transcripts_from_spatialdata` reads such a frame the same way, into
float32 or float64 coordinates. A gene column that a call reads has a string
dtype in a frame, and is text or a dictionary of text in a dataset.

A row filter is one mask over columns of the frame that it filters:

```python
import dask.dataframe as dd

points = dd.read_parquet(path)
good = points[points.is_gene & (points.qv >= 20)]
probes = points[~points.feature_name.str.startswith("NegControl")]
listed = points[~points.feature_name.isin(controls)]
csr = cs.tl.aggregate_to_cells(good, polygons)
```

The mask joins tests with `&`, `|` and `~`, and counts at most 16 tests and
operators together. A test is one of:

- a boolean column;
- `<`, `<=`, `>`, `>=`, `==` or `!=` of a number column and a Python `int` or
  `float` that the type of the column holds exactly. A float32 column holds
  `20` and `20.5`, and does not hold `20.3`. A 64-bit integer column takes an
  `int`;
- `==` or `!=` with a string, `isin` with a list, tuple, set or array of
  strings, or (for pandas `StringDtype`) `str.startswith` with one string, on a
  text column.

The number and boolean columns of a mask hold no missing values. cuSpa
evaluates the mask first, on the columns that it tests, and then reads the row
groups that keep a row.

Scaled coordinates are `x`, `y` or both, each multiplied by a Python number
within the range of its type, in one `assign`:

```python
microns = points.assign(x=points.x * 0.2125, y=points.y * 0.2125)
```

`Dataset.filter` takes any expression that Arrow evaluates.
`aggregate_to_cells` reads the gene column as a dictionary, so a text function
of that column needs a cast:

```python
import pyarrow.compute as pc
import pyarrow.dataset as ds

dataset = ds.dataset(path, format="parquet")
good = dataset.filter(ds.field("is_gene") & (ds.field("qv") >= 20))
name = ds.field("feature_name").cast("string")
probes = dataset.filter(~pc.starts_with(name, "NegControl"))
csr = cs.tl.aggregate_to_cells(probes, polygons)
```

The files share one schema. They hold `x` and `y` as float32 or float64, both
of one type, and no row group of more than `2**24` rows.

cuSpa reads any other source in bounded batches, or by partition, which is slower:
eight partitions at a time for Parquet files under steps on single rows, such as
filters, and one at a time for other frames. It computes a frame that is sorted,
shuffled or merged (`sort_values`, `set_index`, `merge`) once, as a whole, in host
memory: store the result as Parquet first if it does not fit. Where the
counts of a frame do not fit the device, `aggregate_to_cells` reads it twice, and
raises an error if a step gives other genes the second time, such as
`map_partitions` with a random function: call `points.persist()` first.

The common cases, and what to write instead:

- A categorical gene column, which is how SpatialData holds a feature key.
  `aggregate_to_cells` and `transcripts_from_spatialdata` read a frame by
  partition where they read such a column. So does every call on a frame
  whose feature key `PointsModel.parse` has turned into categories, until the
  points are written to a store and read back. `aggregate_to_cells` reads the
  Arrow dataset of the same files by row group. Its gene names are then the
  sorted names that occur, where the frame lists its categories.
- Two steps on a frame: two filters, a filter and a scale, two `assign` calls,
  or a selection of columns. Join the filters into one mask, as in
  `points[first & second]`, and select no columns: cuSpa reads only the ones
  it needs.
- A mask that is applied in another way, such as `points.loc[mask]` or
  `points.query(...)`. Write `points[mask]`.
- A test that the list above lacks, such as an ordering comparison of text or a
  comparison of two columns, `isna`, `str.contains`, `isin` of numbers, or a
  comparison with a NumPy number. Pass `value.item()` for a NumPy number, or
  filter the Arrow dataset.
- A coordinate that is computed in another way, such as a division, an offset
  or a NumPy factor, and scaled `float32` coordinates where numexpr is
  installed and pandas uses it (`compute.use_numexpr`).
- A frame that is read with `filters=` or a `dtype_backend`, a dataset with
  partition keys or reading options of its own, a dataset made from a
  `_metadata` file when a gene column is read, and an `out=` of
  `assign_points` that is not a NumPy array.
- A dataset of more than 1024 row groups that hold fewer than 4096 rows on
  average, and a filtered or scaled frame with more row groups than 32 for
  each partition and one for every 4096 rows, or every 16384 rows where the
  call reads no gene column. cuSpa reads such a dataset faster in bounded
  batches and such a frame faster by partition; larger row groups are read
  by row group.

A read by row group holds a batch of row groups on the GPU beside the work of
the call, and up to four in `aggregate_to_cells`. A read that finds no room
there starts again at the first row, in bounded batches or by partition.
In `aggregate_to_cells`, a count matrix that outgrows the GPU is built in
host memory instead. That takes a read of the gene column and two reads of
the points: one sizes the matrix, the other fills it. In host memory a read
holds up to 14 page-locked batches. They stay in CuPy's pinned memory pool
after the call, until
`cupy.get_default_pinned_memory_pool().free_all_blocks()` frees them.

## Buffer lifetime and streams

`Polygons` validates its buffers at construction and caches derived AABBs and a
uniform-grid index. Treat the buffers as immutable. After changing them in
place, call `polygons.clear_cache()` before the next query.

The optional `stream=` argument is a raw CUDA stream handle used by the native
kernels. Operations may synchronize it while sizing indexes or results. Keep
inputs alive and synchronize or use the same stream before consuming results
elsewhere.

## Limits

Polygon, ring, and spatial-index offsets use signed 32-bit indices. The polygon
buffers and index must fit on the GPU. Complete host results require enough
host RAM for their arrays and working storage.
