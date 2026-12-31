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
GPU memory. A NumPy label array passed as `out=` must not share storage with
the input coordinates.

`overlap_pairs(points, polygons)` returns every matching point and polygon.
Device results have two `int32` columns. Host inputs return a NumPy array with
two `int64` columns. CuPy inputs use the same host result above `2**31 - 1`
input points or when GPU memory runs short.

To get both results in one query, use
`pairs, cell_ids = cs.tl.overlap_pairs(points_xy, polygons, return_labels=True)`.
The labels follow the same first-match rule as `assign_points`.

## Transcript aggregation

`aggregate_to_cells` consumes an iterable of `(points_xy, gene_ids)` NumPy or CuPy
batches, a live points frame, or a PyArrow Dataset. For example,
`cs.tl.aggregate_to_cells(dataset, polygons)` reads `x` and `y` (or
`x_location` and `y_location`) and sets `csr.gene_names` from the observed
values of `feature_name`. Use `gene_column=` for another string column. Arrow
datasets can store gene names as strings, large strings or string views,
including dictionary-encoded values. For in-memory coordinates and gene IDs,
pass a single batch.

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
runs short, cuSpa determines the size of the host CSR before filling its arrays.
For a one-shot source, cuSpa keeps partial counts in host RAM.
If even the row offsets of a batch exceed GPU memory, it saves the cell labels
and gene IDs for that batch on the host. If the final host arrays do not fit
in RAM, aggregation raises `MemoryError` without rereading the input.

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
frame, cuSpa reads only coordinates and the requested gene column. When reading
by partition, cuSpa computes partitions that share an upstream task together.
For example, if you shuffle a partition and then split it, both halves come
from the same shuffle. Allow enough host memory for the largest such group.

## Points in Parquet files

`assign_points`, `overlap_pairs`, `aggregate_to_cells` and
`cs.io.transcripts_from_spatialdata` can read Parquet-backed Dask frames by
row group. Worker threads decode each group into page-locked memory while
the GPU processes the previous batch. This works for an unmodified frame,
a single row filter or scaled coordinates.

The three `cs.tl` functions also accept Arrow datasets such as
`pyarrow.dataset.dataset(path, format="parquet")`, with or without
`Dataset.filter`.

```python
import dask.dataframe as dd

points = dd.read_parquet(path)
good = points[points.is_gene & (points.qv >= 20)]
probes = points[~points.feature_name.str.startswith("NegControl")]
microns = points.assign(x=points.x * 0.2125, y=points.y * 0.2125)
csr = cs.tl.aggregate_to_cells(good, polygons)
```

A row filter is one mask, applied as `points[mask]`. It joins with `&`, `|` and
`~` up to 16 tests and operators: boolean columns, comparisons of a number column
with a Python number that its type holds exactly (a float32 column holds `20.5`
but not `20.3`), and `==`, `!=`, `isin` or, for text, `str.startswith` with
strings. The tested number and boolean columns hold no missing values.
If the files use different pandas string types for a comparison or prefix
test, cuSpa lets Dask apply the filter so each file keeps its null semantics.
If the filter masks exceed available memory, cuSpa reads Dask partitions
or Arrow batches instead.
Coordinates are scaled by Python numbers in one `assign`. `Dataset.filter` takes
any expression that Arrow evaluates; a text function of the gene column needs a
cast, as in `pc.starts_with(ds.field("feature_name").cast("string"), "NegControl")`.

Any other source gives the same result, but is read in bounded batches or by
partition, which is slower. To stay on the fast path:

- join two filters into one mask, and select no columns: cuSpa reads only the
  ones it needs;
- pass `value.item()` for a NumPy number;
- write a frame whose feature key `PointsModel.parse` has turned into categories
  to a store and read it back;
- write files with large row groups: many small ones are read faster by partition.

The gene names of a frame of categories are its categories, in their order, also
those that no row has. Those of text, and of an Arrow dataset, are the sorted
names that occur.

cuSpa computes a sorted, shuffled or merged frame in host memory. Store it
as Parquet first if it does not fit. If the count matrix outgrows the GPU,
`aggregate_to_cells` may reread the input to build the matrix in host memory.
For a row-group read, it collects gene names, identifies the cell–gene pairs
and then counts them in separate passes. Keep the input stable between passes.
For a Dask frame that can change, use `points = points.persist()` first.

CuPy caches page-locked batches until you call
`cupy.get_default_pinned_memory_pool().free_all_blocks()`.

## Buffer lifetime and streams

`Polygons` validates its buffers at construction and caches derived AABBs and a
uniform-grid index. Treat the buffers as immutable. After changing them in
place, call `polygons.clear_cache()` before the next query. CuPy polygon
buffers, the index and query batches can mix CUDA device and managed memory
on the same GPU.

The optional `stream=` argument is a raw CUDA stream handle used by the native
kernels. Operations may synchronize it while sizing indexes or results. Keep
inputs alive and synchronize or use the same stream before consuming results
elsewhere.

## Limits

Polygon, ring, and spatial-index offsets use signed 32-bit indices. The polygon
buffers and index must fit on the GPU. Complete host results require enough
host RAM for their arrays and working storage.
