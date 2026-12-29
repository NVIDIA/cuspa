# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy frames, batches and full devices that once gave wrong or no results."""

from __future__ import annotations

import base64

import pytest

cp = pytest.importorskip("cupy")
dd = pytest.importorskip("dask.dataframe")
pa = pytest.importorskip("pyarrow")

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from _readers import _assert_counts, _labels, _polygons, _table, full

import cuspa as cs
from cuspa import _memory
from cuspa.io._spatialdata import transcripts_from_spatialdata
from cuspa.tl import _aggregate, _assign


def _write(directory, table, files=6, **options):
    step = -(-len(table) // files)
    for i in range(files):
        part = table.iloc[i * step : (i + 1) * step]
        part.to_parquet(directory / f"part.{i}.parquet", **options)
    return directory


def _assert_all_calls_match(frame, expected):
    """Compare every call on a lazy frame with the rows that it computes to."""
    polygons = _polygons()
    labels = _labels(expected)
    inside = np.flatnonzero(labels >= 0)
    np.testing.assert_array_equal(cs.tl.assign_points(frame, polygons), labels)
    pairs = cs.tl.overlap_pairs(frame, polygons)
    np.testing.assert_array_equal(pairs[:, 0], inside)
    np.testing.assert_array_equal(pairs[:, 1], labels[inside])
    tx = transcripts_from_spatialdata({"t": frame}, "t")
    np.testing.assert_array_equal(tx.xy.get(), expected[["x", "y"]])
    named = [tx.gene_names[i] for i in tx.gene_ids.get()]
    assert named == list(expected["feature_name"])
    _assert_counts(frame, expected)


@pytest.mark.parametrize("size", ["16kB", "32kB", "1MB"])
def test_partitions_of_a_size_hold_every_row(tmp_path, size):
    table = _table(24_000)
    points = dd.read_parquet(_write(tmp_path, table, files=16))
    frame = points.repartition(partition_size=size)
    expected = frame.compute()
    assert len(expected) == len(table)
    _assert_all_calls_match(frame, expected)


def test_split_partitions_share_the_transformed_rows(monkeypatch):
    import dask

    # A repeatable stand-in for shuffling without a seed. Splitting two
    # different permutations duplicates some rows and loses the others.
    calls = []

    def reorder(part):
        key = part.index[0]
        calls.append(key)
        return part if calls.count(key) == 1 else part.iloc[::-1]

    coords = np.tile([5.0, 5.0, 25.0, 25.0], 3)
    table = pd.DataFrame(
        {"x": coords, "y": coords, "feature_name": [f"g{i}" for i in range(12)]}
    )
    source = dd.from_pandas(table, npartitions=3)
    shuffled = source.map_partitions(reorder, meta=source._meta, clear_divisions=True)
    frame = shuffled.repartition(npartitions=6)
    expected = frame.compute()
    sizes, compute = [], dask.compute

    def counted(*parts, **kwargs):
        sizes.append(len(parts))
        return compute(*parts, **kwargs)

    monkeypatch.setattr(dask, "compute", counted)
    # Dask can reuse equivalent expressions, including their call counters.
    # Exercise all readers on one graph and check each read separately.
    for call in (cs.tl.assign_points, cs.tl.overlap_pairs, cs.tl.aggregate_to_cells):
        calls.clear()
        sizes.clear()
        if call is cs.tl.aggregate_to_cells:
            _assert_counts(frame, expected)
        else:
            result = call(frame, _polygons())
            labels = result if call is cs.tl.assign_points else result[:, 1]
            np.testing.assert_array_equal(labels, _labels(expected))
        assert sorted(calls) == [0, 4, 8]
        assert sizes == [2, 2, 2]  # Independent input partitions stay separate.


@pytest.mark.parametrize("reverse", [False, True])
def test_text_filter_uses_each_files_null_semantics(tmp_path, reverse):
    import dask

    # The Arrow fields agree. Only pandas metadata distinguishes the two.
    dtypes = ["string[python]", "object"]
    for i, dtype in enumerate(dtypes[::-1] if reverse else dtypes):
        table = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0],
                "y": [5.0] * 3,
                "feature_name": ["a", "b", "c"],
                "probe": pd.Series(["X", "Y", None], dtype=dtype),
            }
        )
        table.to_parquet(tmp_path / f"part.{i}.parquet")
    with dask.config.set({"dataframe.convert-string": False}):
        frame = dd.read_parquet(tmp_path)
        kept = frame[frame.probe != "X"]
        expected = kept.compute()
        assert len(expected) == 3
        assert cs.io._points._row_groups(kept) is None
        _assert_all_calls_match(kept, expected)


def test_divisions_after_an_index_hold_every_row(tmp_path):
    table = _table()
    table["order"] = np.random.default_rng(0).permutation(len(table))
    points = dd.read_parquet(_write(tmp_path, table)).set_index("order")
    frame = points.repartition(divisions=[0, 500, 1700, 2399])
    expected = frame.compute()
    assert len(expected) == len(table)
    _assert_all_calls_match(frame, expected)


def test_rows_with_equal_sort_keys_stay_in_the_order_of_compute(tmp_path):
    frame = dd.read_parquet(_write(tmp_path, _table())).sort_values("cell")
    expected = frame.compute()
    # Dask gives this order each time.
    pd.testing.assert_frame_equal(frame.compute(), expected)
    _assert_all_calls_match(frame, expected)


def test_a_sorted_frame_keeps_the_genes_that_its_files_declare(tmp_path):
    table = _table(1200)
    for i, names in enumerate((["Z", "a", "b", "c", "d"], ["d", "c", "b", "a", "Y"])):
        part = table.iloc[600 * i : 600 * (i + 1)]
        genes = pd.Categorical(part["feature_name"], categories=names)
        part.assign(feature_name=genes).to_parquet(tmp_path / f"{i}.parquet")
    frame = dd.read_parquet(tmp_path).sort_values("cell")
    expected = list(frame.compute()["feature_name"].cat.categories)
    tx = transcripts_from_spatialdata({"t": frame}, "t")
    assert tx.gene_names == expected
    assert set(expected) == {"a", "b", "c", "d", "Y", "Z"}


STEPS = {
    "categorize filter": lambda f: (lambda c: c[c.feature_name != "b"])(
        f.categorize("feature_name")
    ),
    "categorize scale": lambda f: (lambda c: c.assign(x=c.x * 2))(
        f.categorize("feature_name")
    ),
    "nlargest": lambda f: f.nlargest(100, "qv"),
    "map_overlap": lambda f: f.map_overlap(lambda part: part, 1, 1),
    "tail": lambda f: f.sort_values("qv").tail(50, compute=False),
    "dropna": lambda f: f.dropna(),
    "query": lambda f: f.query("qv > 20"),
    "concat": lambda f: dd.concat([f, f]),
    "partitions": lambda f: f[f.feature_name.isin(["a", "b"])].partitions[1:3],
    "isin repartition": lambda f: f[f.feature_name.isin(["a", "b"])].repartition(
        npartitions=2
    ),
    "persist": lambda f: f.persist(),
}


@pytest.mark.parametrize("step", STEPS)
def test_steps_of_a_frame(tmp_path, step):
    frame = STEPS[step](dd.read_parquet(_write(tmp_path, _table())))
    _assert_all_calls_match(frame, frame.compute())


def test_a_filter_under_which_dask_lists_no_columns(tmp_path):
    table = _table()
    path = tmp_path / "points.parquet"
    stored = pa.table(
        {
            "x": table.x,
            "y": table.y,
            "feature_name": pa.array(table.feature_name).dictionary_encode(),
        }
    )
    pq.write_table(stored, path)
    points = dd.read_parquet(path)
    frame = points[~points.feature_name.str.startswith("a")]
    _assert_all_calls_match(frame, frame.compute())


def test_a_missing_column_is_named_before_dask_computes():
    def fail(part):
        raise AssertionError("computed")

    table = _table()[["x", "feature_name"]]
    frame = dd.from_pandas(table, npartitions=2)
    frame = frame.map_partitions(fail, meta=frame._meta)
    for call in (cs.tl.assign_points, cs.tl.overlap_pairs, cs.tl.aggregate_to_cells):
        with pytest.raises(ValueError, match="'y'"):
            call(frame, _polygons())
    with pytest.raises(ValueError, match="'y'"):
        transcripts_from_spatialdata({"t": frame}, "t")


@pytest.mark.parametrize("call", [cs.tl.assign_points, cs.tl.overlap_pairs])
def test_two_flat_columns_are_no_batches(call):
    table = _table()
    x, y = table.x.to_numpy(), table.y.to_numpy()
    for source in ((x, y), [x, y], iter((x, y)), (x[:-1], y[:-1])):
        with pytest.raises(ValueError, match="one-dimensional"):
            call(source, _polygons())
    # A flat array that is the whole input is interleaved.
    xy = np.stack([x, y], axis=1)
    expected = call(xy, _polygons())
    np.testing.assert_array_equal(call(xy.ravel(), _polygons()), expected)


@pytest.mark.parametrize("source", ["frame", "dataset"])
def test_genes_that_change_between_the_reads_are_reported(
    tmp_path, monkeypatch, source
):
    table = _table(1000, genes=[f"g{i}" for i in range(900)])
    if source == "frame":
        points = dd.from_pandas(table, npartitions=4)
        points = points.map_partitions(
            lambda part: part.sample(frac=0.2), meta=points._meta
        )
        # Computed once, such a frame counts as it is.
        inside = table.assign(x=5, y=5)
        inside = dd.from_pandas(inside, npartitions=4)
        inside = inside.map_partitions(
            lambda part: part.sample(frac=0.2), meta=inside._meta
        )
        assert cs.tl.aggregate_to_cells(inside, _polygons()).data.sum() == 200
        # A device without room for the counts leaves them to two reads.
        monkeypatch.setattr(_aggregate, "_aggregate_partitions", full)
    else:
        # Row groups this small are read in one scan of the dataset.
        monkeypatch.setattr(cs.io._points, "_MANY_GROUPS", 1)
        first, second = tmp_path / "first", tmp_path / "second"
        for path, part in ((first, table), (second, table.assign(feature_name="new"))):
            path.mkdir()
            part.to_parquet(path / "points.parquet", row_group_size=100)
        points = ds.dataset(first, format="parquet")
        read, reads = cs.io._points._read_batches, []

        def changed(dataset, *args, **kwargs):
            reads.append(dataset)
            if len(reads) > 1:
                dataset = ds.dataset(second, format="parquet")
            return read(dataset, *args, **kwargs)

        monkeypatch.setattr(cs.io._points, "_read_batches", changed)
    with pytest.raises(ValueError, match="genes changed"):
        cs.tl.aggregate_to_cells(points, _polygons())


@pytest.mark.parametrize("call", ["aggregate", "assign", "pairs"])
def test_device_points_that_another_stream_still_computes(monkeypatch, call):
    polygons = _polygons()
    polygons.ensure_index()
    table = _table()
    xy = cp.asarray(table[["x", "y"]].to_numpy(), order="C")
    genes = cp.zeros(len(xy), cp.int32)
    waited = []
    wait = cp.cuda.ExternalStream.wait_event

    def record(self, event):
        waited.append(self.ptr)
        return wait(self, event)

    monkeypatch.setattr(cp.cuda.ExternalStream, "wait_event", record, raising=False)
    stream = cp.cuda.Stream(non_blocking=True)
    if call == "aggregate":
        csr = cs.tl.aggregate_to_cells([(xy, genes)], polygons, 1, stream=stream.ptr)
        stream.synchronize()
        assert int(csr.data.sum()) == (_labels(table) >= 0).sum()
    elif call == "assign":
        out = np.empty(len(xy), np.int32)
        cs.tl.assign_points(xy, polygons, out=out, stream=stream.ptr)
        np.testing.assert_array_equal(out, _labels(table))
    else:
        list(_assign._overlap_batches(xy, polygons, stream=stream.ptr))
    assert waited == [stream.ptr]


def test_a_generator_of_device_batches_keeps_one_batch(monkeypatch):
    import weakref

    alive, most = set(), []

    def batches():
        for i in range(5):
            xy = cp.full((1000, 2), 5, cp.float32)
            alive.add(i)
            weakref.finalize(xy, alive.discard, i)
            most.append(len(alive))
            yield xy, cp.full(1000, i, cp.int32)
            del xy

    csr = cs.tl.aggregate_to_cells(batches(), _polygons(), 5)
    assert csr.data.tolist() == [1000] * 5
    # The loop of the caller holds a batch until the next one is made.
    assert max(most) <= 2, most

    # The same once the counts go on in host memory.
    most.clear()
    merge = _aggregate._merge_csr

    def full(a, b, **options):
        if a is not None:
            raise MemoryError("no room for the counts")
        return merge(a, b, **options)

    monkeypatch.setattr(_aggregate, "_merge_csr", full)
    csr = cs.tl.aggregate_to_cells(batches(), _polygons(), 5)
    assert csr.data.tolist() == [1000] * 5
    assert max(most) <= 2, most


def test_arrow_dictionaries_keep_the_order_of_their_genes(tmp_path):
    names = ["Z", "b", "a", "blank_1"]
    table = _table(1200, genes=("a", "b", "Z"))
    table["feature_name"] = pd.Categorical(table["feature_name"], categories=names)
    _write(tmp_path, table)
    frame = dd.read_parquet(tmp_path, dtype_backend="pyarrow")
    assert transcripts_from_spatialdata({"t": frame}, "t").gene_names == names
    csr = cs.tl.aggregate_to_cells(frame, _polygons())
    assert csr.gene_names == names
    inside = table["feature_name"][_labels(table) >= 0].value_counts()
    counts = np.bincount(csr.indices, csr.data, minlength=len(names))
    assert dict(zip(names, counts.astype(int), strict=True)) == inside.to_dict()


@pytest.mark.parametrize("plaintext_footer", [False, True])
def test_encrypted_datasets_are_read_by_their_own_scan(tmp_path, plaintext_footer):
    pe = pytest.importorskip("pyarrow.parquet.encryption")
    keys = {"footer": "0123456789012345", "column": "1234567890123450"}

    class Keys(pe.KmsClient):
        def __init__(self, config):
            pe.KmsClient.__init__(self)

        def wrap_key(self, key, name):
            return base64.b64encode(keys[name].encode() + key)

        def unwrap_key(self, wrapped, name):
            return base64.b64decode(wrapped)[16:]

    table = _table()[["x", "y", "qv", "feature_name"]]
    connection, factory = pe.KmsConnectionConfig(), pe.CryptoFactory(Keys)
    encryption = pe.EncryptionConfiguration(
        footer_key="footer",
        column_keys={"column": list(table.columns)},
        plaintext_footer=plaintext_footer,
    )
    stored = pa.Table.from_pandas(table, preserve_index=False)
    path = tmp_path / "points.parquet"
    properties = factory.file_encryption_properties(connection, encryption)
    with pq.ParquetWriter(path, stored.schema, encryption_properties=properties) as out:
        out.write_table(stored, row_group_size=500)
    scan = ds.ParquetFragmentScanOptions(
        decryption_config=ds.ParquetDecryptionConfig(
            factory, connection, pe.DecryptionConfiguration()
        )
    )
    dataset = ds.dataset(
        path, format=ds.ParquetFileFormat(default_fragment_scan_options=scan)
    )
    for points, rows in (
        (dataset, table),
        (dataset.filter(ds.field("qv") > 20), table[table.qv > 20]),
    ):
        labels = _labels(rows)
        polygons = _polygons()
        np.testing.assert_array_equal(cs.tl.assign_points(points, polygons), labels)
        pairs = cs.tl.overlap_pairs(points, polygons)
        np.testing.assert_array_equal(pairs[:, 0], np.flatnonzero(labels >= 0))
        csr = cs.tl.aggregate_to_cells(points, polygons)
        assert csr.data.sum() == (labels >= 0).sum()


def test_free_memory_counts_the_room_of_an_async_pool(monkeypatch):
    try:
        pool = cp.cuda.MemoryAsyncPool()
    except RuntimeError as error:
        pytest.skip(str(error))
    with cp.cuda.using_allocator(pool.malloc):
        held = cp.empty(64 << 20, cp.uint8)
        del held
        cp.cuda.Stream.null.synchronize()
        room = pool.free_bytes()
        if not room:
            pytest.skip("the pool keeps no freed memory here")
        monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (0, 1 << 30))
        assert _memory._gpu_free_bytes(cp) == room


def test_device_batches_stay_large_on_a_device_that_looks_full(monkeypatch):
    monkeypatch.setattr(_aggregate, "_gpu_free_bytes", lambda _: 0)
    sizes = []
    one = _aggregate._aggregate_one_batch

    def record(points, *args, **kwargs):
        sizes.append(len(points))
        return one(points, *args, **kwargs)

    monkeypatch.setattr(_aggregate, "_aggregate_one_batch", record)
    xy = cp.full((5000, 2), 5, cp.float32)
    csr = cs.tl.aggregate_to_cells([(xy, cp.zeros(5000, cp.int32))], _polygons(), 1)
    assert int(csr.data.sum()) == 5000
    assert sizes == [5000]


@pytest.fixture
def small_device():
    """Let the native code find 32 MiB on the device, from a pool of that size."""
    import ctypes

    class Properties(ctypes.Structure):
        """CUmemPoolProps of the driver."""

        _fields_ = [
            ("kind", ctypes.c_int),
            ("handles", ctypes.c_int),
            ("place", ctypes.c_int),
            ("device", ctypes.c_int),
            ("security", ctypes.c_void_p),
            ("size", ctypes.c_size_t),
            ("usage", ctypes.c_ushort),
            ("reserved", ctypes.c_ubyte * 54),
        ]

    cp.zeros(1)
    driver = ctypes.CDLL("libcuda.so.1")
    device, before, pool = ctypes.c_int(0), ctypes.c_void_p(), ctypes.c_void_p()
    wanted = Properties(kind=1, place=1, device=0, size=32 << 20)
    if driver.cuDeviceGetMemPool(
        ctypes.byref(before), device
    ) or driver.cuMemPoolCreate(ctypes.byref(pool), ctypes.byref(wanted)):
        pytest.skip("no memory pools of a given size here")
    driver.cuDeviceSetMemPool(device, pool)
    yield
    cp.cuda.Stream.null.synchronize()
    driver.cuDeviceSetMemPool(device, before)
    driver.cuMemPoolDestroy(pool)


@pytest.mark.usefixtures("small_device")
def test_an_interrupt_while_cached_memory_is_released(monkeypatch):
    # A batch whose sort needs more than the device has.
    rows = 8_000_000
    polygons = _polygons()
    xy = cp.random.RandomState(0).random_sample((rows, 2), cp.float32) * 30
    genes = cp.arange(rows, dtype=cp.int32)
    calls = []

    def interrupted():
        calls.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(_memory, "release_cached_blocks", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cs.tl.aggregate_to_cells([(xy, genes)], polygons, rows)
    assert calls == [1]


def test_releasing_cached_memory_ignores_only_failures_of_the_device(monkeypatch):
    class Pool:
        def __init__(self, error):
            self.error = error

        def free_all_blocks(self):
            raise self.error

    device = Pool(cp.cuda.runtime.CUDARuntimeError(1))
    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: device)
    _memory.release_cached_blocks()
    signal = Pool(KeyboardInterrupt())
    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: signal)
    with pytest.raises(KeyboardInterrupt):
        _memory.release_cached_blocks()


def test_a_batch_may_be_any_pair():
    table = _table()
    xy = np.ascontiguousarray(table[["x", "y"]].to_numpy())
    genes = np.zeros(len(xy), np.int32)
    host = [(xy[:1000], genes[:1000]), (xy[1000:], genes[1000:])]
    expected = np.bincount(_labels(table)[_labels(table) >= 0])
    for move in (np.ascontiguousarray, cp.asarray):
        batches = (map(move, batch) for batch in host)
        csr = cs.tl.aggregate_to_cells(batches, _polygons(), 1)
        assert csr.data.tolist() == expected.tolist()


@pytest.mark.parametrize("name", ["num_rows", "get_partition", "compute"])
def test_columns_named_like_attributes_of_a_source(tmp_path, name):
    table = _table().assign(**{name: 1})
    frames = [
        dd.from_pandas(table, npartitions=2),
        dd.read_parquet(_write(tmp_path, table)).sort_values("qv"),
    ]
    for frame in frames:
        _assert_all_calls_match(frame, frame.compute())
    _assert_all_calls_match(table, table)


def test_pair_batches_grow_again_after_a_short_shortage(monkeypatch):
    polygons = _polygons()
    xy = np.full((80_000, 2), 5, np.float32)
    xy[::7] = 15
    expected = np.flatnonzero(np.arange(len(xy)) % 7)
    monkeypatch.setattr(_assign, "_ASSIGN_WORK_BYTES", 64 * 4096)
    pages, sizes = _assign._overlap_pages, []

    def once_full(points, *args, **kwargs):
        sizes.append(len(points))
        # The shortage meets the short tail of the first batch.
        if len(sizes) == 2:
            raise MemoryError("no room for a moment")
        return pages(points, *args, **kwargs)

    monkeypatch.setattr(_assign, "_overlap_pages", once_full)
    pairs = cs.tl.overlap_pairs([xy[:4200], xy[4200:]], polygons)
    np.testing.assert_array_equal(pairs[:, 0], expected)
    assert sizes[:2] == [4096, 104]
    assert sizes[-3:-1] == [4096, 4096], sizes
    assert len(sizes) < 50


@pytest.mark.parametrize("genes", ["same", "different", "mixed", "missing"])
def test_the_loader_reads_categorical_files_once(tmp_path, monkeypatch, genes):
    table = _table(2400)
    lists = [["Z", "b", "a", "c", "d"], ["d", "Y", "c", "b", "a"]]
    parts = []
    for i in range(12):
        part = table.iloc[200 * i : 200 * (i + 1)].copy()
        names = lists[i % 2 if genes == "different" else 0]
        if genes == "missing":
            part.loc[part.index[::3], "feature_name"] = None
        if genes != "mixed" or i % 2:
            part["feature_name"] = pd.Categorical(part["feature_name"], names)
        part.to_parquet(tmp_path / f"part.{i:02}.parquet")
        parts.append(part)
    expected = pd.concat(parts)
    points = dd.read_parquet(tmp_path)
    reads = []
    delayed = cs.io._points._delayed

    def counted(frame, columns):
        reads.append(tuple(columns))
        return delayed(frame, columns)

    monkeypatch.setattr(cs.io._points, "_row_groups", lambda *_: None)
    monkeypatch.setattr(cs.io._points, "_delayed", counted)
    tx = transcripts_from_spatialdata({"t": points}, "t")
    assert reads == [("x", "y", "feature_name")]
    np.testing.assert_array_equal(tx.xy.get(), expected[["x", "y"]])
    named = [tx.gene_names[i] if i >= 0 else None for i in tx.gene_ids.get()]
    assert named == [None if pd.isna(g) else g for g in expected["feature_name"]]
    # Declared names stay in their order; next to text only those that occur count.
    order = {"different": [*lists[0], "Y"], "mixed": ["a", "b", "c", "d"]}
    assert tx.gene_names == order.get(genes, lists[0])
    inside = expected[(_labels(expected) >= 0) & expected["feature_name"].notna()]
    counts = inside["feature_name"].astype(object).value_counts()
    for room in (True, False):
        reads.clear()
        with monkeypatch.context() as patch:
            patch.setattr(_aggregate, "_PARTITION_ROWS", 500)
            if not room:
                patch.setattr(_aggregate, "_aggregate_partitions", full)
            csr = cs.tl.aggregate_to_cells(points, _polygons())
        assert len(reads) == 2 - room
        assert csr.gene_names == tx.gene_names
        found = np.bincount(csr.indices, csr.data, minlength=len(csr.gene_names))
        named = dict(zip(csr.gene_names, found.astype(int), strict=True))
        assert {k: v for k, v in named.items() if v} == counts.to_dict()
        for start, stop in zip(csr.indptr[:-1], csr.indptr[1:], strict=True):
            assert (np.diff(csr.indices[start:stop]) > 0).all()


def test_partitions_of_files_are_computed_side_by_side(tmp_path, monkeypatch):
    import dask

    table = _table().astype({"feature_name": "category"})
    points = dd.read_parquet(_write(tmp_path, table, files=12))
    sizes, compute = [], dask.compute

    def counted(*parts, **options):
        sizes.append(len(parts))
        return compute(*parts, **options)

    monkeypatch.setattr(dask, "compute", counted)
    monkeypatch.setattr(cs.io._points, "_PARTITIONS_AT_ONCE", 5, raising=False)
    monkeypatch.setattr(cs.io._points, "_row_groups", lambda *_: None)
    transcripts_from_spatialdata({"t": points}, "t")
    assert sizes == [5, 5, 2]


LISTS = [["Z", "b", "unused", "a", "c", "d"], ["d", "Y", "c", "b", "a"]]
FILTERS = {
    "none": lambda p: p,
    "some rows": lambda p: p[p.x >= float(p.x.dtype.type(0.5))],
    "whole row groups": lambda p: p[p.depth >= 1100],
    "no row": lambda p: p[p.depth < 0],
    "equal": lambda p: p[p.feature_name == "b"],
    "not equal": lambda p: p[p.feature_name != "b"],
    "equal to no category": lambda p: p[p.feature_name == "nowhere"],
    "not equal to any": lambda p: p[p.feature_name != "nowhere"],
    "in a list": lambda p: p[p.feature_name.isin(["Y", "a", "nowhere"])],
    "not in a list": lambda p: p[~p.feature_name.isin(["Y", "a"])],
}
WRITERS = {
    "dictionary": {},
    "small dictionary": {"dictionary_pagesize_limit": 8},
    "no dictionary": {"use_dictionary": False},
}


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("keep", FILTERS)
def test_categories_are_read_by_row_group_as_by_partition(
    tmp_path, monkeypatch, keep, writer
):
    """The names, their order and every result are those of the partitions."""
    table = _table(2400).assign(depth=np.arange(2400))
    table.loc[table.index[::7], "feature_name"] = None
    for i in range(6):
        part = table.iloc[400 * i : 400 * (i + 1)].copy()
        part["feature_name"] = pd.Categorical(part["feature_name"], LISTS[i % 2])
        path = tmp_path / f"part.{i}.parquet"
        part.to_parquet(path, row_group_size=150, **WRITERS[writer])
    points, polygons = FILTERS[keep](dd.read_parquet(tmp_path)), _polygons()

    def results():
        tx = transcripts_from_spatialdata({"t": points}, "t")
        yield from (tx.xy.get(), tx.gene_ids.get(), tx.gene_names)
        for fold in (_aggregate._fold, full):  # and counts in host memory
            with monkeypatch.context() as patch:
                patch.setattr(_aggregate, "_fold", fold)
                csr = cs.tl.aggregate_to_cells(points, polygons)
            yield from (csr.indptr, csr.indices, csr.data, csr.gene_names)

    plan = cs.io._points._row_groups(points, "feature_name")
    if "in a list" not in keep:  # Older versions of Dask hide the list.
        assert (plan is None) == (keep in ("no row", "equal to no category"))
    monkeypatch.setattr(cs.io._staging, "_BATCH_ROWS", 200)
    staged = list(results())
    monkeypatch.setattr(cs.io._points, "_row_groups", lambda *_: None)
    for got, want in zip(staged, results(), strict=True):
        np.testing.assert_array_equal(got, want)
    if writer == "dictionary":
        assert staged[2] == [*LISTS[0], "Y"]


def test_the_categories_of_an_empty_row_group_are_left_to_dask(tmp_path):
    table = _table(400)
    for i, rows in enumerate((400, 0)):
        part = table.iloc[:rows].copy()
        part["feature_name"] = pd.Categorical(part["feature_name"], LISTS[i])
        part.to_parquet(tmp_path / f"part.{i}.parquet")
    points = dd.read_parquet(tmp_path)
    parts = [part.compute()["feature_name"] for part in points.partitions]
    want = list(dict.fromkeys(name for g in parts for name in g.cat.categories))
    assert transcripts_from_spatialdata({"t": points}, "t").gene_names == want
    assert cs.tl.aggregate_to_cells(points, _polygons()).gene_names == want
