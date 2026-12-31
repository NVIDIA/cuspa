# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":
    # Load the exact extension under test, even with multiple editable installs.
    import importlib.util

    spec = importlib.util.spec_from_file_location("_core", sys.argv[2])
    _core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_core)
else:
    from cuspa import _core

PAGE_BITS = 2048  # At this row width, each cell occupies one page.


def _layout(plan, cells, dtype=np.int32):
    ptr = np.empty(cells + 1, dtype)
    cols = np.empty(plan.nnz(), dtype)
    plan.layout(ptr, cols)
    return ptr, cols


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_host_csr_plans_sparse_wide_rows_and_exact_counts(dtype):
    genes = 2**31 - 1
    plan = _core.HostCSRPlan(4, genes)
    cells = np.array([2, 0, -1, 2, 2, 2, 0], np.int32)
    ids = np.array([genes - 1, 7, 3, 0, genes - 1, -1, 7], np.int32)
    plan.mark(cells[:4], ids[:4])
    plan.mark(cells[4:], ids[4:])
    assert plan.nnz() == 3
    ptr, cols = _layout(plan, 4, dtype)
    np.testing.assert_array_equal(ptr, [0, 1, 1, 3, 3])
    np.testing.assert_array_equal(cols, [7, 0, genes - 1])
    counts = np.zeros(3, np.int32)
    plan.add(cells, ids, counts)
    np.testing.assert_array_equal(counts, [2, 1, 2])
    counts[:] = np.iinfo(np.int32).max
    with pytest.raises(OverflowError):
        plan.add(cells, ids, counts)


def _concurrent(workers, call):
    """Start native calls together and propagate worker failures to pytest."""
    gate = threading.Barrier(workers, timeout=30)

    def worker(i):
        gate.wait()
        return call(i)

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(worker, range(workers)))


def _marked_plan(ids):
    plan = _core.HostCSRPlan(len(ids), PAGE_BITS)
    plan.mark(ids, ids % PAGE_BITS)
    return plan


def test_host_plan_callers_wait_for_the_one_size():
    ids = np.arange(200_000, dtype=np.int32)
    plan = _marked_plan(ids)
    assert _concurrent(4, lambda _: plan.nnz()) == [len(ids)] * 4
    with pytest.raises(RuntimeError, match="mark must precede"):
        plan.mark(ids[:0], ids[:0])


def test_host_plan_marks_and_sizing_take_turns():
    cells, step = 200_000, 500
    ids = np.arange(cells, dtype=np.int32)
    with ThreadPoolExecutor(1) as pool:
        for _ in range(3):
            plan = _marked_plan(ids)
            sizing = pool.submit(plan.nnz)
            # Each block is accepted in full before sizing or refused after it.
            blocks = 0
            with pytest.raises(RuntimeError, match="mark must precede"):
                for shift in range(1, PAGE_BITS):
                    for start in range(0, cells, step):
                        block = ids[start : start + step]
                        plan.mark(block, (block + shift) % PAGE_BITS)
                        blocks += 1
            marked = cells + blocks * step
            assert sizing.result() == plan.nnz() == marked
            # Replay all accepted marks. Each must own a distinct entry.
            counts = np.zeros(marked, np.int32)
            for shift, start in enumerate(range(0, marked, cells)):
                rows = ids[: marked - start]
                plan.add(rows, (rows + shift) % PAGE_BITS, counts)
            assert counts.min() == counts.max() == 1


def test_host_plan_takes_no_buffers_until_it_is_sized():
    cells = 2_000
    rows = np.resize(np.arange(cells, dtype=np.int32), 100_000)
    last = np.full(rows.size, PAGE_BITS - 1, np.int32)
    empty, one = np.empty(0, np.int32), np.empty(1, np.int32)
    with ThreadPoolExecutor(1) as pool:
        for _ in range(200):
            plan = _core.HostCSRPlan(cells, PAGE_BITS)
            plan.mark(rows, last)
            sizing = pool.submit(plan.nnz)
            # A duplicate mark can hold the lock while the worker starts.
            with contextlib.suppress(RuntimeError):
                plan.mark(rows, last)
            # add() reads the size without a lock. A partial sum would accept
            # lengths 0 or 1 as sizing walks the first two pages.
            while not sizing.done():
                for out in (empty, one):
                    with pytest.raises(ValueError):
                        plan.add(empty, empty, out)
            assert sizing.result() == cells
            with pytest.raises(ValueError, match="nnz"):
                plan.add(empty, empty, empty)


def test_host_plan_concurrent_add_after_nnz():
    cells, genes = 256, 2500
    rng = np.random.default_rng(11)
    rows = rng.integers(0, cells, 40_000, dtype=np.int32)
    cols = rng.integers(0, genes, 40_000, dtype=np.int32)
    plan = _core.HostCSRPlan(cells, genes)
    plan.mark(rows, cols)
    _layout(plan, cells)

    parts = [(rows[i::8].copy(), cols[i::8].copy()) for i in range(8)]
    partial = np.zeros((8, plan.nnz()), np.int32)
    _concurrent(8, lambda i: plan.add(*parts[i], partial[i]))
    expected = np.zeros(plan.nnz(), np.int32)
    plan.add(rows, cols, expected)
    np.testing.assert_array_equal(partial.sum(axis=0, dtype=np.int32), expected)


def test_host_plan_mark_csr_and_add_csr_match_mark_and_add():
    cells, genes = 64, 3000
    rng = np.random.default_rng(17)
    csr = _core.HostCSRPlan(cells, genes)
    reference = _core.HostCSRPlan(cells, genes)
    batches = []
    for _ in range(4):
        sizes = rng.integers(0, 12, cells)
        sizes[[0, 13, -1]] = 0
        ptr = np.cumsum([0, *sizes], dtype=np.int32)
        rows = np.repeat(np.arange(cells, dtype=np.int32), sizes)
        cols = np.concatenate(
            [np.sort(rng.choice(genes, n, replace=False)) for n in sizes]
        ).astype(np.int32)
        csr.mark_csr(ptr, cols)
        reference.mark(rows, cols)
        batches.append((ptr, rows, cols, rng.integers(1, 7, len(cols), dtype=np.int32)))

    assert csr.nnz() == reference.nnz()
    np.testing.assert_equal(_layout(csr, cells), _layout(reference, cells))
    csr_data, expected = np.zeros((2, csr.nnz()), np.int32)
    for ptr, rows, cols, values in batches:
        csr.add_csr(ptr, cols, csr_data, values)
        reference.add(rows, cols, expected, values)
    np.testing.assert_array_equal(csr_data, expected)


def _statm(field):
    """Bytes mapped (field 0) or resident (field 1)."""
    pages = int(Path("/proc/self/statm").read_text().split()[field])
    return pages * os.sysconf("SC_PAGE_SIZE")


def test_host_plan_returns_its_pages_when_it_ends():
    ids = np.arange(600_000, dtype=np.int32)

    def fill():
        before = _statm(1)
        plan = _marked_plan(ids)
        assert plan.nnz() == len(ids)
        held = _statm(1) - before
        del plan
        assert held > 150 << 20 and _statm(1) - before < held // 4

    # End each thread so its allocator cannot reuse the previous plan's pages.
    for _ in range(3):
        with ThreadPoolExecutor(1) as pool:
            pool.submit(fill).result()


def test_host_plan_maps_little_beyond_its_pages():
    cells = 900_000
    ids = np.arange(cells, dtype=np.int32)
    columns = ids % PAGE_BITS
    before = _statm(0)
    plan = _core.HostCSRPlan(cells, PAGE_BITS)
    plan.mark(ids, columns)
    # 344 bytes per page, two 8-byte buckets and at most two spare 32 MiB blocks.
    assert _statm(0) - before < 360 * cells + (64 << 20)
    assert plan.nnz() == cells
    del plan
    assert _statm(0) - before < 16 << 20


def test_host_plan_of_a_page_maps_no_room_for_a_huge_page():
    one = np.zeros(1, np.int32)
    before = _statm(0)
    plans = []
    for _ in range(500):
        plan = _core.HostCSRPlan(10, 10)
        plan.mark(one, one)
        assert plan.nnz() == 1
        plans.append(plan)
    # A tiny plan shouldn't reserve a 2 MiB huge page.
    assert _statm(0) - before < len(plans) * (256 << 10)
    del plans, plan
    assert _statm(0) - before < 16 << 20


def _exhaust_map_entries():
    import ctypes
    import gc

    limit = Path("/proc/sys/vm/max_map_count")
    if not limit.exists() or int(limit.read_text()) > 1 << 20:
        pytest.skip("needs a map table that a process can fill")
    libc = ctypes.CDLL(None)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = (
        [ctypes.c_void_p, ctypes.c_size_t] + 3 * [ctypes.c_int] + [ctypes.c_long]
    )
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    page = os.sysconf("SC_PAGE_SIZE")
    ids = np.arange(64, dtype=np.int32)
    plans = [None] * 512
    gc.disable()
    before = _statm(1)
    for i in range(len(plans)):
        plans[i] = _marked_plan(ids)
    held = _statm(1) - before

    # Alternating protections consume nearly all map entries without touching pages.
    with Path("/proc/self/maps").open() as lines:
        spare = int(limit.read_text()) - sum(1 for _ in lines) - 8
    start = libc.mmap(None, (spare + 1) * page, 0, 0x4022, -1, 0)
    if start in (None, ctypes.c_void_p(-1).value):
        pytest.skip("needs room in the address space for the map entries")
    for at in range(1, spare, 2):
        assert libc.mprotect(start + at * page, page, 1) == 0
    # Free alternate plans first. Splitting a mapping can now fail, but its
    # resident pages must still be returned.
    for offset in (0, 1):
        for i in range(offset, len(plans), 2):
            plans[i] = None
    kept = _statm(1) - before
    assert held > 8 << 20 and kept < held // 4, (held, kept)


def _limit_address_space():
    import resource

    cells = 2_000_000  # About 700 MB of pages.
    ids = np.arange(cells, dtype=np.int32)
    columns = ids % PAGE_BITS
    plan = _core.HostCSRPlan(cells, PAGE_BITS)
    limits = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (_statm(0) + (128 << 20), limits[1]))
    try:
        with pytest.raises(MemoryError):
            plan.mark(ids, columns)
    finally:
        resource.setrlimit(resource.RLIMIT_AS, limits)


def _oversized_buckets():
    # The 48 MB bucket array must fit beside the capped 32 MiB blocks.
    cells = 3_000_000
    ids = np.arange(cells, dtype=np.int32)
    columns = (7 * ids + 3) % PAGE_BITS
    plan = _core.HostCSRPlan(cells, PAGE_BITS)
    for rows, cols in zip(np.split(ids, 6), np.split(columns, 6), strict=True):
        plan.mark(rows, cols)
    assert plan.nnz() == cells
    ptr, indices = _layout(plan, cells)
    counts = np.zeros(cells, np.int32)
    plan.add(ids, columns, counts)
    np.testing.assert_array_equal(ptr, np.arange(cells + 1))
    np.testing.assert_array_equal(indices, columns)
    assert counts.min() == counts.max() == 1


# Exhausting process resources or overrunning a block must not kill pytest.
_CASES = {
    "map_entries": _exhaust_map_entries,
    "address_space": _limit_address_space,
    "oversized_buckets": _oversized_buckets,
}


@pytest.mark.parametrize("case", _CASES)
def test_host_plan_resource_limits(case):
    module = sys.modules[_core.HostCSRPlan.__module__]
    done = subprocess.run(
        [sys.executable, __file__, case, module.__file__],
        capture_output=True,
        text=True,
        timeout=50,
    )
    if done.returncode == 77:
        pytest.skip(done.stdout.strip())
    assert done.returncode == 0, done.stderr


if __name__ == "__main__":
    try:
        _CASES[sys.argv[1]]()
    except pytest.skip.Exception as error:
        print(error)
        sys.exit(77)
