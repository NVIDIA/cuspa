# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from cuspa import _core


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_host_csr_plans_sparse_wide_rows_and_exact_counts(dtype):
    genes = 2**31 - 1
    plan = _core.HostCSRPlan(4, genes)
    cells = np.array([2, 0, -1, 2, 2, 2, 0], np.int32)
    ids = np.array([genes - 1, 7, 3, 0, genes - 1, -1, 7], np.int32)
    plan.mark(cells[:4], ids[:4])
    plan.mark(cells[4:], ids[4:])
    assert plan.nnz() == 3
    ptr, cols = np.empty(5, dtype), np.empty(3, dtype)
    plan.layout(ptr, cols)
    np.testing.assert_array_equal(ptr, [0, 1, 1, 3, 3])
    np.testing.assert_array_equal(cols, [7, 0, genes - 1])
    counts = np.zeros(3, np.int32)
    plan.add(cells, ids, counts)
    np.testing.assert_array_equal(counts, [2, 1, 2])
    counts[:] = np.iinfo(np.int32).max
    with pytest.raises(OverflowError):
        plan.add(cells, ids, counts)


def test_host_plan_callers_wait_for_the_one_size():
    # A page a cell, so that sizing walks as many pages as the matrix has rows.
    cells, genes = 200_000, 2048
    ids = np.arange(cells, dtype=np.int32)
    # nnz() runs without the GIL: callers that arrive together wait for the
    # one size.
    plan = _core.HostCSRPlan(cells, genes)
    plan.mark(ids, ids % genes)
    gate, sizes = threading.Barrier(4), []

    def size():
        gate.wait()
        sizes.append(plan.nnz())

    callers = [threading.Thread(target=size) for _ in range(4)]
    try:
        for caller in callers:
            caller.start()
    except BaseException:
        # The callers that started wait for all four.
        gate.abort()
        raise
    for caller in callers:
        caller.join()
    assert sizes == 4 * [cells]
    # A sized plan refuses every mark, one of an empty block as well.
    nothing = np.empty(0, np.int32)
    with pytest.raises(RuntimeError, match="mark must precede"):
        plan.mark(nothing, nothing)


def test_host_plan_marks_and_sizing_take_turns():
    # A page a cell, so that sizing walks as many pages as the matrix has rows.
    cells, genes, step = 200_000, 2048, 500
    ids = np.arange(cells, dtype=np.int32)
    for _ in range(3):
        plan = _core.HostCSRPlan(cells, genes)
        plan.mark(ids, ids % genes)
        sizing = threading.Thread(target=plan.nnz)
        sizing.start()
        # Marks keep arriving while another thread sizes the matrix: one more
        # entry on every page, a block at a time and no entry twice. A block
        # is taken whole before the pages are placed or refused whole after
        # it. One that marked a page sizing had passed would be missing from
        # the size, and would move the places of the entries behind it.
        blocks = 0
        with pytest.raises(RuntimeError, match="mark must precede"):
            for shift in range(1, genes):
                for start in range(0, cells, step):
                    block = ids[start : start + step]
                    plan.mark(block, (block + shift) % genes)
                    blocks += 1
        sizing.join()
        marked = cells + blocks * step
        assert plan.nnz() == marked
        # Every entry that was taken has a place of its own.
        counts = np.zeros(marked, np.int32)
        whole, part = divmod(blocks, cells // step)
        for shift in range(whole + 1):
            plan.add(ids, (ids + shift) % genes, counts)
        rest = ids[: part * step]
        plan.add(rest, (rest + whole + 1) % genes, counts)
        assert counts.min() == counts.max() == 1


def test_host_plan_takes_no_buffers_until_it_is_sized():
    # A page a cell, its one entry in the last word: a size that is summed
    # where others read it is none for the first page and one for the second.
    cells, genes = 2_000, 2048
    rows = np.resize(np.arange(cells, dtype=np.int32), 100_000)
    last = np.full(rows.size, genes - 1, np.int32)
    parts = [np.empty(entries, np.int32) for entries in (0, 1)]
    nothing = parts[0]

    def size(plan, ready):
        ready.wait()
        plan.nnz()

    for _ in range(200):
        plan = _core.HostCSRPlan(cells, genes)
        plan.mark(rows, last)
        ready, taken = threading.Event(), []
        sizing = threading.Thread(target=size, args=(plan, ready))
        sizing.start()
        ready.set()
        # These marks hold the lock while the thread gets to nnz(), which then
        # starts under the calls below. A thread that got there first has
        # sized the plan, and the marks are refused.
        with contextlib.suppress(RuntimeError):
            plan.mark(rows, last)
        # add() and layout() take no lock: the size alone keeps them off a
        # plan that is being sized, so it is never the sum so far.
        while sizing.is_alive():
            for part in parts:
                try:
                    plan.add(nothing, nothing, part)
                except ValueError:
                    continue
                taken.append(part.size)
        sizing.join()
        assert not taken
        with pytest.raises(ValueError, match="nnz"):
            plan.add(nothing, nothing, nothing)
        assert plan.nnz() == cells


def _statm(field):
    """Bytes the process has mapped (field 0) or holds in memory (field 1)."""
    pages = int(Path("/proc/self/statm").read_text().split()[field])
    return pages * os.sysconf("SC_PAGE_SIZE")


def test_host_plan_returns_its_pages_when_it_ends():
    # A page a cell: about 200 MB of pages.
    cells, genes = 600_000, 2048
    ids = np.arange(cells, dtype=np.int32)
    sizes = []

    def fill():
        before = _statm(1)
        plan = _core.HostCSRPlan(cells, genes)
        plan.mark(ids, ids % genes)
        assert plan.nnz() == cells
        held = _statm(1) - before
        del plan
        sizes.append((held, _statm(1) - before))

    # A plan may be filled on a thread that ends with it. The allocator of
    # the process would keep the freed pages for that thread, which never
    # asks again, so a few threads would hold the memory of as many matrices.
    for _ in range(3):
        thread = threading.Thread(target=fill)
        thread.start()
        thread.join()
    assert len(sizes) == 3
    for held, kept in sizes:
        assert held > 150 << 20 and kept < held // 4


def test_host_plan_maps_little_beyond_its_pages():
    # A page a cell: about 310 MB of pages. Blocks that grew by half without
    # a bound would hold 290 MB when these pages ask for the next one, which
    # would be 145 MB.
    cells, genes = 900_000, 2048
    ids = np.arange(cells, dtype=np.int32)
    columns = ids % genes
    before = _statm(0)
    plan = _core.HostCSRPlan(cells, genes)
    plan.mark(ids, columns)
    mapped = _statm(0) - before
    assert plan.nnz() == cells
    del plan
    # A limit on the address space of the process counts a block from the
    # moment it is mapped, filled or not: a block that grew with the plan
    # would be a third of it. A page takes 344 bytes and at most two buckets
    # of 8. One block of 32 MiB may be mapped ahead of the pages, and the
    # bound allows two.
    assert mapped < 360 * cells + (64 << 20)
    # Nothing of the plan stays mapped once it ends: neither its blocks nor
    # the buckets that it replaced as it grew, 11 MB of them, nor its last.
    assert _statm(0) - before < 16 << 20


# A child process loads the file of the plan this process tests, and no package.
_CHILD = textwrap.dedent(
    """
    import importlib.util
    import os
    import sys
    from pathlib import Path

    import numpy as np

    spec = importlib.util.spec_from_file_location(*sys.argv[1:])
    _core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_core)

    def _statm(field):
        pages = int(Path("/proc/self/statm").read_text().split()[field])
        return pages * os.sysconf("SC_PAGE_SIZE")
    """
)


def _child(script):
    """Run a script behind ``_CHILD`` in a process of its own; return its output."""
    module = sys.modules[_core.HostCSRPlan.__module__]
    command = [sys.executable, "-c", _CHILD + textwrap.dedent(script)]
    done = subprocess.run(
        [*command, module.__name__, module.__file__],
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_host_plan_returns_its_pages_to_a_process_out_of_map_entries():
    limit = Path("/proc/sys/vm/max_map_count")
    if not limit.exists() or int(limit.read_text()) > 1 << 20:
        pytest.skip("needs a map table that a process can fill")
    # In a process of its own: the addresses of the blocks stay taken.
    told = _child(
        """
        import ctypes
        import gc

        libc = ctypes.CDLL(None)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mmap.argtypes += 3 * [ctypes.c_int] + [ctypes.c_long]
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        page = os.sysconf("SC_PAGE_SIZE")

        def maps():
            with open("/proc/self/maps") as lines:
                return sum(1 for _ in lines)

        # 64 pages a plan: each fills a part of its first block.
        cells, genes, count = 64, 2048, 512
        ids, zeros = np.arange(cells, dtype=np.int32), np.zeros(cells, np.int32)
        plans = [None] * count
        gc.disable()
        before = _statm(1)
        for i in range(count):
            plans[i] = _core.HostCSRPlan(cells, genes)
            plans[i].mark(ids, zeros)
        held = _statm(1) - before
        # Single pages of another protection than their neighbours take all
        # but a few of the map entries of the process. None of them is read.
        spare = int(Path("/proc/sys/vm/max_map_count").read_text()) - maps() - 8
        start = libc.mmap(None, (spare + 1) * page, 0, 0x4022, -1, 0)
        if start in (None, ctypes.c_void_p(-1).value):
            # A page an entry: a limit on the address space of the process
            # has no room for them.
            print("no room")
            sys.exit()
        for at in range(1, spare, 2):
            assert libc.mprotect(start + at * page, page, 1) == 0
        # The blocks of plans that live together lie side by side in one
        # mapping. One between two that stay cannot be unmapped without a
        # map entry more, which the process does not have.
        for i in (*range(0, count, 2), *range(1, count, 2)):
            plans[i] = None
        kept = _statm(1) - before
        assert held > 8 << 20 and kept < held // 4, (held, kept)
        print("returned")
        """
    )
    if told == "no room":
        pytest.skip("needs room in the address space for the map entries")
    assert told == "returned"


def test_host_plan_without_room_for_its_pages_is_short_of_memory():
    told = _child(
        """
        import resource

        # A page a cell: about 700 MB of pages.
        cells, genes = 2_000_000, 2048
        ids = np.arange(cells, dtype=np.int32)
        columns = ids % genes
        plan = _core.HostCSRPlan(cells, genes)
        mapped = _statm(0)
        # An address space with room for 128 MB more. One call of mark() asks
        # for the blocks of its pages and for nothing else.
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (mapped + (128 << 20), hard))
        try:
            plan.mark(ids, columns)
        except MemoryError:
            # Room again, to say so and to end.
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
            print("short of memory")
        else:
            print("marked")
        """
    )
    # A reader with smaller needs takes over only what is reported as short
    # of memory, and a block the system refused is no memory to write to.
    assert told == "short of memory"


def test_host_plan_of_many_pages_holds_its_buckets_beside_the_blocks():
    # In a process of its own: buckets written past the end of a block end it.
    told = _child(
        """
        # A page a cell: about 1 GB of pages. The map of more than 2,938,679
        # pages has 5,967,347 buckets, 48 MB of them: more than a block holds.
        cells, genes = 3_000_000, 2048
        ids = np.arange(cells, dtype=np.int32)
        columns = (7 * ids + 3) % genes
        plan = _core.HostCSRPlan(cells, genes)
        # A block at a time, as the batches of a call arrive.
        for start in range(0, cells, 500_000):
            plan.mark(ids[start : start + 500_000], columns[start : start + 500_000])
        assert plan.nnz() == cells
        indptr, indices = np.empty(cells + 1, np.int32), np.empty(cells, np.int32)
        plan.layout(indptr, indices)
        counts = np.zeros(cells, np.int32)
        plan.add(ids, columns, counts)
        # Every page is found again, with its one entry in its place.
        assert np.array_equal(indptr, np.arange(cells + 1))
        assert np.array_equal(indices, columns)
        assert counts.min() == counts.max() == 1
        print("listed")
        """
    )
    # The blocks grow up to a bound and the buckets of the map do not stop
    # there: they are mapped alone, where a block has no room for them.
    assert told == "listed"


def test_host_plan_of_a_page_maps_no_room_for_a_huge_page():
    one = np.zeros(1, np.int32)
    before = _statm(0)
    plans = []
    for _ in range(500):
        plan = _core.HostCSRPlan(10, 10)
        plan.mark(one, one)
        assert plan.nnz() == 1
        plans.append(plan)
    held = _statm(0) - before
    del plans, plan
    kept = _statm(0) - before
    # A call makes a plan, and a small matrix has few pages. A first block
    # that a huge page fits takes 2 MiB of the address space for each of them,
    # and as much memory where the system places the block for one.
    assert held < 500 * (256 << 10) and kept < 16 << 20


def test_host_plan_concurrent_add_after_nnz():
    cells, genes = 256, 2500
    rng = np.random.default_rng(11)
    rows = rng.integers(0, cells, 40_000, dtype=np.int32)
    cols = rng.integers(0, genes, 40_000, dtype=np.int32)
    plan = _core.HostCSRPlan(cells, genes)
    plan.mark(rows, cols)
    nnz = plan.nnz()
    indptr = np.empty(cells + 1, np.int32)
    indices = np.empty(nnz, np.int32)
    plan.layout(indptr, indices)

    parts = [
        (np.ascontiguousarray(rows[i::8]), np.ascontiguousarray(cols[i::8]))
        for i in range(8)
    ]
    locals_ = [np.zeros(nnz, np.int32) for _ in parts]
    barrier = threading.Barrier(len(parts), timeout=30)

    def worker(part, out):
        barrier.wait()
        plan.add(part[0], part[1], out)

    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        futures = [
            pool.submit(worker, part, out)
            for part, out in zip(parts, locals_, strict=True)
        ]
        for fut in futures:
            fut.result()
    counts = np.sum(locals_, axis=0, dtype=np.int32)

    expected = np.zeros(nnz, np.int32)
    plan.add(rows, cols, expected)
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize("indptr_dtype", [np.int32, np.int64])
def test_host_plan_mark_csr_and_add_csr_match_mark_and_add(indptr_dtype):
    cells, genes = 64, 3000
    rng = np.random.default_rng(17)
    batches = []
    for _ in range(4):
        sizes = rng.integers(0, 12, cells)
        sizes[[0, 13, cells - 1]] = 0
        indptr = np.cumsum([0, *sizes], dtype=indptr_dtype)
        row_cols = [
            np.sort(rng.choice(genes, int(s), replace=False)).astype(np.int32)
            for s in sizes
        ]
        indices = np.concatenate(row_cols) if int(indptr[-1]) else np.empty(0, np.int32)
        values = rng.integers(1, 7, int(indptr[-1]), dtype=np.int32)
        batches.append((indptr, indices, values))

    plan_csr = _core.HostCSRPlan(cells, genes)
    plan_coo = _core.HostCSRPlan(cells, genes)
    for indptr, indices, _ in batches:
        plan_csr.mark_csr(indptr, indices)
        row_ids = np.repeat(np.arange(cells, dtype=np.int32), np.diff(indptr))
        plan_coo.mark(row_ids, indices)

    nnz = plan_csr.nnz()
    assert nnz == plan_coo.nnz()
    ptr_csr, idx_csr = np.empty(cells + 1, np.int32), np.empty(nnz, np.int32)
    ptr_coo, idx_coo = np.empty(cells + 1, np.int32), np.empty(nnz, np.int32)
    plan_csr.layout(ptr_csr, idx_csr)
    plan_coo.layout(ptr_coo, idx_coo)
    np.testing.assert_array_equal(ptr_csr, ptr_coo)
    np.testing.assert_array_equal(idx_csr, idx_coo)

    data_csr = np.zeros(nnz, np.int32)
    data_coo = np.zeros(nnz, np.int32)
    for indptr, indices, values in batches:
        plan_csr.add_csr(indptr, indices, data_csr, values)
        row_ids = np.repeat(np.arange(cells, dtype=np.int32), np.diff(indptr))
        plan_coo.add(row_ids, indices, data_coo, values)
    np.testing.assert_array_equal(data_csr, data_coo)

    ones_csr = np.zeros(nnz, np.int32)
    ones_coo = np.zeros(nnz, np.int32)
    for indptr, indices, _ in batches:
        plan_csr.add_csr(indptr, indices, ones_csr)
        row_ids = np.repeat(np.arange(cells, dtype=np.int32), np.diff(indptr))
        plan_coo.add(row_ids, indices, ones_coo)
    np.testing.assert_array_equal(ones_csr, ones_coo)
