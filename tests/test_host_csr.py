# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import textwrap
import threading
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


def test_host_plan_has_no_size_until_it_is_sized():
    # A page a cell, so that sizing walks as many pages as the matrix has rows.
    cells, genes = 200_000, 2048
    ids = np.arange(cells, dtype=np.int32)
    nothing = np.empty(0, np.int32)
    for _ in range(3):
        plan = _core.HostCSRPlan(cells, genes)
        plan.mark(ids, ids % genes)
        plan.mark(ids, (7 * ids + 3) % genes)
        sizing = threading.Thread(target=plan.nnz)
        sizing.start()
        # nnz() runs without the GIL. The plan refuses marks from the moment
        # it has a size, and layout() and add() take buffers of that size from
        # then on: it has to be the whole one, not the sum so far. A sizing
        # that failed leaves no size, which the mark after it tells.
        with pytest.raises(RuntimeError, match="mark must precede"):
            while sizing.is_alive():
                plan.mark(nothing, nothing)
            plan.mark(nothing, nothing)
        told = plan.nnz()
        sizing.join()
        assert told == plan.nnz() == 2 * cells
    # Callers that arrive together wait for the one size.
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


def _resident():
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE")


def test_host_plan_returns_its_pages_when_it_ends():
    # A page a cell: about 200 MB of pages.
    cells, genes = 600_000, 2048
    ids = np.arange(cells, dtype=np.int32)
    sizes = []

    def fill():
        before = _resident()
        plan = _core.HostCSRPlan(cells, genes)
        plan.mark(ids, ids % genes)
        assert plan.nnz() == cells
        held = _resident() - before
        del plan
        sizes.append((held, _resident() - before))

    # The staged reader fills its plan on a thread of the call. The allocator
    # of the process would keep the freed pages for that thread, which never
    # asks again, so a few calls would hold the memory of as many matrices.
    for _ in range(3):
        thread = threading.Thread(target=fill)
        thread.start()
        thread.join()
    assert len(sizes) == 3
    for held, kept in sizes:
        assert held > 150 << 20 and kept < held // 4


def _mapped():
    pages = int(Path("/proc/self/statm").read_text().split()[0])
    return pages * os.sysconf("SC_PAGE_SIZE")


def test_host_plan_maps_little_beyond_its_pages():
    # A page a cell: about 310 MB of pages. Blocks that grew by half without
    # a bound would hold 290 MB when these pages ask for the next one, which
    # would be 145 MB.
    cells, genes = 900_000, 2048
    ids = np.arange(cells, dtype=np.int32)
    columns = ids % genes
    before = _mapped()
    plan = _core.HostCSRPlan(cells, genes)
    plan.mark(ids, columns)
    mapped = _mapped() - before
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
    assert _mapped() - before < 16 << 20


def test_host_plan_returns_its_pages_to_a_process_out_of_map_entries():
    limit = Path("/proc/sys/vm/max_map_count")
    if not limit.exists() or int(limit.read_text()) > 1 << 20:
        pytest.skip("needs a map table that a process can fill")
    # In a process of its own: the addresses of the blocks stay taken.
    script = textwrap.dedent(
        """
        import ctypes
        import gc
        import importlib.util
        import os
        import sys
        from pathlib import Path

        import numpy as np

        spec = importlib.util.spec_from_file_location(*sys.argv[1:])
        _core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_core)
        libc = ctypes.CDLL(None)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mmap.argtypes += 3 * [ctypes.c_int] + [ctypes.c_long]
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        page = os.sysconf("SC_PAGE_SIZE")

        def resident():
            return int(Path("/proc/self/statm").read_text().split()[1]) * page

        def maps():
            with open("/proc/self/maps") as lines:
                return sum(1 for _ in lines)

        # 64 pages a plan: each fills a part of its first block.
        cells, genes, count = 64, 2048, 512
        ids, zeros = np.arange(cells, dtype=np.int32), np.zeros(cells, np.int32)
        plans = [None] * count
        gc.disable()
        before = resident()
        for i in range(count):
            plans[i] = _core.HostCSRPlan(cells, genes)
            plans[i].mark(ids, zeros)
        held = resident() - before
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
        kept = resident() - before
        assert held > 8 << 20 and kept < held // 4, (held, kept)
        print("returned")
        """
    )
    # The child loads the file of the plan this process tests, and no package.
    module = sys.modules[_core.HostCSRPlan.__module__]
    done = subprocess.run(
        [sys.executable, "-c", script, module.__name__, module.__file__],
        capture_output=True,
        text=True,
        timeout=50,
    )
    if (done.returncode, done.stdout.strip()) == (0, "no room"):
        pytest.skip("needs room in the address space for the map entries")
    assert (done.returncode, done.stdout.strip()) == (0, "returned"), done.stderr


def test_host_plan_without_room_for_its_pages_is_short_of_memory():
    child = textwrap.dedent(
        """
        import importlib.util
        import resource
        import sys

        import numpy as np

        spec = importlib.util.spec_from_file_location(*sys.argv[1:])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # A page a cell: about 700 MB of pages.
        cells, genes = 2_000_000, 2048
        ids = np.arange(cells, dtype=np.int32)
        columns = ids % genes
        plan = module.HostCSRPlan(cells, genes)
        with open("/proc/self/statm") as statm:
            mapped = int(statm.read().split()[0]) * resource.getpagesize()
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
    # The child loads the file of the plan this process tests, and no package.
    module = sys.modules[_core.HostCSRPlan.__module__]
    done = subprocess.run(
        [sys.executable, "-c", child, module.__name__, module.__file__],
        capture_output=True,
        text=True,
        timeout=50,
    )
    # A reader with smaller needs takes over only what is reported as short
    # of memory, and a block the system refused is no memory to write to.
    assert (done.returncode, done.stdout.strip()) == (0, "short of memory"), done.stderr


def test_host_plan_of_many_pages_holds_its_buckets_beside_the_blocks():
    # In a process of its own: buckets written past the end of a block end it.
    child = textwrap.dedent(
        """
        import importlib.util
        import sys

        import numpy as np

        spec = importlib.util.spec_from_file_location(*sys.argv[1:])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # A page a cell: about 1 GB of pages. The map of more than 2,938,679
        # pages has 5,967,347 buckets, 48 MB of them: more than a block holds.
        cells, genes = 3_000_000, 2048
        ids = np.arange(cells, dtype=np.int32)
        columns = (7 * ids + 3) % genes
        plan = module.HostCSRPlan(cells, genes)
        # A block at a time, as the staged reader hands them over.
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
    # The child loads the file of the plan this process tests, and no package.
    module = sys.modules[_core.HostCSRPlan.__module__]
    done = subprocess.run(
        [sys.executable, "-c", child, module.__name__, module.__file__],
        capture_output=True,
        text=True,
        timeout=50,
    )
    # The blocks grow up to a bound and the buckets of the map do not stop
    # there: they are mapped alone, where a block has no room for them.
    assert (done.returncode, done.stdout.strip()) == (0, "listed"), done.stderr


def test_host_plan_of_a_page_maps_no_room_for_a_huge_page():
    one = np.zeros(1, np.int32)
    before = _mapped()
    plans = []
    for _ in range(500):
        plan = _core.HostCSRPlan(10, 10)
        plan.mark(one, one)
        assert plan.nnz() == 1
        plans.append(plan)
    held = _mapped() - before
    del plans, plan
    kept = _mapped() - before
    # A call makes a plan, and a small matrix has few pages. A first block
    # that a huge page fits takes 2 MiB of the address space for each of them,
    # and as much memory where the system places the block for one.
    assert held < 500 * (256 << 10) and kept < 16 << 20
