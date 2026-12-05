# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import _thread
import sys
import threading

import numpy as np
import pytest

from cuspa._memory import _collect_host, _Released, release_cached_blocks


def test_release_cached_blocks_preserves_live_allocations(monkeypatch):
    cp = pytest.importorskip("cupy")
    active = cp.cuda.MemoryPool()
    default = cp.cuda.MemoryPool()
    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: default)
    with cp.cuda.using_allocator(default.malloc):
        cached = cp.empty(512, cp.uint8)
        del cached
    with cp.cuda.using_allocator(active.malloc):
        live = cp.ones(128, cp.uint8)
        cached = cp.empty(1024, cp.uint8)
        del cached
        assert active.free_bytes() and default.free_bytes()
        release_cached_blocks()
        assert active.free_bytes() == default.free_bytes() == 0
        assert live.sum().item() == 128


def test_failed_reads_empty_the_calls_of_the_error_theirs_was_raised_from():
    def blocks():
        yield np.zeros(4, np.int32)
        raise OSError("a source that fails")

    def collect():
        failures = []
        for _ in range(2):
            try:
                return _collect_host(blocks(), np.int32, size=8)
            except OSError as error:
                failures.append(error)
        # No handler holds the first failure by now: the second is raised
        # from it, and during no other.
        raise failures[1] from failures[0]

    def variables(error):
        # Of each call that the error has passed, by the name of its function.
        found, trace = {}, error.__traceback__
        while trace is not None:
            found[trace.tb_frame.f_code.co_name] = sorted(trace.tb_frame.f_locals)
            trace = trace.tb_next
        return found

    with pytest.raises(OSError, match="a source that fails") as raised:
        with _Released():
            collect()
    first = raised.value.__cause__
    assert first is not None and raised.value.__context__ is None
    # The calls of this package have given up their variables, the output
    # among them: those that the first failure passed as those of the second.
    # The calls of anyone else have theirs.
    for error in (raised.value, first):
        assert variables(error)["_collect_host"] == []
        assert "failures" in variables(error)["collect"]


def test_failed_reads_empty_a_call_that_is_the_first_of_its_thread(monkeypatch):
    def blocks():
        yield np.zeros(4, np.int32)
        raise OSError("a source that fails")

    failures, ended = [], threading.Event()

    def unraised(failure):
        failures.append(failure.exc_value)
        ended.set()

    monkeypatch.setattr(sys, "unraisablehook", unraised)
    # No call is above the first call of a thread, as none is above a
    # generator that waits for its next turn.
    _thread.start_new_thread(_collect_host, (blocks(), np.int32), {"size": 8})
    assert ended.wait(timeout=60)
    monkeypatch.undo()
    error = failures.pop()
    first = error.__traceback__.tb_frame
    assert first.f_code.co_name == "_collect_host" and first.f_back is None
    assert "out" in first.f_locals
    with pytest.raises(OSError, match="a source that fails"):
        with _Released():
            raise error
    # The call has ended, and gives up its variables as any other.
    assert sorted(first.f_locals) == []
