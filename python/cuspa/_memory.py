# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import sys

import numpy as np


class _HostMemoryError(MemoryError):
    """Host allocation failure that retrying with smaller GPU batches cannot fix."""


@contextlib.contextmanager
def _host_memory():
    """Say that it is the host that has no room: no other step needs less."""
    try:
        yield
    except MemoryError as exc:
        raise _HostMemoryError(str(exc)) from exc


def _collect_host(chunks, dtype, tail=(), *, size=None, out=None):
    """Fill the output directly, growing a host buffer only for unknown row counts."""
    dtype = np.dtype(dtype)
    if out is None and size is not None:
        out = np.empty((size, *tail), dtype)
    if out is not None:
        shape = tuple(out.shape)
        if not shape or shape[1:] != tail or (size is not None and shape[0] != size):
            raise ValueError("out has the wrong shape")
        pos = 0
        for block in chunks:
            end = pos + len(block)
            if end > out.shape[0]:
                raise ValueError("out is too short for the points")
            out[pos:end] = block
            pos = end
        if pos != out.shape[0]:
            raise ValueError("out length differs from the number of points")
        return out

    buffer = bytearray()
    for block in chunks:
        arr = np.ascontiguousarray(block, dtype=dtype)
        if arr.ndim != 1 + len(tail) or arr.shape[1:] != tail:
            raise ValueError("chunk has the wrong shape")
        if len(arr):
            buffer.extend(memoryview(arr).cast("B"))
    return np.frombuffer(buffer, dtype=dtype).reshape(-1, *tail)


def _gpu_free_bytes(cp) -> int:
    """Estimate available GPU memory, accounting for an active CuPy memory pool."""
    free, _ = cp.cuda.runtime.memGetInfo()
    pool = getattr(cp.cuda.get_allocator(), "__self__", None)
    if isinstance(pool, (cp.cuda.MemoryPool, cp.cuda.MemoryAsyncPool)):
        free += pool.free_bytes()
        if limit := pool.get_limit():
            free = min(free, max(0, limit - pool.used_bytes()))
    return max(0, int(free))


def release_cached_blocks() -> None:
    """Return unused framework blocks before retrying a native scratch allocation.

    A framework that fails to is passed over. Any other error reaches the caller,
    such as the ``KeyboardInterrupt`` of a signal that arrives meanwhile.
    """
    if (cp := sys.modules.get("cupy")) is not None:
        default = cp.get_default_memory_pool()
        active = getattr(cp.cuda.get_allocator(), "__self__", None)
        pools = [default]
        if active is not default and hasattr(active, "free_all_blocks"):
            pools.insert(0, active)
        for pool in pools:
            with contextlib.suppress(cp.cuda.runtime.CUDARuntimeError):
                pool.free_all_blocks()
    if (torch := sys.modules.get("torch")) is not None and torch.cuda.is_initialized():
        with contextlib.suppress(RuntimeError):
            torch.cuda.empty_cache()
