# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys

import numpy as np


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
            # A block can be a view of its source's buffer, and the source can
            # fail at the next: the error then keeps what this call holds.
            del block
        if pos != out.shape[0]:
            raise ValueError("out length differs from the number of points")
        return out

    buffer = bytearray()
    for block in chunks:
        if len(block):
            buffer.extend(memoryview(block).cast("B"))
        del block  # As above.
    return np.frombuffer(buffer, dtype=dtype).reshape(-1, *tail)


# The modules of this package, by the start of their names.
_OWN = __name__.partition(".")[0] + "."


class _Released:
    """Empty the calls of a read that failed inside the block, as its error leaves.

    An error holds the calls it has passed, with their variables, for as long
    as anyone holds the error: a handler that reads again before it is done, a
    log record, a future, the last error of an interactive session. The read
    is over when its error leaves the block. The calls of this package that
    the error has passed, and that have ended, give up their variables: the
    stage, its page-locked slots and the arrays on the device go with them,
    and a reader that one of them left waiting ends with what it had read
    ahead. The traceback keeps its lines. The errors it was raised from or
    during are passed likewise, down to the one that the caller was handling
    when the block began. That one is the caller's, with the calls it had
    passed and the errors behind it: a read that raises it once more empties
    the calls it has passed since. The calls of anyone else are left as they
    are, and so is a generator that waits for its next turn.
    """

    __slots__ = ("_handled", "_passed")

    def __enter__(self):
        handled = self._handled = sys.exception()
        self._passed = None if handled is None else handled.__traceback__

    def __exit__(self, kind, error, trace):
        handled, self._handled = self._handled, None
        passed, self._passed = self._passed, None
        if error is None:
            return
        import inspect

        paused = (
            inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
        )
        # Emptied, a generator that waits for its next turn ends before Python
        # 3.13, which refuses. There, one that waits has no call above it, and
        # one that has ended keeps the calls above it.
        ends = sys.version_info < (3, 13)
        seen, errors = set(), [error]
        while errors:
            raised = errors.pop()
            if raised is None or id(raised) in seen:
                continue
            seen.add(id(raised))
            trace = raised.__traceback__
            # An error takes the calls it passes in front of those it had.
            last = passed if raised is handled else None
            while trace is not None and trace is not last:
                frame = trace.tb_frame
                name = frame.f_globals.get("__name__")
                waits = ends and frame.f_back is None and frame.f_code.co_flags & paused
                if isinstance(name, str) and name.startswith(_OWN) and not waits:
                    try:
                        frame.clear()
                    except RuntimeError:
                        # A call that still runs, as the one of this block.
                        pass
                trace = trace.tb_next
            if raised is not handled:
                errors += [raised.__cause__, raised.__context__]


def release_cached_blocks() -> None:
    """Return unused framework blocks before retrying a native scratch allocation."""
    if (cp := sys.modules.get("cupy")) is not None:
        default = cp.get_default_memory_pool()
        active = getattr(cp.cuda.get_allocator(), "__self__", None)
        if active is not default and hasattr(active, "free_all_blocks"):
            active.free_all_blocks()
        default.free_all_blocks()
    if (torch := sys.modules.get("torch")) is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
