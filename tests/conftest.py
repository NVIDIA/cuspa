# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest


@pytest.fixture
def own_pool():
    """A CuPy memory pool of the test's own, of the memory the process uses."""
    cp = pytest.importorskip("cupy")
    # One call cannot mix arrays of unified memory with arrays of device
    # memory, so the pool allocates what the arrays made outside it have.
    managed = cp.empty(1, cp.int8).__dlpack_device__()[0] == 13  # kDLCUDAManaged
    return cp.cuda.MemoryPool(cp.cuda.malloc_managed if managed else None)
