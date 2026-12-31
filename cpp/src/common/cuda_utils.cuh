/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>

namespace cuspa {

// --- small CUDA helpers -----------------------------------------------------

// Python sees std::bad_alloc as MemoryError, so callers can retry in smaller batches.
struct DeviceOutOfMemory : std::bad_alloc {
  char const* what() const noexcept override { return "CUDA error: out of memory"; }
};

#define CS_CHECK(expr)                                                                  \
  do {                                                                                  \
    auto _err = (expr);                                                                 \
    if (_err != cudaSuccess) {                                                          \
      (void)cudaGetLastError();                                                         \
      if (_err == cudaErrorMemoryAllocation)                                            \
        throw ::cuspa::DeviceOutOfMemory{};                                             \
      throw std::runtime_error(std::string{"CUDA error: "} + cudaGetErrorString(_err)); \
    }                                                                                   \
  } while (0)

void* allocate_scratch(std::size_t bytes, cudaStream_t stream);

// Smallest b with 2^b >= count, so the values [0, count) fit in b bits.
inline int bits_to_hold(std::uint64_t count) {
  int bits = 0;
  while (bits < 64 && (std::uint64_t{1} << bits) < count)
    ++bits;
  return bits;
}

struct DeviceScratch {
  void* ptr     = nullptr;
  std::size_t n = 0;
  cudaStream_t stream;

  explicit DeviceScratch(cudaStream_t s) : stream{s} {}
  ~DeviceScratch() {
    if (ptr)
      cudaFreeAsync(ptr, stream);
  }
  DeviceScratch(DeviceScratch const&)            = delete;
  DeviceScratch& operator=(DeviceScratch const&) = delete;

  void resize(std::size_t bytes) {
    if (bytes <= n)
      return;
    if (ptr) {
      CS_CHECK(cudaFreeAsync(ptr, stream));
      ptr = nullptr;
      n   = 0;
    }
    ptr = allocate_scratch(bytes, stream);
    n   = bytes;
  }
};

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  cudaStream_t stream;

  DeviceBuffer(std::size_t count, cudaStream_t s) : stream{s} {
    if (count)
      ptr = static_cast<T*>(allocate_scratch(sizeof(T) * count, stream));
  }
  ~DeviceBuffer() {
    if (ptr)
      cudaFreeAsync(ptr, stream);
  }
  DeviceBuffer(DeviceBuffer const&)            = delete;
  DeviceBuffer& operator=(DeviceBuffer const&) = delete;
};

}  // namespace cuspa
