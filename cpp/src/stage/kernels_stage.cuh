/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <vector>

#include "../common/cuda_utils.cuh"

namespace cuspa {

// --- Staged table columns → query inputs ------------------------------------
//
// A reader uploads the x, y and gene-code columns as it decoded them. These
// kernels turn them into the interleaved coordinates and global gene ids the
// query kernels take, so the host never touches a row twice.

constexpr int STAGE_BLOCK = 256;

inline unsigned stage_grid(std::int64_t n) {
  return static_cast<unsigned>((n + STAGE_BLOCK - 1) / STAGE_BLOCK);
}

template <typename TI, typename TO>
__global__ void pack_xy_kernel(TI const* x, TI const* y, std::int64_t n, TO* out_xy) {
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  out_xy[2 * i + 0] = static_cast<TO>(x[i]);
  out_xy[2 * i + 1] = static_cast<TO>(y[i]);
}

template <typename TI, typename TO>
void run_pack_xy(TI const* x, TI const* y, std::int64_t n, TO* out_xy, cudaStream_t stream) {
  if (n == 0)
    return;
  pack_xy_kernel<TI, TO><<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(x, y, n, out_xy);
  CS_CHECK(cudaGetLastError());
}

// Rows [segment_rows[s], segment_rows[s + 1]) hold codes into the lookup table
// lut[segment_luts[s], segment_luts[s + 1]): one segment per source dictionary.
// A null code, or one outside its table, maps to -1. Every id that occurs is
// flagged in `seen`; all writers store the same value, so the race is benign.
__global__ void map_codes_kernel(std::int32_t const* codes,
                                 std::int64_t n,
                                 std::int32_t const* segment_rows,
                                 std::int32_t const* segment_luts,
                                 std::int32_t num_segments,
                                 std::int32_t const* lut,
                                 std::int32_t num_ids,
                                 std::int32_t* out_ids,
                                 std::uint8_t* seen) {
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  // Largest s with segment_rows[s] <= i; an empty segment is never chosen.
  std::int32_t lo = 0, hi = num_segments;
  while (hi - lo > 1) {
    auto const mid = lo + (hi - lo) / 2;
    if (segment_rows[mid] <= i)
      lo = mid;
    else
      hi = mid;
  }
  auto const code = codes[i];
  std::int32_t id = -1;
  if (code >= 0 && code < segment_luts[lo + 1] - segment_luts[lo])
    id = lut[segment_luts[lo] + code];
  if (id >= 0 && id < num_ids)
    seen[id] = 1;
  else
    id = -1;
  out_ids[i] = id;
}

inline void run_map_codes(std::int32_t const* codes,
                          std::int64_t n,
                          std::int32_t const* segment_rows,
                          std::int32_t const* segment_luts,
                          std::int32_t num_segments,
                          std::int32_t const* lut,
                          std::int32_t num_ids,
                          std::int32_t* out_ids,
                          std::uint8_t* seen,
                          cudaStream_t stream) {
  if (n == 0)
    return;
  map_codes_kernel<<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(
      codes, n, segment_rows, segment_luts, num_segments, lut, num_ids, out_ids, seen);
  CS_CHECK(cudaGetLastError());
}

// --- Relabel CSR columns and restore the row order --------------------------
//
// Columns are renamed through `rank`, which need not preserve their order, and
// every row is sorted by its new columns. Rows are independent, so they are
// sorted in groups with a bounded number of entries: each entry gets the key
// (row within the group, new column), and one radix sort over just those bits
// orders the whole group.

template <typename I>
__global__ void csr_row_keys_kernel(I const* indptr,
                                    I const* indices,
                                    std::int32_t const* rank,
                                    std::int32_t row_begin,
                                    std::int32_t row_end,
                                    std::int64_t base,
                                    std::int64_t n,
                                    int column_bits,
                                    std::uint64_t* keys) {
  auto const j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  auto const i = base + j;
  // Largest row in [row_begin, row_end) with indptr[row] <= i.
  std::int32_t lo = row_begin, hi = row_end;
  while (hi - lo > 1) {
    auto const mid = lo + (hi - lo) / 2;
    if (static_cast<std::int64_t>(indptr[mid]) <= i)
      lo = mid;
    else
      hi = mid;
  }
  auto const column = static_cast<std::uint32_t>(rank[indices[i]]);
  keys[j]           = (static_cast<std::uint64_t>(lo - row_begin) << column_bits) | column;
}

template <typename I>
__global__ void csr_row_unpack_kernel(std::uint64_t const* keys,
                                      std::int32_t const* counts,
                                      std::int64_t n,
                                      std::uint64_t column_mask,
                                      I* indices,
                                      std::int32_t* data) {
  auto const j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  indices[j] = static_cast<I>(keys[j] & column_mask);
  data[j]    = counts[j];
}

// Entries sorted at once by default: the keys and scratch of one group stay
// under a few gigabytes.
constexpr std::int64_t CSR_SORT_ENTRIES = std::int64_t{1} << 26;

template <typename I>
void run_sort_csr_rows(I const* indptr,
                       I* indices,
                       std::int32_t* data,
                       std::int32_t num_rows,
                       std::int32_t const* rank,
                       std::int32_t num_columns,
                       std::int64_t group_entries,
                       cudaStream_t stream) {
  if (num_rows == 0)
    return;
  // Rows [begin, end) and their entries [base, base + n).
  struct Group {
    std::int32_t begin, end;
    std::int64_t base, n;
  };
  std::vector<Group> groups;
  // The two ends of indptr tell whether all rows are one group, which spares
  // reading the pointers of every row.
  I ends[2];
  CS_CHECK(cudaMemcpyAsync(&ends[0], indptr, sizeof(I), cudaMemcpyDeviceToHost, stream));
  CS_CHECK(cudaMemcpyAsync(&ends[1], indptr + num_rows, sizeof(I), cudaMemcpyDeviceToHost, stream));
  CS_CHECK(cudaStreamSynchronize(stream));
  if (static_cast<std::int64_t>(ends[1]) - ends[0] <= group_entries) {
    groups.push_back({0, num_rows, ends[0], static_cast<std::int64_t>(ends[1]) - ends[0]});
  } else {
    std::vector<I> ptr(static_cast<std::size_t>(num_rows) + 1);
    CS_CHECK(cudaMemcpyAsync(
        ptr.data(), indptr, sizeof(I) * ptr.size(), cudaMemcpyDeviceToHost, stream));
    CS_CHECK(cudaStreamSynchronize(stream));
    // Group rows up to the entry limit; a longer row forms its own group.
    for (std::int32_t begin = 0; begin < num_rows;) {
      auto end        = begin + 1;
      auto const base = static_cast<std::int64_t>(ptr[begin]);
      while (end < num_rows && static_cast<std::int64_t>(ptr[end + 1]) - base <= group_entries)
        ++end;
      groups.push_back({begin, end, base, static_cast<std::int64_t>(ptr[end]) - base});
      begin = end;
    }
  }
  std::int64_t largest = 0;
  for (auto const& group : groups)
    largest = group.n > largest ? group.n : largest;
  if (largest < 1)
    return;

  auto const count = static_cast<std::size_t>(largest);
  DeviceBuffer<std::uint64_t> keys{count, stream};
  DeviceBuffer<std::uint64_t> keys_alt{count, stream};
  DeviceBuffer<std::int32_t> counts_alt{count, stream};
  DeviceScratch scratch{stream};
  auto const column_bits = bits_to_hold(static_cast<std::uint64_t>(num_columns));
  auto const column_mask = (std::uint64_t{1} << column_bits) - 1;

  for (auto const& [begin, end, base, n] : groups) {
    if (n == 0)
      continue;
    csr_row_keys_kernel<I><<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(
        indptr, indices, rank, begin, end, base, n, column_bits, keys.ptr);
    CS_CHECK(cudaGetLastError());

    // The counts sort in place: either buffer may hold the result.
    cub::DoubleBuffer<std::uint64_t> d_keys{keys.ptr, keys_alt.ptr};
    cub::DoubleBuffer<std::int32_t> d_counts{data + base, counts_alt.ptr};
    auto const bits = column_bits + bits_to_hold(static_cast<std::uint64_t>(end - begin));
    if (bits > 0) {
      std::size_t temp_bytes = 0;
      CS_CHECK(cub::DeviceRadixSort::SortPairs(
          nullptr, temp_bytes, d_keys, d_counts, n, 0, bits, stream));
      scratch.resize(temp_bytes);
      CS_CHECK(cub::DeviceRadixSort::SortPairs(
          scratch.ptr, temp_bytes, d_keys, d_counts, n, 0, bits, stream));
    }
    csr_row_unpack_kernel<I><<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(
        d_keys.Current(), d_counts.Current(), n, column_mask, indices + base, data + base);
    CS_CHECK(cudaGetLastError());
  }
}

}  // namespace cuspa
