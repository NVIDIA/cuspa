/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <limits>
#include <stdexcept>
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
                                 std::int32_t lut_len,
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
  std::int32_t id = -1;
  if (i >= segment_rows[lo] && i < segment_rows[lo + 1]) {
    auto const lut_beg = segment_luts[lo];
    auto const lut_end = segment_luts[lo + 1];
    auto const code    = codes[i];
    if (lut_beg >= 0 && lut_end >= lut_beg && lut_end <= lut_len && code >= 0 &&
        code < lut_end - lut_beg) {
      id = lut[lut_beg + code];
    }
  }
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
                          std::int32_t lut_len,
                          std::int32_t num_ids,
                          std::int32_t* out_ids,
                          std::uint8_t* seen,
                          cudaStream_t stream) {
  if (n == 0)
    return;
  map_codes_kernel<<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(
      codes, n, segment_rows, segment_luts, num_segments, lut, lut_len, num_ids, out_ids, seen);
  CS_CHECK(cudaGetLastError());
}

// --- Relabel CSR columns and restore the row order --------------------------
//
// Columns are renamed through `rank`, which need not preserve their order, and
// every row is sorted by its new columns. Rows are independent, so they are
// sorted in groups with a bounded number of entries using segmented radix sort
// over just the 32-bit remapped column keys.

template <typename I>
__global__ void csr_remap_validate_kernel(I const* indices,
                                          std::int32_t const* rank,
                                          std::int32_t rank_len,
                                          std::int32_t num_columns,
                                          std::int64_t base,
                                          std::int64_t n,
                                          std::uint32_t* keys,
                                          int* invalid) {
  auto const j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  auto const old_col = static_cast<std::int64_t>(indices[base + j]);
  if (old_col < 0 || old_col >= rank_len) {
    atomicOr(invalid, 1);
    keys[j] = 0;
    return;
  }
  auto const new_col = rank[old_col];
  if (new_col < 0 || new_col >= num_columns) {
    atomicOr(invalid, 2);
    keys[j] = 0;
    return;
  }
  keys[j] = static_cast<std::uint32_t>(new_col);
}

template <typename I>
__global__ void csr_rel_offsets_kernel(I const* indptr,
                                       std::int32_t row_begin,
                                       std::int32_t group_rows,
                                       std::int64_t base,
                                       std::int64_t n,
                                       std::int32_t* rel_offsets,
                                       int* invalid) {
  auto const r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r > group_rows)
    return;
  auto const off = static_cast<std::int64_t>(indptr[row_begin + r]);
  if (off < base || off > base + n) {
    atomicOr(invalid, 4);
    rel_offsets[r] = 0;
    return;
  }
  if (r < group_rows) {
    auto const next = static_cast<std::int64_t>(indptr[row_begin + r + 1]);
    if (next < off || next > base + n)
      atomicOr(invalid, 4);
  }
  rel_offsets[r] = static_cast<std::int32_t>(off - base);
}

template <typename I>
__global__ void csr_row_unpack_kernel(std::uint32_t const* keys,
                                      std::int32_t const* counts,
                                      std::int64_t n,
                                      I* indices,
                                      std::int32_t* data,
                                      bool copy_data) {
  auto const j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  indices[j] = static_cast<I>(keys[j]);
  if (copy_data)
    data[j] = counts[j];
}

// Entries sorted at once by default: the keys and scratch of one group stay
// under a few gigabytes.
constexpr std::int64_t CSR_SORT_ENTRIES = std::int64_t{1} << 26;

template <typename I>
void run_sort_csr_rows(I const* indptr,
                       I* indices,
                       std::int32_t* data,
                       std::int64_t nnz_total,
                       std::int32_t num_rows,
                       std::int32_t const* rank,
                       std::int32_t rank_len,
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
  auto const first_off = static_cast<std::int64_t>(ends[0]);
  auto const last_off  = static_cast<std::int64_t>(ends[1]);
  if (first_off < 0 || last_off < first_off || last_off > nnz_total)
    throw std::invalid_argument("CSR indptr out of range");

  auto const total_n = last_off - first_off;
  if (total_n <= group_entries && total_n <= std::numeric_limits<std::int32_t>::max()) {
    groups.push_back({0, num_rows, first_off, total_n});
  } else {
    std::vector<I> ptr(static_cast<std::size_t>(num_rows) + 1);
    CS_CHECK(cudaMemcpyAsync(
        ptr.data(), indptr, sizeof(I) * ptr.size(), cudaMemcpyDeviceToHost, stream));
    CS_CHECK(cudaStreamSynchronize(stream));
    for (std::int32_t r = 0; r < num_rows; ++r) {
      if (ptr[r] < 0 || ptr[r + 1] < ptr[r] || static_cast<std::int64_t>(ptr[r + 1]) > nnz_total)
        throw std::invalid_argument("CSR indptr must be non-decreasing and within indices");
    }
    auto const cap =
        std::min<std::int64_t>(group_entries, std::numeric_limits<std::int32_t>::max());
    // Group rows up to the entry limit; a longer row forms its own group.
    for (std::int32_t begin = 0; begin < num_rows;) {
      auto end        = begin + 1;
      auto const base = static_cast<std::int64_t>(ptr[begin]);
      while (end < num_rows && static_cast<std::int64_t>(ptr[end + 1]) - base <= cap)
        ++end;
      auto const n = static_cast<std::int64_t>(ptr[end]) - base;
      if (n > std::numeric_limits<std::int32_t>::max())
        throw std::overflow_error("CSR row exceeds int32 entry limit");
      groups.push_back({begin, end, base, n});
      begin = end;
    }
  }
  std::int64_t largest        = 0;
  std::int32_t max_group_rows = 0;
  for (auto const& group : groups) {
    largest        = group.n > largest ? group.n : largest;
    auto const gr  = group.end - group.begin;
    max_group_rows = gr > max_group_rows ? gr : max_group_rows;
  }
  if (largest < 1)
    return;

  auto const count = static_cast<std::size_t>(largest);
  DeviceBuffer<std::uint32_t> keys{count, stream};
  DeviceBuffer<std::uint32_t> keys_alt{count, stream};
  DeviceBuffer<std::int32_t> counts_alt{count, stream};
  DeviceBuffer<std::int32_t> rel_offsets{static_cast<std::size_t>(max_group_rows) + 1, stream};
  DeviceBuffer<int> d_invalid{1, stream};
  DeviceScratch scratch{stream};
  auto const column_bits = bits_to_hold(static_cast<std::uint64_t>(num_columns));

  for (auto const& [begin, end, base, n] : groups) {
    if (n == 0)
      continue;
    auto const group_rows = end - begin;
    CS_CHECK(cudaMemsetAsync(d_invalid.ptr, 0, sizeof(int), stream));
    csr_remap_validate_kernel<I><<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(
        indices, rank, rank_len, num_columns, base, n, keys.ptr, d_invalid.ptr);
    CS_CHECK(cudaGetLastError());

    csr_rel_offsets_kernel<I>
        <<<stage_grid(static_cast<std::int64_t>(group_rows) + 1), STAGE_BLOCK, 0, stream>>>(
            indptr, begin, group_rows, base, n, rel_offsets.ptr, d_invalid.ptr);
    CS_CHECK(cudaGetLastError());

    int invalid_host = 0;
    CS_CHECK(
        cudaMemcpyAsync(&invalid_host, d_invalid.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CS_CHECK(cudaStreamSynchronize(stream));
    if (invalid_host & 4)
      throw std::invalid_argument("CSR indptr must be non-decreasing and within indices");
    if (invalid_host & 1)
      throw std::invalid_argument("CSR indices out of bounds for rank");
    if (invalid_host & 2)
      throw std::invalid_argument("rank contains a value outside [0, num_columns)");

    // The counts sort in place: either buffer may hold the result.
    cub::DoubleBuffer<std::uint32_t> d_keys{keys.ptr, keys_alt.ptr};
    cub::DoubleBuffer<std::int32_t> d_counts{data + base, counts_alt.ptr};
    if (column_bits > 0) {
      std::size_t temp_bytes = 0;
      CS_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr,
                                                        temp_bytes,
                                                        d_keys,
                                                        d_counts,
                                                        static_cast<int>(n),
                                                        static_cast<int>(group_rows),
                                                        rel_offsets.ptr,
                                                        rel_offsets.ptr + 1,
                                                        0,
                                                        column_bits,
                                                        stream));
      scratch.resize(temp_bytes);
      CS_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(scratch.ptr,
                                                        temp_bytes,
                                                        d_keys,
                                                        d_counts,
                                                        static_cast<int>(n),
                                                        static_cast<int>(group_rows),
                                                        rel_offsets.ptr,
                                                        rel_offsets.ptr + 1,
                                                        0,
                                                        column_bits,
                                                        stream));
    }
    csr_row_unpack_kernel<I>
        <<<stage_grid(n), STAGE_BLOCK, 0, stream>>>(d_keys.Current(),
                                                    d_counts.Current(),
                                                    n,
                                                    indices + base,
                                                    data + base,
                                                    d_counts.Current() != data + base);
    CS_CHECK(cudaGetLastError());
  }
}

}  // namespace cuspa
