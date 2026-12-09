/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <limits>
#include <stdexcept>

#include "../common/cuda_utils.cuh"

namespace cuspa {

// --- Aggregation: (cell_id, gene_id) pairs → sparse CSR counts -------------
//
// Strategy:
//   1. Pack each (cell_id, gene_id) into a KeyT (uint32 when key_bits <= 32,
//      else uint64), cell above gene, using only the bits both ranges need.
//      Invalid assignments (a negative or out-of-range id) get the key of cell
//      `num_cells`, one past the last row, so they sort to the end and drop
//      out of the RLE result.
//   2. CUB radix-sort the used key bits (ascending) into a DoubleBuffer →
//      groups identical (cell, gene) pairs. Narrow keys take fewer radix passes.
//   3. CUB run-length encode → unique keys in the alternate buffer + counts
//      directly into out_data. A trailing sentinel run (if any) is stripped on
//      the GPU so only one D2H sync is needed.
//   4. Unpack unique keys into out_indices (gene_ids).
//   5. Build indptr by lower_bound directly on unique_keys using
//      (cell << gene_bits). Runs in one kernel, num_cells+1 threads.

template <typename KeyT>
__global__ void build_pair_keys_kernel(std::int32_t const* cell_ids,
                                       std::int32_t const* gene_ids,
                                       std::int64_t N,
                                       std::int32_t num_cells,
                                       std::int32_t num_genes,
                                       int gene_bits,
                                       KeyT sentinel,
                                       KeyT* keys) {
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  auto const c        = cell_ids[i];
  auto const g_signed = gene_ids[i];
  auto const g        = static_cast<std::uint32_t>(g_signed);
  bool const bad_gene =
      (g_signed < 0) || (num_genes > 0 && g >= static_cast<std::uint32_t>(num_genes));
  if (c < 0 || c >= num_cells || bad_gene) {
    keys[i] = sentinel;
    return;
  }
  keys[i] = (static_cast<KeyT>(c) << gene_bits) | static_cast<KeyT>(g);
}

template <typename KeyT>
__global__ void strip_sentinel_run_kernel(KeyT const* unique_keys,
                                          KeyT sentinel,
                                          std::int64_t* num_runs) {
  auto const k = *num_runs;
  if (k > 0 && unique_keys[k - 1] == sentinel)
    *num_runs = k - 1;
}

template <typename KeyT>
__global__ void decode_unique_genes_kernel(KeyT const* unique_keys,
                                           std::int64_t K,
                                           KeyT gene_mask,
                                           std::int32_t* out_genes) {
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= K)
    return;
  out_genes[i] = static_cast<std::int32_t>(unique_keys[i] & gene_mask);
}

template <typename KeyT>
__global__ void lower_bound_indptr_kernel(KeyT const* unique_keys,
                                          std::int64_t K,
                                          std::int32_t num_cells,
                                          int gene_bits,
                                          std::int32_t* indptr /* size num_cells+1 */) {
  auto const c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c > num_cells)
    return;
  // Find first index into unique_keys where key >= (c << gene_bits).
  std::int64_t lo = 0, hi = K;
  KeyT const target = static_cast<KeyT>(c) << gene_bits;
  while (lo < hi) {
    auto const mid = lo + (hi - lo) / 2;
    if (unique_keys[mid] < target)
      lo = mid + 1;
    else
      hi = mid;
  }
  indptr[c] = static_cast<std::int32_t>(lo);
}

template <typename KeyT>
std::int64_t run_aggregate_to_cells_typed(std::int32_t const* cell_ids,
                                          std::int32_t const* gene_ids,
                                          std::int64_t N,
                                          std::int32_t num_cells,
                                          std::int32_t num_genes,
                                          int gene_bits,
                                          int key_bits,
                                          std::int32_t* out_indptr,  /* (num_cells+1,) */
                                          std::int32_t* out_indices, /* scratch sized N */
                                          std::int32_t* out_data,    /* scratch sized N */
                                          cudaStream_t stream) {
  constexpr int block  = 256;
  auto const sentinel  = static_cast<KeyT>(static_cast<std::uint64_t>(num_cells) << gene_bits);
  auto const gene_mask = static_cast<KeyT>((std::uint64_t{1} << gene_bits) - 1);

  DeviceScratch scratch{stream};
  DeviceBuffer<KeyT> d_keys_0{static_cast<std::size_t>(N), stream};
  DeviceBuffer<KeyT> d_keys_1{static_cast<std::size_t>(N), stream};
  DeviceBuffer<std::int64_t> d_num_runs_dev{1, stream};

  auto const grid = static_cast<unsigned>((N + block - 1) / block);
  build_pair_keys_kernel<KeyT><<<grid, block, 0, stream>>>(
      cell_ids, gene_ids, N, num_cells, num_genes, gene_bits, sentinel, d_keys_0.ptr);
  CS_CHECK(cudaGetLastError());

  // (cell_id, gene_id) packed in cell:high, gene:low, so the sort groups
  // genes within cells. Invalid entries (sentinel) land at the end.
  cub::DoubleBuffer<KeyT> d_keys{d_keys_0.ptr, d_keys_1.ptr};
  {
    std::size_t temp_bytes = 0;
    CS_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, d_keys, N, 0, key_bits, stream));
    scratch.resize(temp_bytes);
    CS_CHECK(
        cub::DeviceRadixSort::SortKeys(scratch.ptr, temp_bytes, d_keys, N, 0, key_bits, stream));
  }

  // RLE unique keys into the alternate key buffer and counts directly into out_data.
  KeyT* const unique_keys = d_keys.Alternate();
  {
    std::size_t temp_bytes = 0;
    CS_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr,
                                                temp_bytes,
                                                d_keys.Current(),
                                                unique_keys,
                                                out_data,
                                                d_num_runs_dev.ptr,
                                                N,
                                                stream));
    scratch.resize(temp_bytes);
    CS_CHECK(cub::DeviceRunLengthEncode::Encode(scratch.ptr,
                                                temp_bytes,
                                                d_keys.Current(),
                                                unique_keys,
                                                out_data,
                                                d_num_runs_dev.ptr,
                                                N,
                                                stream));
  }

  // Strip the trailing sentinel run on GPU so only a single D2H sync is needed.
  strip_sentinel_run_kernel<KeyT><<<1, 1, 0, stream>>>(unique_keys, sentinel, d_num_runs_dev.ptr);
  CS_CHECK(cudaGetLastError());

  std::int64_t K = 0;
  CS_CHECK(cudaMemcpyAsync(
      &K, d_num_runs_dev.ptr, sizeof(std::int64_t), cudaMemcpyDeviceToHost, stream));
  CS_CHECK(cudaStreamSynchronize(stream));

  if (K == 0) {
    CS_CHECK(cudaMemsetAsync(
        out_indptr, 0, sizeof(std::int32_t) * (static_cast<std::size_t>(num_cells) + 1), stream));
  } else {
    auto const dg = static_cast<unsigned>((K + block - 1) / block);
    decode_unique_genes_kernel<KeyT>
        <<<dg, block, 0, stream>>>(unique_keys, K, gene_mask, out_indices);
    CS_CHECK(cudaGetLastError());

    auto const ig =
        static_cast<unsigned>((static_cast<std::int64_t>(num_cells) + 1 + block - 1) / block);
    lower_bound_indptr_kernel<KeyT>
        <<<ig, block, 0, stream>>>(unique_keys, K, num_cells, gene_bits, out_indptr);
    CS_CHECK(cudaGetLastError());
  }

  return K;
}

// `num_genes` bounds the gene ids; 0 means any non-negative int32.
std::int64_t run_aggregate_to_cells(std::int32_t const* cell_ids,
                                    std::int32_t const* gene_ids,
                                    std::int64_t N,
                                    std::int32_t num_cells,
                                    std::int32_t num_genes,
                                    std::int32_t* out_indptr,  /* (num_cells+1,) */
                                    std::int32_t* out_indices, /* scratch sized N */
                                    std::int32_t* out_data,    /* scratch sized N */
                                    cudaStream_t stream) {
  if (N == 0 || num_cells == 0) {
    CS_CHECK(cudaMemsetAsync(
        out_indptr, 0, sizeof(std::int32_t) * (static_cast<std::size_t>(num_cells) + 1), stream));
    return 0;
  }

  auto const gene_bits = num_genes > 0 ? bits_to_hold(static_cast<std::uint64_t>(num_genes)) : 31;
  // Cells run to num_cells inclusive: the last value marks invalid pairs.
  auto const key_bits   = gene_bits + bits_to_hold(static_cast<std::uint64_t>(num_cells) + 1);
  auto const sentinel64 = static_cast<std::uint64_t>(num_cells) << gene_bits;

  if (key_bits <= 32 && sentinel64 <= std::numeric_limits<std::uint32_t>::max()) {
    return run_aggregate_to_cells_typed<std::uint32_t>(cell_ids,
                                                       gene_ids,
                                                       N,
                                                       num_cells,
                                                       num_genes,
                                                       gene_bits,
                                                       key_bits,
                                                       out_indptr,
                                                       out_indices,
                                                       out_data,
                                                       stream);
  }
  return run_aggregate_to_cells_typed<std::uint64_t>(cell_ids,
                                                     gene_ids,
                                                     N,
                                                     num_cells,
                                                     num_genes,
                                                     gene_bits,
                                                     key_bits,
                                                     out_indptr,
                                                     out_indices,
                                                     out_data,
                                                     stream);
}

// --- Batch merge: accumulated CSR + batch CSR → their exact sum --------------
//
// A (the accumulator) and B (one batch) have the same shape, sorted genes
// within each row, and no duplicates. Every output entry's position is computed
// directly, so the result is written in canonical order with one thread per
// input entry and no concatenate-then-sort buffer.
//
// B is always int32 because a batch has at most 2^31-1 points. A and the output
// use IA and IO for indptr and indices: int32 while the non-zeros fit, int64
// once they do not. The caller picks IO from the exact count of step 2, so the
// combinations are (int32, int32), (int32, int64), and (int64, int64).
//
//   1. For each B entry, flag whether its (row, gene) is new, i.e. absent from
//      A. The row comes from a binary search on b_indptr, and the gene from a
//      binary search in A's row. Flags are packed one bit per entry into
//      32-bit words, with a per-word popcount alongside.
//   2. Exclusive-scan the per-word popcounts. rank(j), the number of new B
//      entries before j, is then one scanned count plus one popcount. This
//      costs 8 bytes per 32 B entries instead of a 4-byte prefix per entry.
//      The output has nA + rank(nB) non-zeros.
//   3. out_indptr[r] = a_indptr[r] + rank(b_indptr[r]).
//   4. Each A entry lands after the A entries before it in its row and the new
//      B entries with a smaller gene; a matching B count is added to it.
//   5. Each new B entry lands after the A entries with a smaller gene and the
//      new B entries before it in its row.
//
// Counts are summed as uint32: both inputs are at most 2^31-1, so a sum never
// wraps, and a sum above 2^31-1 sets an overflow flag instead of being cast.

constexpr int CSR_MERGE_BLOCK = 256;  // a multiple of 32, so warps cover whole flag words

struct NewEntryRank {
  std::uint32_t const* words;  // bit j % 32 of words[j / 32] is set if B entry j is new
  std::int32_t const* counts;  // exclusive scan of popcount(words), plus the total

  __device__ std::int32_t operator()(std::int64_t j) const {
    auto const w   = j >> 5;
    auto const bit = static_cast<unsigned>(j & 31);
    // A whole-word boundary (including j == nB) needs no word lookup.
    if (bit == 0)
      return counts[w];
    return counts[w] + __popc(words[w] & ((1u << bit) - 1u));
  }

  __device__ bool is_new(std::int64_t j) const { return (words[j >> 5] >> (j & 31)) & 1u; }
};

// Largest r with indptr[r] <= j, i.e. the row that holds entry j.
template <typename I>
__device__ inline std::int32_t csr_row_of(I const* indptr, std::int32_t num_rows, std::int64_t j) {
  std::int64_t lo = 0, hi = static_cast<std::int64_t>(num_rows) + 1;
  while (lo < hi) {
    auto const mid = lo + (hi - lo) / 2;
    if (static_cast<std::int64_t>(indptr[mid]) <= j)
      lo = mid + 1;
    else
      hi = mid;
  }
  return static_cast<std::int32_t>(lo - 1);
}

// First index in [begin, end) whose gene is >= g.
template <typename I>
__device__ inline std::int64_t csr_lower_bound(I const* indices,
                                               std::int64_t begin,
                                               std::int64_t end,
                                               std::int32_t g) {
  while (begin < end) {
    auto const mid = begin + (end - begin) / 2;
    if (static_cast<std::int32_t>(indices[mid]) < g)
      begin = mid + 1;
    else
      end = mid;
  }
  return begin;
}

template <typename IA>
__global__ void csr_merge_flag_new_kernel(IA const* a_indptr,
                                          IA const* a_indices,
                                          std::int32_t const* b_indptr,
                                          std::int32_t const* b_indices,
                                          std::int32_t num_rows,
                                          std::int64_t nB,
                                          std::uint32_t* words,
                                          std::int32_t* counts) {
  auto const j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool is_new  = false;
  if (j < nB) {
    auto const r     = csr_row_of(b_indptr, num_rows, j);
    auto const g     = b_indices[j];
    auto const a_end = static_cast<std::int64_t>(a_indptr[r + 1]);
    auto const pos   = csr_lower_bound(a_indices, a_indptr[r], a_end, g);
    is_new           = !(pos < a_end && static_cast<std::int32_t>(a_indices[pos]) == g);
  }
  // Every lane reaches the ballot; lane 0 of each warp owns word j / 32.
  auto const word = __ballot_sync(0xFFFFFFFFu, is_new);
  if ((threadIdx.x & 31) == 0 && j < nB) {
    words[j >> 5]  = word;
    counts[j >> 5] = __popc(word);
  }
}

template <typename IA, typename IO>
__global__ void csr_merge_indptr_kernel(IA const* a_indptr,
                                        std::int32_t const* b_indptr,
                                        NewEntryRank rank,
                                        std::int32_t num_rows,
                                        IO* out_indptr) {
  auto const r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r > num_rows)
    return;
  out_indptr[r] = static_cast<IO>(static_cast<std::int64_t>(a_indptr[r]) + rank(b_indptr[r]));
}

template <typename IA, typename IO>
__global__ void csr_merge_scatter_a_kernel(IA const* a_indptr,
                                           IA const* a_indices,
                                           std::int32_t const* a_data,
                                           std::int32_t const* b_indptr,
                                           std::int32_t const* b_indices,
                                           std::int32_t const* b_data,
                                           NewEntryRank rank,
                                           IO const* out_indptr,
                                           std::int32_t num_rows,
                                           std::int64_t nA,
                                           IO* out_indices,
                                           std::int32_t* out_data,
                                           int* overflow) {
  auto const i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nA)
    return;
  auto const r       = csr_row_of(a_indptr, num_rows, i);
  auto const g       = static_cast<std::int32_t>(a_indices[i]);
  auto const b_start = b_indptr[r];
  auto const b_end   = b_indptr[r + 1];
  auto const pos     = csr_lower_bound(b_indices, b_start, b_end, g);
  auto count         = static_cast<std::uint32_t>(a_data[i]);
  if (pos < b_end && b_indices[pos] == g)
    count += static_cast<std::uint32_t>(b_data[pos]);
  if (count > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
    atomicOr(overflow, 1);
  auto const out =
      static_cast<std::int64_t>(out_indptr[r]) + (i - a_indptr[r]) + (rank(pos) - rank(b_start));
  out_indices[out] = static_cast<IO>(g);
  out_data[out]    = static_cast<std::int32_t>(count);
}

template <typename IA, typename IO>
__global__ void csr_merge_scatter_b_kernel(IA const* a_indptr,
                                           IA const* a_indices,
                                           std::int32_t const* b_indptr,
                                           std::int32_t const* b_indices,
                                           std::int32_t const* b_data,
                                           NewEntryRank rank,
                                           IO const* out_indptr,
                                           std::int32_t num_rows,
                                           std::int64_t nB,
                                           IO* out_indices,
                                           std::int32_t* out_data) {
  auto const j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= nB || !rank.is_new(j))
    return;
  auto const r       = csr_row_of(b_indptr, num_rows, j);
  auto const g       = b_indices[j];
  auto const a_start = static_cast<std::int64_t>(a_indptr[r]);
  auto const pos     = csr_lower_bound(a_indices, a_start, a_indptr[r + 1], g);
  auto const out =
      static_cast<std::int64_t>(out_indptr[r]) + (pos - a_start) + (rank(j) - rank(b_indptr[r]));
  out_indices[out] = static_cast<IO>(g);
  out_data[out]    = b_data[j];
}

// Words and counts for nB entries, packed into one int32 scratch buffer.
inline std::int64_t csr_merge_num_words(std::int64_t nB) {
  return (nB + 31) / 32;
}
inline std::int64_t csr_merge_scratch_size(std::int64_t nB) {
  return 2 * csr_merge_num_words(nB) + 1;
}
inline NewEntryRank csr_merge_rank(std::int32_t const* scratch, std::int64_t nB) {
  return NewEntryRank{reinterpret_cast<std::uint32_t const*>(scratch),
                      scratch + csr_merge_num_words(nB)};
}

inline unsigned csr_merge_grid(std::int64_t n) {
  return static_cast<unsigned>((n + CSR_MERGE_BLOCK - 1) / CSR_MERGE_BLOCK);
}

// Steps 1--2. Returns the exact number of non-zeros in A + B.
template <typename IA>
std::int64_t run_csr_merge_count(IA const* a_indptr,
                                 IA const* a_indices,
                                 std::int64_t nA,
                                 std::int32_t const* b_indptr,
                                 std::int32_t const* b_indices,
                                 std::int64_t nB,
                                 std::int32_t num_rows,
                                 std::int32_t* rank_scratch, /* csr_merge_scratch_size(nB) */
                                 cudaStream_t stream) {
  auto const num_words = csr_merge_num_words(nB);
  auto* words          = reinterpret_cast<std::uint32_t*>(rank_scratch);
  auto* counts         = rank_scratch + num_words;
  // Zero the trailing count, which becomes the total after the scan.
  CS_CHECK(cudaMemsetAsync(counts, 0, sizeof(std::int32_t) * (num_words + 1), stream));
  if (nB > 0) {
    csr_merge_flag_new_kernel<<<csr_merge_grid(nB), CSR_MERGE_BLOCK, 0, stream>>>(
        a_indptr, a_indices, b_indptr, b_indices, num_rows, nB, words, counts);
    CS_CHECK(cudaGetLastError());

    DeviceScratch scratch{stream};
    std::size_t temp_bytes = 0;
    CS_CHECK(
        cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, counts, counts, num_words + 1, stream));
    scratch.resize(temp_bytes);
    CS_CHECK(cub::DeviceScan::ExclusiveSum(
        scratch.ptr, temp_bytes, counts, counts, num_words + 1, stream));
  }

  std::int32_t num_new = 0;
  CS_CHECK(cudaMemcpyAsync(
      &num_new, counts + num_words, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
  CS_CHECK(cudaStreamSynchronize(stream));
  return nA + num_new;
}

// Steps 3--5. Throws std::overflow_error if any summed count exceeds 2^31-1.
template <typename IA, typename IO>
void run_csr_merge_fill(IA const* a_indptr,
                        IA const* a_indices,
                        std::int32_t const* a_data,
                        std::int64_t nA,
                        std::int32_t const* b_indptr,
                        std::int32_t const* b_indices,
                        std::int32_t const* b_data,
                        std::int64_t nB,
                        std::int32_t num_rows,
                        std::int32_t const* rank_scratch,
                        IO* out_indptr,
                        IO* out_indices,
                        std::int32_t* out_data,
                        cudaStream_t stream) {
  constexpr int block = CSR_MERGE_BLOCK;
  auto const rank     = csr_merge_rank(rank_scratch, nB);
  csr_merge_indptr_kernel<<<csr_merge_grid(static_cast<std::int64_t>(num_rows) + 1),
                            block,
                            0,
                            stream>>>(a_indptr, b_indptr, rank, num_rows, out_indptr);
  CS_CHECK(cudaGetLastError());

  DeviceBuffer<int> d_overflow{1, stream};
  CS_CHECK(cudaMemsetAsync(d_overflow.ptr, 0, sizeof(int), stream));
  if (nA > 0) {
    csr_merge_scatter_a_kernel<<<csr_merge_grid(nA), block, 0, stream>>>(a_indptr,
                                                                         a_indices,
                                                                         a_data,
                                                                         b_indptr,
                                                                         b_indices,
                                                                         b_data,
                                                                         rank,
                                                                         out_indptr,
                                                                         num_rows,
                                                                         nA,
                                                                         out_indices,
                                                                         out_data,
                                                                         d_overflow.ptr);
    CS_CHECK(cudaGetLastError());
  }
  if (nB > 0) {
    csr_merge_scatter_b_kernel<<<csr_merge_grid(nB), block, 0, stream>>>(a_indptr,
                                                                         a_indices,
                                                                         b_indptr,
                                                                         b_indices,
                                                                         b_data,
                                                                         rank,
                                                                         out_indptr,
                                                                         num_rows,
                                                                         nB,
                                                                         out_indices,
                                                                         out_data);
    CS_CHECK(cudaGetLastError());
  }

  int overflow_host = 0;
  CS_CHECK(
      cudaMemcpyAsync(&overflow_host, d_overflow.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CS_CHECK(cudaStreamSynchronize(stream));
  if (overflow_host) {
    throw std::overflow_error(
        "aggregate_to_cells: a (cell, gene) count exceeds the int32 limit of 2^31-1");
  }
}

}  // namespace cuspa
