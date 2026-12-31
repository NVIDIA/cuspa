/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <cub/device/device_scan.cuh>

#include "../common/cuda_utils.cuh"
#include "../common/geometry.cuh"

namespace cuspa {

constexpr int QUERY_BLOCK = 256;

// --- Point accessors (AoS (N, 2) and SoA (x, y)) ----------------------------

template <typename T>
struct AoSPoints {
  T const* xy;
  __device__ __forceinline__ T x(std::int64_t i) const { return xy[2 * i + 0]; }
  __device__ __forceinline__ T y(std::int64_t i) const { return xy[2 * i + 1]; }
};

template <typename SrcT, typename DstT>
struct SoAPoints {
  SrcT const* xs;
  SrcT const* ys;
  __device__ __forceinline__ DstT x(std::int64_t i) const { return static_cast<DstT>(xs[i]); }
  __device__ __forceinline__ DstT y(std::int64_t i) const { return static_cast<DstT>(ys[i]); }
};

// --- Query kernel: point → cell_id assignment -------------------------------

template <typename T, typename PointAccessor>
__global__ void assign_points_kernel(PointAccessor points,
                                     std::int64_t num_points,
                                     T origin_x,
                                     T origin_y,
                                     T inv_cell_x,
                                     T inv_cell_y,
                                     std::int32_t nx,
                                     std::int32_t ny,
                                     std::int32_t const* grid_offsets,
                                     std::int32_t const* poly_ids,
                                     T const* poly_aabbs,
                                     std::int32_t const* part_offsets,
                                     std::int32_t const* ring_offsets,
                                     T const* poly_xy,
                                     int edge_inclusive,
                                     std::int32_t* out_cell_id) {
  auto const tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_points)
    return;

  T const px = points.x(tid);
  T const py = points.y(tid);

  T const grid_x = (px - origin_x) * inv_cell_x;
  T const grid_y = (py - origin_y) * inv_cell_y;
  if (!(grid_x >= T{0} && grid_x < static_cast<T>(nx) && grid_y >= T{0} &&
        grid_y < static_cast<T>(ny))) {
    out_cell_id[tid] = -1;
    return;
  }
  int const gx = static_cast<int>(grid_x);
  int const gy = static_cast<int>(grid_y);

  std::int32_t const cell_idx = gy * nx + gx;
  std::int32_t const beg      = grid_offsets[cell_idx];
  std::int32_t const end      = grid_offsets[cell_idx + 1];

  for (std::int32_t i = beg; i < end; ++i) {
    std::int64_t const p = poly_ids[i];

    if (outside_aabb<T>(poly_aabbs + 4 * p, px, py))
      continue;

    std::int32_t const rb = part_offsets[p];
    std::int32_t const re = part_offsets[p + 1];
    if (is_point_in_polygon<T>(px, py, ring_offsets, rb, re - rb, poly_xy, edge_inclusive)) {
      out_cell_id[tid] = p;
      return;
    }
  }
  out_cell_id[tid] = -1;
}

// --- Overlap-pairs kernels: many-to-many (transcript, polygon) hits ---------
//
// Two passes using the same grid index:
//   pass 1: count hits per point  → offsets[1:]
//                                 → in-place inclusive scan → offsets[N+1], K = offsets[N]
//   pass 2: emit (point, polygon) pairs at offsets[tid]+slot into pairs[K,2]
//
// Pass 1 can also record which of a point's first 64 candidate polygons hit,
// one bit each in masks[N]. Pass 2 then reads those hits back and only tests
// the candidates beyond the 64th.

constexpr std::int32_t MASK_CANDIDATES = 64;

template <typename T, typename PointAccessor>
__global__ void overlap_count_kernel(PointAccessor points,
                                     std::int64_t num_points,
                                     T origin_x,
                                     T origin_y,
                                     T inv_cell_x,
                                     T inv_cell_y,
                                     std::int32_t nx,
                                     std::int32_t ny,
                                     std::int32_t const* grid_offsets,
                                     std::int32_t const* poly_ids,
                                     T const* poly_aabbs,
                                     std::int32_t const* part_offsets,
                                     std::int32_t const* ring_offsets,
                                     T const* poly_xy,
                                     int edge_inclusive,
                                     std::int64_t* out_counts,
                                     std::uint64_t* out_masks /* [N] or null */,
                                     std::int32_t* out_labels /* [N] or null */) {
  auto const tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_points)
    return;

  T const px = points.x(tid);
  T const py = points.y(tid);

  T const grid_x = (px - origin_x) * inv_cell_x;
  T const grid_y = (py - origin_y) * inv_cell_y;
  if (!(grid_x >= T{0} && grid_x < static_cast<T>(nx) && grid_y >= T{0} &&
        grid_y < static_cast<T>(ny))) {
    out_counts[tid] = 0;
    if (out_masks)
      out_masks[tid] = 0;
    if (out_labels)
      out_labels[tid] = -1;
    return;
  }
  int const gx = static_cast<int>(grid_x);
  int const gy = static_cast<int>(grid_y);

  std::int32_t const cell_idx = gy * nx + gx;
  std::int32_t const beg      = grid_offsets[cell_idx];
  std::int32_t const end      = grid_offsets[cell_idx + 1];

  std::int32_t n_hits = 0;
  std::int32_t first  = -1;
  std::uint64_t mask  = 0;
  for (std::int32_t i = beg; i < end; ++i) {
    std::int64_t const p = poly_ids[i];
    if (outside_aabb<T>(poly_aabbs + 4 * p, px, py))
      continue;

    std::int32_t const rb = part_offsets[p];
    std::int32_t const re = part_offsets[p + 1];
    if (is_point_in_polygon<T>(px, py, ring_offsets, rb, re - rb, poly_xy, edge_inclusive)) {
      if (n_hits == 0)
        first = p;
      ++n_hits;
      if (i - beg < MASK_CANDIDATES)
        mask |= std::uint64_t{1} << (i - beg);
    }
  }
  out_counts[tid] = n_hits;
  if (out_masks)
    out_masks[tid] = mask;
  if (out_labels)
    out_labels[tid] = first;
}

// `P` is the pair type: int32, or int64 with `point_base` added to each point
// index so a batch can write its rows of a larger result.
template <typename T, typename P, typename PointAccessor>
__global__ void overlap_emit_kernel(PointAccessor points,
                                    std::int64_t num_points,
                                    T origin_x,
                                    T origin_y,
                                    T inv_cell_x,
                                    T inv_cell_y,
                                    std::int32_t nx,
                                    std::int32_t ny,
                                    std::int32_t const* grid_offsets,
                                    std::int32_t const* poly_ids,
                                    T const* poly_aabbs,
                                    std::int32_t const* part_offsets,
                                    std::int32_t const* ring_offsets,
                                    T const* poly_xy,
                                    int edge_inclusive,
                                    std::int64_t const* offsets /* [N+1] */,
                                    std::uint64_t const* masks /* [N] or null */,
                                    std::int64_t pair_start,
                                    std::int64_t pair_count,
                                    std::int64_t point_base,
                                    P* pairs /* [K, 2] flattened */) {
  auto const tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  // A point without hits, or whose pairs lie outside this page, writes nothing.
  if (tid >= num_points || offsets[tid + 1] == offsets[tid] || offsets[tid + 1] <= pair_start ||
      offsets[tid] - pair_start >= pair_count)
    return;

  T const px = points.x(tid);
  T const py = points.y(tid);

  T const grid_x = (px - origin_x) * inv_cell_x;
  T const grid_y = (py - origin_y) * inv_cell_y;
  if (!(grid_x >= T{0} && grid_x < static_cast<T>(nx) && grid_y >= T{0} &&
        grid_y < static_cast<T>(ny)))
    return;
  int const gx = static_cast<int>(grid_x);
  int const gy = static_cast<int>(grid_y);

  std::int32_t const cell_idx = gy * nx + gx;
  std::int32_t const beg      = grid_offsets[cell_idx];
  std::int32_t const end      = grid_offsets[cell_idx + 1];

  std::int64_t slot = offsets[tid] - pair_start;
  std::int32_t i    = beg;

  if (masks) {
    // Set bits are candidates in cell order, the order of the tested ones.
    for (auto bits = masks[tid]; bits; bits &= bits - 1) {
      std::int64_t const p = poly_ids[beg + __ffsll(static_cast<long long>(bits)) - 1];
      if (slot >= 0) {
        pairs[2 * slot + 0] = static_cast<P>(point_base + tid);
        pairs[2 * slot + 1] = static_cast<P>(p);
      }
      if (++slot == pair_count)
        return;
    }
    i = end - beg > MASK_CANDIDATES ? beg + MASK_CANDIDATES : end;
  }

  for (; i < end; ++i) {
    std::int64_t const p = poly_ids[i];
    if (outside_aabb<T>(poly_aabbs + 4 * p, px, py))
      continue;

    std::int32_t const rb = part_offsets[p];
    std::int32_t const re = part_offsets[p + 1];
    if (is_point_in_polygon<T>(px, py, ring_offsets, rb, re - rb, poly_xy, edge_inclusive)) {
      if (slot >= 0) {
        pairs[2 * slot + 0] = static_cast<P>(point_base + tid);
        pairs[2 * slot + 1] = static_cast<P>(p);
      }
      if (++slot == pair_count)
        return;
    }
  }
}

template <typename T, typename PointAccessor>
void run_assign_points(PointAccessor points,
                       std::int64_t num_points,
                       T origin_x,
                       T origin_y,
                       T inv_cell_x,
                       T inv_cell_y,
                       std::int32_t nx,
                       std::int32_t ny,
                       std::int32_t const* grid_offsets,
                       std::int32_t const* poly_ids,
                       T const* poly_aabbs,
                       std::int32_t const* part_offsets,
                       std::int32_t const* ring_offsets,
                       T const* poly_xy,
                       int edge_inclusive,
                       std::int32_t* out_cell_id,
                       cudaStream_t stream) {
  if (num_points == 0)
    return;
  auto const grid = static_cast<unsigned>((num_points + QUERY_BLOCK - 1) / QUERY_BLOCK);
  assign_points_kernel<T, PointAccessor><<<grid, QUERY_BLOCK, 0, stream>>>(points,
                                                                           num_points,
                                                                           origin_x,
                                                                           origin_y,
                                                                           inv_cell_x,
                                                                           inv_cell_y,
                                                                           nx,
                                                                           ny,
                                                                           grid_offsets,
                                                                           poly_ids,
                                                                           poly_aabbs,
                                                                           part_offsets,
                                                                           ring_offsets,
                                                                           poly_xy,
                                                                           edge_inclusive,
                                                                           out_cell_id);
  CS_CHECK(cudaGetLastError());
}

// Counts-and-scans: writes N counts into offsets[1:], then scans in place (offsets[N] = K).
// Returns K to the host.
template <typename T, typename PointAccessor>
std::int64_t run_overlap_count_and_scan(PointAccessor points,
                                        std::int64_t num_points,
                                        T origin_x,
                                        T origin_y,
                                        T inv_cell_x,
                                        T inv_cell_y,
                                        std::int32_t nx,
                                        std::int32_t ny,
                                        std::int32_t const* grid_offsets,
                                        std::int32_t const* poly_ids,
                                        T const* poly_aabbs,
                                        std::int32_t const* part_offsets,
                                        std::int32_t const* ring_offsets,
                                        T const* poly_xy,
                                        int edge_inclusive,
                                        std::int64_t* out_offsets /* [N+1] */,
                                        std::uint64_t* out_masks /* [N] or null */,
                                        std::int32_t* out_labels /* [N] or null */,
                                        cudaStream_t stream) {
  CS_CHECK(cudaMemsetAsync(out_offsets, 0, sizeof(std::int64_t), stream));
  if (num_points == 0) {
    return 0;
  }
  DeviceScratch scratch{stream};

  auto const grid = static_cast<unsigned>((num_points + QUERY_BLOCK - 1) / QUERY_BLOCK);
  overlap_count_kernel<T, PointAccessor><<<grid, QUERY_BLOCK, 0, stream>>>(points,
                                                                           num_points,
                                                                           origin_x,
                                                                           origin_y,
                                                                           inv_cell_x,
                                                                           inv_cell_y,
                                                                           nx,
                                                                           ny,
                                                                           grid_offsets,
                                                                           poly_ids,
                                                                           poly_aabbs,
                                                                           part_offsets,
                                                                           ring_offsets,
                                                                           poly_xy,
                                                                           edge_inclusive,
                                                                           out_offsets + 1,
                                                                           out_masks,
                                                                           out_labels);
  CS_CHECK(cudaGetLastError());

  std::size_t scan_bytes = 0;
  // Scan N items in place so the item count fits int32 even at CUDA 12.2's input limit.
  CS_CHECK(cub::DeviceScan::InclusiveSum(
      nullptr, scan_bytes, out_offsets + 1, out_offsets + 1, num_points, stream));
  scratch.resize(scan_bytes);
  CS_CHECK(cub::DeviceScan::InclusiveSum(
      scratch.ptr, scan_bytes, out_offsets + 1, out_offsets + 1, num_points, stream));

  std::int64_t K_host = 0;
  CS_CHECK(cudaMemcpyAsync(
      &K_host, out_offsets + num_points, sizeof(std::int64_t), cudaMemcpyDeviceToHost, stream));
  CS_CHECK(cudaStreamSynchronize(stream));
  return K_host;
}

template <typename T, typename P, typename PointAccessor>
void run_overlap_emit(PointAccessor points,
                      std::int64_t num_points,
                      T origin_x,
                      T origin_y,
                      T inv_cell_x,
                      T inv_cell_y,
                      std::int32_t nx,
                      std::int32_t ny,
                      std::int32_t const* grid_offsets,
                      std::int32_t const* poly_ids,
                      T const* poly_aabbs,
                      std::int32_t const* part_offsets,
                      std::int32_t const* ring_offsets,
                      T const* poly_xy,
                      int edge_inclusive,
                      std::int64_t const* offsets,
                      std::uint64_t const* masks,
                      std::int64_t pair_start,
                      std::int64_t pair_count,
                      std::int64_t point_base,
                      P* pairs_out,
                      cudaStream_t stream) {
  if (num_points == 0 || pair_count == 0)
    return;
  auto const grid = static_cast<unsigned>((num_points + QUERY_BLOCK - 1) / QUERY_BLOCK);
  overlap_emit_kernel<T, P, PointAccessor><<<grid, QUERY_BLOCK, 0, stream>>>(points,
                                                                             num_points,
                                                                             origin_x,
                                                                             origin_y,
                                                                             inv_cell_x,
                                                                             inv_cell_y,
                                                                             nx,
                                                                             ny,
                                                                             grid_offsets,
                                                                             poly_ids,
                                                                             poly_aabbs,
                                                                             part_offsets,
                                                                             ring_offsets,
                                                                             poly_xy,
                                                                             edge_inclusive,
                                                                             offsets,
                                                                             masks,
                                                                             pair_start,
                                                                             pair_count,
                                                                             point_base,
                                                                             pairs_out);
  CS_CHECK(cudaGetLastError());
}

}  // namespace cuspa
