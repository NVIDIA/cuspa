/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nanobind/stl/optional.h>

#include <cstdint>
#include <limits>
#include <optional>

#include "../common/ndarray_utils.cuh"
#include "../ops.hpp"
#include "kernels_query.cuh"

namespace nb = nanobind;

namespace cuspa {

// Shared precondition check for polygon/grid inputs used by AoS and SoA query entries.
template <typename Device>
static void _validate_poly_inputs(double origin_x,
                                  double origin_y,
                                  double cell_size_x,
                                  double cell_size_y,
                                  std::int32_t nx,
                                  std::int32_t ny,
                                  DeviceArray<Device> const& grid_offsets,
                                  DeviceArray<Device> const& poly_ids,
                                  DeviceArray<Device> const& poly_aabbs,
                                  DeviceArray<Device> const& part_offsets,
                                  DeviceArray<Device> const& ring_offsets,
                                  DeviceArray<Device> const& poly_points_xy) {
  _require_2xy(poly_points_xy, "poly_points_xy");
  _require_1d(grid_offsets, "grid_offsets");
  _require_1d(poly_ids, "poly_ids");
  _require_1d(part_offsets, "part_offsets");
  _require_1d(ring_offsets, "ring_offsets");
  _require_int32(grid_offsets, "grid_offsets");
  _require_int32(poly_ids, "poly_ids");
  _require_int32(part_offsets, "part_offsets");
  _require_int32(ring_offsets, "ring_offsets");
  if (poly_aabbs.ndim() != 2 || poly_aabbs.shape(1) != 4)
    throw std::invalid_argument("poly_aabbs must have shape (P, 4)");
  _require_grid_params(origin_x, origin_y, cell_size_x, cell_size_y, nx, ny);
  auto const ncells = _checked_grid_size(nx, ny);
  if (static_cast<std::int64_t>(grid_offsets.shape(0)) != ncells + 1)
    throw std::invalid_argument("grid_offsets size must be nx*ny + 1");
  if (part_offsets.shape(0) < 2 || ring_offsets.shape(0) < 2)
    throw std::invalid_argument("offset arrays must each contain at least two entries");
  auto const P = part_offsets.shape(0) - 1;
  if (poly_aabbs.shape(0) != P)
    throw std::invalid_argument("poly_aabbs row count must equal the polygon count");
  if (poly_points_xy.dtype() != poly_aabbs.dtype())
    throw std::invalid_argument("poly_points and poly_aabbs must share a dtype");
  if (poly_points_xy.dtype() != nb::dtype<float>() && poly_points_xy.dtype() != nb::dtype<double>())
    throw std::invalid_argument("polygon dtype must be float32 or float64");
}

// Shared precondition check used by AoS assign_points / overlap_pairs entries.
template <typename Device>
static void _validate_query_inputs(DeviceArray<Device> const& points_xy,
                                   double origin_x,
                                   double origin_y,
                                   double cell_size_x,
                                   double cell_size_y,
                                   std::int32_t nx,
                                   std::int32_t ny,
                                   DeviceArray<Device> const& grid_offsets,
                                   DeviceArray<Device> const& poly_ids,
                                   DeviceArray<Device> const& poly_aabbs,
                                   DeviceArray<Device> const& part_offsets,
                                   DeviceArray<Device> const& ring_offsets,
                                   DeviceArray<Device> const& poly_points_xy) {
  _require_2xy(points_xy, "points_xy");
  _validate_poly_inputs(origin_x,
                        origin_y,
                        cell_size_x,
                        cell_size_y,
                        nx,
                        ny,
                        grid_offsets,
                        poly_ids,
                        poly_aabbs,
                        part_offsets,
                        ring_offsets,
                        poly_points_xy);
  if (points_xy.dtype() != poly_points_xy.dtype())
    throw std::invalid_argument("points, poly_points, and poly_aabbs must share a dtype");
}

// Shared precondition check used by SoA (x, y) assign_points / overlap_pairs entries.
template <typename Device>
static void _validate_query_xy_inputs(DeviceArray<Device> const& points_x,
                                      DeviceArray<Device> const& points_y,
                                      double origin_x,
                                      double origin_y,
                                      double cell_size_x,
                                      double cell_size_y,
                                      std::int32_t nx,
                                      std::int32_t ny,
                                      DeviceArray<Device> const& grid_offsets,
                                      DeviceArray<Device> const& poly_ids,
                                      DeviceArray<Device> const& poly_aabbs,
                                      DeviceArray<Device> const& part_offsets,
                                      DeviceArray<Device> const& ring_offsets,
                                      DeviceArray<Device> const& poly_points_xy) {
  _require_1d(points_x, "points_x");
  _require_1d(points_y, "points_y");
  if (points_x.shape(0) != points_y.shape(0))
    throw std::invalid_argument("points_x and points_y must have the same length");
  if (points_x.dtype() != points_y.dtype())
    throw std::invalid_argument("points_x and points_y must share a dtype");
  if (points_x.dtype() != nb::dtype<float>() && points_x.dtype() != nb::dtype<double>())
    throw std::invalid_argument("points dtype must be float32 or float64");
  _validate_poly_inputs(origin_x,
                        origin_y,
                        cell_size_x,
                        cell_size_y,
                        nx,
                        ny,
                        grid_offsets,
                        poly_ids,
                        poly_aabbs,
                        part_offsets,
                        ring_offsets,
                        poly_points_xy);
}

static void _check_point_base(std::int64_t N, std::int64_t point_base, bool wide) {
  if (N == 0)
    return;
  if (!wide && point_base > std::numeric_limits<std::int32_t>::max() - (N - 1))
    throw std::overflow_error("point indices exceed int32; use int64 out_pairs");
  if (wide && point_base > std::numeric_limits<std::int64_t>::max() - (N - 1))
    throw std::overflow_error("point indices exceed int64");
}

template <typename Device, typename Fn>
static decltype(auto) _dispatch_xy(DeviceArray<Device> const& points_x,
                                   DeviceArray<Device> const& points_y,
                                   DeviceArray<Device> const& poly_points_xy,
                                   Fn&& fn) {
  auto const x_f32 = points_x.dtype() == nb::dtype<float>();
  auto const p_f32 = poly_points_xy.dtype() == nb::dtype<float>();
  if (x_f32 && p_f32)
    return fn(float{},
              SoAPoints<float, float>{static_cast<float const*>(points_x.data()),
                                      static_cast<float const*>(points_y.data())});
  if (x_f32 && !p_f32)
    return fn(double{},
              SoAPoints<float, double>{static_cast<float const*>(points_x.data()),
                                       static_cast<float const*>(points_y.data())});
  if (!x_f32 && p_f32)
    return fn(float{},
              SoAPoints<double, float>{static_cast<double const*>(points_x.data()),
                                       static_cast<double const*>(points_y.data())});
  return fn(double{},
            SoAPoints<double, double>{static_cast<double const*>(points_x.data()),
                                      static_cast<double const*>(points_y.data())});
}

template <typename Device>
void assign_points_entry(DeviceArray<Device> points_xy,
                         double origin_x,
                         double origin_y,
                         double cell_size_x,
                         double cell_size_y,
                         std::int32_t nx,
                         std::int32_t ny,
                         DeviceArray<Device> grid_offsets,
                         DeviceArray<Device> poly_ids,
                         DeviceArray<Device> poly_aabbs,
                         DeviceArray<Device> part_offsets,
                         DeviceArray<Device> ring_offsets,
                         DeviceArray<Device> poly_points_xy,
                         DeviceArray<Device> out_cell_id,
                         int edge_inclusive,
                         std::uintptr_t stream_handle) {
  _validate_query_inputs(points_xy,
                         origin_x,
                         origin_y,
                         cell_size_x,
                         cell_size_y,
                         nx,
                         ny,
                         grid_offsets,
                         poly_ids,
                         poly_aabbs,
                         part_offsets,
                         ring_offsets,
                         poly_points_xy);
  _require_1d(out_cell_id, "out_cell_id");
  _require_int32(out_cell_id, "out_cell_id");

  auto const N = static_cast<std::int64_t>(points_xy.shape(0));
  if (static_cast<std::int64_t>(out_cell_id.shape(0)) != N)
    throw std::invalid_argument("out_cell_id size must equal number of points");

  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const offs_p = static_cast<std::int32_t const*>(grid_offsets.data());
  auto const poly_p = static_cast<std::int32_t const*>(poly_ids.data());
  auto const part_p = static_cast<std::int32_t const*>(part_offsets.data());
  auto const ring_p = static_cast<std::int32_t const*>(ring_offsets.data());
  auto const out_p  = static_cast<std::int32_t*>(out_cell_id.data());

  if (points_xy.dtype() == nb::dtype<float>()) {
    run_assign_points<float>(AoSPoints<float>{static_cast<float const*>(points_xy.data())},
                             N,
                             static_cast<float>(origin_x),
                             static_cast<float>(origin_y),
                             static_cast<float>(1.0 / cell_size_x),
                             static_cast<float>(1.0 / cell_size_y),
                             nx,
                             ny,
                             offs_p,
                             poly_p,
                             static_cast<float const*>(poly_aabbs.data()),
                             part_p,
                             ring_p,
                             static_cast<float const*>(poly_points_xy.data()),
                             edge_inclusive,
                             out_p,
                             stream);
  } else {
    run_assign_points<double>(AoSPoints<double>{static_cast<double const*>(points_xy.data())},
                              N,
                              origin_x,
                              origin_y,
                              1.0 / cell_size_x,
                              1.0 / cell_size_y,
                              nx,
                              ny,
                              offs_p,
                              poly_p,
                              static_cast<double const*>(poly_aabbs.data()),
                              part_p,
                              ring_p,
                              static_cast<double const*>(poly_points_xy.data()),
                              edge_inclusive,
                              out_p,
                              stream);
  }
}

template <typename Device>
void assign_points_xy_entry(DeviceArray<Device> points_x,
                            DeviceArray<Device> points_y,
                            double origin_x,
                            double origin_y,
                            double cell_size_x,
                            double cell_size_y,
                            std::int32_t nx,
                            std::int32_t ny,
                            DeviceArray<Device> grid_offsets,
                            DeviceArray<Device> poly_ids,
                            DeviceArray<Device> poly_aabbs,
                            DeviceArray<Device> part_offsets,
                            DeviceArray<Device> ring_offsets,
                            DeviceArray<Device> poly_points_xy,
                            DeviceArray<Device> out_cell_id,
                            int edge_inclusive,
                            std::uintptr_t stream_handle) {
  _validate_query_xy_inputs(points_x,
                            points_y,
                            origin_x,
                            origin_y,
                            cell_size_x,
                            cell_size_y,
                            nx,
                            ny,
                            grid_offsets,
                            poly_ids,
                            poly_aabbs,
                            part_offsets,
                            ring_offsets,
                            poly_points_xy);
  _require_1d(out_cell_id, "out_cell_id");
  _require_int32(out_cell_id, "out_cell_id");

  auto const N = static_cast<std::int64_t>(points_x.shape(0));
  if (static_cast<std::int64_t>(out_cell_id.shape(0)) != N)
    throw std::invalid_argument("out_cell_id size must equal number of points");

  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const offs_p = static_cast<std::int32_t const*>(grid_offsets.data());
  auto const poly_p = static_cast<std::int32_t const*>(poly_ids.data());
  auto const part_p = static_cast<std::int32_t const*>(part_offsets.data());
  auto const ring_p = static_cast<std::int32_t const*>(ring_offsets.data());
  auto const out_p  = static_cast<std::int32_t*>(out_cell_id.data());

  _dispatch_xy(points_x, points_y, poly_points_xy, [&](auto tag, auto pts) {
    using T = decltype(tag);
    run_assign_points<T>(pts,
                         N,
                         static_cast<T>(origin_x),
                         static_cast<T>(origin_y),
                         static_cast<T>(1.0 / cell_size_x),
                         static_cast<T>(1.0 / cell_size_y),
                         nx,
                         ny,
                         offs_p,
                         poly_p,
                         static_cast<T const*>(poly_aabbs.data()),
                         part_p,
                         ring_p,
                         static_cast<T const*>(poly_points_xy.data()),
                         edge_inclusive,
                         out_p,
                         stream);
  });
}

// The hit masks of overlap_pairs, one uint64 per point carried as int64, or
// null when the caller passes none.
template <typename Device>
static std::uint64_t* _masks_pointer(std::optional<DeviceArray<Device>> const& masks,
                                     std::int64_t num_points) {
  if (!masks)
    return nullptr;
  _require_1d(*masks, "masks");
  _require_int64(*masks, "masks");
  if (static_cast<std::int64_t>(masks->shape(0)) != num_points)
    throw std::invalid_argument("masks size must be num_points");
  return static_cast<std::uint64_t*>(masks->data());
}

// Pass 1 of overlap_pairs: count hits, inclusive-scan into offsets[1:], return K.
template <typename Device>
std::int64_t overlap_count_and_scan_entry(DeviceArray<Device> points_xy,
                                          double origin_x,
                                          double origin_y,
                                          double cell_size_x,
                                          double cell_size_y,
                                          std::int32_t nx,
                                          std::int32_t ny,
                                          DeviceArray<Device> grid_offsets,
                                          DeviceArray<Device> poly_ids,
                                          DeviceArray<Device> poly_aabbs,
                                          DeviceArray<Device> part_offsets,
                                          DeviceArray<Device> ring_offsets,
                                          DeviceArray<Device> poly_points_xy,
                                          DeviceArray<Device> out_offsets,
                                          int edge_inclusive,
                                          std::uintptr_t stream_handle,
                                          std::optional<DeviceArray<Device>> out_masks) {
  _validate_query_inputs(points_xy,
                         origin_x,
                         origin_y,
                         cell_size_x,
                         cell_size_y,
                         nx,
                         ny,
                         grid_offsets,
                         poly_ids,
                         poly_aabbs,
                         part_offsets,
                         ring_offsets,
                         poly_points_xy);
  _require_1d(out_offsets, "out_offsets");
  _require_int64(out_offsets, "out_offsets");

  auto const N = static_cast<std::int64_t>(points_xy.shape(0));
  if (N > std::numeric_limits<std::int32_t>::max())
    throw std::overflow_error("overlap_pairs supports at most 2^31-1 input points");
  if (static_cast<std::int64_t>(out_offsets.shape(0)) != N + 1)
    throw std::invalid_argument("out_offsets size must be num_points + 1");
  auto* const mask_p = _masks_pointer(out_masks, N);

  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const offs_p = static_cast<std::int32_t const*>(grid_offsets.data());
  auto const poly_p = static_cast<std::int32_t const*>(poly_ids.data());
  auto const part_p = static_cast<std::int32_t const*>(part_offsets.data());
  auto const ring_p = static_cast<std::int32_t const*>(ring_offsets.data());
  auto const oo_p   = static_cast<std::int64_t*>(out_offsets.data());

  if (points_xy.dtype() == nb::dtype<float>()) {
    return run_overlap_count_and_scan<float>(
        AoSPoints<float>{static_cast<float const*>(points_xy.data())},
        N,
        static_cast<float>(origin_x),
        static_cast<float>(origin_y),
        static_cast<float>(1.0 / cell_size_x),
        static_cast<float>(1.0 / cell_size_y),
        nx,
        ny,
        offs_p,
        poly_p,
        static_cast<float const*>(poly_aabbs.data()),
        part_p,
        ring_p,
        static_cast<float const*>(poly_points_xy.data()),
        edge_inclusive,
        oo_p,
        mask_p,
        stream);
  }
  return run_overlap_count_and_scan<double>(
      AoSPoints<double>{static_cast<double const*>(points_xy.data())},
      N,
      origin_x,
      origin_y,
      1.0 / cell_size_x,
      1.0 / cell_size_y,
      nx,
      ny,
      offs_p,
      poly_p,
      static_cast<double const*>(poly_aabbs.data()),
      part_p,
      ring_p,
      static_cast<double const*>(poly_points_xy.data()),
      edge_inclusive,
      oo_p,
      mask_p,
      stream);
}

template <typename Device>
std::int64_t overlap_count_and_scan_xy_entry(DeviceArray<Device> points_x,
                                             DeviceArray<Device> points_y,
                                             double origin_x,
                                             double origin_y,
                                             double cell_size_x,
                                             double cell_size_y,
                                             std::int32_t nx,
                                             std::int32_t ny,
                                             DeviceArray<Device> grid_offsets,
                                             DeviceArray<Device> poly_ids,
                                             DeviceArray<Device> poly_aabbs,
                                             DeviceArray<Device> part_offsets,
                                             DeviceArray<Device> ring_offsets,
                                             DeviceArray<Device> poly_points_xy,
                                             DeviceArray<Device> out_offsets,
                                             int edge_inclusive,
                                             std::uintptr_t stream_handle,
                                             std::optional<DeviceArray<Device>> out_masks) {
  _validate_query_xy_inputs(points_x,
                            points_y,
                            origin_x,
                            origin_y,
                            cell_size_x,
                            cell_size_y,
                            nx,
                            ny,
                            grid_offsets,
                            poly_ids,
                            poly_aabbs,
                            part_offsets,
                            ring_offsets,
                            poly_points_xy);
  _require_1d(out_offsets, "out_offsets");
  _require_int64(out_offsets, "out_offsets");

  auto const N = static_cast<std::int64_t>(points_x.shape(0));
  if (N > std::numeric_limits<std::int32_t>::max())
    throw std::overflow_error("overlap_pairs supports at most 2^31-1 input points");
  if (static_cast<std::int64_t>(out_offsets.shape(0)) != N + 1)
    throw std::invalid_argument("out_offsets size must be num_points + 1");
  auto* const mask_p = _masks_pointer(out_masks, N);

  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const offs_p = static_cast<std::int32_t const*>(grid_offsets.data());
  auto const poly_p = static_cast<std::int32_t const*>(poly_ids.data());
  auto const part_p = static_cast<std::int32_t const*>(part_offsets.data());
  auto const ring_p = static_cast<std::int32_t const*>(ring_offsets.data());
  auto const oo_p   = static_cast<std::int64_t*>(out_offsets.data());

  return _dispatch_xy(points_x, points_y, poly_points_xy, [&](auto tag, auto pts) {
    using T = decltype(tag);
    return run_overlap_count_and_scan<T>(pts,
                                         N,
                                         static_cast<T>(origin_x),
                                         static_cast<T>(origin_y),
                                         static_cast<T>(1.0 / cell_size_x),
                                         static_cast<T>(1.0 / cell_size_y),
                                         nx,
                                         ny,
                                         offs_p,
                                         poly_p,
                                         static_cast<T const*>(poly_aabbs.data()),
                                         part_p,
                                         ring_p,
                                         static_cast<T const*>(poly_points_xy.data()),
                                         edge_inclusive,
                                         oo_p,
                                         mask_p,
                                         stream);
  });
}

// Pass 2 of overlap_pairs: fill pairs[K, 2].
template <typename Device>
void overlap_emit_entry(DeviceArray<Device> points_xy,
                        double origin_x,
                        double origin_y,
                        double cell_size_x,
                        double cell_size_y,
                        std::int32_t nx,
                        std::int32_t ny,
                        DeviceArray<Device> grid_offsets,
                        DeviceArray<Device> poly_ids,
                        DeviceArray<Device> poly_aabbs,
                        DeviceArray<Device> part_offsets,
                        DeviceArray<Device> ring_offsets,
                        DeviceArray<Device> poly_points_xy,
                        DeviceArray<Device> offsets,
                        DeviceArray<Device> out_pairs,
                        int edge_inclusive,
                        std::uintptr_t stream_handle,
                        std::int64_t pair_start,
                        std::int64_t point_base,
                        std::optional<DeviceArray<Device>> masks) {
  _validate_query_inputs(points_xy,
                         origin_x,
                         origin_y,
                         cell_size_x,
                         cell_size_y,
                         nx,
                         ny,
                         grid_offsets,
                         poly_ids,
                         poly_aabbs,
                         part_offsets,
                         ring_offsets,
                         poly_points_xy);
  if (pair_start < 0 || point_base < 0)
    throw std::invalid_argument("pair_start and point_base must be non-negative");
  _require_1d(offsets, "offsets");
  _require_int64(offsets, "offsets");
  if (out_pairs.ndim() != 2 || out_pairs.shape(1) != 2)
    throw std::invalid_argument("out_pairs must have shape (K, 2)");
  auto const wide = out_pairs.dtype() == nb::dtype<std::int64_t>();
  if (!wide && out_pairs.dtype() != nb::dtype<std::int32_t>())
    throw std::invalid_argument("out_pairs must be int32 or int64");

  auto const N = static_cast<std::int64_t>(points_xy.shape(0));
  if (N > std::numeric_limits<std::int32_t>::max())
    throw std::overflow_error("overlap_pairs supports at most 2^31-1 input points");
  _check_point_base(N, point_base, wide);
  if (static_cast<std::int64_t>(offsets.shape(0)) != N + 1)
    throw std::invalid_argument("offsets size must be num_points + 1");
  auto const* const mask_p = _masks_pointer(masks, N);

  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const offs_p = static_cast<std::int32_t const*>(grid_offsets.data());
  auto const poly_p = static_cast<std::int32_t const*>(poly_ids.data());
  auto const part_p = static_cast<std::int32_t const*>(part_offsets.data());
  auto const ring_p = static_cast<std::int32_t const*>(ring_offsets.data());
  auto const off_p  = static_cast<std::int64_t const*>(offsets.data());

  auto const run = [&](auto tag, auto* pairs) {
    using T = decltype(tag);
    run_overlap_emit(AoSPoints<T>{static_cast<T const*>(points_xy.data())},
                     N,
                     static_cast<T>(origin_x),
                     static_cast<T>(origin_y),
                     static_cast<T>(1.0 / cell_size_x),
                     static_cast<T>(1.0 / cell_size_y),
                     nx,
                     ny,
                     offs_p,
                     poly_p,
                     static_cast<T const*>(poly_aabbs.data()),
                     part_p,
                     ring_p,
                     static_cast<T const*>(poly_points_xy.data()),
                     edge_inclusive,
                     off_p,
                     mask_p,
                     pair_start,
                     static_cast<std::int64_t>(out_pairs.shape(0)),
                     point_base,
                     pairs,
                     stream);
  };
  auto const dispatch = [&](auto* pairs) {
    if (points_xy.dtype() == nb::dtype<float>())
      run(float{}, pairs);
    else
      run(double{}, pairs);
  };
  if (wide)
    dispatch(static_cast<std::int64_t*>(out_pairs.data()));
  else
    dispatch(static_cast<std::int32_t*>(out_pairs.data()));
}

template <typename Device>
void overlap_emit_xy_entry(DeviceArray<Device> points_x,
                           DeviceArray<Device> points_y,
                           double origin_x,
                           double origin_y,
                           double cell_size_x,
                           double cell_size_y,
                           std::int32_t nx,
                           std::int32_t ny,
                           DeviceArray<Device> grid_offsets,
                           DeviceArray<Device> poly_ids,
                           DeviceArray<Device> poly_aabbs,
                           DeviceArray<Device> part_offsets,
                           DeviceArray<Device> ring_offsets,
                           DeviceArray<Device> poly_points_xy,
                           DeviceArray<Device> offsets,
                           DeviceArray<Device> out_pairs,
                           int edge_inclusive,
                           std::uintptr_t stream_handle,
                           std::int64_t pair_start,
                           std::int64_t point_base,
                           std::optional<DeviceArray<Device>> masks) {
  _validate_query_xy_inputs(points_x,
                            points_y,
                            origin_x,
                            origin_y,
                            cell_size_x,
                            cell_size_y,
                            nx,
                            ny,
                            grid_offsets,
                            poly_ids,
                            poly_aabbs,
                            part_offsets,
                            ring_offsets,
                            poly_points_xy);
  if (pair_start < 0 || point_base < 0)
    throw std::invalid_argument("pair_start and point_base must be non-negative");
  _require_1d(offsets, "offsets");
  _require_int64(offsets, "offsets");
  if (out_pairs.ndim() != 2 || out_pairs.shape(1) != 2)
    throw std::invalid_argument("out_pairs must have shape (K, 2)");
  auto const wide = out_pairs.dtype() == nb::dtype<std::int64_t>();
  if (!wide && out_pairs.dtype() != nb::dtype<std::int32_t>())
    throw std::invalid_argument("out_pairs must be int32 or int64");

  auto const N = static_cast<std::int64_t>(points_x.shape(0));
  if (N > std::numeric_limits<std::int32_t>::max())
    throw std::overflow_error("overlap_pairs supports at most 2^31-1 input points");
  _check_point_base(N, point_base, wide);
  if (static_cast<std::int64_t>(offsets.shape(0)) != N + 1)
    throw std::invalid_argument("offsets size must be num_points + 1");
  auto const* const mask_p = _masks_pointer(masks, N);

  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const offs_p = static_cast<std::int32_t const*>(grid_offsets.data());
  auto const poly_p = static_cast<std::int32_t const*>(poly_ids.data());
  auto const part_p = static_cast<std::int32_t const*>(part_offsets.data());
  auto const ring_p = static_cast<std::int32_t const*>(ring_offsets.data());
  auto const off_p  = static_cast<std::int64_t const*>(offsets.data());

  auto const dispatch = [&](auto* pairs) {
    _dispatch_xy(points_x, points_y, poly_points_xy, [&](auto tag, auto pts) {
      using T = decltype(tag);
      run_overlap_emit(pts,
                       N,
                       static_cast<T>(origin_x),
                       static_cast<T>(origin_y),
                       static_cast<T>(1.0 / cell_size_x),
                       static_cast<T>(1.0 / cell_size_y),
                       nx,
                       ny,
                       offs_p,
                       poly_p,
                       static_cast<T const*>(poly_aabbs.data()),
                       part_p,
                       ring_p,
                       static_cast<T const*>(poly_points_xy.data()),
                       edge_inclusive,
                       off_p,
                       mask_p,
                       pair_start,
                       static_cast<std::int64_t>(out_pairs.shape(0)),
                       point_base,
                       pairs,
                       stream);
    });
  };
  if (wide)
    dispatch(static_cast<std::int64_t*>(out_pairs.data()));
  else
    dispatch(static_cast<std::int32_t*>(out_pairs.data()));
}

template <typename Device>
void bind_query_device(nb::module_& m) {
  m.def("assign_points",
        &cuspa::assign_points_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("points_xy"),
        nb::arg("origin_x"),
        nb::arg("origin_y"),
        nb::arg("cell_size_x"),
        nb::arg("cell_size_y"),
        nb::arg("nx"),
        nb::arg("ny"),
        nb::arg("grid_offsets"),
        nb::arg("poly_ids"),
        nb::arg("poly_aabbs"),
        nb::arg("part_offsets"),
        nb::arg("ring_offsets"),
        nb::arg("poly_points_xy"),
        nb::arg("out_cell_id"),
        nb::arg("edge_inclusive") = 0,
        nb::arg("stream")         = std::uintptr_t{0});

  m.def("assign_points_xy",
        &cuspa::assign_points_xy_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("points_x"),
        nb::arg("points_y"),
        nb::arg("origin_x"),
        nb::arg("origin_y"),
        nb::arg("cell_size_x"),
        nb::arg("cell_size_y"),
        nb::arg("nx"),
        nb::arg("ny"),
        nb::arg("grid_offsets"),
        nb::arg("poly_ids"),
        nb::arg("poly_aabbs"),
        nb::arg("part_offsets"),
        nb::arg("ring_offsets"),
        nb::arg("poly_points_xy"),
        nb::arg("out_cell_id"),
        nb::arg("edge_inclusive") = 0,
        nb::arg("stream")         = std::uintptr_t{0});

  m.def("overlap_count_and_scan",
        &cuspa::overlap_count_and_scan_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("points_xy"),
        nb::arg("origin_x"),
        nb::arg("origin_y"),
        nb::arg("cell_size_x"),
        nb::arg("cell_size_y"),
        nb::arg("nx"),
        nb::arg("ny"),
        nb::arg("grid_offsets"),
        nb::arg("poly_ids"),
        nb::arg("poly_aabbs"),
        nb::arg("part_offsets"),
        nb::arg("ring_offsets"),
        nb::arg("poly_points_xy"),
        nb::arg("out_offsets"),
        nb::arg("edge_inclusive") = 0,
        nb::arg("stream")         = std::uintptr_t{0},
        // A converted copy would take the masks and be dropped.
        nb::arg("out_masks").noconvert() = nb::none(),
        "Pass 1 of many-to-many overlap_pairs: count hits per point + "
        "exclusive scan into out_offsets. Returns K = total number of "
        "(point, polygon) hits. out_masks, int64 per point, receives the hits "
        "among each point's first 64 candidates for overlap_emit.");

  m.def("overlap_count_and_scan_xy",
        &cuspa::overlap_count_and_scan_xy_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("points_x"),
        nb::arg("points_y"),
        nb::arg("origin_x"),
        nb::arg("origin_y"),
        nb::arg("cell_size_x"),
        nb::arg("cell_size_y"),
        nb::arg("nx"),
        nb::arg("ny"),
        nb::arg("grid_offsets"),
        nb::arg("poly_ids"),
        nb::arg("poly_aabbs"),
        nb::arg("part_offsets"),
        nb::arg("ring_offsets"),
        nb::arg("poly_points_xy"),
        nb::arg("out_offsets"),
        nb::arg("edge_inclusive")        = 0,
        nb::arg("stream")                = std::uintptr_t{0},
        nb::arg("out_masks").noconvert() = nb::none(),
        "SoA (x, y) variant of overlap_count_and_scan.");

  m.def("overlap_emit",
        &cuspa::overlap_emit_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("points_xy"),
        nb::arg("origin_x"),
        nb::arg("origin_y"),
        nb::arg("cell_size_x"),
        nb::arg("cell_size_y"),
        nb::arg("nx"),
        nb::arg("ny"),
        nb::arg("grid_offsets"),
        nb::arg("poly_ids"),
        nb::arg("poly_aabbs"),
        nb::arg("part_offsets"),
        nb::arg("ring_offsets"),
        nb::arg("poly_points_xy"),
        nb::arg("offsets"),
        nb::arg("out_pairs"),
        nb::arg("edge_inclusive")    = 0,
        nb::arg("stream")            = std::uintptr_t{0},
        nb::arg("pair_start")        = std::int64_t{0},
        nb::arg("point_base")        = std::int64_t{0},
        nb::arg("masks").noconvert() = nb::none(),
        "Pass 2 of many-to-many overlap_pairs: fill (K, 2) int32 or int64 pairs "
        "using offsets from overlap_count_and_scan. point_base is added to each "
        "point index. masks, filled by the same overlap_count_and_scan call, "
        "spares testing the candidates it covers again.");

  m.def("overlap_emit_xy",
        &cuspa::overlap_emit_xy_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("points_x"),
        nb::arg("points_y"),
        nb::arg("origin_x"),
        nb::arg("origin_y"),
        nb::arg("cell_size_x"),
        nb::arg("cell_size_y"),
        nb::arg("nx"),
        nb::arg("ny"),
        nb::arg("grid_offsets"),
        nb::arg("poly_ids"),
        nb::arg("poly_aabbs"),
        nb::arg("part_offsets"),
        nb::arg("ring_offsets"),
        nb::arg("poly_points_xy"),
        nb::arg("offsets"),
        nb::arg("out_pairs"),
        nb::arg("edge_inclusive")    = 0,
        nb::arg("stream")            = std::uintptr_t{0},
        nb::arg("pair_start")        = std::int64_t{0},
        nb::arg("point_base")        = std::int64_t{0},
        nb::arg("masks").noconvert() = nb::none(),
        "SoA (x, y) variant of overlap_emit.");
}

void bind_query_ops(nb::module_& m) {
  bind_query_device<nb::device::cuda>(m);
  bind_query_device<nb::device::cuda_managed>(m);
}

}  // namespace cuspa
