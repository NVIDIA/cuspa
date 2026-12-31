/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <nanobind/ndarray.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace cuspa {

// Polygons, the cached grid, and the query buffers can be allocated under
// different CuPy allocators. Check the memory kind of each argument separately.
struct DeviceArray : nb::ndarray<nb::c_contig> {
  using ndarray::operator=;
};

}  // namespace cuspa

namespace nanobind::detail {

template <>
struct type_caster<cuspa::DeviceArray> {
  using Device  = ndarray<device::cuda, c_contig>;
  using Managed = ndarray<device::cuda_managed, c_contig>;
  NB_TYPE_CASTER(cuspa::DeviceArray,
                 make_caster<Device>::Name + const_name(" | ") + make_caster<Managed>::Name)

  bool from_python(handle src, std::uint32_t flags, cleanup_list* cleanup) noexcept {
    // Import once, without an implicit copy that would discard output writes.
    make_caster<ndarray<c_contig>> array;
    if (!array.from_python(src, flags & ~cast_flags::convert, cleanup))
      return false;
    auto const kind = array.value.device_type();
    if (kind != device::cuda::value && kind != device::cuda_managed::value)
      return false;
    value = std::move(array.value);
    return true;
  }
};

}  // namespace nanobind::detail

namespace cuspa {

static void _require_int32(DeviceArray const& a, char const* name) {
  if (a.dtype() != nb::dtype<std::int32_t>())
    throw std::invalid_argument(std::string{name} + " must be int32");
}

static void _require_int64(DeviceArray const& a, char const* name) {
  if (a.dtype() != nb::dtype<std::int64_t>())
    throw std::invalid_argument(std::string{name} + " must be int64");
}

static void _require_2xy(DeviceArray const& a, char const* name) {
  if (a.ndim() != 2 || a.shape(1) != 2)
    throw std::invalid_argument(std::string{name} + " must have shape (N, 2)");
}

static void _require_1d(DeviceArray const& a, char const* name) {
  if (a.ndim() != 1)
    throw std::invalid_argument(std::string{name} + " must be 1-D");
}

static std::int32_t _checked_int32_size(std::size_t size, char const* name) {
  if (size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::overflow_error(std::string{name} + " exceeds the int32 size limit");
  return static_cast<std::int32_t>(size);
}

static std::int64_t _checked_grid_size(std::int32_t nx, std::int32_t ny) {
  if (nx <= 0 || ny <= 0)
    throw std::invalid_argument("nx and ny must be positive");
  auto const ncells = static_cast<std::int64_t>(nx) * ny;
  if (ncells > std::numeric_limits<std::int32_t>::max())
    throw std::overflow_error("nx * ny exceeds the int32 size limit");
  return ncells;
}

static void _require_grid_params(double origin_x,
                                 double origin_y,
                                 double cell_size_x,
                                 double cell_size_y,
                                 std::int32_t nx,
                                 std::int32_t ny) {
  if (!std::isfinite(origin_x) || !std::isfinite(origin_y))
    throw std::invalid_argument("grid origin must be finite");
  if (!std::isfinite(cell_size_x) || !std::isfinite(cell_size_y) || cell_size_x <= 0 ||
      cell_size_y <= 0)
    throw std::invalid_argument("grid cell sizes must be finite and positive");
  _checked_grid_size(nx, ny);
}

}  // namespace cuspa
