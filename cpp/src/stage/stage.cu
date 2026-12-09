/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>

#include "../common/ndarray_utils.cuh"
#include "../ops.hpp"
#include "kernels_stage.cuh"

namespace nb = nanobind;

namespace cuspa {

template <typename Device>
void pack_xy_entry(DeviceArray<Device> x,
                   DeviceArray<Device> y,
                   DeviceArray<Device> out_xy,
                   std::uintptr_t stream_handle) {
  _require_1d(x, "x");
  _require_1d(y, "y");
  _require_2xy(out_xy, "out_xy");
  if (x.dtype() != y.dtype())
    throw std::invalid_argument("x and y must share a dtype");
  if (x.shape(0) != y.shape(0) || x.shape(0) != out_xy.shape(0))
    throw std::invalid_argument("x, y and out_xy must have the same number of rows");

  auto const n      = static_cast<std::int64_t>(x.shape(0));
  auto const stream = reinterpret_cast<cudaStream_t>(stream_handle);
  auto const run    = [&](auto const* xs, auto const* ys) {
    if (out_xy.dtype() == nb::dtype<float>())
      run_pack_xy(xs, ys, n, static_cast<float*>(out_xy.data()), stream);
    else if (out_xy.dtype() == nb::dtype<double>())
      run_pack_xy(xs, ys, n, static_cast<double*>(out_xy.data()), stream);
    else
      throw std::invalid_argument("out_xy must be float32 or float64");
  };
  if (x.dtype() == nb::dtype<float>())
    run(static_cast<float const*>(x.data()), static_cast<float const*>(y.data()));
  else if (x.dtype() == nb::dtype<double>())
    run(static_cast<double const*>(x.data()), static_cast<double const*>(y.data()));
  else
    throw std::invalid_argument("x and y must be float32 or float64");
}

template <typename Device>
void map_codes_entry(DeviceArray<Device> codes,
                     DeviceArray<Device> segment_rows,
                     DeviceArray<Device> segment_luts,
                     DeviceArray<Device> lut,
                     DeviceArray<Device> out_ids,
                     DeviceArray<Device> seen,
                     std::uintptr_t stream_handle) {
  _require_1d(codes, "codes");
  _require_1d(segment_rows, "segment_rows");
  _require_1d(segment_luts, "segment_luts");
  _require_1d(lut, "lut");
  _require_1d(out_ids, "out_ids");
  _require_1d(seen, "seen");
  _require_int32(codes, "codes");
  _require_int32(segment_rows, "segment_rows");
  _require_int32(segment_luts, "segment_luts");
  _require_int32(lut, "lut");
  _require_int32(out_ids, "out_ids");
  if (seen.dtype() != nb::dtype<std::uint8_t>())
    throw std::invalid_argument("seen must be uint8");
  if (out_ids.shape(0) != codes.shape(0))
    throw std::invalid_argument("out_ids and codes must have the same length");
  if (segment_rows.shape(0) < 2 || segment_rows.shape(0) != segment_luts.shape(0))
    throw std::invalid_argument("segment offsets must share a length of at least two");
  _checked_int32_size(codes.shape(0), "codes");

  run_map_codes(static_cast<std::int32_t const*>(codes.data()),
                static_cast<std::int64_t>(codes.shape(0)),
                static_cast<std::int32_t const*>(segment_rows.data()),
                static_cast<std::int32_t const*>(segment_luts.data()),
                _checked_int32_size(segment_rows.shape(0) - 1, "segments"),
                static_cast<std::int32_t const*>(lut.data()),
                _checked_int32_size(lut.shape(0), "lut"),
                _checked_int32_size(seen.shape(0), "seen"),
                static_cast<std::int32_t*>(out_ids.data()),
                static_cast<std::uint8_t*>(seen.data()),
                reinterpret_cast<cudaStream_t>(stream_handle));
}

template <typename Device>
void sort_csr_rows_entry(DeviceArray<Device> indptr,
                         DeviceArray<Device> indices,
                         DeviceArray<Device> data,
                         DeviceArray<Device> rank,
                         std::int32_t num_columns,
                         std::uintptr_t stream_handle,
                         std::int64_t group_entries) {
  _require_1d(indptr, "indptr");
  _require_1d(indices, "indices");
  _require_1d(data, "data");
  _require_1d(rank, "rank");
  _require_int32(data, "data");
  _require_int32(rank, "rank");
  if (indptr.shape(0) == 0)
    throw std::invalid_argument("indptr must not be empty");
  if (indices.dtype() != indptr.dtype())
    throw std::invalid_argument("indptr and indices must have the same dtype");
  if (data.shape(0) != indices.shape(0))
    throw std::invalid_argument("data and indices must have the same length");
  if (num_columns < 0)
    throw std::invalid_argument("num_columns must be non-negative");
  if (group_entries < 1)
    throw std::invalid_argument("group_entries must be positive");

  auto const num_rows  = _checked_int32_size(indptr.shape(0) - 1, "num_rows");
  auto const rank_len  = _checked_int32_size(rank.shape(0), "rank");
  auto const nnz_total = static_cast<std::int64_t>(indices.shape(0));
  auto const stream    = reinterpret_cast<cudaStream_t>(stream_handle);
  auto* counts         = static_cast<std::int32_t*>(data.data());
  auto const* ranks    = static_cast<std::int32_t const*>(rank.data());
  auto const run       = [&](auto const* offsets, auto* columns) {
    run_sort_csr_rows(offsets,
                      columns,
                      counts,
                      nnz_total,
                      num_rows,
                      ranks,
                      rank_len,
                      num_columns,
                      group_entries,
                      stream);
  };
  if (indptr.dtype() == nb::dtype<std::int32_t>())
    run(static_cast<std::int32_t const*>(indptr.data()),
        static_cast<std::int32_t*>(indices.data()));
  else if (indptr.dtype() == nb::dtype<std::int64_t>())
    run(static_cast<std::int64_t const*>(indptr.data()),
        static_cast<std::int64_t*>(indices.data()));
  else
    throw std::invalid_argument("indptr must be int32 or int64");
}

template <typename Device>
void bind_stage_device(nb::module_& m) {
  m.def("pack_xy",
        &cuspa::pack_xy_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("x"),
        nb::arg("y"),
        nb::arg("out_xy"),
        nb::arg("stream") = std::uintptr_t{0},
        "Interleave x and y columns into (N, 2) coordinates, casting to its dtype.");
  m.def("map_codes",
        &cuspa::map_codes_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("codes"),
        nb::arg("segment_rows"),
        nb::arg("segment_luts"),
        nb::arg("lut"),
        nb::arg("out_ids"),
        nb::arg("seen"),
        nb::arg("stream") = std::uintptr_t{0},
        "Map per-segment dictionary codes through their lookup tables and flag "
        "the ids that occur. out_ids may alias codes.");
  m.def("sort_csr_rows",
        &cuspa::sort_csr_rows_entry<Device>,
        nb::call_guard<nb::gil_scoped_release>(),
        nb::arg("indptr"),
        nb::arg("indices"),
        nb::arg("data"),
        nb::arg("rank"),
        nb::arg("num_columns"),
        nb::arg("stream")        = std::uintptr_t{0},
        nb::arg("group_entries") = CSR_SORT_ENTRIES,
        "Rename CSR columns through rank in place and sort each row by them. "
        "Rows are sorted in groups of at most group_entries entries.");
}

void bind_stage_ops(nb::module_& m) {
  bind_stage_device<nb::device::cuda>(m);
  bind_stage_device<nb::device::cuda_managed>(m);
}

}  // namespace cuspa
