/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nanobind/ndarray.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "../ops.hpp"

namespace nb = nanobind;

namespace cuspa {
namespace {

template <typename T>
using Vector = nb::ndarray<nb::numpy, T, nb::device::cpu, nb::ndim<1>, nb::c_contig>;

// Compact both coordinates directly into one worker's portion of a staging
// slot. Arrow stores bit 0 of each byte first. The last byte can have padding.
template <typename T>
void filter_points(Vector<T const> x,
                   Vector<T const> y,
                   Vector<std::uint8_t const> mask,
                   Vector<T> out_x,
                   Vector<T> out_y) {
  auto const n = x.size(), capacity = out_x.size();
  if (y.size() != n || out_y.size() != capacity || mask.size() != (n + 7) / 8)
    throw std::invalid_argument("inconsistent point or filter lengths");

  auto const *xs = x.data(), *ys = y.data();
  auto *dst_x = out_x.data(), *dst_y = out_y.data();
  std::size_t written = 0;
  for (std::size_t i = 0; i < n; i += 64) {
    std::uint64_t bits = 0;
    auto const* bytes  = mask.data() + i / 8;
    if (n - i >= 64)
      std::memcpy(&bits, bytes, sizeof(bits));
    else
      std::memcpy(&bits, bytes, mask.size() - i / 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    bits = __builtin_bswap64(bits);
#endif
    if (n - i < 64)
      bits &= (std::uint64_t{1} << (n - i)) - 1;
    if (capacity - written < 64 &&
        static_cast<std::size_t>(__builtin_popcountll(bits)) > capacity - written)
      throw std::invalid_argument("too many points selected by filter");
    // Visit only set bits, in source order. X and Y share the same mask.
    for (; bits; bits &= bits - 1) {
      auto const row = i + __builtin_ctzll(bits);
      dst_x[written] = xs[row];
      dst_y[written] = ys[row];
      ++written;
    }
  }
  if (written != capacity)
    throw std::invalid_argument("too few points selected by filter");
}

}  // namespace

void bind_host_filter(nb::module_& m) {
  using namespace nb::literals;
  auto bind = [&](auto fn) {
    m.def("filter_points",
          fn,
          "x"_a.noconvert(),
          "y"_a.noconvert(),
          "mask"_a.noconvert(),
          "out_x"_a.noconvert(),
          "out_y"_a.noconvert(),
          nb::call_guard<nb::gil_scoped_release>());
  };
  bind(&filter_points<float>);
  bind(&filter_points<double>);
}

}  // namespace cuspa
