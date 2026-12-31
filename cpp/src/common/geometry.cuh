/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace cuspa {

// --- Comparison keys --------------------------------------------------------
//
// A float64 comparison is a double-precision instruction, and many GPUs run
// those at a fraction of the single-precision rate. The bits of a double map
// to an int64 with the same order, which turns every coordinate comparison
// into an integer one. float32 already compares at the full rate.

__device__ __forceinline__ float order_key(float value) {
  return value;
}

__device__ __forceinline__ std::int64_t order_key(double value) {
  auto const bits = __double_as_longlong(value);
  // Negative doubles order by decreasing bit pattern; -0.0 and 0.0 share key 0.
  return bits >= 0 ? bits : -(bits & 0x7fffffffffffffffLL);
}

__device__ __forceinline__ bool is_nan_key(float k) {
  return isnan(k);
}

// Finite doubles and +/-inf satisfy |order_key(v)| <= 0x7ff0000000000000LL;
// any NaN lies strictly outside [-inf_key, +inf_key].
__device__ __forceinline__ bool is_nan_key(std::int64_t k) {
  return static_cast<std::uint64_t>(k) + 0x7ff0000000000000ULL > 0xffe0000000000000ULL;
}

// Whether (px, py) lies outside the closed box {minx, miny, maxx, maxy}.
template <typename T>
__device__ __forceinline__ bool outside_aabb(T const* aabb, T px, T py) {
  auto const kx   = order_key(px);
  auto const ky   = order_key(py);
  auto const minx = order_key(aabb[0]);
  auto const miny = order_key(aabb[1]);
  auto const maxx = order_key(aabb[2]);
  auto const maxy = order_key(aabb[3]);
  if constexpr (std::is_same_v<T, double>) {
    if (is_nan_key(kx) || is_nan_key(ky) || is_nan_key(minx) || is_nan_key(miny) ||
        is_nan_key(maxx) || is_nan_key(maxy))
      return true;
    return kx < minx || kx > maxx || ky < miny || ky > maxy;
  } else {
    return !(kx >= minx && kx <= maxx && ky >= miny && ky <= maxy);
  }
}

// --- Exact orientation ------------------------------------------------------

// Adds `value` to the non-overlapping expansion e[0, n), which stays
// non-overlapping and ordered by increasing magnitude (Shewchuk's
// grow-expansion). The components always sum to the exact total.
__device__ inline void expansion_add(double* e, int& n, double value) {
  double carry = value;
  for (int i = 0; i < n; ++i) {
    double const sum       = carry + e[i];
    double const e_virtual = sum - carry;
    double const c_virtual = sum - e_virtual;
    e[i]                   = (carry - c_virtual) + (e[i] - e_virtual);
    carry                  = sum;
  }
  e[n++] = carry;
}

// Sign of (bx - ax) * (py - ay) - (by - ay) * (px - ax) for finite inputs.
// Keep powers of two separate so neither a product nor its error can overflow
// or underflow, even when the coordinates have very different magnitudes.
__device__ __noinline__ int orientation_exact(
    double ax, double ay, double bx, double by, double px, double py) {
  double const lhs[6] = {bx, bx, ax, by, by, ay};
  double const rhs[6] = {py, -ay, -py, -px, ax, px};
  struct Product {
    double x, y;
    int exponent;
  };
  Product terms[6];
  int count = 0;
  for (int i = 0; i < 6; ++i) {
    if (lhs[i] == 0.0 || rhs[i] == 0.0)
      continue;
    int ex, ey;
    double const x = frexp(lhs[i], &ex), y = frexp(rhs[i], &ey);
    int j = count++;
    while (j > 0 && terms[j - 1].exponent < ex + ey) {
      terms[j] = terms[j - 1];
      --j;
    }
    terms[j] = {x, y, ex + ey};
  }

  // Split at gaps of 110 bits. For minimum group exponent E, a nonzero
  // sum is at least 2^(E-106) (two 53-bit significands), and all remaining
  // products together are smaller than 6 * 2^(E-110). Only an exact zero
  // needs the next group. Within a group the exponent span is at most 5*109.
  for (int i = 0; i < count;) {
    int const top = terms[i].exponent;
    double e[12];
    int n = 0;
    do {
      double const x       = ldexp(terms[i].x, terms[i].exponent - top);
      double const y       = terms[i].y;
      double const product = __dmul_rn(x, y);  // Keep the rounded product for fma.
      expansion_add(e, n, fma(x, y, -product));
      expansion_add(e, n, product);
      ++i;
    } while (i < count && terms[i - 1].exponent - terms[i].exponent < 110);
    for (int j = n - 1; j >= 0; --j) {
      if (e[j] != 0.0)
        return e[j] > 0.0 ? 1 : -1;
    }
  }
  return 0;
}

// Sign of the cross product (b - a) x (p - a): +1 when p is left of the
// directed line a -> b, -1 when right of it, 0 when on it.
//
// The rounded value is o = fma(e1, e2, -q) with q = e3 * e4, over the rounded
// differences e1 = bx - ax, e2 = py - ay, e3 = by - ay, e4 = px - ax. Each
// difference, the product q and the fma round once, so with u = 2^-53 the
// exact determinant D satisfies |o - D| < u |o| + 2u |D| + 5u |q| to first
// order. |o| > 2^-49 |q| = 16u |q| therefore fixes the sign of D. The test
// reads the two exponent fields, so it needs no double-precision instruction:
// o normal with field Eo and q finite with field Eq <= Eo + 48 give
// |o| >= 2^(Eo - 1023) > 2^-49 |q|. Everything else, including an exact zero,
// goes to the exact evaluation.
__device__ __forceinline__ int orientation(
    double ax, double ay, double bx, double by, double px, double py) {
  double const e1 = bx - ax, e2 = py - ay, e3 = by - ay, e4 = px - ax;
  double const q = e3 * e4;
  double const o = fma(e1, e2, -q);
  auto const hi  = __double2hiint(o);
  auto const eo  = static_cast<std::uint32_t>(hi >> 20) & 0x7ffu;
  auto const eq  = static_cast<std::uint32_t>(__double2hiint(q) >> 20) & 0x7ffu;
  if (eo - 1u < 0x7feu && eq < 0x7ffu && eq <= eo + 48u)
    return hi < 0 ? -1 : 1;
  // A difference of finite doubles is zero only for equal operands, so two
  // zero factors make the determinant an exact zero: the point shares a
  // coordinate with an axis-parallel edge, or coincides with vertex a.
  if ((e1 == 0.0 || e2 == 0.0) && (e3 == 0.0 || e4 == 0.0))
    return 0;
  return orientation_exact(ax, ay, bx, by, px, py);
}

// --- 2D point in polygon ----------------------------------------------------
//
// Even-odd rule over every ring with a ray towards +x, and an exact boundary
// test. Comparisons decide most edges: one whose y-range misses the point is
// skipped, and one wholly on one side of the point in x either crosses the ray
// or cannot. Only an edge whose box contains the point needs an orientation,
// and a zero there places the point on the edge. float32 coordinates convert
// to double exactly, so both precisions share the exact orientation.
//
// ``edge_inclusive``: 0 = contains (strict, boundary excluded; default,
// matches GEOS `contains`); 1 = intersects (boundary included).
template <typename T>
__device__ inline bool is_point_in_polygon(T px,
                                           T py,
                                           std::int32_t const* ring_offsets,
                                           std::int32_t ring_begin_idx,
                                           std::int32_t polygon_num_rings,
                                           T const* xy,
                                           int edge_inclusive) {
  auto const kx = order_key(px);
  auto const ky = order_key(py);
  if (is_nan_key(kx) || is_nan_key(ky))
    return false;
  bool inside = false;

  for (std::int32_t r = 0; r < polygon_num_rings; ++r) {
    std::int32_t const ring_begin = ring_offsets[ring_begin_idx + r];
    std::int64_t const ring_end   = ring_offsets[ring_begin_idx + r + 1];
    if (ring_end - ring_begin < 2)
      continue;

    T bx       = xy[2 * (ring_end - 1) + 0];
    T by       = xy[2 * (ring_end - 1) + 1];
    auto kbx   = order_key(bx);
    auto kby   = order_key(by);
    bool b_nan = false;
    if constexpr (std::is_same_v<T, double>)
      b_nan = is_nan_key(kbx) || is_nan_key(kby);

    for (std::int64_t i = ring_begin; i < ring_end; ++i) {
      T const ax     = xy[2 * i + 0];
      T const ay     = xy[2 * i + 1];
      auto const kax = order_key(ax);
      auto const kay = order_key(ay);
      bool a_nan     = false;
      if constexpr (std::is_same_v<T, double>)
        a_nan = is_nan_key(kax) || is_nan_key(kay);

      bool const finite_edge = std::is_same_v<T, double> ? (!a_nan && !b_nan) : true;
      if (finite_edge && ky >= (kay < kby ? kay : kby) && ky <= (kay < kby ? kby : kay)) {
        bool const finite_x =
            std::is_same_v<T, double> ? true : (!is_nan_key(kax) && !is_nan_key(kbx));
        if (finite_x) {
          // Half-open in y, so a vertex on the ray counts for one of its edges.
          bool const crosses_line = (kay > ky) != (kby > ky);
          if (kx < (kax < kbx ? kax : kbx)) {
            inside ^= crosses_line;
          } else if (kx <= (kax < kbx ? kbx : kax)) {
            int const side = orientation(ax, ay, bx, by, px, py);
            if (side == 0)
              return edge_inclusive != 0;
            // The point is left of an upward edge or right of a downward one.
            inside ^= crosses_line && ((side > 0) == (kby > kay));
          }
        }
      }

      bx  = ax;
      by  = ay;
      kbx = kax;
      kby = kay;
      if constexpr (std::is_same_v<T, double>)
        b_nan = a_nan;
    }
  }
  return inside;
}

}  // namespace cuspa
