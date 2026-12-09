/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../ops.hpp"

namespace nb = nanobind;

namespace cuspa {
namespace {

template <typename T>
using Vector = nb::ndarray<nb::numpy, T, nb::device::cpu, nb::ndim<1>, nb::c_contig>;

// Names interned to dense ids in the order they are first met. Reader threads
// translate one dictionary per call. Known names are found under a shared
// lock, so only a dictionary that brings new names waits for the others.
class NameTable {
  // A slot carries the name's place in `bytes_`, so a probe reads one slot
  // and the bytes it compares.
  struct Slot {
    std::uint64_t hash   = 0;
    std::uint64_t offset = 0;
    std::uint32_t length = 0;
    std::int32_t id      = -1;
  };
  struct Name {
    std::uint64_t offset;
    std::uint32_t length;
  };

  // Open addressing with linear probing, at most half full.
  std::vector<Slot> slots_ = std::vector<Slot>(1024);
  std::vector<Name> names_;
  std::vector<char> bytes_;
  mutable std::shared_mutex mutex_;
  // Drawn per table, so no fixed set of names lands in one probe chain. Ids
  // follow the order of first use and do not depend on it.
  std::uint64_t const seed_ = [] {
    std::random_device device;
    return (static_cast<std::uint64_t>(device()) << 32) ^ device();
  }();

  // Folds the 128-bit product, which spreads every input bit over the result.
  // The operands are folded back in, so a zero operand does not zero the hash
  // of everything that follows.
  static std::uint64_t mix(std::uint64_t a, std::uint64_t b) {
    auto const product = static_cast<unsigned __int128>(a) * b;
    return a ^ b ^ static_cast<std::uint64_t>(product) ^ static_cast<std::uint64_t>(product >> 64);
  }

  // Eight bytes per step: gene names are short, so most take two steps.
  std::uint64_t hash(std::string_view name) const {
    auto const* bytes = name.data();
    auto left         = name.size();
    std::uint64_t h   = seed_ ^ left;
    for (; left >= 8; bytes += 8, left -= 8) {
      std::uint64_t word;
      std::memcpy(&word, bytes, 8);
      h = mix(h ^ word, 0xe7037ed1a0b428dbull);
    }
    if (left) {
      std::uint64_t word = 0;
      std::memcpy(&word, bytes, left);
      h = mix(h ^ word, 0x8ebc6af09c88c6e3ull);
    }
    return mix(h, 0x589965cc75374cc3ull);
  }

  std::int32_t find(std::string_view key, std::uint64_t h) const {
    auto const mask = slots_.size() - 1;
    for (auto i = h & mask;; i = (i + 1) & mask) {
      auto const& slot = slots_[i];
      if (slot.id < 0)
        return -1;
      // An empty arena has no address to compare an empty name with.
      if (slot.hash == h && slot.length == key.size() &&
          (key.empty() || std::memcmp(bytes_.data() + slot.offset, key.data(), key.size()) == 0))
        return slot.id;
    }
  }

  void place(std::vector<Slot>& slots, Slot entry) const {
    auto const mask = slots.size() - 1;
    auto i          = entry.hash & mask;
    while (slots[i].id >= 0)
      i = (i + 1) & mask;
    slots[i] = entry;
  }

  // Whether `name` decodes as UTF-8 the way Python decodes it: no overlong
  // forms, no surrogates, nothing past U+10FFFF.
  static bool is_utf8(std::string_view name) {
    auto const* at        = reinterpret_cast<unsigned char const*>(name.data());
    auto const* const end = at + name.size();
    while (at < end) {
      unsigned const lead = *at++;
      if (lead < 0x80)
        continue;
      int more;
      unsigned point, least;
      if ((lead & 0xe0) == 0xc0) {
        more = 1, point = lead & 0x1f, least = 0x80;
      } else if ((lead & 0xf0) == 0xe0) {
        more = 2, point = lead & 0x0f, least = 0x800;
      } else if ((lead & 0xf8) == 0xf0) {
        more = 3, point = lead & 0x07, least = 0x10000;
      } else {
        return false;
      }
      if (end - at < more)
        return false;
      for (; more > 0; --more, ++at) {
        if ((*at & 0xc0) != 0x80)
          return false;
        point = (point << 6) | (*at & 0x3f);
      }
      if (point < least || point > 0x10ffff || (point >= 0xd800 && point <= 0xdfff))
        return false;
    }
    return true;
  }

  // Nothing is stored unless everything is: a failed allocation leaves the
  // table as it was, apart from unused room.
  std::int32_t add(std::string_view key, std::uint64_t h) {
    if (names_.size() >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::overflow_error("too many distinct names for int32 ids");
    if (key.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::overflow_error("name is too long");
    // names() returns Python strings, so a name that is none fails here,
    // before the table is read to its end.
    if (!is_utf8(key))
      throw std::invalid_argument("names must be valid UTF-8");
    if (2 * (names_.size() + 1) > slots_.size()) {
      std::vector<Slot> grown(2 * slots_.size());
      for (auto const& slot : slots_) {
        if (slot.id >= 0)
          place(grown, slot);
      }
      slots_.swap(grown);
    }
    auto const id     = static_cast<std::int32_t>(names_.size());
    auto const length = static_cast<std::uint32_t>(key.size());
    auto const offset = bytes_.size();
    names_.push_back({offset, length});
    try {
      bytes_.insert(bytes_.end(), key.begin(), key.end());
    } catch (...) {
      names_.pop_back();
      throw;
    }
    place(slots_, {h, offset, length, id});
    return id;
  }

public:
  // Writes the id of every name of an Arrow string array, given as its
  // offsets and bytes. Entries whose `valid` flag is zero get -1.
  void intern(Vector<std::int32_t const> offsets,
              Vector<std::uint8_t const> data,
              Vector<std::int32_t> out_ids,
              std::optional<Vector<std::uint8_t const>> valid) {
    auto const n = out_ids.shape(0);
    if (offsets.shape(0) != n + 1)
      throw std::invalid_argument("offsets must have one more entry than out_ids");
    if (valid && valid->shape(0) != n)
      throw std::invalid_argument("valid and out_ids must have the same length");
    auto const* starts = offsets.data();
    auto const* flags  = valid ? valid->data() : nullptr;
    if (starts[0] < 0 || static_cast<std::size_t>(starts[n]) > data.shape(0))
      throw std::invalid_argument("offsets must lie within data");
    for (std::size_t i = 0; i < n; ++i) {
      if (starts[i] > starts[i + 1])
        throw std::invalid_argument("offsets must not decrease");
    }
    auto const* bytes = reinterpret_cast<char const*>(data.data());
    auto const key    = [&](std::size_t i) {
      return std::string_view{bytes + starts[i],
                              static_cast<std::size_t>(starts[i + 1] - starts[i])};
    };
    auto* ids           = out_ids.data();
    std::size_t missing = 0;
    {
      std::shared_lock lock{mutex_};
      for (std::size_t i = 0; i < n; ++i) {
        if (flags && !flags[i]) {
          ids[i] = -1;
          continue;
        }
        auto const name = key(i);
        ids[i]          = find(name, hash(name));
        missing += ids[i] < 0;
      }
    }
    if (!missing)
      return;
    // Another thread may have added a name since the shared pass.
    std::unique_lock lock{mutex_};
    for (std::size_t i = 0; i < n; ++i) {
      if (ids[i] >= 0 || (flags && !flags[i]))
        continue;
      auto const name = key(i);
      auto const h    = hash(name);
      auto const id   = find(name, h);
      ids[i]          = id >= 0 ? id : add(name, h);
    }
  }

  std::size_t size() const {
    std::shared_lock lock{mutex_};
    return names_.size();
  }

  // The names in id order.
  nb::list names() const {
    std::vector<Name> entries;
    std::vector<char> bytes;
    {
      nb::gil_scoped_release release;
      std::shared_lock lock{mutex_};
      entries = names_;
      bytes   = bytes_;
    }
    nb::list result;
    for (auto const& entry : entries) {
      auto const* ptr = entry.length ? bytes.data() + entry.offset : "";
      result.append(nb::str(ptr, entry.length));
    }
    return result;
  }
};

}  // namespace

void bind_name_table(nb::module_& m) {
  using namespace nb::literals;
  nb::class_<NameTable>(m, "NameTable")
      .def(nb::init<>())
      // Hashing touches no Python state. Let the other reader threads run.
      .def("intern",
           &NameTable::intern,
           "offsets"_a.noconvert(),
           "data"_a.noconvert(),
           "out_ids"_a.noconvert(),
           "valid"_a.noconvert() = nb::none(),
           nb::call_guard<nb::gil_scoped_release>())
      .def("__len__", &NameTable::size, nb::call_guard<nb::gil_scoped_release>())
      .def("names", &NameTable::names);
}

}  // namespace cuspa
