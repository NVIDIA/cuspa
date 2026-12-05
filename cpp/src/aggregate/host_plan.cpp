/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <mutex>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "../ops.hpp"

namespace nb = nanobind;

namespace cuspa {
namespace {

template <typename T>
using Vector = nb::ndarray<nb::numpy, T, nb::device::cpu, nb::ndim<1>, nb::c_contig>;
using Input  = Vector<std::int32_t const>;

// Only occupied pages have storage. Each set bit gets a permanent CSR offset
// once nnz() has computed the prefix sums of the words in key order.
struct Page {
  static constexpr int words = 32;
  std::uint64_t bits[words]{};
  std::uint16_t prefix[words]{};
  std::int64_t start{};
};

// Blocks of memory mapped on their own and filled in order. They return to
// the system when the plan that took them ends: the allocator of the process
// keeps what a thread frees for that thread, and the thread that fills a plan
// asks only once. They take huge pages where the system gives them, which the
// marks of a sparse matrix find faster.
//
// The blocks grow from one too small for a huge page, so that a plan of a few
// pages takes a few kilobytes, up to a bound. A block that kept growing with
// the plan would be a third of it, mapped whole before a page is in it, and a
// limit on the address space of the process counts it from then on.
class MappedBlocks final : public std::pmr::memory_resource {
  static constexpr std::size_t first = std::size_t{1} << 16, largest = std::size_t{1} << 25;
  struct Block {
    void* start;
    std::size_t bytes;
  };
  std::vector<Block> blocks_;
  std::uintptr_t free_ = 0;
  std::size_t left_ = 0, next_ = first;

  static void* map(std::size_t bytes) {
    void* block = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (block == MAP_FAILED)
      throw std::bad_alloc();
    // A hint: systems without transparent huge pages reject it.
    madvise(block, bytes, MADV_HUGEPAGE);
    return block;
  }
  // A process out of map entries cannot cut a block out of a mapping that it
  // shares with the blocks of other plans: the addresses stay taken then.
  // The pages go back all the same.
  static void unmap(void* block, std::size_t bytes) noexcept {
    if (munmap(block, bytes) != 0)
      madvise(block, bytes, MADV_DONTNEED);
  }
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    // The buckets of a large map are mapped alone, and unmapped when the map
    // replaces them. Everything else is smaller than any block.
    if (bytes >= first)
      return map(bytes);
    auto skip = -free_ & (alignment - 1);
    if (left_ < skip + bytes) {
      blocks_.reserve(blocks_.size() + 1);
      free_ = reinterpret_cast<std::uintptr_t>(map(next_));
      blocks_.push_back({reinterpret_cast<void*>(free_), next_});
      left_ = next_;
      skip  = 0;
      next_ = std::min(next_ + next_ / 2, largest);
    }
    auto at = free_ + skip;
    free_   = at + bytes;
    left_ -= skip + bytes;
    return reinterpret_cast<void*>(at);
  }
  void do_deallocate(void* block, std::size_t bytes, std::size_t) override {
    if (bytes >= first)
      unmap(block, bytes);
  }
  bool do_is_equal(std::pmr::memory_resource const& other) const noexcept override {
    return this == &other;
  }

public:
  ~MappedBlocks() override {
    for (auto const& block : blocks_)
      unmap(block.start, block.bytes);
  }
};

class HostCSRPlan {
  std::int64_t cells_, genes_;
  // Negative until nnz() has placed every page. The bindings release the GIL,
  // so a caller on another thread may read it while nnz() runs.
  std::atomic<std::int64_t> size_{-1};
  // Held while the pages or their order change: by mark() and by nnz().
  std::mutex sizing_;
  // The pages are never freed one at a time, so they fill blocks in order.
  MappedBlocks blocks_;
  std::pmr::unordered_map<std::int64_t, Page> pages_{&blocks_};
  std::vector<std::int64_t> order_;
  std::vector<Page*> directory_;

  template <bool mark>
  void visit(Input labels, Input genes, std::int32_t* output, std::int32_t const* counts) {
    if (mark != (size_ < 0))
      throw std::logic_error("mark must precede nnz() and add must follow it");
    auto n = labels.shape(0);
    if (n != genes.shape(0))
      throw std::invalid_argument("labels and genes must have equal length");
    // A direct page lookup costs at most 16 pointers per occupied page.
    // Map values keep their addresses when newly occupied pages trigger a rehash.
    constexpr std::size_t page_bits = 64 * Page::words;
    auto possible = (static_cast<std::uint64_t>(cells_ * genes_) + page_bits - 1) / page_bits;
    if (directory_.empty() && possible && (possible - 1) / 16 < pages_.size()) {
      directory_.resize(possible);
      for (auto& [id, page] : pages_)
        directory_[id] = &page;
    }
    auto const* rows    = labels.data();
    auto const* columns = genes.data();
    std::int64_t last   = -1;
    Page* page          = nullptr;
    for (std::size_t i = 0; i < n; ++i) {
      auto row = rows[i], col = columns[i];
      if (col >= genes_)
        throw std::invalid_argument("gene_ids contains a value outside num_genes");
      if (row < -1 || row >= cells_)
        throw std::invalid_argument("cell ID outside matrix shape");
      if (row == -1 || col < 0)
        continue;
      auto key = row * genes_ + col, id = key / (64 * Page::words);
      if (id != last) {
        page = directory_.empty() ? nullptr : directory_[id];
        if (!page) {
          if constexpr (mark) {
            page = &pages_[id];
            if (!directory_.empty())
              directory_[id] = page;
          } else {
            auto found = pages_.find(id);
            if (found == pages_.end())
              throw std::out_of_range("cell/gene pair missing from first pass");
            page = &found->second;
          }
        }
        last = id;
      }
      auto word = (key / 64) % Page::words;
      auto mask = std::uint64_t{1} << (key % 64);
      if constexpr (mark) {
        page->bits[word] |= mask;
      } else {
        auto bits = page->bits[word];
        if (!(bits & mask))
          throw std::out_of_range("cell/gene pair missing from first pass");
        auto& value =
            output[page->start + page->prefix[word] + __builtin_popcountll(bits & (mask - 1))];
        auto increment = counts ? counts[i] : 1;
        if (increment < 0 || value < 0)
          throw std::invalid_argument("counts must be non-negative");
        if (value > std::numeric_limits<std::int32_t>::max() - increment)
          throw std::overflow_error("cell/gene count exceeds int32");
        value += increment;
      }
    }
  }

public:
  HostCSRPlan(std::int64_t cells, std::int64_t genes) : cells_(cells), genes_(genes) {
    if (cells < 0 || genes < 0)
      throw std::invalid_argument("matrix dimensions must be non-negative");
    if (cells && genes > std::numeric_limits<std::int64_t>::max() / cells)
      throw std::overflow_error("matrix keys exceed int64");
  }
  void mark(Input labels, Input genes) {
    std::lock_guard<std::mutex> lock(sizing_);
    visit<true>(labels, genes, nullptr, nullptr);
  }
  std::int64_t nnz() {
    // A second caller waits for the size instead of sorting the same order.
    std::lock_guard<std::mutex> lock(sizing_);
    if (size_ >= 0)
      return size_;
    order_.reserve(pages_.size());
    for (auto const& item : pages_)
      order_.push_back(item.first);
    std::sort(order_.begin(), order_.end());
    std::int64_t size = 0;
    for (auto id : order_) {
      auto& page = pages_.at(id);
      page.start = size;
      for (int w = 0; w < Page::words; ++w) {
        page.prefix[w] = static_cast<std::uint16_t>(size - page.start);
        size += __builtin_popcountll(page.bits[w]);
      }
    }
    // layout() and add() take the plan from here on, and mark() no longer does.
    size_ = size;
    return size;
  }
  template <typename I>
  void layout(Vector<I> indptr, Vector<I> indices) {
    if (size_ < 0 || indptr.size() != static_cast<std::size_t>(cells_) + 1 ||
        indices.size() != static_cast<std::size_t>(size_))
      throw std::invalid_argument("layout needs buffers sized from nnz() and matrix shape");
    if (size_ > std::numeric_limits<I>::max())
      throw std::overflow_error("CSR offsets need int64");
    std::int64_t row = 0, base = 0, pos = 0;
    auto* offsets = indptr.data();
    auto* cols    = indices.data();
    offsets[0]    = 0;
    for (auto id : order_) {
      auto const& page = pages_.at(id);
      for (int w = 0; w < Page::words; ++w) {
        for (auto bits = page.bits[w]; bits; bits &= bits - 1) {
          auto key = (id * Page::words + w) * 64 + __builtin_ctzll(bits);
          while (key - base >= genes_) {
            offsets[++row] = static_cast<I>(pos);
            base += genes_;
          }
          cols[pos++] = static_cast<I>(key - base);
        }
      }
    }
    std::fill(offsets + row + 1, offsets + indptr.size(), static_cast<I>(pos));
  }
  void add(Input labels, Input genes, Vector<std::int32_t> output, std::optional<Input> counts) {
    if (size_ < 0 || output.size() != static_cast<std::size_t>(size_) ||
        (counts && counts->size() != labels.size()))
      throw std::invalid_argument("output must have nnz() entries and counts must match labels");
    visit<false>(labels, genes, output.data(), counts ? counts->data() : nullptr);
  }
};

}  // namespace

void bind_host_plan(nb::module_& m) {
  using namespace nb::literals;
  nb::class_<HostCSRPlan>(m, "HostCSRPlan")
      .def(nb::init<std::int64_t, std::int64_t>(), "cells"_a, "genes"_a)
      // The per-transcript loops touch no Python state. Let the reader thread run.
      .def("mark",
           &HostCSRPlan::mark,
           "labels"_a.noconvert(),
           "genes"_a.noconvert(),
           nb::call_guard<nb::gil_scoped_release>())
      // Sizing and laying out a large matrix takes as long as a pass over it.
      .def("nnz", &HostCSRPlan::nnz, nb::call_guard<nb::gil_scoped_release>())
      .def("layout",
           &HostCSRPlan::layout<std::int32_t>,
           "out_indptr"_a.noconvert(),
           "out_indices"_a.noconvert(),
           nb::call_guard<nb::gil_scoped_release>())
      .def("layout",
           &HostCSRPlan::layout<std::int64_t>,
           "out_indptr"_a.noconvert(),
           "out_indices"_a.noconvert(),
           nb::call_guard<nb::gil_scoped_release>())
      .def("add",
           &HostCSRPlan::add,
           "labels"_a.noconvert(),
           "genes"_a.noconvert(),
           "out_data"_a.noconvert(),
           "counts"_a.noconvert() = nb::none(),
           nb::call_guard<nb::gil_scoped_release>());
}
}  // namespace cuspa
