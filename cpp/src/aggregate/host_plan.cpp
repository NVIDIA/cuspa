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
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "../ops.hpp"

namespace nb = nanobind;

namespace cuspa {
namespace {

template <typename T>
using Vector   = nb::ndarray<nb::numpy, T, nb::device::cpu, nb::ndim<1>, nb::c_contig>;
using CpuArray = nb::ndarray<nb::numpy, nb::device::cpu, nb::ndim<1>, nb::c_contig>;
using Input    = Vector<std::int32_t const>;

// Only occupied pages have storage. Each set bit gets a permanent CSR offset
// once nnz() has computed the prefix sums of the words in key order.
struct Page {
  static constexpr int words = 32;
  std::uint64_t bits[words]{};
  std::uint16_t prefix[words]{};
  std::int64_t start{};
};
static_assert(Page::words == 32, "page bit shifts assume 32 64-bit words per page");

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
  struct OrderedPage {
    std::int64_t id;
    Page* page;
  };

  std::int64_t cells_, genes_;
  // Negative until nnz() has placed every page. The bindings release the GIL,
  // so a caller on another thread may read it while nnz() runs.
  std::atomic<std::int64_t> size_{-1};
  // Held while the pages or their order change: by mark() and by nnz().
  std::mutex sizing_;
  // The pages are never freed one at a time, so they fill blocks in order.
  MappedBlocks blocks_;
  std::pmr::unordered_map<std::int64_t, Page> pages_{&blocks_};
  std::pmr::vector<OrderedPage> order_{&blocks_};
  std::pmr::vector<Page*> directory_{&blocks_};

  void maybe_build_directory_locked() {
    // A direct page lookup costs at most 16 pointers per occupied page.
    // Map values keep their addresses when newly occupied pages trigger a rehash.
    constexpr std::uint64_t page_bits = 64 * Page::words;
    auto const total_keys = static_cast<std::uint64_t>(cells_) * static_cast<std::uint64_t>(genes_);
    auto const possible   = total_keys ? (total_keys - 1) / page_bits + 1 : std::uint64_t{0};
    if (directory_.empty() && possible && (possible - 1) / 16 < pages_.size()) {
      directory_.resize(static_cast<std::size_t>(possible));
      for (auto& [id, page] : pages_)
        directory_[static_cast<std::size_t>(id)] = &page;
    }
  }

  template <bool mark>
  Page* lookup_page(std::int64_t id) {
    Page* page = directory_.empty() ? nullptr : directory_[static_cast<std::size_t>(id)];
    if (!page) {
      if constexpr (mark) {
        page = &pages_[id];
        if (!directory_.empty())
          directory_[static_cast<std::size_t>(id)] = page;
      } else {
        auto found = pages_.find(id);
        if (found == pages_.end())
          throw std::out_of_range("cell/gene pair missing from first pass");
        page = &found->second;
      }
    }
    return page;
  }

  template <bool mark, typename OutT, typename CountT>
  static void touch_entry(
      Page* page, std::uint64_t ukey, OutT* output, CountT const* counts, std::size_t index) {
    auto const word = (ukey >> 6) & 31;
    auto const mask = std::uint64_t{1} << (ukey & 63);
    if constexpr (mark) {
      page->bits[word] |= mask;
    } else {
      auto const bits = page->bits[word];
      if (!(bits & mask))
        throw std::out_of_range("cell/gene pair missing from first pass");
      auto& value =
          output[page->start + page->prefix[word] + __builtin_popcountll(bits & (mask - 1))];
      auto const increment = counts ? static_cast<std::int64_t>(counts[index]) : std::int64_t{1};
      if (increment < 0 || value < 0)
        throw std::invalid_argument("counts must be non-negative");
      if (increment > static_cast<std::int64_t>(std::numeric_limits<OutT>::max()) -
                          static_cast<std::int64_t>(value))
        throw std::overflow_error(sizeof(OutT) == 4 ? "cell/gene count exceeds int32"
                                                    : "cell/gene count exceeds int64");
      value = static_cast<OutT>(static_cast<std::int64_t>(value) + increment);
    }
  }

  template <bool mark>
  void visit(Input labels, Input genes, std::int32_t* output, std::int32_t const* counts) {
    if (mark != (size_.load(std::memory_order_acquire) < 0))
      throw std::logic_error("mark must precede nnz() and add must follow it");
    auto const n = labels.shape(0);
    if (n != genes.shape(0))
      throw std::invalid_argument("labels and genes must have equal length");
    if constexpr (mark) {
      maybe_build_directory_locked();
    }
    auto const* rows    = labels.data();
    auto const* columns = genes.data();
    auto const ugenes   = static_cast<std::uint64_t>(genes_);
    std::int64_t last   = -1;
    Page* page          = nullptr;
    for (std::size_t i = 0; i < n; ++i) {
      auto const row = rows[i], col = columns[i];
      if (col >= genes_)
        throw std::invalid_argument("gene_ids contains a value outside num_genes");
      if (row < -1 || row >= cells_)
        throw std::invalid_argument("cell ID outside matrix shape");
      if (row == -1 || col < 0)
        continue;
      auto const ukey = static_cast<std::uint64_t>(row) * ugenes + static_cast<std::uint64_t>(col);
      auto const id   = static_cast<std::int64_t>(ukey >> 11);
      if (id != last) {
        page = lookup_page<mark>(id);
        last = id;
      }
      touch_entry<mark>(page, ukey, output, counts, i);
    }
  }

  template <bool mark, typename IndPtrT, typename OutT, typename CountT>
  void visit_csr(IndPtrT const* indptr,
                 std::int32_t const* columns,
                 std::size_t nnz,
                 OutT* output,
                 CountT const* counts) {
    if (mark != (size_.load(std::memory_order_acquire) < 0))
      throw std::logic_error("mark must precede nnz() and add must follow it");
    if constexpr (mark) {
      maybe_build_directory_locked();
    }
    if (static_cast<std::int64_t>(indptr[0]) < 0 ||
        static_cast<std::int64_t>(indptr[cells_]) > static_cast<std::int64_t>(nnz))
      throw std::invalid_argument("CSR indptr out of range");
    auto const ugenes = static_cast<std::uint64_t>(genes_);
    std::int64_t last = -1;
    Page* page        = nullptr;
    for (std::int64_t cell = 0; cell < cells_; ++cell) {
      auto const beg = static_cast<std::int64_t>(indptr[cell]);
      auto const end = static_cast<std::int64_t>(indptr[cell + 1]);
      if (beg < 0 || end < beg || end > static_cast<std::int64_t>(nnz))
        throw std::invalid_argument("CSR indptr must be non-decreasing and within indices");
      if (beg == end)
        continue;
      auto const row_base = static_cast<std::uint64_t>(cell) * ugenes;
      for (std::int64_t p = beg; p < end; ++p) {
        auto const col = columns[p];
        if (col >= genes_)
          throw std::invalid_argument("gene_ids contains a value outside num_genes");
        if (col < 0)
          continue;
        auto const ukey = row_base + static_cast<std::uint64_t>(col);
        auto const id   = static_cast<std::int64_t>(ukey >> 11);
        if (id != last) {
          page = lookup_page<mark>(id);
          last = id;
        }
        touch_entry<mark>(page, ukey, output, counts, static_cast<std::size_t>(p));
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
  void mark_csr(CpuArray indptr, Input indices) {
    if (indptr.shape(0) != static_cast<std::size_t>(cells_) + 1)
      throw std::invalid_argument("indptr must have length cells + 1");
    std::lock_guard<std::mutex> lock(sizing_);
    if (indptr.dtype() == nb::dtype<std::int32_t>()) {
      visit_csr<true, std::int32_t, std::int32_t, std::int32_t>(
          static_cast<std::int32_t const*>(indptr.data()),
          indices.data(),
          indices.shape(0),
          nullptr,
          nullptr);
    } else if (indptr.dtype() == nb::dtype<std::int64_t>()) {
      visit_csr<true, std::int64_t, std::int32_t, std::int32_t>(
          static_cast<std::int64_t const*>(indptr.data()),
          indices.data(),
          indices.shape(0),
          nullptr,
          nullptr);
    } else {
      throw std::invalid_argument("indptr must be int32 or int64");
    }
  }
  std::int64_t nnz() {
    // A second caller waits for the size instead of sorting the same order.
    std::lock_guard<std::mutex> lock(sizing_);
    auto const cached = size_.load(std::memory_order_acquire);
    if (cached >= 0)
      return cached;
    std::pmr::vector<OrderedPage> ordered(order_.get_allocator());
    ordered.reserve(pages_.size());
    for (auto& [id, page] : pages_)
      ordered.push_back({id, &page});
    std::sort(ordered.begin(), ordered.end(), [](OrderedPage const& a, OrderedPage const& b) {
      return a.id < b.id;
    });
    std::int64_t size = 0;
    for (auto const& entry : ordered) {
      auto& page = *entry.page;
      page.start = size;
      for (int w = 0; w < Page::words; ++w) {
        page.prefix[w] = static_cast<std::uint16_t>(size - page.start);
        size += __builtin_popcountll(page.bits[w]);
      }
    }
    maybe_build_directory_locked();
    order_ = std::move(ordered);
    // layout() and add() take the plan from here on, and mark() no longer does.
    size_.store(size, std::memory_order_release);
    return size;
  }
  template <typename I>
  void layout(Vector<I> indptr, Vector<I> indices) {
    auto const total = size_.load(std::memory_order_acquire);
    if (total < 0 || indptr.size() != static_cast<std::size_t>(cells_) + 1 ||
        indices.size() != static_cast<std::size_t>(total))
      throw std::invalid_argument("layout needs buffers sized from nnz() and matrix shape");
    if (total > std::numeric_limits<I>::max())
      throw std::overflow_error("CSR offsets need int64");
    std::int64_t row = 0, base = 0, pos = 0;
    auto* offsets = indptr.data();
    auto* cols    = indices.data();
    offsets[0]    = 0;
    for (auto const& entry : order_) {
      auto const id    = entry.id;
      auto const& page = *entry.page;
      for (int w = 0; w < Page::words; ++w) {
        for (auto bits = page.bits[w]; bits; bits &= bits - 1) {
          auto const key = ((id << 5) | w) * 64 + __builtin_ctzll(bits);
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
    auto const total = size_.load(std::memory_order_acquire);
    if (total < 0 || output.size() != static_cast<std::size_t>(total) ||
        (counts && counts->size() != labels.size()))
      throw std::invalid_argument("output must have nnz() entries and counts must match labels");
    visit<false>(labels, genes, output.data(), counts ? counts->data() : nullptr);
  }
  void add_csr(CpuArray indptr, Input indices, CpuArray output, std::optional<CpuArray> counts) {
    auto const total = size_.load(std::memory_order_acquire);
    if (total < 0 || output.shape(0) != static_cast<std::size_t>(total) ||
        indptr.shape(0) != static_cast<std::size_t>(cells_) + 1 ||
        (counts && counts->shape(0) != indices.shape(0)))
      throw std::invalid_argument(
          "output must have nnz() entries, indptr cells + 1, and counts must match indices");
    auto dispatch_counts = [&](auto const* ip, auto* out_ptr) {
      using IndPtrT = std::remove_const_t<std::remove_pointer_t<decltype(ip)>>;
      using OutT    = std::remove_pointer_t<decltype(out_ptr)>;
      if (!counts) {
        visit_csr<false, IndPtrT, OutT, std::int32_t>(
            ip, indices.data(), indices.shape(0), out_ptr, nullptr);
      } else if (counts->dtype() == nb::dtype<std::int32_t>()) {
        visit_csr<false, IndPtrT, OutT, std::int32_t>(
            ip,
            indices.data(),
            indices.shape(0),
            out_ptr,
            static_cast<std::int32_t const*>(counts->data()));
      } else if (counts->dtype() == nb::dtype<std::int64_t>()) {
        visit_csr<false, IndPtrT, OutT, std::int64_t>(
            ip,
            indices.data(),
            indices.shape(0),
            out_ptr,
            static_cast<std::int64_t const*>(counts->data()));
      } else {
        throw std::invalid_argument("counts must be int32 or int64");
      }
    };
    auto dispatch_out = [&](auto const* ip) {
      if (output.dtype() == nb::dtype<std::int32_t>())
        dispatch_counts(ip, static_cast<std::int32_t*>(output.data()));
      else if (output.dtype() == nb::dtype<std::int64_t>())
        dispatch_counts(ip, static_cast<std::int64_t*>(output.data()));
      else
        throw std::invalid_argument("output must be int32 or int64");
    };
    if (indptr.dtype() == nb::dtype<std::int32_t>())
      dispatch_out(static_cast<std::int32_t const*>(indptr.data()));
    else if (indptr.dtype() == nb::dtype<std::int64_t>())
      dispatch_out(static_cast<std::int64_t const*>(indptr.data()));
    else
      throw std::invalid_argument("indptr must be int32 or int64");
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
      .def("mark_csr",
           &HostCSRPlan::mark_csr,
           "indptr"_a.noconvert(),
           "indices"_a.noconvert(),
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
           nb::call_guard<nb::gil_scoped_release>())
      .def("add_csr",
           &HostCSRPlan::add_csr,
           "indptr"_a.noconvert(),
           "indices"_a.noconvert(),
           "out_data"_a.noconvert(),
           "counts"_a.noconvert() = nb::none(),
           nb::call_guard<nb::gil_scoped_release>());
}
}  // namespace cuspa
