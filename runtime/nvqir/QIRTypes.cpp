/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "QIRTypes.h"
#include "NVQIRUtil.h"
#include "common/FmtCore.h"
#include "cudaq/runtime/logger/logger.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

extern "C" {
extern bool initialized;
extern bool verbose;
}

namespace {
std::size_t checkedByteSize(std::size_t itemCount, int itemSize) {
  if (itemSize <= 0)
    throw std::invalid_argument("Array element size must be positive.");

  const auto elementSize = static_cast<std::size_t>(itemSize);
  const auto maxStorageSize = std::vector<std::int8_t>().max_size();
  if (itemCount > maxStorageSize / elementSize)
    throw std::length_error(
        "Array byte size exceeds the maximum supported size.");

  return itemCount * elementSize;
}
} // namespace

nvqir::ArrayTracker &nvqir::ArrayTracker::getInstance() {
  static thread_local nvqir::ArrayTracker instance;
  return instance;
}

// Track the given array
void nvqir::ArrayTracker::track(Array *arr) {
  if (use_set)
    allocated_arrays.insert(arr);
  else
    recent_arrays.push_back(arr);
}
// Untrack the given array (manually delete outside)
void nvqir::ArrayTracker::untrack(Array *arr) {
  if (arr == nullptr)
    return;

  if (!use_set && recent_arrays.size() > maxScannedArrays) {
    allocated_arrays.reserve(recent_arrays.size());
    allocated_arrays.insert(recent_arrays.begin(), recent_arrays.end());
    recent_arrays.clear();
    use_set = true;
  }

  if (use_set) {
    if (!allocated_arrays.erase(arr))
      CUDAQ_WARN("Attempting to untrack an Array that is not tracked.");
    return;
  }

  // Newest arrays are usually released first.
  auto it = std::find(recent_arrays.rbegin(), recent_arrays.rend(), arr);
  if (it == recent_arrays.rend()) {
    CUDAQ_WARN("Attempting to untrack an Array that is not tracked.");
    return;
  }
  *it = recent_arrays.back();
  recent_arrays.pop_back();
}

// Clean up all tracked arrays
void nvqir::ArrayTracker::clear() {
  CUDAQ_INFO("Cleaning up {} allocated arrays",
             recent_arrays.size() + allocated_arrays.size());

  for (auto arr : recent_arrays)
    delete arr;
  recent_arrays.clear();
  // Clearing the set touches every bucket, so skip it when unused.
  if (use_set) {
    for (auto arr : allocated_arrays)
      delete arr;
    allocated_arrays.clear();
    use_set = false;
  }
}

std::int8_t *Array::operator[](std::size_t index) {
  // Check the element index before computing a potentially overflowing byte
  // offset.
  if (index >= size())
    throw std::runtime_error(
        fmt::format("Provided index [{}] >= array size [{}]", index, size()));
  return &storage.at(index * element_size_bytes);
}
// Ctors
// Default items are pointers.
Array::Array(std::size_t _nitems, int _item_size)
    : element_size_bytes(_item_size),
      // Initialized to zero
      storage(checkedByteSize(_nitems, _item_size), 0) {}

Array::Array(const Array &other)
    : element_size_bytes(other.element_size_bytes), storage(other.storage) {}

void Array::append(const Array &other) {
  if (other.element_size_bytes != element_size_bytes) {
    throw std::runtime_error("Cannot append Arrays of different types.");
  }

  storage.insert(storage.end(), other.storage.begin(), other.storage.end());
}

void Array::add_element() {
  const auto elementSize = static_cast<std::size_t>(element_size_bytes);
  const auto maxStorageSize = storage.max_size();
  if (elementSize > maxStorageSize ||
      storage.size() > maxStorageSize - elementSize)
    throw std::length_error("Array size exceeds the maximum supported size.");
  storage.resize(storage.size() + elementSize);
}

std::size_t Array::size() const { return storage.size() / element_size_bytes; }
void Array::clear() { storage.clear(); }
int Array::element_size() const { return element_size_bytes; }

Array::~Array() { clear(); }

// Slice a range of qubits from an array.
// Note: the qubits are referenced (copy pointers), not created new ones.
Array *sliceArrayRange(Array *in_array, const Range &in_range) {
  const bool is_fwd_range = in_range.step > 0;

  const auto convertIndex = [&](std::int64_t in_rawIdx) -> std::int64_t {
    if (in_rawIdx >= 0) {
      return in_rawIdx;
    }
    // Negative-based index:
    // in_rawIdx = -1 => size - 1 (last element)
    std::int64_t result = in_array->size() + in_rawIdx;
    if (result < 0) {
      throw std::invalid_argument("range");
    }
    return result;
  };

  // Convert to absolute index.
  const auto start_idx = convertIndex(in_range.start);
  const auto end_idx = convertIndex(in_range.end);
  Array *result = new Array(0, sizeof(Qubit *));
  nvqir::ArrayTracker::getInstance().track(result);
  if (is_fwd_range) {
    if (start_idx > end_idx) {
      return result;
    }

    assert(in_range.step > 0);

    for (std::int64_t i = start_idx; i <= end_idx; i += in_range.step) {
      Qubit *qubit = *reinterpret_cast<Qubit **>((*in_array)[i]);
      result->add_element();
      auto arrayPtr = (*result)[result->size() - 1];
      *reinterpret_cast<Qubit **>(arrayPtr) = qubit;
    }
    return result;
  }

  if (start_idx < end_idx) {
    return result;
  }

  assert(in_range.step < 0);
  for (std::int64_t i = start_idx; i >= end_idx; i += in_range.step) {
    auto qubit = *reinterpret_cast<Qubit **>((*in_array)[i]);
    result->add_element();
    auto arrayPtr = (*result)[result->size() - 1];
    *reinterpret_cast<Qubit **>(arrayPtr) = qubit;
  }
  return result;
}

namespace nvqir {
Array *vectorSizetToArray(std::vector<std::size_t> &);
}

extern "C" {

Array *__quantum__rt__array_create_1d(std::int32_t itemSizeInBytes,
                                      std::int64_t count_items) {
  if (count_items < 0)
    throw std::invalid_argument("Array element count cannot be negative.");
  if (static_cast<std::uint64_t>(count_items) >
      std::numeric_limits<std::size_t>::max())
    throw std::length_error(
        "Array element count exceeds the maximum supported size.");

  auto *array =
      new Array(static_cast<std::size_t>(count_items), itemSizeInBytes);
  nvqir::ArrayTracker::getInstance().track(array);
  return array;
}

std::int8_t *__quantum__rt__array_get_element_ptr_1d(Array *q,
                                                     std::uint64_t idx) {
  Array &arr = *q;
  std::int8_t *ptr = arr[idx];
  return ptr;
}

std::int64_t __quantum__rt__array_get_size_1d(Array *state1) {
  if (state1 == nullptr)
    return 0;

  return state1->size();
}
Array *__quantum__rt__array_slice(Array *array, std::int32_t dim,
                                  std::int64_t range_start,
                                  std::int64_t range_step,
                                  std::int64_t range_end) {
  return quantum__rt__array_slice(array, dim,
                                  {range_start, range_step, range_end});
}

Array *__quantum__rt__array_slice_1d(Array *array, std::int64_t range_start,
                                     std::int64_t range_step,
                                     std::int64_t range_end) {
  return __quantum__rt__array_slice(array, 0, range_start, range_step,
                                    range_end);
}

Array *quantum__rt__array_slice(Array *array, std::int32_t dim, Range range) {
  return sliceArrayRange(array, range);
}

Array *__quantum__rt__array_concatenate(Array *head, Array *tail) {
  if (head && tail) {
    auto *resultArray = new Array(*head);
    nvqir::ArrayTracker::getInstance().track(resultArray);
    resultArray->append(*tail);
    return resultArray;
  }

  return nullptr;
}
Array *__quantum__rt__array_copy(Array *array, bool forceNewInstance) {
  if (array && forceNewInstance) {
    auto *newArray = new Array(*array);
    nvqir::ArrayTracker::getInstance().track(newArray);
    return newArray;
  }

  if (!array) {
    return nullptr;
  }

  return array;
}
void __quantum__rt__array_release(Array *a) {
  nvqir::ArrayTracker::getInstance().untrack(a);
  delete a;
}

void __nvqir_cleanupArrays() { nvqir::ArrayTracker::getInstance().clear(); }
}
