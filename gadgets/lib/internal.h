/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Helpers shared by the library's sources; not installed.
namespace cudaq::gadgets {
inline namespace v0 {

/// Floating-point tolerance per term summed, for unitarity and probability
/// checks.
// TODO: Make the tolerance configurable.
inline constexpr double tolerance = 1e-12;

/// The pointer, unless it is null; then throws std::invalid_argument naming
/// what.
template <typename T>
const std::shared_ptr<T> &non_null(const std::shared_ptr<T> &ptr,
                                   const std::string &what) {
  if (!ptr)
    throw std::invalid_argument(what + " is null");
  return ptr;
}

/// The rank of rows, bit vectors of equal size, over GF(2).
std::size_t gf2_rank(std::vector<std::vector<bool>> rows);

} // namespace v0
} // namespace cudaq::gadgets
