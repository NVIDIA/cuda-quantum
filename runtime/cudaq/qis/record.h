/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <stdexcept>

namespace cudaq {

/// @brief Publish a classical value from a kernel as one record.
///
/// The value is captured where the call executes. Each execution of a call
/// appends one record to the output of the enclosing `cudaq::launch`, in
/// program order. Measurement results are recorded as Booleans; recording a
/// qubit is an error. The label, when given, must be a string literal.
///
/// Kernels are compiled by `nvq++`; there is no library-mode implementation.
template <typename T>
void record([[maybe_unused]] const T &value) {
  throw std::runtime_error("cudaq::record is not supported in library mode.");
}

template <typename T>
void record([[maybe_unused]] const T &value,
            [[maybe_unused]] const char *label) {
  throw std::runtime_error("cudaq::record is not supported in library mode.");
}

} // namespace cudaq
