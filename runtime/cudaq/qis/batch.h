/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <cstddef>
#include <stdexcept>

namespace cudaq {

/// @brief Run a kernel \p count times, as independent executions.
///
/// Every execution is a shot of the kernel with the same \p args, which are
/// evaluated once when the batch starts. What a shot records is published in
/// the output of the enclosing `cudaq::launch` as part of that shot, together
/// with whether it succeeded. A shot that fails does not stop the others. A
/// value that the kernel returns is not published; record it instead.
///
/// \p kernel must be a direct reference to a `__qpu__` function or functor.
///
/// Kernels are compiled by `nvq++`; there is no library-mode implementation.
template <typename Kernel, typename... Args>
void batch(Kernel &&, std::size_t, Args &&...) {
  throw std::runtime_error("cudaq::batch is not supported in library mode.");
}

} // namespace cudaq
