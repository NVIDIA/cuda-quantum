/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <type_traits>
#include <vector>

namespace cudaq::detail {

// NOTE: `log_output` is an implementation detail of the compiler and of
// `cudaq::run`. It is not part of the CUDA-Q API. Users should not call it, and
// it may change or be removed without notice.

/// A value that a kernel may log is a value that it may return: an arithmetic
/// type, a `std::vector` of such a value, or a struct of such values, nested
/// as deeply as the kernel likes, and bottoming out at arithmetic types.
///
/// C++ cannot list the members of a struct, so this checks that a struct is an
/// aggregate and leaves the check of its members to the bridge. The bridge
/// rejects a value of a type that it cannot lower, and a value that is
/// quantum.
template <typename T>
struct is_loggable
    : std::bool_constant<std::is_arithmetic_v<T> ||
                         (std::is_class_v<T> && std::is_aggregate_v<T>)> {};
template <typename T, typename Alloc>
struct is_loggable<std::vector<T, Alloc>> : is_loggable<std::remove_cv_t<T>> {};

/// A type that `log_output` takes.
template <typename T>
concept LoggableOutput = is_loggable<std::remove_cvref_t<T>>::value;

/// Make \p value observable to the outside of a kernel. The value is recorded
/// to the output of the kernel's launch, as the value that a kernel returns is.
///
/// For internal use only; users should not call this function.
///
/// In a kernel, the bridge lowers a call of this function to `quake.evince`.
/// This is how a kernel written in C++ says that a value is part of its
/// output without returning it, as the kernel that `cudaq::run` creates around
/// the kernel it runs does. Elsewhere, the function does nothing. The value is
/// taken by reference so that logging a vector or a struct does not copy it.
template <LoggableOutput T>
void log_output(const T &value) {
  (void)value;
}

} // namespace cudaq::detail
