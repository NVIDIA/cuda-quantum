/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/RecordDecoder.h"
#include <array>
#include <cstddef>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudaq {

namespace detail {

template <typename T>
struct is_std_vector : std::false_type {};
template <typename T, typename A>
struct is_std_vector<std::vector<T, A>> : std::true_type {};

template <typename T>
struct is_std_array : std::false_type {};
template <typename T, std::size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

template <typename T>
struct is_std_tuple : std::false_type {};
template <typename... Ts>
struct is_std_tuple<std::tuple<Ts...>> : std::true_type {};
template <typename A, typename B>
struct is_std_tuple<std::pair<A, B>> : std::true_type {};

template <typename T>
inline constexpr bool always_false = false;

[[noreturn]] inline void recordTypeMismatch(const char *wanted) {
  throw std::runtime_error(std::string("the record cannot be read as ") +
                           wanted);
}

/// Convert a recorded value to \p T, throwing `std::runtime_error` when the
/// value does not have the shape or range of \p T.
template <typename T>
T recordValueAs(const records::Value &v) {
  using Kind = records::Value::Kind;
  if constexpr (std::is_same_v<T, bool>) {
    if (v.kind != Kind::Bool)
      recordTypeMismatch("a bool");
    return v.b;
  } else if constexpr (std::is_integral_v<T>) {
    if (v.kind != Kind::Int)
      recordTypeMismatch("an integer");
    // Integers are recorded as two's complement, so an unsigned type also
    // accepts the negative values that are its same-width signed counterpart.
    bool fits = std::in_range<T>(v.i);
    if constexpr (std::is_unsigned_v<T>)
      fits = fits || std::in_range<std::make_signed_t<T>>(v.i);
    if (!fits)
      recordTypeMismatch("an integer of this width");
    return static_cast<T>(v.i);
  } else if constexpr (std::is_floating_point_v<T>) {
    if (v.kind != Kind::Float)
      recordTypeMismatch("a floating-point number");
    return static_cast<T>(v.d);
  } else if constexpr (is_std_vector<T>::value) {
    if (v.kind != Kind::Array)
      recordTypeMismatch("a vector");
    T out;
    out.reserve(v.items.size());
    for (auto &item : v.items)
      out.push_back(recordValueAs<typename T::value_type>(item));
    return out;
  } else if constexpr (is_std_array<T>::value) {
    if (v.kind != Kind::Array || v.items.size() != std::tuple_size_v<T>)
      recordTypeMismatch("an array of this size");
    T out{};
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = recordValueAs<typename T::value_type>(v.items[i]);
    return out;
  } else if constexpr (is_std_tuple<T>::value) {
    if (v.kind != Kind::Tuple || v.items.size() != std::tuple_size_v<T>)
      recordTypeMismatch("a tuple of this size");
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return T{recordValueAs<std::tuple_element_t<I, T>>(v.items[I])...};
    }(std::make_index_sequence<std::tuple_size_v<T>>{});
  } else {
    static_assert(always_false<T>, "unsupported record type");
  }
}

} // namespace detail

/// @brief One classical value published by a kernel with `cudaq::record`, or a
/// batch.
///
/// For a batch, `value.kind` is `Batch`, `value.i` is the number of shots
/// requested, and `value.shots` holds the shots that were run, each with the
/// records it published.
struct launch_record {
  /// The label given to `cudaq::record`, if any.
  std::optional<std::string> label;
  /// The recorded value.
  records::Value value;

  /// Read the value as \p T. Supported types are `bool`, integral and
  /// floating-point types, `std::vector`, `std::array`, `std::tuple` and
  /// `std::pair` of these. Throws `std::runtime_error` when the value does not
  /// fit \p T.
  template <typename T>
  T as() const {
    return detail::recordValueAs<T>(value);
  }
};

enum class launch_status { succeeded, failed, indeterminate };

/// @brief The records of one kernel execution and how it ended.
struct launch_result {
  launch_status status = launch_status::indeterminate;
  /// Why the execution failed, if it did.
  std::optional<std::string> error;
  /// The complete records the execution produced, in order. After a failure,
  /// these are the records produced before it.
  std::vector<launch_record> records;

  bool succeeded() const { return status == launch_status::succeeded; }

  /// Throw `std::runtime_error` unless the execution succeeded.
  void throw_if_failed() const {
    if (status == launch_status::succeeded)
      return;
    throw std::runtime_error(
        error ? *error
              : std::string("the kernel execution did not complete "
                            "successfully"));
  }
};

/// @brief A kernel execution in flight, returned by `cudaq::launch`.
class launch_handle {
public:
  explicit launch_handle(std::future<launch_result> future)
      : future(std::move(future)) {}

  /// Wait for the execution to finish and return its result. Can be called
  /// once.
  launch_result get() { return future.get(); }

  /// Whether `get` can still be called.
  bool valid() const { return future.valid(); }

private:
  std::future<launch_result> future;
};

} // namespace cudaq
