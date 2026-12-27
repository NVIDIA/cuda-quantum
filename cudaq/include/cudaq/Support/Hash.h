/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <concepts>
#include <cstddef>
#include <functional>
#include <optional>
#include <type_traits>
#include <variant>
#include <vector>

namespace cudaq {

template <typename T>
concept Hashable = requires(const T &value) {
  { std::hash<T>{}(value) } -> std::same_as<std::size_t>;
};

/// A generalization of `std::hash` for types that may hold un-hash-able
/// instances.
///
/// Every `std::hash`-able type is automatically `fallible_hash`-able.
template <typename T>
struct fallible_hash {
  std::optional<std::size_t> operator()(const T &value) const
    requires Hashable<T>
  {
    return std::hash<T>{}(value);
  }
};

template <typename T>
concept FallibleHashable = requires(const T &value) {
  {
    cudaq::fallible_hash<T>{}(value)
  } -> std::same_as<std::optional<std::size_t>>;
};

namespace detail {

inline void hashCombineHelper(std::size_t &seed, std::size_t hash) {
  seed ^= hash + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

/// Combine \p val into an existing hash \p seed (boost-style).
///
/// `T` is hashed with either `std::hash` or `cudaq::fallible_hash`, depending
/// on whether \p seed is a `std::optional` type.
template <Hashable T>
void hashCombine(std::size_t &seed, const T &val) {
  hashCombineHelper(seed, std::hash<T>{}(val));
}
template <FallibleHashable T>
void hashCombine(std::optional<std::size_t> &seed, const T &val) {
  if (!seed.has_value())
    return;
  auto hash = fallible_hash<T>{}(val);
  if (!hash) {
    seed = std::nullopt;
    return;
  }
  hashCombineHelper(*seed, *hash);
}

/// Wrap `T` in `std::optional` if `SupportsNullopt` is true.
template <bool SupportsNullopt, typename T>
using MaybeOptional = std::conditional_t<SupportsNullopt, std::optional<T>, T>;

/// Hash an arbitrary list of values into a single seed.
///
/// `Args` are hashed with either `std::hash` or `cudaq::fallible_hash`,
/// depending on the value of  `SupportsNullopt`.
template <bool SupportsNullopt = false, typename... Args>
MaybeOptional<SupportsNullopt, std::size_t> hashVal(const Args &...args) {
  MaybeOptional<SupportsNullopt, std::size_t> seed = 0;
  (hashCombine(seed, args), ...);
  return seed;
}

} // namespace detail

template <typename T>
struct fallible_hash<std::vector<T>> {
  std::optional<std::size_t> operator()(const std::vector<T> &values) const {
    std::optional<std::size_t> seed = 0;
    for (const auto &value : values) {
      detail::hashCombine(seed, value);
      if (!seed.has_value())
        break;
    }
    return seed;
  }
};

template <typename T>
struct fallible_hash<std::optional<T>> {
  std::optional<std::size_t> operator()(const std::optional<T> &value) const {
    if (!value)
      return detail::hashVal(false);
    return detail::hashVal<true>(true, *value);
  }
};

template <typename... Ts>
struct fallible_hash<std::variant<Ts...>> {
  std::optional<std::size_t>
  operator()(const std::variant<Ts...> &value) const {
    return std::visit(
        [&](const auto &alternative) {
          return detail::hashVal<true>(value.index(), alternative);
        },
        value);
  }
};

} // namespace cudaq
