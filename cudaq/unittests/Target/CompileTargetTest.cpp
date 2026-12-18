/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Target/CompileTarget.h"
#include "cudaq/Support/Hash.h"
#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace {

/// A type whose hash always fails.
struct Unhashable {};

} // namespace

template <>
struct cudaq::fallible_hash<Unhashable> {
  std::optional<std::size_t> operator()(const Unhashable &) const {
    return std::nullopt;
  }
};

TEST(FallibleHash, DefersToStdHash) {
  EXPECT_EQ(cudaq::fallible_hash<std::string>{}("abc"),
            std::hash<std::string>{}("abc"));
}

// `SupportsNullopt` switches `hashVal` between `std::hash` and `fallible_hash`.
static_assert(std::is_same_v<decltype(cudaq::detail::hashVal(1)), std::size_t>);
static_assert(std::is_same_v<decltype(cudaq::detail::hashVal<true>(1)),
                             std::optional<std::size_t>>);
static_assert(cudaq::FallibleHashable<cudaq::CompileTarget>);

TEST(FallibleHash, HashValFailsIfAnyValueFails) {
  EXPECT_TRUE(cudaq::detail::hashVal<true>(1, std::string("a")));
  EXPECT_FALSE(cudaq::detail::hashVal<true>(1, Unhashable{}, std::string("a")));
}

TEST(FallibleHash, Containers) {
  using cudaq::fallible_hash;
  EXPECT_TRUE(fallible_hash<std::vector<int>>{}({1, 2}));
  EXPECT_FALSE(fallible_hash<std::vector<Unhashable>>{}({Unhashable{}}));
  EXPECT_TRUE(fallible_hash<std::vector<Unhashable>>{}({}));

  EXPECT_TRUE(fallible_hash<std::optional<Unhashable>>{}(std::nullopt));
  EXPECT_FALSE(fallible_hash<std::optional<Unhashable>>{}(Unhashable{}));

  using Var = std::variant<int, Unhashable>;
  EXPECT_TRUE(fallible_hash<Var>{}(Var{1}));
  EXPECT_FALSE(fallible_hash<Var>{}(Var{Unhashable{}}));

  // The active alternative's index contributes to the hash.
  using SameTypes = std::variant<int, int>;
  EXPECT_NE(fallible_hash<SameTypes>{}(SameTypes{std::in_place_index<0>, 1}),
            fallible_hash<SameTypes>{}(SameTypes{std::in_place_index<1>, 1}));
}

TEST(CompileTargetHash, CustomU3SynthesisIsUnhashable) {
  using cudaq::config::U3SynthesisFn;

  cudaq::config::QuakeUnmappedProfile profile;
  cudaq::CompileTarget target;
  target.stages.push_back({.irOutputProfile = profile});

  const cudaq::fallible_hash<cudaq::CompileTarget> hash;
  const auto plainHash = hash(target);
  ASSERT_TRUE(plainHash);
  EXPECT_EQ(plainHash, hash(target));

  profile.u3Synthesis =
      U3SynthesisFn{.fn = std::make_shared<const U3SynthesisFn::Fn>(
                        [](double, double, double,
                           double) -> U3SynthesisFn::Result { return {}; })};

  target.stages[0].irOutputProfile = profile;
  EXPECT_FALSE(hash(target));
}
