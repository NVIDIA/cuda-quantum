/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "Yaml/v2/ProfileYaml.h"
#include "cudaq/Target/Profile/QuakeUnmappedProfile.h"
#include <optional>
#include <string>
#include <vector>

template <>
struct rfl::Reflector<cudaq::config::CostModel> {
  using ReflType = std::string;
  static cudaq::config::CostModel to(const std::string &name) {
    return cudaq::config::detail::enumFromYamlName<cudaq::config::CostModel>(
        name);
  }
  static std::string from(const cudaq::config::CostModel &value) {
    switch (value) {
    case cudaq::config::CostModel::t_count:
      return "t-count";
    case cudaq::config::CostModel::two_qubit_gate_count:
      return "two-qubit-gate-count";
    case cudaq::config::CostModel::gate_count:
      return "gate-count";
    }
    cudaq::config::detail::unknownEnumerator();
  }
};

template <>
struct rfl::Reflector<cudaq::config::LoopUnrolling> {
  using ReflType = std::string;
  static cudaq::config::LoopUnrolling to(const std::string &name) {
    return cudaq::config::detail::enumFromYamlName<
        cudaq::config::LoopUnrolling>(name);
  }
  static std::string from(const cudaq::config::LoopUnrolling &value) {
    switch (value) {
    case cudaq::config::LoopUnrolling::all:
      return "all";
    case cudaq::config::LoopUnrolling::index_use:
      return "index-use";
    }
    cudaq::config::detail::unknownEnumerator();
  }
};

template <>
struct rfl::Reflector<cudaq::config::MeasurementForm> {
  using ReflType = std::string;
  static cudaq::config::MeasurementForm to(const std::string &name) {
    return cudaq::config::detail::enumFromYamlName<
        cudaq::config::MeasurementForm>(name);
  }
  static std::string from(const cudaq::config::MeasurementForm &value) {
    switch (value) {
    case cudaq::config::MeasurementForm::any:
      return "any";
    case cudaq::config::MeasurementForm::single_qubit:
      return "single-qubit";
    }
    cudaq::config::detail::unknownEnumerator();
  }
};

/// YAML form of `QuakeUnmappedProfile`. Every option may be omitted and then
/// takes the profile's default.
template <>
struct cudaq::config::v2::ProfileYaml<cudaq::config::QuakeUnmappedProfile> {
  struct Yaml {
    using Tag = rfl::Literal<QuakeUnmappedProfile::name>;
    struct Options {
      rfl::DefaultVal<std::vector<std::string>> basisGates =
          QuakeUnmappedProfile{}.basisGates;
      rfl::DefaultVal<double> approximationTolerance =
          QuakeUnmappedProfile{}.approximationTolerance;
      std::optional<CostModel> costModel;
      rfl::DefaultVal<LoopUnrolling> unrollLoops =
          QuakeUnmappedProfile{}.unrollLoops;
      rfl::DefaultVal<unsigned> maxUnrollIterations =
          QuakeUnmappedProfile{}.maxUnrollIterations;
      rfl::DefaultVal<MeasurementForm> measurementType =
          QuakeUnmappedProfile{}.measurementType;
      rfl::DefaultVal<bool> resetAfterMeasure =
          QuakeUnmappedProfile{}.resetAfterMeasure;
    };
    rfl::DefaultVal<Options> options;
  };
  // Checks that the options and the profile have the same number of fields,
  // so that a profile field without a YAML option fails the build. The `+ 1`
  // is `u3Synthesis`, which is set from Python only.
  static_assert(rfl::named_tuple_t<Yaml::Options>::size() + 1 ==
                rfl::named_tuple_t<QuakeUnmappedProfile>::size());

  static QuakeUnmappedProfile to(const Yaml &yaml);
  static Yaml from(const QuakeUnmappedProfile &profile);
};
