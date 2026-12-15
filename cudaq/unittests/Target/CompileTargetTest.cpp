/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Target/CompileTarget.h"
#include <functional>
#include <gtest/gtest.h>
#include <memory>

TEST(CompileTargetHash, CustomU3SynthesisReturnsDifferentSuccessiveHashes) {
  using cudaq::config::U3SynthesisFn;

  cudaq::config::QuakeUnmappedProfile profile;
  profile.u3Synthesis =
      U3SynthesisFn{.fn = std::make_shared<const U3SynthesisFn::Fn>(
                        [](double, double, double,
                           double) -> U3SynthesisFn::Result { return {}; })};

  cudaq::CompileTarget target;
  target.stages.push_back({.irOutputProfile = profile});

  std::hash<cudaq::CompileTarget> hash;
  EXPECT_NE(hash(target), hash(target));
}
