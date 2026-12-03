/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include <cstdlib>

// The tensornet backend samples all the PTSBE trajectories with one sampler.
// With the same seed, it must return the same counts as the generic path,
// which builds a new sampler for each trajectory.

CUDAQ_TEST(TensorNetPTSBETester, checkBatchMatchesGeneric) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(4);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    // Applied as a controlled tensor operator.
    x<cudaq::ctrl>(q[0], q[1], q[2]);
    ry(0.7, q[3]);
    x<cudaq::ctrl>(q[2], q[3]);
    mz(q);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.1));
  noise.add_all_qubit_channel("ry", cudaq::depolarization_channel(0.1));
  noise.add_all_qubit_channel("cx", cudaq::depolarization2(0.1));

  cudaq::ptsbe::sample_options options;
  options.shots = 2000;
  options.noise = noise;
  options.ptsbe.max_trajectories = 50;

  const auto run = [&](bool forceGeneric) {
    if (forceGeneric)
      setenv("CUDAQ_PTSBE_FORCE_GENERIC", "1", 1);
    else
      unsetenv("CUDAQ_PTSBE_FORCE_GENERIC");
    cudaq::set_random_seed(13);
    auto result = cudaq::ptsbe::sample(options, kernel);
    unsetenv("CUDAQ_PTSBE_FORCE_GENERIC");
    return result;
  };

  const auto batch = run(false);
  const auto generic = run(true);
  EXPECT_EQ(batch.get_total_shots(), 2000u);
  // More than one outcome, i.e., the noise has an effect.
  EXPECT_GT(batch.size(), 2u);
  EXPECT_EQ(batch.to_map(), generic.to_map());
}
