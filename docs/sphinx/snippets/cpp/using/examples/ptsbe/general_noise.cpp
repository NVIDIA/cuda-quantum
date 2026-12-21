/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// [Begin PTSBE_General_Noise]
#include "cudaq/ptsbe/PTSBESample.h"
#include <cudaq.h>

auto kernel = []() __qpu__ {
  cudaq::qvector q(2);
  x(q[0]);
  cx(q[0], q[1]);
  mz(q);
};

int main() {
  // Amplitude damping after `x(q[0])`: the qubit decays to 0 with
  // probability 0.2.
  cudaq::ptsbe::sample_options opts;
  opts.shots = 10000;
  opts.noise.add_channel<cudaq::types::x>(
      {0}, cudaq::amplitude_damping_channel(0.2));

  auto result = cudaq::ptsbe::sample(opts, kernel);
  result.dump();
}
// [End PTSBE_General_Noise]
