/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// [Begin PTSBE_Mid_Circuit]
#include "cudaq/ptsbe/PTSBESample.h"
#include <cudaq.h>

// Two rounds of a parity check, with the ancilla measured and reset each round.
auto kernel = []() __qpu__ {
  cudaq::qvector data(2);
  cudaq::qubit ancilla;
  x(data[0]);
  for (int round = 0; round < 2; ++round) {
    cx(data[0], ancilla);
    cx(data[1], ancilla);
    mz(ancilla);
    reset(ancilla);
  }
  mz(data);
};

int main() {
  // Bit flip after `x(data[0])` with probability 0.2.
  cudaq::ptsbe::sample_options opts;
  opts.shots = 10000;
  opts.noise.add_channel<cudaq::types::x>({0}, cudaq::bit_flip_channel(0.2));
  opts.ptsbe.explicit_measurements = true;

  auto result = cudaq::ptsbe::sample(opts, kernel);
  result.dump();
}
// [End PTSBE_Mid_Circuit]
