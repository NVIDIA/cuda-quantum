/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

// Testing `cudaq::contrib::draw` with apply_noise. Currently the noise is never
// displayed, but whether a warning is produced depends on whether a noise model
// was set (fair enough).

#include <cudaq.h>
#include <cudaq/algorithms/draw.h>
#include <iostream>

struct noisy_kernel {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    cudaq::apply_noise<cudaq::bit_flip_channel>(0.25, q);
  }
};

int main() {
  // No noise model anywhere: the channel is dropped with a warning.
  std::cout << cudaq::contrib::draw(noisy_kernel{}) << '\n';

  // With a noise model registered on the platform, the channel is resolved
  // (and captured in the trace as a Noise instruction), but it is still not
  // drawn.
  cudaq::noise_model noise;
  noise.register_channel<cudaq::bit_flip_channel>();
  cudaq::set_noise(noise);
  std::cout << cudaq::contrib::draw(noisy_kernel{}) << '\n';

  return 0;
}

// The first draw has no noise model anywhere: the channel is dropped with a
// warning.
// CHECK: apply_noise called but no noise model provided.
// CHECK:      ╭───╮
// CHECK: q0 : ┤ x ├
// CHECK:      ╰───╯

// The second draw resolves the channel against the platform's noise model: no
// warning, but the channel is still not drawn.
// CHECK-NOT: apply_noise called but no noise model
// CHECK:      ╭───╮
// CHECK: q0 : ┤ x ├
// CHECK:      ╰───╯
// CHECK-NOT: bit_flip
