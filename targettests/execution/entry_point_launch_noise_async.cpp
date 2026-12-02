/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ --target density-matrix-cpu %s -o %t && %t | FileCheck %s
// clang-format on

#include <cstdio>
#include <cudaq.h>
#include <stdexcept>

// What a launch runs on and under is a property of its policy, not of the
// kernel: the QPU, the noise model, and whether the caller waits.

// The qubit is flipped and measured, so it reads 1 unless a noise model flips
// it back.
struct Flipped : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    log_output(b);
  }
};

static void show(const char *label, const std::vector<bool> &bits) {
  printf("%s:", label);
  for (bool b : bits)
    printf(" %d", static_cast<int>(b));
  printf("\n");
}

int main() {
  // A bit flip on every `x` that always happens.
  cudaq::bit_flip_channel flip(1.0);
  cudaq::noise_model noise;
  noise.add_all_qubit_channel<cudaq::types::x>(flip);

  show("ideal", cudaq::launch(cudaq::policy::run<bool>{3}, Flipped{}));

  show("noisy", cudaq::launch(cudaq::policy::run<bool>{3}.with_noise(noise),
                              Flipped{}));

  // The noise model was removed when the launch ended.
  show("ideal again", cudaq::launch(cudaq::policy::run<bool>{2}, Flipped{}));

  // Without waiting.
  auto pending = cudaq::launch_async(cudaq::policy::run<bool>{2}, Flipped{});
  show("async", pending.get());

  auto pendingNoisy = cudaq::launch_async(
      cudaq::policy::run<bool>{2}.with_noise(noise), Flipped{});
  show("async noisy", pendingNoisy.get());

  // An integer variable counts the shots.
  int count = 4;
  show("int count", cudaq::launch(cudaq::policy::run<bool>{count}, Flipped{}));

  // A QPU that is not there.
  try {
    cudaq::launch_async(cudaq::policy::run<bool>{1}.on_qpu(99), Flipped{});
    printf("invalid qpu: no error\n");
  } catch (const std::invalid_argument &) {
    printf("invalid qpu: caught\n");
  }
  return 0;
}

// CHECK: ideal: 1 1 1
// CHECK: noisy: 0 0 0
// CHECK: ideal again: 1 1
// CHECK: async: 1 1
// CHECK: async noisy: 0 0
// CHECK: int count: 1 1 1 1
// CHECK: invalid qpu: caught
