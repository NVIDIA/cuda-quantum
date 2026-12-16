/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>

// A std::vector<bool> member stores bits and is larger than other vectors. It
// must reach the kernel intact, with the members around it, on the simulator
// and when the arguments are synthesized into the kernel.
struct F {
  int a;
  std::vector<bool> f;
  int b;
};

struct read_flags : cudaq::EntryPoint<int> {
  void operator()(F s) __qpu__ {
    int r = 1000 * s.a + 100 * s.b + 10 * s.f.size();
    if (s.f[1])
      r += 1;
    log_output(r);
  }
};

int main() {
  F flags{3, {false, true, true}, 7};
  printf("flags: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, read_flags{}, flags)[0]);
  return 0;
}

// CHECK: flags: 3731
