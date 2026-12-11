/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

#include <cstdio>
#include <cudaq.h>

// A qubit that is used again after the logged measurement cannot have its
// measurement deferred to the end of the kernel: the bits of the two qubits
// would be drawn independently. `sample` runs the shots one by one then, and
// the Bell pair is only ever 00 or 11.
struct Reuse : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    bool b0 = mz(q[0]);
    x(q[0]); // the measured qubit changes: deferring would log its new value.
    bool b1 = mz(q[1]);
    std::vector<bool> bits(2);
    bits[0] = b0;
    bits[1] = b1;
    log_output(bits);
  }
};

int main() {
  auto counts = cudaq::sample(200, Reuse{});
  printf("outcomes: %zu\n", counts.size());
  printf("only correlated: %d\n",
         counts.count("01") + counts.count("10") == 0 ? 1 : 0);
  return 0;
}

// CHECK: outcomes: 2
// CHECK: only correlated: 1
