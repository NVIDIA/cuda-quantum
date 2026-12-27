/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ --target density-matrix-cpu %s -o %t && %t | FileCheck %s
// clang-format on

// Regression test for a bug in the density matrix simulator, where the qubit
// ordering flipped after resizing the density matrix with new qubits.

#include <cstdio>
#include <cudaq.h>

// Returns the measured bits packed into an integer, most significant first.
struct test_resizing {
  int operator()() __qpu__ {
    // Start with an initial allocation of 2 qubits.
    cudaq::qvector q(2);
    cudaq::x(q);
    auto result = mz(q[0]);
    auto result1 = mz(q[1]);
    int bits = 0;
    if (result)
      bits += 0b1000;
    if (result1)
      bits += 0b0100;
    if (result && result1) {
      // Allocate two more qubits mid-circuit.
      cudaq::qvector q2(2);
      auto result2 = mz(q2);
      if (result2[0])
        bits += 0b0010;
      if (result2[1])
        bits += 0b0001;
    }
    return bits;
  }
};

int main() {
  constexpr std::size_t shots = 100;
  auto results = cudaq::run(shots, test_resizing{});
  if (results.size() != shots) {
    printf("FAILED! Expected %zu shots. Got %zu\n", shots, results.size());
    return 1;
  }
  // Expect both initial qubits in |1> and both new qubits in |0>: 0b1100.
  for (int bits : results) {
    if (bits != 0b1100) {
      printf("FAILED! Unexpected measurement results: %d\n", bits);
      return 1;
    }
  }
  printf("success\n");
  return 0;
}

// CHECK: success
