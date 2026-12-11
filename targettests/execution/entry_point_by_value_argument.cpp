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

// A kernel is launched once per shot (`run`), or once and then once per shot if
// it cannot be sampled at the end (`sample`). An argument that the kernel takes
// by value must reach every launch intact: forwarding it as an rvalue would let
// the first launch move it out, and the later ones would see it empty. A
// `pauli_word` makes it visible. exp(i XY) takes |00> to |11> with probability
// sin(1)^2, about 0.71, and an empty word leaves |00>.

struct rotate : cudaq::EntryPoint<std::vector<bool>> {
  void operator()(cudaq::pauli_word w) __qpu__ {
    cudaq::qvector q(2);
    cudaq::exp_pauli(1.0, q, w);
    log_output(cudaq::to_bools(mz(q)));
  }
};

int main() {
  auto bits = cudaq::run(200, rotate{}, cudaq::pauli_word{"XY"});
  std::size_t ones = 0;
  for (auto &b : bits)
    ones += b[0] && b[1];
  // Every shot sees the word: about 140 of 200, never close to 0.
  printf("run: %s\n", ones > 80 ? "rotated" : "empty word");

  auto counts = cudaq::sample(1000, rotate{}, cudaq::pauli_word{"XY"});
  printf("sample: %s\n", counts.count("11") > 400 ? "rotated" : "empty word");
  return 0;
}

// CHECK: run: rotated
// CHECK: sample: rotated
