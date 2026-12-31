/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Every shot of a run uses the same arguments. An argument that is passed as an
// rvalue must therefore not be moved from by the first shot: the kernel of the
// second shot would see an empty vector.

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: nvq++ -DWITH_NOISE --target density-matrix-cpu %s -o %t && %t | FileCheck %s --check-prefixes=CHECK,NOISE
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>

#include <cstdio>
#include <vector>

__qpu__ int count_elements(std::vector<int> v) { return v.size(); }

void show(const std::vector<int> &results) {
  for (auto r : results)
    printf("%d ", r);
  printf("\n");
}

int main() {
  // The argument is a temporary.
  show(cudaq::run(3, count_elements, std::vector<int>{1, 2, 3}));
  // CHECK: 3 3 3

  // The same for an asynchronous run.
  auto future =
      cudaq::run_async(0, 3, count_elements, std::vector<int>{1, 2, 3});
  show(future.get());
  // CHECK: 3 3 3

  // A named variable is copied for every shot, and is still intact.
  std::vector<int> named{1, 2, 3};
  show(cudaq::run(3, count_elements, named));
  // CHECK: 3 3 3
  printf("%zu\n", named.size());
  // CHECK: 3

#ifdef WITH_NOISE
  cudaq::noise_model noise;
  show(cudaq::run(3, noise, count_elements, std::vector<int>{1, 2, 3}));
  // NOISE: 3 3 3
#endif
  return 0;
}
