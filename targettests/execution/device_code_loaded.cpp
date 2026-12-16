/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t | FileCheck %s

#include <cudaq.h>

// Define a quantum kernel
struct ghz : cudaq::EntryPoint<std::vector<bool>> {
  auto operator()(const int N) __qpu__ {
    cudaq::qvector q(N);
    h(q[0]);
    for (int i = 0; i < N - 1; i++) {
      cx(q[i], q[i + 1]);
    }
    log_output(cudaq::to_bools(mz(q)));
  }
};

int main() {
  auto counts = cudaq::sample(ghz{}, 3);
  counts.dump();

  printf("%s\n", cudaq::get_quake(ghz{}).data());
  return 0;
}

// clang-format off
// CHECK: { [[B0:.*]]:[[C0:.*]] [[B1:.*]]:[[C1:.*]] }
// CHECK-NEXT: module {{.*}} func.func @__nvqpp__mlirgen__ghz{{.*}}(%arg0: i32{{.*}}) attributes {
// clang-format on
