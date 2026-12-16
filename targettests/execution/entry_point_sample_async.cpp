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

// `sample_async` of a kernel that declares its output gives the same handle as
// one that does not: an `async_sample_result`. A remote target persists it to
// read the job again later, which a `std::future` cannot do.

struct flip : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    x(q[1]);
    log_output(cudaq::to_bools(mz(q)));
  }
};

int main() {
  cudaq::async_sample_result pending = cudaq::sample_async(flip{});
  auto counts = pending.get();
  printf("%s %zu\n", counts.most_probable().c_str(), counts.size());

  cudaq::async_sample_result onQpu = cudaq::sample_async(0, flip{});
  printf("%s\n", onQpu.get().most_probable().c_str());
  cudaq::async_sample_result withShots = cudaq::sample_async(50, 0, flip{});
  printf("%zu\n", withShots.get().get_total_shots());
  return 0;
}

// CHECK: 01 1
// CHECK: 01
// CHECK: 50
