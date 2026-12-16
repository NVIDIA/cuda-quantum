/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: not nvq++ %s -o %t 2>&1 | FileCheck %s
// clang-format on

#include <cudaq.h>

// A policy collects records of one type, and `launch` checks that the kernel
// logs records of that type. A mismatch is an error where the kernel is
// launched, not a failure at run time.

struct Coin : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    bool b = mz(q);
    log_output(b);
  }
};

int main() {
  // `sample` needs bits.
  cudaq::launch(cudaq::policy::sample{10}, Coin{});
  // `run<int>` collects integers.
  cudaq::launch(cudaq::policy::run<int>{10}, Coin{});
  return 0;
}

// clang-format off
// CHECK-DAG: error: no matching function for call to 'launch'
// CHECK-DAG: because 'EntryPointFor<Coin, std::vector<bool>>' evaluated to false
// CHECK-DAG: because 'EntryPointFor<Coin, int>' evaluated to false
// clang-format on
