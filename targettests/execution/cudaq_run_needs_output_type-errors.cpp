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

// A kernel that is run declares the type of its output. Its return value is its
// own: a kernel that returns a value, and has no output type, is not run.

__qpu__ int returns_a_value() {
  cudaq::qubit q;
  return mz(q);
}

struct Declared : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    bool b = mz(q);
    log_output(b);
  }
};

int main() {
  // Fine: the kernel declares its output.
  auto fine = cudaq::run(3, Declared{});
  auto fineAsync = cudaq::run_async(0, 3, Declared{});
  // Errors: it declares none.
  auto bad = cudaq::run(3, returns_a_value);
  auto badAsync = cudaq::run_async(0, 3, returns_a_value);
  return 0;
}

// CHECK: static assertion failed{{.*}}a kernel that is run declares the type of its output
// CHECK: static assertion failed{{.*}}a kernel that is run declares the type of its output
