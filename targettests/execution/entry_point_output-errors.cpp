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

// The calls of `log_output`, in one execution, construct the output type of the
// kernel. A value that cannot is an error when the program is compiled.

// A scalar output takes one call, not two.
struct Twice : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    bool b = mz(q);
    log_output(b);
    log_output(b);
  }
};

int main() {
  cudaq::launch(cudaq::policy::run<bool>{1}, Twice{});
  return 0;
}

// clang-format off
// CHECK: error: kernel '__nvqpp__mlirgen__Twice' logs 2 value(s) instead of 1, which cannot construct its output type i1
// clang-format on
