/*******************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: not nvq++ %s -o %t 2>&1 | FileCheck %s
// clang-format on

#include <complex>
#include <cudaq.h>

// The output of a kernel is a scalar, a vector of scalars, or a struct of
// scalars. A type that is none of them is an error where the kernel is
// launched, and not when it runs.
struct complex_test : cudaq::EntryPoint<std::complex<double>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    mz(q);
  }
};

int main() {
  cudaq::launch(cudaq::policy::run<std::complex<double>>{3}, complex_test{});
  return 0;
}

// CHECK: an output is a scalar, a vector of scalars, or a struct of scalars
