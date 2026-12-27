/*******************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s -check-prefix=LOOP
// RUN: if %quantinuum_avail; then not nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t 2>&1 | FileCheck %s -check-prefix=FAIL; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

auto complex_test = [](double real, double imag)
                        __qpu__ { return std::complex<double>(real, imag); };

int main() {
  const auto results = cudaq::run(3, complex_test, 1.0, 2.0);

  std::cout << "Custom struct results:\n";
  for (const auto &r : results) {
    std::cout << "Real: " << r.real() << ", Imag: " << r.imag() << "\n";
  }

  return 0;
}

// A target that runs the kernel directly returns any type the kernel can
// return.
// LOOP: Real: 1, Imag: 2
//
// A target that reports results through an output log can only report what
// `log_output` can log, so any other return type is rejected when compiling.
// FAIL: no matching function for call to 'log_output'
