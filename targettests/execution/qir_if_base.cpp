/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: if %ionq_avail; then nvq++ %s -o %t --target ionq --emulate && %t 2>&1 | FileCheck %s; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ void qir_test(cudaq::EntryPoint<bool> &self) {
  cudaq::qubit q0;
  cudaq::qubit q1;
  x(q0);
  auto measureResult = mz(q0);
  if (measureResult)
    x(q1);
  self.log_output(static_cast<bool>(mz(q1)));
};

int main() {
  auto result = cudaq::launch(cudaq::policy::run<bool>{1000},
                              cudaq::make_entry_point<bool>(qir_test));
  return 0;
}

// Note: Need to support `run` with Base profile so as to enable this check
// XCHECK: Do you have if statements in a Base Profile QIR program
// CHECK: `run` is not yet supported on this target.
