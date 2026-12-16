/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: if %quantinuum_avail; then nvq++ %s -o %t --target quantinuum --emulate && CUDAQ_DUMP_JIT_IR=1 %t 2>&1 | FileCheck %s ; fi
// RUN: if %quantinuum_avail; then nvq++ %s -o %t --target quantinuum --quantinuum-machine H2-1SC --emulate && CUDAQ_DUMP_JIT_IR=1 %t 2>&1 | FileCheck %s ; fi
// RUN: if %quantinuum_avail; then nvq++ %s -o %t --target quantinuum --quantinuum-machine Helios-1SC --emulate && CUDAQ_DUMP_JIT_IR=1 %t 2>&1 | FileCheck %s --check-prefix=CHECK-NG; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ void foo(cudaq::EntryPoint<std::vector<bool>> &self) {
  cudaq::qubit q0, q1;
  x(q0);
  x(q1);
  bool bits_0 = mz(q0);
  std::vector<bool> bits(1);
  bits[0] = bits_0;
  self.log_output(bits);
}

int main() {
  auto result =
      cudaq::sample(1000, cudaq::make_entry_point<std::vector<bool>>(foo));
  return 0;
}

// CHECK: requiredQubits
// CHECK: requiredResults
// CHECK-NG: required_num_qubits
// CHECK-NG: required_num_results
