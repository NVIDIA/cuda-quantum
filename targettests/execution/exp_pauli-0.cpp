/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates and Contributors. *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// Simulators
// RUN: nvq++ %s -o %t && %t | FileCheck %s
//
// Quantum emulators
// RUN: if %quantinuum_avail; then nvq++ -fkernel-exec-kind=2 -target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %ionq_avail; then nvq++ -fkernel-exec-kind=2 -target ionq       --emulate %s -o %t && %t | FileCheck %s ; fi
// RUN: if %oqc_avail; then nvq++ -fkernel-exec-kind=2 -target oqc        --emulate %s -o %t && %t | FileCheck %s ; fi
// RUN: if %anyon_avail; then nvq++ -fkernel-exec-kind=2 -target anyon      --emulate %s -o %t && %t | FileCheck %s ; fi
// RUN: if %iqm_avail; then nvq++ -fkernel-exec-kind=2 -target iqm        --emulate %s -o %t && IQM_QPU_QA=%iqm_tests_dir/Crystal_5.txt  %t | FileCheck %s ; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ void test(cudaq::EntryPoint<std::vector<bool>> &self) {
  cudaq::qvector q(2);
  cudaq::exp_pauli(1.0, q, "XX");
  self.log_output(cudaq::to_bools(mz(q)));
}

__qpu__ void test_param(cudaq::EntryPoint<std::vector<bool>> &self,
                        cudaq::pauli_word w) {
  cudaq::qvector q(2);
  cudaq::exp_pauli(1.0, q, w);
  self.log_output(cudaq::to_bools(mz(q)));
}

void printCounts(cudaq::sample_result &result) {
  std::vector<std::string> values{};
  for (auto &&[bits, counts] : result) {
    values.push_back(bits);
  }

  std::sort(values.begin(), values.end());
  for (auto &&bits : values) {
    std::cout << bits << '\n';
  }
}

int main() {
  auto counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(test));
  printCounts(counts);

  counts = cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(test_param),
                         cudaq::pauli_word{"XY"});
  printCounts(counts);
  return 0;
}

// CHECK: 00
// CHECK: 11

// CHECK: 00
// CHECK: 11
