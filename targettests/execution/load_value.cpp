/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates and Contributors. *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: if %anyon_avail; then nvq++ --target anyon      --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %infleqtion_avail; then nvq++ --target infleqtion --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %ionq_avail; then nvq++ --target ionq       --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %iqm_avail; then nvq++ --target iqm        --emulate %s -o %t && IQM_QPU_QA=%iqm_tests_dir/Crystal_5.txt  %t | FileCheck %s; fi
// RUN: if %oqc_avail; then nvq++ --target oqc        --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %qbraid_avail; then nvq++ --target qbraid     --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %braket_avail; then nvq++ --target braket --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ void load_value(cudaq::EntryPoint<std::vector<bool>> &self,
                        unsigned value) {
  cudaq::qvector qubits(4);
  for (std::size_t i = 0; i < 4; ++i) {
    // Doesn't work, even with: `if (value)`
    if (value & (1 << i))
      x(qubits[3 - i]);
  }

  self.log_output(cudaq::to_bools(mz(qubits)));
}

int main() {
  for (auto i = 0; i < 16; ++i) {
    auto result = cudaq::sample(
        1000, cudaq::make_entry_point<std::vector<bool>>(load_value), i);

#ifndef SYNTAX_CHECK
    std::cout << result.most_probable() << '\n';
    assert(i == std::stoi(result.most_probable(), nullptr, 2));
#endif
  }
  return 0;
}

// CHECK: 0000
// CHECK-NEXT: 0001
// CHECK-NEXT: 0010
// CHECK-NEXT: 0011
// CHECK-NEXT: 0100
// CHECK-NEXT: 0101
// CHECK-NEXT: 0110
// CHECK-NEXT: 0111
// CHECK-NEXT: 1000
// CHECK-NEXT: 1001
// CHECK-NEXT: 1010
// CHECK-NEXT: 1011
// CHECK-NEXT: 1100
// CHECK-NEXT: 1101
// CHECK-NEXT: 1110
// CHECK-NEXT: 1111
