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
// RUN: if %iqm_avail; then nvq++ --target iqm        --emulate %s -o %t && IQM_QPU_QA=%iqm_tests_dir/Crystal_5.txt %t | FileCheck %s; fi
// RUN: if %oqc_avail; then nvq++ --target oqc        --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %qbraid_avail; then nvq++ --target qbraid     --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %braket_avail; then nvq++ --target braket --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantum_machines_avail; then nvq++ --target quantum_machines --quantum_machines-qubit_mapping_mode backend --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ void variable_qreg(cudaq::EntryPoint<std::vector<bool>> &self,
                           unsigned value) {
  cudaq::qvector qubits(value);

  self.log_output(cudaq::to_bools(mz(qubits)));
}

int main() {
  for (auto i = 1; i < 5; ++i) {
    auto result = cudaq::sample(
        1000, cudaq::make_entry_point<std::vector<bool>>(variable_qreg), i);

#ifndef SYNTAX_CHECK
    std::cout << result.most_probable() << '\n';
    assert(std::string(i, '0') == result.most_probable());
#endif
  }

  return 0;
}

// CHECK: 0
// CHECK-NEXT: 00
// CHECK-NEXT: 000
// CHECK-NEXT: 0000
