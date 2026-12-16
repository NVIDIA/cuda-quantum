/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates and Contributors. *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %anyon_avail; then nvq++ --target anyon --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %ionq_avail; then nvq++ --target ionq  --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %iqm_avail; then nvq++ --target iqm   --emulate %s -o %t && IQM_QPU_QA=%iqm_tests_dir/Crystal_5.txt  %t | FileCheck %s; fi
// RUN: if %oqc_avail; then nvq++ --target oqc   --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %infleqtion_avail; then nvq++ --target infleqtion --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %braket_avail; then nvq++ --target braket --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>

CUDAQ_REGISTER_OPERATION(custom_s, 1, 0,
                         {1, 0, 0, std::complex<double>{0.0, 1.0}})

CUDAQ_REGISTER_OPERATION(custom_s_adj, 1, 0,
                         {1, 0, 0, std::complex<double>{0.0, -1.0}})

__qpu__ void kernel(cudaq::EntryPoint<std::vector<bool>> &self) {
  cudaq::qubit q;
  h(q);
  custom_s<cudaq::adj>(q);
  custom_s_adj(q);
  h(q);
  bool bits_0 = mz(q);
  std::vector<bool> bits(1);
  bits[0] = bits_0;
  self.log_output(bits);
}

int main() {
  auto counts =
      cudaq::sample(cudaq::make_entry_point<std::vector<bool>>(kernel));
  for (auto &[bits, count] : counts) {
    printf("%s\n", bits.data());
  }
  return 0;
}

// CHECK: 1
