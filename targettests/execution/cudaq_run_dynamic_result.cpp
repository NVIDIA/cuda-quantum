/*******************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t 2>&1 | FileCheck %s --check-prefix=QTM; fi
// clang-format on

#include <cudaq.h>

// Size determined by input argument — argument synthesis substitutes the
// concrete value, making the qubit count and return vector size statically
// known at JIT time.  Succeeds on all targets.
__qpu__ void arg_size_bool(cudaq::EntryPoint<std::vector<bool>> &self, int n) {
  cudaq::qvector qs(n);
  x(qs);
  self.log_output(cudaq::to_bools(mz(qs)));
}

__qpu__ void arg_size_int(cudaq::EntryPoint<std::vector<int>> &self, int n) {
  cudaq::qvector qs(n);
  x(qs);
  auto bits = mz(qs);
  std::vector<int> result(n);
  for (int i = 0; i < n; i++)
    result[i] = bits[i] ? 1 : 0;
  self.log_output(result);
}

__qpu__ void arg_size_float(cudaq::EntryPoint<std::vector<float>> &self,
                            int n) {
  cudaq::qvector qs(n);
  x(qs);
  auto bits = mz(qs);
  std::vector<float> result(n);
  for (int i = 0; i < n; i++)
    result[i] = bits[i] ? 1.0f : 0.0f;
  self.log_output(result);
}

// Size determined by measurement outcome — cannot be synthesized.
// Fails on hardware targets (qir-adaptive requires static qubit counts).
__qpu__ void branch_vec_test(cudaq::EntryPoint<std::vector<bool>> &self,
                             bool flip) {
  cudaq::qubit ctrl;
  if (flip)
    x(ctrl);
  bool b = mz(ctrl);
  int sz = b ? 2 : 4;
  cudaq::qvector data(sz);
  self.log_output(cudaq::to_bools(mz(data)));
}

int main() {
  auto res1 = cudaq::launch(
      cudaq::policy::run<std::vector<bool>>{1},
      cudaq::make_entry_point<std::vector<bool>>(arg_size_bool), 3);
  printf("Bool arg:");
  for (bool b : res1[0])
    printf(" %d", b ? 1 : 0);
  printf("\n");

  auto res2 =
      cudaq::launch(cudaq::policy::run<std::vector<int>>{1},
                    cudaq::make_entry_point<std::vector<int>>(arg_size_int), 3);
  printf("Int arg:");
  for (int v : res2[0])
    printf(" %d", v);
  printf("\n");

  auto res3 = cudaq::launch(
      cudaq::policy::run<std::vector<float>>{1},
      cudaq::make_entry_point<std::vector<float>>(arg_size_float), 3);
  printf("Float arg:");
  for (float v : res3[0])
    printf(" %.0f", v);
  printf("\n");

  // Flush stdout before the expected Quantinuum failure so QTM checks see
  // the successful outputs before the error message.
  fflush(stdout);

  auto res4 = cudaq::launch(
      cudaq::policy::run<std::vector<bool>>{1},
      cudaq::make_entry_point<std::vector<bool>>(branch_vec_test), false);
  auto res5 = cudaq::launch(
      cudaq::policy::run<std::vector<bool>>{1},
      cudaq::make_entry_point<std::vector<bool>>(branch_vec_test), true);
  printf("Bool branch: %ld %ld\n", res4[0].size(), res5[0].size());
}

// CHECK: Bool arg: 1 1 1
// CHECK: Int arg: 1 1 1
// CHECK: Float arg: 1 1 1
// CHECK: Bool branch: 4 2

// QTM: Bool arg: 1 1 1
// QTM: Int arg: 1 1 1
// QTM: Float arg: 1 1 1
// QTM: error: 'quake.alloca' op must have a constant size
