/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// On a target that reports results through an output log, `cudaq::run`
// launches an adaptor that is given the kernel as an argument. The JIT copies
// the kernel's definition into the adaptor's module, and it must copy the
// kernels that the kernel calls and that its translation unit defines as well.
// The call to `cudaq::detectors` keeps `measure_twice` from being inlined
// ahead of time, so the call is still there when the JIT compiles the adaptor.

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cstdio>
#include <cudaq.h>

// Uses `cudaq::detectors` to prevent inlining of the kernel at compile time
__qpu__ void kernel_no_inlining(cudaq::qview<> q) {
  std::vector<cudaq::measure_result> first(q.size()), second(q.size());
  for (std::size_t i = 0; i < q.size(); i++)
    first[i] = mz(q[i]);
  for (std::size_t i = 0; i < q.size(); i++)
    second[i] = mz(q[i]);
  cudaq::detectors(first, second);
}

__qpu__ int calls_a_kernel(int n) {
  cudaq::qvector q(n);
  kernel_no_inlining(q);
  return n;
}

int main() {
  auto results = cudaq::run(3, calls_a_kernel, 2);
  std::printf("shots: %zu\n", results.size());
  for (auto r : results)
    std::printf("result: %d\n", r);
  return 0;
}

// CHECK: shots: 3
// CHECK: result: 2
// CHECK: result: 2
// CHECK: result: 2
