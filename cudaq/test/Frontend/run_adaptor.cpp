/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s | FileCheck %s

// The adaptor that `cudaq::run` launches for each shot: it calls the original
// kernel and logs the result. The bridge marks it as a run entry, recording the
// logged type. A vector passed to a kernel by value is forwarded as a span (no
// element copy), as the QPU side has no memory for that.

#include <cudaq.h>

__qpu__ int sum(std::vector<int> v) {
  int s = 0;
  for (auto x : v)
    s += x;
  return s;
}

__qpu__ int total(std::vector<int> v) { return sum(v); }

int main() {
  std::vector<int> v{1, 2, 3};
  total(v);
  cudaq::detail::run_adaptor(cudaq::qkernel{total}, v);
  return 0;
}

// CHECK-LABEL: func.func @__nvqpp__mlirgen__function_total
// CHECK-NOT: cc.loop
// CHECK: call @__nvqpp__mlirgen__function_sum{{.*}}(%arg0)
// CHECK-LABEL: func.func @__nvqpp__mlirgen__instance_function_run_adaptor
// CHECK-SAME: quake.cudaq_run = [i32]
// CHECK: quake.evince
