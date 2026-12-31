/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// nvq++ driver test (for its whole pipeline) for `cudaq::run` of a kernel that
// returns a vector of bools, with the output log variant of `run` (selected by
// the target; forced here with a definition).
//
// The adaptor that `run` launches is an instantiation of a template, so every
// translation unit that runs a kernel of the same signature has one. The test
// checks that no `.run` function is generated, that the adaptor is marked as a
// run entry and has `linkonce_odr` linkage, and that two translation units that
// both have the adaptor link into one program.
//
// clang-format off
// RUN: rm -rf %t && mkdir %t
// RUN: cd %t && nvq++ -DCUDAQ_RUN_VIA_OUTPUT_LOG -save-temps %s -o app
// RUN: FileCheck %s --input-file=%t/run_vector_return.dcl.qke
// Keep the saved object; the next compile reuses its basename.
// RUN: cd %t && cp run_vector_return.o first.o
// RUN: cd %t && nvq++ -DCUDAQ_RUN_VIA_OUTPUT_LOG -Drun_vector_return=run_vector_return_second \
// RUN:   -Dmain=run_vector_return_second_main -c %s -o second.o
// RUN: cd %t && nvq++ first.o second.o -o linked-app
// clang-format on

#include <cudaq.h>

struct run_vector_return {
  std::vector<bool> operator()() __qpu__ {
    cudaq::qvector q(1);
    std::vector<bool> result(1);
    x(q[0]);
    result[0] = mz(q[0]);
    return result;
  }
};

int main() {
  auto results = cudaq::run(1, run_vector_return{});
  return results[0][0] ? 0 : 1;
}

// CHECK-NOT: .run
// CHECK: func.func @__nvqpp__mlirgen__instance_function_run_adaptor
// CHECK-SAME: llvm.linkage = #llvm.linkage<linkonce_odr>
// CHECK-SAME: quake.cudaq_run = [!cc.sequence<i1>]
// CHECK: quake.evince
