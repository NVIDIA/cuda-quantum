/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Verify that a program built with -fno-inlining keeps the call to another
// kernel when the JIT compiler lowers the kernel for the QPU, and that the
// call is inlined when the option is not given. The option reaches the JIT
// compiler through the options that nvq++ records in the program.

// The adaptive profile (quantinuum) allows calls between functions. The base
// profile does not, so there is no kernel call to keep there.

// clang-format off
// RUN: if %quantinuum_avail; then nvq++ %s -o %t.inlined --target quantinuum --emulate && CUDAQ_DUMP_JIT_IR=1 %t.inlined 2>&1 | FileCheck --check-prefix=INLINED %s; fi
// RUN: if %quantinuum_avail; then nvq++ -fno-inlining %s -o %t.kept --target quantinuum --emulate && CUDAQ_DUMP_JIT_IR=1 %t.kept 2>&1 | FileCheck --check-prefix=KEPT %s; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

__qpu__ void callee(cudaq::qubit &q) { x(q); }

__qpu__ void caller() {
  cudaq::qubit q;
  callee(q);
  auto r = mz(q);
}

int main() {
  auto result = cudaq::sample(100, caller);
  for (auto &&[bits, counts] : result)
    std::cout << bits << '\n';
  return 0;
}

// Inlined: the body of the callee is in the caller, and the callee is gone.
// INLINED: define void @__nvqpp__mlirgen__function_caller.
// INLINED-NOT: function_callee
// INLINED: call void @__quantum__qis__x__body
// INLINED-NOT: function_callee
// INLINED: call void @__quantum__rt__result_record_output

// Kept: the caller calls the callee, which is a function of its own.
// KEPT: define void @__nvqpp__mlirgen__function_caller.
// KEPT: call void @__nvqpp__mlirgen__function_callee.
// KEPT-NOT: call void @__quantum__qis__x__body(ptr null)
// KEPT: define void @__nvqpp__mlirgen__function_callee.
// KEPT: call void @__quantum__qis__x__body
