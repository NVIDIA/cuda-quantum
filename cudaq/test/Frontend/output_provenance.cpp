/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// The kernel is inlined and its classical memory promoted to registers, as it
// is when it is launched, before the output is read off.
// RUN: cudaq-quake %s | cudaq-opt
// --pass-pipeline='builtin.module(func.func(memtoreg{quantum=0}),canonicalize,cse,inline,canonicalize,cse,output-provenance)'
// 2>&1 | FileCheck %s Without inlining, a value that comes back through a call
// cannot be traced. RUN: cudaq-quake %s | cudaq-opt
// --pass-pipeline='builtin.module(func.func(memtoreg{quantum=0}),canonicalize,cse,output-provenance)'
// 2>&1 | FileCheck %s --check-prefix=NOINLINE

#include <cudaq.h>

__qpu__ bool measure_it(cudaq::qubit &q) { return mz(q); }

// One bit, measured and logged: direct, and terminal.
struct Direct : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    bool b = mz(q[0]);
    log_output(b);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], terminal

// The order of the output is the order of the `log_output` calls, not the
// order of the measurements.
struct Ordered : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    bool b0 = mz(q[0]);
    bool b2 = mz(q[2]);
    log_output(b2);
    log_output(b0);
  }
};

// CHECK-LABEL: remark: output: static, 2 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[2], terminal
// CHECK: remark: position 1: direct, qubit alloca#0[0], terminal

// A value that comes back through a call is a functional result. Once the
// callee is inlined it is direct.
struct ThroughCall : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool b = measure_it(q[1]);
    log_output(b);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[1], terminal

// A computed value depends on two measurements and names no qubit.
struct Computed : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool a = mz(q[0]);
    bool b = mz(q[1]);
    log_output(a != b);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: derived from 2 measurement(s), terminal

// A register of bits is one position per qubit.
struct Register : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    log_output(cudaq::to_bools(mz(q)));
  }
};

// CHECK-LABEL: remark: output: static, 3 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], terminal
// CHECK: remark: position 1: direct, qubit alloca#0[1], terminal
// CHECK: remark: position 2: direct, qubit alloca#0[2], terminal

// A qubit that is used after its measurement cannot be deferred.
struct Reused : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool b = mz(q[0]);
    x(q[0]);
    log_output(b);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], not terminal (the qubit
// is used by quake.x after its measurement)

// Operations on other qubits commute with a measurement.
struct OtherQubit : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool b = mz(q[0]);
    x(q[1]);
    log_output(b);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], terminal

// A classical value that is not a measurement.
struct Constant : cudaq::EntryPoint<int> {
  void operator()() __qpu__ {
    cudaq::qvector q(1);
    mz(q[0]);
    log_output(3);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: not from a measurement (not a bit)

// A measurement whose result also decides something is not only output, so it
// cannot be deferred to the end of the kernel.
struct Feedback : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    bool b = mz(q[0]);
    if (b)
      x(q[1]);
    log_output(b);
  }
};

// CHECK-LABEL: remark: output: static, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0[0], not terminal (the
// result is used by cc.if)

// A `log_output` in a loop gives a number of positions that is not known before
// the kernel runs, and its measurement is not in straight-line code.
struct Looping : cudaq::EntryPoint<bool> {
  void operator()(int n) __qpu__ {
    cudaq::qubit q;
    for (int i = 0; i < n; ++i) {
      bool b = mz(q);
      log_output(b);
    }
  }
};

// CHECK-LABEL: remark: output: dynamic, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0, not terminal (the
// measurement is not in straight-line code of the kernel)

// A register whose size is only known at launch is still direct, but the
// number of positions is not known yet.
struct Sized : cudaq::EntryPoint<std::vector<bool>> {
  void operator()(int n) __qpu__ {
    cudaq::qvector q(n);
    log_output(cudaq::to_bools(mz(q)));
  }
};

// CHECK-LABEL: remark: output: dynamic, 1 position(s)
// CHECK: remark: position 0: direct, qubit alloca#0, terminal (a register of
// unknown size)

// NOINLINE: remark: output: static, 1 position(s), incomplete
// NOINLINE: remark: position 0: not from a measurement (the value comes back
// through a call; inline the kernel first)
