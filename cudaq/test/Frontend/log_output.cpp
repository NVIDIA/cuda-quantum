/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s | FileCheck %s

#include <cudaq.h>

// A kernel that has an output derives from `cudaq::EntryPoint<Output>`. The
// output type is part of the type of the kernel, and the entry function
// records it. `log_output` is a member that lowers to a user-written
// `quake.evince`. It is orthogonal to measurement: a measurement is part of the
// program, and it is output only if it is logged.
struct Direct : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    bool b = mz(q[0]);
    log_output(b);
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__Direct(
// CHECK-SAME:      "cudaq-output-type" = i1
// CHECK:           quake.mz %{{.*}} : (!quake.ref) -> !quake.measure
// CHECK:           quake.evince %{{.*}} : (i1) -> ()
// CHECK-NOT:       quake.evince
// clang-format on

// The order of the output is the order of the calls, whatever the order in
// which the qubits were measured.
struct Ordered : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    h(q[0]);
    bool b0 = mz(q[0]);
    bool b2 = mz(q[2]);
    log_output(b2);
    log_output(b0);
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__Ordered(
// CHECK:           quake.mz %{{.*}} : (!quake.ref) -> !quake.measure
// CHECK:           %[[B0:.*]] = cc.alloca i1
// CHECK:           quake.mz %{{.*}} : (!quake.ref) -> !quake.measure
// CHECK:           %[[B2:.*]] = cc.alloca i1
// CHECK:           %[[L2:.*]] = cc.load %[[B2]] : !cc.ptr<i1>
// CHECK:           quake.evince %[[L2]] : (i1) -> ()
// CHECK:           %[[L0:.*]] = cc.load %[[B0]] : !cc.ptr<i1>
// CHECK:           quake.evince %[[L0]] : (i1) -> ()
// CHECK-NOT:       quake.evince
// clang-format on

// A measurement is part of the program whether or not anything is output. It
// is not an output on its own.
struct Unlogged : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(1);
    h(q[0]);
    bool b = mz(q[0]);
    (void)b;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__Unlogged(
// CHECK:           quake.mz
// CHECK-NOT:       quake.evince
// clang-format on

// The record can be a vector of bits, which is what `sample` needs.
struct Bits : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    log_output(cudaq::to_bools(mz(q)));
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__Bits(
// CHECK-SAME:      "cudaq-output-type" = !cc.sequence<i1>
// CHECK:           quake.discriminate %{{.*}} -> !cc.sequence<i1>
// CHECK:           quake.evince %{{.*}} : (!cc.sequence<i1>) -> ()
// clang-format on

// The argument is converted to the output type, as in any C++ call.
struct Wide : cudaq::EntryPoint<long> {
  void operator()() __qpu__ {
    cudaq::qvector q(1);
    mz(q[0]);
    log_output(3);
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__Wide(
// CHECK-SAME:      "cudaq-output-type" = i64
// CHECK:           quake.evince %{{.*}} : (i64) -> ()
// clang-format on

// The return value is orthogonal to the output: it is a functional result.
struct Both : cudaq::EntryPoint<double> {
  int operator()(int n) __qpu__ {
    cudaq::qvector q(1);
    mz(q[0]);
    log_output(1.5);
    return n + 1;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__Both(
// CHECK-SAME:      "cudaq-output-type" = f64
// CHECK:           quake.evince %{{.*}} : (f64) -> ()
// CHECK:           return %{{.*}} : i32
// clang-format on

// `log_output` is static, so a lambda in the kernel can call it. There is no
// object to capture on the device.
struct InLambda : cudaq::EntryPoint<bool> {
  void operator()() __qpu__ {
    cudaq::qvector q(1);
    h(q[0]);
    bool b = mz(q[0]);
    auto emit = [&](bool v) { log_output(v); };
    emit(b);
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__InLambda(
// CHECK:           quake.evince %{{.*}} : (i1) -> ()
// clang-format on
