/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Test for std::vector size constructor support

// RUN: cudaq-quake %s | cudaq-opt | FileCheck %s

#include "cudaq/qis/qubit_qis.h"

__qpu__ void test() {
  cudaq::qubit q;
  std::vector<double> angle(2);
  angle[0] = M_PI_2;
  angle[1] = M_PI_4;
  ry(angle[0], q);
  ry(angle[1], q);
}

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__function_test._Z4testv() attributes {"cudaq-entrypoint", "cudaq-kernel", no_this} {
// CHECK-DAG:       %[[BYTES:.*]] = arith.constant 16 : i64
// CHECK-DAG:       %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 0.78539816339744828 : f64
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1.5707963267948966 : f64
// CHECK:           %[[VAL_2:.*]] = quake.alloca !quake.ref
// CHECK:           %[[VAL_3:.*]] = cc.alloca !cc.array<f64 x 2>
// CHECK:           %[[DEST:.*]] = cc.cast %[[VAL_3]] : {{.*}} -> !cc.ptr<i8>
// CHECK:           call @llvm.memset.p0.i64(%[[DEST]], %[[ZERO]], %[[BYTES]],
// CHECK:           %[[VAL_5:.*]] = cc.cast %[[VAL_3]] : (!cc.ptr<!cc.array<f64 x 2>>) -> !cc.ptr<f64>
// CHECK:           cc.store %[[VAL_1]], %[[VAL_5]] : !cc.ptr<f64>
// CHECK:           %[[VAL_7:.*]] = cc.compute_ptr %[[VAL_3]][1] : (!cc.ptr<!cc.array<f64 x 2>>) -> !cc.ptr<f64>
// CHECK:           cc.store %[[VAL_0]], %[[VAL_7]] : !cc.ptr<f64>
// CHECK:           %[[VAL_9:.*]] = cc.cast %[[VAL_3]] : (!cc.ptr<!cc.array<f64 x 2>>) -> !cc.ptr<f64>
// CHECK:           %[[VAL_10:.*]] = cc.load %[[VAL_9]] : !cc.ptr<f64>
// CHECK:           quake.ry (%[[VAL_10]]) %[[VAL_2]] : (f64, !quake.ref) -> ()
// CHECK:           %[[VAL_12:.*]] = cc.compute_ptr %[[VAL_3]][1] : (!cc.ptr<!cc.array<f64 x 2>>) -> !cc.ptr<f64>
// CHECK:           %[[VAL_13:.*]] = cc.load %[[VAL_12]] : !cc.ptr<f64>
// CHECK:           quake.ry (%[[VAL_13]]) %[[VAL_2]] : (f64, !quake.ref) -> ()
// CHECK:           return
// CHECK:         }
// clang-format on

struct SizedInts {
  int operator()(std::size_t n) __qpu__ {
    std::vector<int> values(n);
    int sum = 0;
    for (std::size_t i = 0; i < n; ++i)
      sum += values[i];
    return sum;
  }
};

// clang-format off
// CHECK-LABEL: func.func @__nvqpp__mlirgen__SizedInts(
// CHECK-DAG:   %[[WIDTH:.*]] = arith.constant 4 : i64
// CHECK-DAG:   %[[BYTE:.*]] = arith.constant 0 : i8
// CHECK:       %[[DATA:.*]] = cc.alloca i32[%[[N:.*]] : i64]
// CHECK:       %[[PTR:.*]] = cc.cast %[[DATA]] : {{.*}} -> !cc.ptr<i8>
// CHECK:       %[[LEN:.*]] = arith.muli %[[N]], %[[WIDTH]] : i64
// CHECK:       call @llvm.memset.p0.i64(%[[PTR]], %[[BYTE]], %[[LEN]],
// CHECK:       cc.load
// clang-format on
