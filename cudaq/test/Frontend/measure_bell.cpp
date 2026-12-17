/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s | cudaq-opt --cse | FileCheck %s

#include "cudaq/qis/qubit_qis.h"
#include <vector>

// These "bell" tests are very similar. Each tests a slightly different syntax
// for the equality test of the bits being measured.

struct bell {
  void operator()(int num_iters) __qpu__ {
    cudaq::qvector q(2);
    int n = 0;
    for (int i = 0; i < num_iters; i++) {
      h(q[0]);
      x<cudaq::ctrl>(q[0], q[1]);
      auto results = mz(q);
      bool r0 = results[0];
      if (r0 == results[1]) {
        n++;
      }
    }
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__bell(
// CHECK-SAME:      %[[VAL_0:.*]]: i32) attributes {"cudaq-entrypoint", "cudaq-kernel"} {
// CHECK:           %[[VAL_1:.*]] = arith.constant 1 : i32
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_3:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_0]], %[[VAL_3]] : !cc.ptr<i32>
// CHECK:           %[[VAL_4:.*]] = quake.alloca !quake.veq<2>
// CHECK:           %[[VAL_5:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_2]], %[[VAL_5]] : !cc.ptr<i32>
// CHECK:           cc.scope {
// CHECK:             %[[VAL_6:.*]] = cc.alloca i32
// CHECK:             cc.store %[[VAL_2]], %[[VAL_6]] : !cc.ptr<i32>
// CHECK:             cc.loop while {
// CHECK:               %[[VAL_7:.*]] = cc.load %[[VAL_6]] : !cc.ptr<i32>
// CHECK:               %[[VAL_8:.*]] = cc.load %[[VAL_3]] : !cc.ptr<i32>
// CHECK:               %[[VAL_9:.*]] = arith.cmpi slt, %[[VAL_7]], %[[VAL_8]] : i32
// CHECK:               cc.condition %[[VAL_9]]
// CHECK:             } do {
// CHECK:               %[[VAL_10:.*]] = quake.extract_ref %[[VAL_4]][0] : (!quake.veq<2>) -> !quake.ref
// CHECK:               quake.h %[[VAL_10]] : (!quake.ref) -> ()
// CHECK:               %[[VAL_11:.*]] = quake.extract_ref %[[VAL_4]][1] : (!quake.veq<2>) -> !quake.ref
// CHECK:               quake.x {{\[}}%[[VAL_10]]] %[[VAL_11]] : (!quake.ref, !quake.ref) -> ()
// CHECK:               %[[VAL_112:.*]] = quake.mz %[[VAL_4]] name "results" : (!quake.veq<2>) -> !cc.sequence<!quake.measure>
// CHECK:               %[[SLOT:.*]] = cc.alloca !cc.sequence<!quake.measure>
// CHECK:               cc.store %[[VAL_112]], %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[LD0:.*]] = cc.load %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[VAL_13:.*]] = cc.sequence_data %[[LD0]] : (!cc.sequence<!quake.measure>) -> !cc.ptr<!cc.array<!quake.measure x ?>>
// CHECK:               %[[VAL_14:.*]] = cc.cast %[[VAL_13]] : (!cc.ptr<!cc.array<!quake.measure x ?>>) -> !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_15:.*]] = cc.load %[[VAL_14]] : !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_35:.*]] = quake.discriminate %[[VAL_15]] : (!quake.measure) -> i1
// CHECK:               %[[VAL_16:.*]] = cc.alloca i1
// CHECK:               cc.store %[[VAL_35]], %[[VAL_16]] : !cc.ptr<i1>
// CHECK:               %[[VAL_17:.*]] = cc.load %[[VAL_16]] : !cc.ptr<i1>
// CHECK:               %[[LD1:.*]] = cc.load %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[D1:.*]] = cc.sequence_data %[[LD1]] : (!cc.sequence<!quake.measure>) -> !cc.ptr<!cc.array<!quake.measure x ?>>
// CHECK:               %[[VAL_18:.*]] = cc.compute_ptr %[[D1]][1] : (!cc.ptr<!cc.array<!quake.measure x ?>>) -> !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_19:.*]] = cc.load %[[VAL_18]] : !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_39:.*]] = quake.discriminate %[[VAL_19]] : (!quake.measure) -> i1
// CHECK:               %[[VAL_20:.*]] = arith.cmpi eq, %[[VAL_17]], %[[VAL_39]] : i1
// CHECK:               cc.if(%[[VAL_20]]) {
// CHECK:                 %[[VAL_21:.*]] = cc.load %[[VAL_5]] : !cc.ptr<i32>
// CHECK:                 %[[VAL_22:.*]] = arith.addi %[[VAL_21]], %[[VAL_1]] : i32
// CHECK:                 cc.store %[[VAL_22]], %[[VAL_5]] : !cc.ptr<i32>
// CHECK:               }
// CHECK:               cc.continue
// CHECK:             } step {
// CHECK:               %[[VAL_23:.*]] = cc.load %[[VAL_6]] : !cc.ptr<i32>
// CHECK:               %[[VAL_24:.*]] = arith.addi %[[VAL_23]], %[[VAL_1]] : i32
// CHECK:               cc.store %[[VAL_24]], %[[VAL_6]] : !cc.ptr<i32>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
// clang-format on

struct libertybell {
  void operator()(int num_iters) __qpu__ {
    cudaq::qvector q(2);
    int n = 0;
    for (int i = 0; i < num_iters; i++) {
      h(q[0]);
      x<cudaq::ctrl>(q[0], q[1]);
      auto results = mz(q);
      if (results[0] == results[1]) {
        n++;
      }
    }
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__libertybell(
// CHECK-SAME:      %[[VAL_0:.*]]: i32) attributes {"cudaq-entrypoint", "cudaq-kernel"} {
// CHECK:           %[[VAL_1:.*]] = arith.constant 1 : i32
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_3:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_0]], %[[VAL_3]] : !cc.ptr<i32>
// CHECK:           %[[VAL_4:.*]] = quake.alloca !quake.veq<2>
// CHECK:           %[[VAL_5:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_2]], %[[VAL_5]] : !cc.ptr<i32>
// CHECK:           cc.scope {
// CHECK:             %[[VAL_6:.*]] = cc.alloca i32
// CHECK:             cc.store %[[VAL_2]], %[[VAL_6]] : !cc.ptr<i32>
// CHECK:             cc.loop while {
// CHECK:               %[[VAL_7:.*]] = cc.load %[[VAL_6]] : !cc.ptr<i32>
// CHECK:               %[[VAL_8:.*]] = cc.load %[[VAL_3]] : !cc.ptr<i32>
// CHECK:               %[[VAL_9:.*]] = arith.cmpi slt, %[[VAL_7]], %[[VAL_8]] : i32
// CHECK:               cc.condition %[[VAL_9]]
// CHECK:             } do {
// CHECK:               %[[VAL_10:.*]] = quake.extract_ref %[[VAL_4]][0] : (!quake.veq<2>) -> !quake.ref
// CHECK:               quake.h %[[VAL_10]] : (!quake.ref) -> ()
// CHECK:               %[[VAL_11:.*]] = quake.extract_ref %[[VAL_4]][1] : (!quake.veq<2>) -> !quake.ref
// CHECK:               quake.x {{\[}}%[[VAL_10]]] %[[VAL_11]] : (!quake.ref, !quake.ref) -> ()
// CHECK:               %[[VAL_112:.*]] = quake.mz %[[VAL_4]] name "results" : (!quake.veq<2>) -> !cc.sequence<!quake.measure>
// CHECK:               %[[SLOT:.*]] = cc.alloca !cc.sequence<!quake.measure>
// CHECK:               cc.store %[[VAL_112]], %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[LD0:.*]] = cc.load %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[VAL_13:.*]] = cc.sequence_data %[[LD0]] : (!cc.sequence<!quake.measure>) -> !cc.ptr<!cc.array<!quake.measure x ?>>
// CHECK:               %[[VAL_14:.*]] = cc.cast %[[VAL_13]] : (!cc.ptr<!cc.array<!quake.measure x ?>>) -> !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_15:.*]] = cc.load %[[VAL_14]] : !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_35:.*]] = quake.discriminate %[[VAL_15]] : (!quake.measure) -> i1
// CHECK:               %[[VAL_16:.*]] = cc.compute_ptr %[[VAL_13]][1] : (!cc.ptr<!cc.array<!quake.measure x ?>>) -> !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_17:.*]] = cc.load %[[VAL_16]] : !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_39:.*]] = quake.discriminate %[[VAL_17]] : (!quake.measure) -> i1
// CHECK:               %[[VAL_18:.*]] = arith.cmpi eq, %[[VAL_35]], %[[VAL_39]] : i1
// CHECK:               cc.if(%[[VAL_18]]) {
// CHECK:                 %[[VAL_19:.*]] = cc.load %[[VAL_5]] : !cc.ptr<i32>
// CHECK:                 %[[VAL_20:.*]] = arith.addi %[[VAL_19]], %[[VAL_1]] : i32
// CHECK:                 cc.store %[[VAL_20]], %[[VAL_5]] : !cc.ptr<i32>
// CHECK:               }
// CHECK:               cc.continue
// CHECK:             } step {
// CHECK:               %[[VAL_21:.*]] = cc.load %[[VAL_6]] : !cc.ptr<i32>
// CHECK:               %[[VAL_22:.*]] = arith.addi %[[VAL_21]], %[[VAL_1]] : i32
// CHECK:               cc.store %[[VAL_22]], %[[VAL_6]] : !cc.ptr<i32>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
// clang-format on

struct tinkerbell {
  void operator()(int num_iters) __qpu__ {
    cudaq::qvector q(2);
    int n = 0;
    for (int i = 0; i < num_iters; i++) {
      h(q[0]);
      x<cudaq::ctrl>(q[0], q[1]);
      auto results = mz(q);
      auto r0 = results[0];
      auto r1 = results[1];
      if (r0 == r1) {
        n++;
      }
    }
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__tinkerbell(
// CHECK-SAME:      %[[VAL_0:.*]]: i32) attributes {"cudaq-entrypoint", "cudaq-kernel"} {
// CHECK:           %[[VAL_1:.*]] = arith.constant 1 : i32
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_3:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_0]], %[[VAL_3]] : !cc.ptr<i32>
// CHECK:           %[[VAL_4:.*]] = quake.alloca !quake.veq<2>
// CHECK:           %[[VAL_5:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_2]], %[[VAL_5]] : !cc.ptr<i32>
// CHECK:           cc.scope {
// CHECK:             %[[VAL_6:.*]] = cc.alloca i32
// CHECK:             cc.store %[[VAL_2]], %[[VAL_6]] : !cc.ptr<i32>
// CHECK:             cc.loop while {
// CHECK:               %[[VAL_7:.*]] = cc.load %[[VAL_6]] : !cc.ptr<i32>
// CHECK:               %[[VAL_8:.*]] = cc.load %[[VAL_3]] : !cc.ptr<i32>
// CHECK:               %[[VAL_9:.*]] = arith.cmpi slt, %[[VAL_7]], %[[VAL_8]] : i32
// CHECK:               cc.condition %[[VAL_9]]
// CHECK:             } do {
// CHECK:               %[[VAL_10:.*]] = quake.extract_ref %[[VAL_4]][0] : (!quake.veq<2>) -> !quake.ref
// CHECK:               quake.h %[[VAL_10]] : (!quake.ref) -> ()
// CHECK:               %[[VAL_11:.*]] = quake.extract_ref %[[VAL_4]][1] : (!quake.veq<2>) -> !quake.ref
// CHECK:               quake.x {{\[}}%[[VAL_10]]] %[[VAL_11]] : (!quake.ref, !quake.ref) -> ()
// CHECK:               %[[VAL_112:.*]] = quake.mz %[[VAL_4]] name "results" : (!quake.veq<2>) -> !cc.sequence<!quake.measure>
// CHECK:               %[[SLOT:.*]] = cc.alloca !cc.sequence<!quake.measure>
// CHECK:               cc.store %[[VAL_112]], %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[LD0:.*]] = cc.load %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[VAL_13:.*]] = cc.sequence_data %[[LD0]] : (!cc.sequence<!quake.measure>) -> !cc.ptr<!cc.array<!quake.measure x ?>>
// CHECK:               %[[VAL_14:.*]] = cc.cast %[[VAL_13]] : (!cc.ptr<!cc.array<!quake.measure x ?>>) -> !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_15:.*]] = cc.load %[[VAL_14]] : !cc.ptr<!quake.measure>
// CHECK:               %[[H0A:.*]] = cc.alloca !quake.measure
// CHECK:               cc.store %[[VAL_15]], %[[H0A]] : !cc.ptr<!quake.measure>
// CHECK:               %[[LD1:.*]] = cc.load %[[SLOT]] : !cc.ptr<!cc.sequence<!quake.measure>>
// CHECK:               %[[D1:.*]] = cc.sequence_data %[[LD1]] : (!cc.sequence<!quake.measure>) -> !cc.ptr<!cc.array<!quake.measure x ?>>
// CHECK:               %[[VAL_16:.*]] = cc.compute_ptr %[[D1]][1] : (!cc.ptr<!cc.array<!quake.measure x ?>>) -> !cc.ptr<!quake.measure>
// CHECK:               %[[VAL_17:.*]] = cc.load %[[VAL_16]] : !cc.ptr<!quake.measure>
// CHECK:               %[[H1A:.*]] = cc.alloca !quake.measure
// CHECK:               cc.store %[[VAL_17]], %[[H1A]] : !cc.ptr<!quake.measure>
// CHECK:               %[[H0L:.*]] = cc.load %[[H0A]] : !cc.ptr<!quake.measure>
// CHECK:               %[[H0D:.*]] = quake.discriminate %[[H0L]] : (!quake.measure) -> i1
// CHECK:               %[[H1L:.*]] = cc.load %[[H1A]] : !cc.ptr<!quake.measure>
// CHECK:               %[[H1D:.*]] = quake.discriminate %[[H1L]] : (!quake.measure) -> i1
// CHECK:               %[[VAL_18:.*]] = arith.cmpi eq, %[[H0D]], %[[H1D]] : i1
// CHECK:               cc.if(%[[VAL_18]]) {
// CHECK:                 %[[VAL_19:.*]] = cc.load %[[VAL_5]] : !cc.ptr<i32>
// CHECK:                 %[[VAL_20:.*]] = arith.addi %[[VAL_19]], %[[VAL_1]] : i32
// CHECK:                 cc.store %[[VAL_20]], %[[VAL_5]] : !cc.ptr<i32>
// CHECK:               }
// CHECK:               cc.continue
// CHECK:             } step {
// CHECK:               %[[VAL_21:.*]] = cc.load %[[VAL_6]] : !cc.ptr<i32>
// CHECK:               %[[VAL_22:.*]] = arith.addi %[[VAL_21]], %[[VAL_1]] : i32
// CHECK:               cc.store %[[VAL_22]], %[[VAL_6]] : !cc.ptr<i32>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
// clang-format on

__qpu__ void helper(unsigned char u) { cudaq::record(u, "helper"); }

__qpu__ void experiment(double theta) {
  cudaq::qubit q;
  ry(theta, q);
  bool bit = mz(q);
  cudaq::record(bit, "readout");
  cudaq::record(theta);
  cudaq::record(mz(q));
  std::vector<int> v(3);
  cudaq::record(v, "v");
  cudaq::qvector qs(2);
  cudaq::record(mz(qs));
  helper(200);
}

// clang-format off
// CHECK-LABEL: func.func @__nvqpp__mlirgen__function_helper
// CHECK:       quake.evince %{{.*}} : (i8) -> () {label = "helper", record}

// CHECK-LABEL: func.func @__nvqpp__mlirgen__function_experiment
// CHECK:       quake.evince %{{.*}} : (i1) -> () {label = "readout", record
// CHECK:       quake.evince %{{.*}} : (f64) -> () {record
// CHECK:       quake.evince %{{.*}} : (i1) -> () {record
// CHECK:       quake.evince %{{.*}} : (!cc.sequence<i32>) -> () {label = "v"
// CHECK:       quake.discriminate %{{.*}} : (!cc.sequence<!quake.measure>) -> !cc.sequence<i1>
// CHECK:       quake.evince %{{.*}} : (!cc.sequence<i1>) -> () {record
// clang-format on
