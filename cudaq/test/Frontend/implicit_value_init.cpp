/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Test for the elements that Clang implicitly value initializes in an
// aggregate initializer list. Arithmetic members are zero, and aggregate
// members are zero filled recursively. A nested aggregate is stored inline in
// the enclosing struct.

// clang-format off
// RUN: cudaq-quake %s | cudaq-opt | FileCheck %s
// clang-format on

#include <complex>
#include <cudaq.h>

struct P0 {
  int a;
  double b;
};

struct O0 {
  P0 p;
  long c;
};

struct B0 {
  bool a;
  int b;
  long c;
};

struct A0 {
  int v[3];
  double d;
};

struct S0 {
  P0 p[2];
  int x;
};

enum Color { Red, Green };

struct WithEnum {
  Color c;
  int x;
};

struct WithF16 {
  _Float16 h;
  int x;
};

struct WithComplex {
  std::complex<double> z;
  int x;
};

struct Empty {};

struct K0 {
  P0 operator()() __qpu__ { return {}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K0() -> !cc.struct<"P0" {i32, f64} [128,8]>
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:           %[[VAL_2:.*]] = cc.alloca !cc.struct<"P0" {i32, f64} [128,8]>
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<f64>
// CHECK:           %[[VAL_3:.*]] = cc.load %[[VAL_2]] : !cc.ptr<!cc.struct<"P0" {i32, f64} [128,8]>>
// CHECK:           return %[[VAL_3]] : !cc.struct<"P0" {i32, f64} [128,8]>
// clang-format on

struct K1 {
  B0 operator()() __qpu__ { return {true}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K1() -> !cc.struct<"B0" {i1, i32, i64} [128,8]>
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant true
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[VAL_2:.*]] = arith.constant 0 : i64
// CHECK:           %[[VAL_3:.*]] = cc.alloca !cc.struct<"B0" {i1, i32, i64} [128,8]>
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i1>
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.store %[[VAL_2]], %{{.*}} : !cc.ptr<i64>
// CHECK:           %[[VAL_4:.*]] = cc.load %[[VAL_3]]
// CHECK:           return %[[VAL_4]] : !cc.struct<"B0" {i1, i32, i64} [128,8]>
// clang-format on

struct K2 {
  O0 operator()() __qpu__ { return {}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K2() -> !cc.struct<"O0" {!cc.struct<"P0" {i32, f64} [128,8]>, i64} [192,8]>
// CHECK:           %[[VAL_0:.*]] = cc.alloca !cc.struct<"O0" {!cc.struct<"P0" {i32, f64} [128,8]>, i64} [192,8]>
// CHECK-NOT:       cc.alloca
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<f64>
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<i64>
// CHECK:           %[[VAL_1:.*]] = cc.load %[[VAL_0]]
// CHECK:           return %[[VAL_1]] : !cc.struct<"O0" {!cc.struct<"P0" {i32, f64} [128,8]>, i64} [192,8]>
// clang-format on

// A nested aggregate that is written out.

struct K3 {
  O0 operator()() __qpu__ { return O0{P0{1, 2.0}, 3}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K3() -> !cc.struct<"O0" {!cc.struct<"P0" {i32, f64} [128,8]>, i64} [192,8]>
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant 3 : i64
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant 1 : i32
// CHECK-DAG:       %[[VAL_2:.*]] = arith.constant 2.000000e+00 : f64
// CHECK:           %[[VAL_3:.*]] = cc.alloca !cc.struct<"O0" {!cc.struct<"P0" {i32, f64} [128,8]>, i64} [192,8]>
// CHECK-NOT:       cc.alloca
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.store %[[VAL_2]], %{{.*}} : !cc.ptr<f64>
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i64>
// clang-format on

// An array member is zero filled in place, element by element.

struct K4 {
  A0 operator()() __qpu__ { return {}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K4() -> !cc.struct<"A0" {!cc.array<i32 x 3>, f64} [192,8]>
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant 0.000000e+00 : f64
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_2:.*]] = cc.alloca !cc.struct<"A0" {!cc.array<i32 x 3>, f64} [192,8]>
// CHECK-NOT:       cc.alloca
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %{{.*}}[1] : (!cc.ptr<!cc.array<i32 x ?>>) -> !cc.ptr<i32>
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %{{.*}}[2] : (!cc.ptr<!cc.array<i32 x ?>>) -> !cc.ptr<i32>
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_2]][1]
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<f64>
// clang-format on

// A scalar that is value initialized with an empty list.

struct K5 {
  int operator()() __qpu__ {
    int x{};
    return x;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K5() -> i32
// CHECK:           %[[VAL_0:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_1:.*]] = cc.alloca i32
// CHECK:           cc.store %[[VAL_0]], %[[VAL_1]] : !cc.ptr<i32>
// clang-format on

// An empty array is zero filled.

struct K6 {
  int operator()() __qpu__ {
    int a[3] = {};
    return a[2];
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K6() -> i32
// CHECK:           %[[VAL_0:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_1:.*]] = cc.alloca !cc.array<i32 x 3>
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_1]][1]
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_1]][2]
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i32>
// clang-format on

// The elements after the end of a short list are zero.

struct K7 {
  int operator()() __qpu__ {
    int a[3] = {1};
    return a[2];
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K7() -> i32
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant 1 : i32
// CHECK:           %[[VAL_2:.*]] = cc.alloca !cc.array<i32 x 3>
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_2]][1]
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_2]][2]
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<i32>
// clang-format on

// A struct with an array of structs. The array is an aggregate member.

struct K8 {
  int operator()() __qpu__ {
    S0 s{};
    return s.x;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K8() -> i32
// CHECK:           %[[VAL_0:.*]] = cc.alloca !cc.struct<"S0" {!cc.array<!cc.struct<"P0" {i32, f64} [128,8]> x 2>, i32} [320,8]>
// CHECK-NOT:       cc.alloca
// CHECK:           cc.compute_ptr %{{.*}}[1, 0]
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %{{.*}}[1, 1]
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<f64>
// CHECK:           cc.compute_ptr %[[VAL_0]][1]
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<i32>
// clang-format on

// A short array of structs. The missing element is zero.

struct K9 {
  double operator()() __qpu__ {
    P0 a[2] = {{1, 2.0}};
    return a[1].b;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K9() -> f64
// CHECK:           %[[VAL_0:.*]] = arith.constant 0.000000e+00 : f64
// CHECK:           %[[VAL_1:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_2:.*]] = cc.alloca !cc.array<!cc.struct<"P0" {i32, f64} [128,8]> x 2>
// CHECK:           cc.compute_ptr %[[VAL_2]][1, 0]
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_2]][1, 1]
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<f64>
// clang-format on

// A long run of zeros is a single memset and not a sequence of stores.

struct S1 {
  int v[100];
  double d;
};

struct K10 {
  int operator()() __qpu__ {
    int a[100] = {};
    return a[99];
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K10() -> i32
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant 400 : i64
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant false
// CHECK-DAG:       %[[VAL_2:.*]] = arith.constant 0 : i8
// CHECK:           %[[VAL_3:.*]] = cc.alloca !cc.array<i32 x 100>
// CHECK:           %[[VAL_4:.*]] = cc.cast %[[VAL_3]] : (!cc.ptr<!cc.array<i32 x 100>>) -> !cc.ptr<i8>
// CHECK:           call @llvm.memset.p0.i64(%[[VAL_4]], %[[VAL_2]], %[[VAL_0]], %[[VAL_1]]) : (!cc.ptr<i8>, i8, i64, i1) -> ()
// clang-format on

// Only the elements after the end of the list are set by the memset.

struct K11 {
  int operator()() __qpu__ {
    int a[100] = {1, 2};
    return a[99];
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K11() -> i32
// CHECK-DAG:       %[[VAL_0:.*]] = arith.constant 392 : i64
// CHECK-DAG:       %[[VAL_1:.*]] = arith.constant false
// CHECK-DAG:       %[[VAL_2:.*]] = arith.constant 0 : i8
// CHECK-DAG:       %[[VAL_3:.*]] = arith.constant 1 : i32
// CHECK-DAG:       %[[VAL_4:.*]] = arith.constant 2 : i32
// CHECK:           %[[VAL_5:.*]] = cc.alloca !cc.array<i32 x 100>
// CHECK:           cc.store %[[VAL_3]], %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.store %[[VAL_4]], %{{.*}} : !cc.ptr<i32>
// CHECK:           %[[VAL_6:.*]] = cc.compute_ptr %[[VAL_5]][2] : (!cc.ptr<!cc.array<i32 x 100>>) -> !cc.ptr<i32>
// CHECK:           %[[VAL_7:.*]] = cc.cast %[[VAL_6]] : (!cc.ptr<i32>) -> !cc.ptr<i8>
// CHECK:           call @llvm.memset.p0.i64(%[[VAL_7]], %[[VAL_2]], %[[VAL_0]], %[[VAL_1]])
// clang-format on

// A large array member of a struct.

struct K12 {
  int operator()() __qpu__ {
    S1 s{};
    return s.v[3];
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K12() -> i32
// CHECK:           %[[VAL_0:.*]] = cc.alloca !cc.struct<"S1" {!cc.array<i32 x 100>, f64} {{.*}}>
// CHECK-NOT:       cc.alloca
// CHECK:           %[[VAL_1:.*]] = cc.cast %[[VAL_0]] : (!cc.ptr<!cc.struct<"S1" {{.*}}>>) -> !cc.ptr<i8>
// CHECK:           call @llvm.memset.p0.i64(%[[VAL_1]], %{{.*}}, %{{.*}}, %{{.*}}) : (!cc.ptr<i8>, i8, i64, i1) -> ()
// CHECK:           cc.compute_ptr %[[VAL_0]][1]
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<f64>
// clang-format on

// An enumeration member is an integer.

struct K13 {
  WithEnum operator()() __qpu__ { return {}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K13() -> !cc.struct<"WithEnum" {i32, i32} [64,4]>
// CHECK:           %[[VAL_0:.*]] = cc.alloca !cc.struct<"WithEnum" {i32, i32} [64,4]>
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<i32>
// CHECK:           cc.compute_ptr %[[VAL_0]][1]
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<i32>
// clang-format on

// A half precision member.

struct K14 {
  WithF16 operator()() __qpu__ { return {}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K14() -> !cc.struct<"WithF16" {f16, i32} [64,4]>
// CHECK:           %[[VAL_0:.*]] = arith.constant 0.000000e+00 : f16
// CHECK:           cc.alloca !cc.struct<"WithF16" {f16, i32} [64,4]>
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<f16>
// clang-format on

// A complex member.

struct K15 {
  WithComplex operator()() __qpu__ { return {}; }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K15() -> !cc.struct<"WithComplex" {complex<f64>, i32} [192,8]>
// CHECK:           %[[VAL_0:.*]] = complex.constant [0.000000e+00, 0.000000e+00] : complex<f64>
// CHECK:           cc.alloca !cc.struct<"WithComplex" {complex<f64>, i32} [192,8]>
// CHECK:           cc.store %[[VAL_0]], %{{.*}} : !cc.ptr<complex<f64>>
// clang-format on

// An empty struct has nothing to initialize.

struct K16 {
  int operator()() __qpu__ {
    Empty e{};
    return 1;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K16() -> i32
// CHECK:           cc.alloca !cc.struct<"Empty" {} [8,1]>
// CHECK-NOT:       cc.store
// CHECK:           return
// clang-format on

// A member that is a named variable is copied. It is not built in place, since
// the variable has other uses.

struct K17 {
  long operator()() __qpu__ {
    P0 p{1, 2.0};
    O0 o{p, 3};
    return o.c;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K17() -> i64
// CHECK:           %[[VAL_0:.*]] = cc.alloca !cc.struct<"P0" {i32, f64} [128,8]>
// CHECK:           %[[VAL_1:.*]] = cc.load %[[VAL_0]] : !cc.ptr<!cc.struct<"P0" {i32, f64} [128,8]>>
// CHECK:           %[[VAL_2:.*]] = cc.alloca !cc.struct<"O0" {{.*}}>
// CHECK:           cc.store %[[VAL_1]], %{{.*}} : !cc.ptr<!cc.struct<"P0" {i32, f64} [128,8]>>
// clang-format on

// An array of structs. The elements are copied into the array.

struct K18 {
  double operator()() __qpu__ {
    P0 a[2] = {{1, 2.0}, {3, 4.0}};
    return a[1].b;
  }
};

// clang-format off
// CHECK-LABEL:   func.func @__nvqpp__mlirgen__K18() -> f64
// CHECK:           cc.alloca !cc.struct<"P0" {i32, f64} [128,8]>
// CHECK:           cc.alloca !cc.struct<"P0" {i32, f64} [128,8]>
// CHECK:           %[[VAL_0:.*]] = cc.alloca !cc.array<!cc.struct<"P0" {i32, f64} [128,8]> x 2>
// CHECK:           cc.load
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<!cc.struct<"P0" {i32, f64} [128,8]>>
// CHECK:           cc.compute_ptr %[[VAL_0]][1]
// CHECK:           cc.load
// CHECK:           cc.store %{{.*}}, %{{.*}} : !cc.ptr<!cc.struct<"P0" {i32, f64} [128,8]>>
// clang-format on
