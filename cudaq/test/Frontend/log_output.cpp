/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: cudaq-quake -D CUDAQ_SIMULATION_SCALAR_FP64 %s | cudaq-opt | FileCheck %s
// RUN: not cudaq-quake -D CUDAQ_SIMULATION_SCALAR_FP64 -D LOG_A_QUBIT %s 2>&1 | FileCheck --check-prefix=QUBIT %s
// RUN: not cudaq-quake -D CUDAQ_SIMULATION_SCALAR_FP64 -D LOG_A_HANDLE %s 2>&1 | FileCheck --check-prefix=HANDLE %s
// clang-format on

// A kernel makes a value observable with `cudaq::detail::log_output`, without
// returning it. The value is of a type that a kernel may return: arithmetic, a
// vector of such a type, or a struct of such types.

#include <cudaq.h>

struct Pair {
  int count;
  double weight;
};

struct Nested {
  Pair pair;
  std::vector<double> samples;
};

#ifdef LOG_A_QUBIT
struct LogQubit {
  void operator()() __qpu__ {
    cudaq::qubit q;
    cudaq::detail::log_output(q);
  }
};
// The type is not one that a kernel may log: the call does not match.
// QUBIT: no matching function for call to 'log_output'
#endif

#ifdef LOG_A_HANDLE
struct LogHandle {
  void operator()() __qpu__ {
    cudaq::qubit q;
    auto h = mz(q);
    cudaq::detail::log_output(h);
  }
};
// HANDLE: no matching function for call to 'log_output'
#endif

struct LogScalar {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    cudaq::detail::log_output(b);
  }
};

struct LogInt {
  void operator()(int n) __qpu__ {
    int twice = n + n;
    cudaq::detail::log_output(twice);
  }
};

struct LogDouble {
  void operator()(double d) __qpu__ { cudaq::detail::log_output(d); }
};

struct LogVector {
  void operator()(std::vector<int> v) __qpu__ { cudaq::detail::log_output(v); }
};

struct LogVectorOfVectors {
  void operator()(std::vector<std::vector<double>> v) __qpu__ {
    cudaq::detail::log_output(v);
  }
};

struct LogStruct {
  void operator()(Pair p) __qpu__ { cudaq::detail::log_output(p); }
};

struct LogNested {
  void operator()(Nested n) __qpu__ { cudaq::detail::log_output(n); }
};

// clang-format off
// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogScalar
// CHECK:         quake.evince %{{.*}} : (i1) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogInt
// CHECK:         quake.evince %{{.*}} : (i32) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogDouble
// CHECK:         quake.evince %{{.*}} : (f64) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogVector
// CHECK:         quake.evince %{{.*}} : (!cc.sequence<i32>) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogVectorOfVectors
// CHECK:         quake.evince %{{.*}} : (!cc.sequence<!cc.sequence<f64>>) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogStruct
// CHECK:         quake.evince %{{.*}} : (!cc.struct<"Pair" {i32, f64} {{.*}}>) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__LogNested
// CHECK:         quake.evince %{{.*}} : (!cc.struct<"Nested" {!cc.struct<"Pair" {{.*}}>, !cc.sequence<f64>} {{.*}}>) -> ()
// clang-format on
