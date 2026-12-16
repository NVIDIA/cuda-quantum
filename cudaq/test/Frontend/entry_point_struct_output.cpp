// ========================================================================== //
// Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        //
// All rights reserved.                                                       //
//                                                                            //
// This source code and the accompanying materials are made available under   //
// the terms of the Apache License 2.0 which accompanies this distribution.   //
// ========================================================================== //

// RUN: cudaq-quake %s | FileCheck %s

#include <cstdint>
#include <cudaq.h>
#include <tuple>

// The output of a kernel is a struct in the IR, whatever the type in C++ is,
// and its members are in the order of the constructor. A standard library may
// lay the members of a `std::tuple` out in memory in any order, and that must
// not show here: the call of `log_output` that makes member `i` is matched to
// member `i` of this struct.

struct AsTuple : cudaq::EntryPoint<std::tuple<bool, std::int64_t, double>> {
  void operator()() __qpu__ {
    log_output(true);
    log_output(static_cast<std::int64_t>(1));
    log_output(2.0);
  }
};

struct AsPair : cudaq::EntryPoint<std::pair<int, double>> {
  void operator()() __qpu__ {
    log_output(1);
    log_output(2.0);
  }
};

struct Point {
  bool flag;
  std::int64_t count;
  double weight;
};

struct AsAggregate : cudaq::EntryPoint<Point> {
  void operator()() __qpu__ {
    log_output(true);
    log_output(static_cast<std::int64_t>(1));
    log_output(2.0);
  }
};

// CHECK-LABEL: func.func @__nvqpp__mlirgen__AsTuple
// CHECK-SAME: "cudaq-output-type" = !cc.struct<{i1, i64, f64}>
// CHECK: quake.evince %{{.*}} : (i1) -> ()
// CHECK: quake.evince %{{.*}} : (i64) -> ()
// CHECK: quake.evince %{{.*}} : (f64) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__AsPair
// CHECK-SAME: "cudaq-output-type" = !cc.struct<{i32, f64}
// CHECK: quake.evince %{{.*}} : (i32) -> ()
// CHECK: quake.evince %{{.*}} : (f64) -> ()

// CHECK-LABEL: func.func @__nvqpp__mlirgen__AsAggregate
// CHECK-SAME: "cudaq-output-type" = !cc.struct<"Point" {i1, i64, f64}
// CHECK: quake.evince %{{.*}} : (i1) -> ()
// CHECK: quake.evince %{{.*}} : (i64) -> ()
// CHECK: quake.evince %{{.*}} : (f64) -> ()
