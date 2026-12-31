/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s | FileCheck %s

// Initializing a struct from a vector value copy-constructs the vector. On the
// QPU side a vector is a span (pointer, length), so the copy forwards the span
// and does not duplicate the elements. This must lower to a store of the span
// into the struct. (An unsupported constructor here used to continue lowering
// with a value that the initializer list did not expect, and fail an
// assertion.)

#include "cudaq/qis/qubit_qis.h"

struct Foo {
  int bar;
  std::vector<int> baz;
};

struct Quark {
  Foo operator()(std::vector<int> v) __qpu__ { return {747, v}; }
};

int main() {
  Quark{}({1, 2});
  return 0;
}

// CHECK-LABEL: func.func @__nvqpp__mlirgen__Quark(
// CHECK-SAME: %[[ARG:.*]]: !cc.sequence<i32>
// CHECK: cc.store %[[ARG]], %{{.*}} : !cc.ptr<!cc.sequence<i32>>
