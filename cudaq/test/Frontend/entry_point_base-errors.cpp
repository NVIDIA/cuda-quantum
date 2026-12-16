/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: not cudaq-quake %s 2>&1 | FileCheck %s

#include <cudaq.h>

// A kernel class may have one base: `cudaq::EntryPoint<Output>`, which gives
// the kernel an output type and `log_output`. Any other base is not allowed.

struct Base {};

struct OtherBase : Base {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
  }
};

struct EntryAndOther : cudaq::EntryPoint<bool>, Base {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
  }
};

// clang-format off
// CHECK-DAG: error: class inheritance is not allowed for CUDA-Q kernel, other than from `cudaq::EntryPoint`
// clang-format on
