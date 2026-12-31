/*******************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: if %quantinuum_avail; then nvq++ -fno-quantum-optimization --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include "cudaq/qis/qubit_qis.h"
#include <cudaq/algorithms/resource_estimation.h>

struct mykernel {
  auto operator()() __qpu__ {
    cudaq::qubit q;

    rx(.0, q);
    ry(.0, q);
    rz(.0, q);
    h(q);
    x(q);
    y(q);
    z(q);
    s(q);
    t(q);
  }
};

int main() {
  auto kernel = mykernel{};
  auto gateCounts = cudaq::estimate_resources(kernel);

  gateCounts.dump();
  // clang-format off
  // CHECK: Total # of gates: 9, total # of qubits: 1
  // Note: This is a little fragile with filecheck, it's important to have `rx :  1`
  //       before `x :  1` or else `x :  1` will match `rx :  1` and `rx :  1` will
  //       have no matches
  // CHECK-DAG: rx :  1
  // CHECK-DAG: ry :  1
  // CHECK-DAG: rz :  1
  // CHECK-DAG: h :  1
  // CHECK-DAG: x :  1
  // CHECK-DAG: y :  1
  // CHECK-DAG: z :  1
  // CHECK-DAG: s :  1
  // CHECK-DAG: t :  1
  // clang-format on

  return 0;
}
