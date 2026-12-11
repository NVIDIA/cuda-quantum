/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %anyon_avail; then nvq++ --target anyon --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %ionq_avail; then nvq++ --target ionq --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %oqc_avail; then nvq++ --target oqc --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cmath>
#include <cstdio>
#include <cudaq.h>

// `observe` of a kernel that declares its output observes the qubits that the
// kernel logs: the index of a term of the observable is the position of a
// logged measurement, in the order the kernel logged them, not the order the
// qubits were allocated.

struct prepared : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    x(q[1]); // q0 is |0>, q1 is |1>.
    bool b1 = mz(q[1]);
    bool b0 = mz(q[0]);
    std::vector<bool> bits(2);
    bits[0] = b1; // position 0 is q1.
    bits[1] = b0; // position 1 is q0.
    log_output(bits);
  }
};

// Not a computational basis state, and a position order that is not the order
// of the qubits: only the right mapping gives the expected value.
struct entangled : cudaq::EntryPoint<std::vector<bool>> {
  void operator()(double t) __qpu__ {
    cudaq::qvector q(3);
    ry(t, q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    rx(0.7 * t, q[2]);
    x<cudaq::ctrl>(q[2], q[1]);
    bool b2 = mz(q[2]);
    bool b0 = mz(q[0]);
    bool b1 = mz(q[1]);
    std::vector<bool> bits(3);
    bits[0] = b2;
    bits[1] = b0;
    bits[2] = b1;
    log_output(bits);
  }
};

int main() {
  using namespace cudaq;
  auto near = [](double a, double b, double tol) { return std::abs(a - b) < tol; };

  // Position 0 is q1, which is |1>.
  printf("z0 %s\n",
         near(observe(10000, prepared{}, spin_op::z(0)).expectation(), -1.0,
              0.05)
             ? "ok"
             : "wrong");
  // Position 1 is q0, which is |0>.
  printf("z1 %s\n",
         near(observe(10000, prepared{}, spin_op::z(1)).expectation(), 1.0,
              0.05)
             ? "ok"
             : "wrong");
  printf("z0z1 %s\n",
         near(observe(10000, prepared{},
                      spin_op::z(0) * spin_op::z(1))
                  .expectation(),
              -1.0, 0.05)
             ? "ok"
             : "wrong");

  // The value was computed by the exact simulator for the positions below.
  auto H = 0.5 * spin_op::x(0) * spin_op::x(1) +
           0.25 * spin_op::y(1) * spin_op::y(2) + 0.75 * spin_op::z(0) +
           0.3 * spin_op::z(2) * spin_op::x(1) -
           0.2 * spin_op::y(0) * spin_op::z(2);
  printf("entangled %s\n",
         near(observe(100000, entangled{}, H, 0.9).expectation(), 0.448, 0.02)
             ? "ok"
             : "wrong");
  return 0;
}

// CHECK: z0 ok
// CHECK: z1 ok
// CHECK: z0z1 ok
// CHECK: entangled ok
