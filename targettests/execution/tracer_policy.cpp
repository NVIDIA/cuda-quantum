/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

// Trace kernels using the `tracer_policy`.

#include <cstdio>
#include <cudaq.h>
#include <cudaq/algorithms/launch.h>
#include <cudaq/algorithms/tracer/policy.h>

struct Rotation {
  void operator()(double theta) __qpu__ {
    cudaq::qvector q(2);
    rx(theta, q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q);
  }
};

struct Branching {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    if (mz(q[0]))
      x(q[1]);
  }
};

struct InlineNoise {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    cudaq::apply_noise<cudaq::bit_flip_channel>(0.25, q);
  }
};

template <typename Kernel, typename... Args>
void trace(const char *name, cudaq::tracer_policy policy, Kernel &&kernel,
           Args &&...args) {
  policy.kernelName = cudaq::getKernelName(kernel);
  auto traced = cudaq::detail::launch(policy, /*qpu_id=*/0,
                                      cudaq::get_platform(), kernel, args...);
  printf("%s: qubits=%zu conditionals=%d\n", name, traced.trace.getNumQudits(),
         traced.hasConditionalsOnMeasureResults);
  for (const auto &inst : traced.trace) {
    printf("  %s", inst.name.c_str());
    for (auto param : inst.params)
      printf(" (%.2f)", param);
    for (const auto &q : inst.controls)
      printf(" c%zu", q.id);
    for (const auto &q : inst.targets)
      printf(" t%zu", q.id);
    printf("\n");
  }
}

int main() {
  trace("rotation", {}, Rotation{}, 0.5);
  // Each launch starts from a clean trace and qubit numbering.
  trace("again", {}, Rotation{}, 1.5);
  trace("branching", {}, Branching{});

  // The noise model resolves the name of the channel.
  cudaq::noise_model noise;
  cudaq::tracer_policy policy;
  policy.noiseModel = &noise;
  trace("noise", policy, InlineNoise{});
  return 0;
}

// CHECK: rotation: qubits=2 conditionals=0
// CHECK-NEXT: rx (0.50) t0
// CHECK-NEXT: x c0 t1
// CHECK-NEXT: mz t0
// CHECK-NEXT: mz t1
// CHECK-NEXT: again: qubits=2 conditionals=0
// CHECK-NEXT: rx (1.50) t0
// CHECK-NEXT: x c0 t1
// CHECK-NEXT: mz t0
// CHECK-NEXT: mz t1
// CHECK-NEXT: branching: qubits=2 conditionals=1
// CHECK-NEXT: h t0
// CHECK-NEXT: mz t0
// CHECK: noise: qubits=1 conditionals=0
// CHECK-NEXT: x t0
// CHECK-NEXT: bit_flip_channel (0.25) t0
