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

// PTSBE trace of nvq++-compiled kernels with reset, mx, my and mid-circuit
// measurement.

#include <cudaq.h>
#include <cudaq/algorithms/draw.h>
#include <cudaq/ptsbe/PTSBESample.h>

#include <cstdio>

struct ResetKernel {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    reset(q[0]);
    x(q[1]);
    mz(q);
  }
};

struct BasisMeasureKernel {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    mx(q[0]);
    my(q[1]);
    mz(q[2]);
  }
};

struct SyndromeLoopKernel {
  void operator()() __qpu__ {
    cudaq::qvector data(2);
    cudaq::qubit ancilla;
    h(data[0]);
    for (int round = 0; round < 2; ++round) {
      x<cudaq::ctrl>(data[0], ancilla);
      x<cudaq::ctrl>(data[1], ancilla);
      mz(ancilla);
      reset(ancilla);
    }
    mz(data);
  }
};

// Print the PTSBE trace of a kernel, with `mz` noise, one entry per line.
// Mid-circuit measurements are marked.
template <typename Kernel>
void printTrace(const char *label, Kernel &&kernel) {
  const auto trace =
      cudaq::contrib::traceFromKernel(kernel, cudaq::get_platform());
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("mz", cudaq::bit_flip_channel(0.1));
  const auto ptsbeTrace = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);
  const auto mid = cudaq::ptsbe::detail::findMidCircuitMeasurements(ptsbeTrace);
  printf("%s\n", label);
  for (std::size_t i = 0; i < ptsbeTrace.size(); ++i) {
    const auto &inst = ptsbeTrace[i];
    const bool isMid = std::find(mid.begin(), mid.end(), i) != mid.end();
    printf("  %s %zu%s\n", inst.name.c_str(), inst.targets.front(),
           isMid ? " mid" : "");
  }
}

int main() {
  printTrace("RESET", ResetKernel{});
  printTrace("BASIS", BasisMeasureKernel{});
  printTrace("LOOP", SyndromeLoopKernel{});
  return 0;
}

// clang-format off
// CHECK-LABEL: RESET
// CHECK-NEXT:    h 0
// CHECK-NEXT:    reset 0
// CHECK-NEXT:    x 1
// CHECK-NEXT:    mz 0
// CHECK-NEXT:    bit_flip_channel 0
// CHECK-NEXT:    mz 1
// CHECK-NEXT:    bit_flip_channel 1
// CHECK-LABEL: BASIS
// CHECK-NEXT:    x 0
// CHECK-NEXT:    h 0
// CHECK-NEXT:    mz 0
// CHECK-NEXT:    bit_flip_channel 0
// CHECK-NEXT:    sdg 1
// CHECK-NEXT:    h 1
// CHECK-NEXT:    mz 1
// CHECK-NEXT:    bit_flip_channel 1
// CHECK-NEXT:    mz 2
// CHECK-NEXT:    bit_flip_channel 2
// CHECK-LABEL: LOOP
// CHECK-NEXT:    h 0
// CHECK-NEXT:    x 2
// CHECK-NEXT:    x 2
// CHECK-NEXT:    bit_flip_channel 2
// CHECK-NEXT:    mz 2 mid
// CHECK-NEXT:    reset 2
// CHECK-NEXT:    x 2
// CHECK-NEXT:    x 2
// CHECK-NEXT:    bit_flip_channel 2
// CHECK-NEXT:    mz 2 mid
// CHECK-NEXT:    reset 2
// CHECK-NEXT:    mz 0
// CHECK-NEXT:    bit_flip_channel 0
// CHECK-NEXT:    mz 1
// CHECK-NEXT:    bit_flip_channel 1
// clang-format on
