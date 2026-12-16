/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ -DCUDAQ_HELLO_WORLD %s -o %t && %t | FileCheck --check-prefixes=DEFINE_ON %s
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if [ $(echo | cut -c4- ) -ge 20 ]; then \
// RUN:   nvq++ %s -o %t && %t | FileCheck %s; \
// RUN: fi
// clang-format on

#include "cudaq.h"

#ifdef CUDAQ_HELLO_WORLD
struct test : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
    bool bits_0 = mz(q);
    std::vector<bool> bits(1);
    bits[0] = bits_0;
    log_output(bits);
  }
};
#else
struct test : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    bool bits_0 = mz(q);
    std::vector<bool> bits(1);
    bits[0] = bits_0;
    log_output(bits);
  }
};
#endif

int main() {
  cudaq::sample(test{}).dump();
  return 0;
}

// DEFINE_ON: { [[B0:.*]]:[[C0:.*]] [[B1:.*]]:[[C1:.*]] }
// CHECK: { [[B0:.*]]:[[C0:.*]] }
