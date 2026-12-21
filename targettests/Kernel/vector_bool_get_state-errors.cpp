/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Defining `CUDAQ_QUANTUM_DEVICE` selects the `get_state` of a quantum device,
// which records the name and the arguments of the kernel. That is all this test
// needs, so it does not depend on a backend being built.
// RUN: nvq++ -DCUDAQ_QUANTUM_DEVICE %s -o %t && not %t 2>&1 | FileCheck %s

#include <cudaq.h>
#include <exception>
#include <iostream>

// A state of a quantum device holds copies of the C++ arguments. A
// `std::vector<bool>` is not converted as it is for a kernel call, so getting
// the state must be an error.

struct Prep {
  void operator()(std::vector<bool> flips) __qpu__ {
    cudaq::qvector q(2);
    if (flips[0])
      x(q[0]);
  }
};

__qpu__ void use(cudaq::state *s) {
  cudaq::qvector q(s);
  mz(q);
}

int main() {
  try {
    auto s = cudaq::get_state(Prep{}, std::vector<bool>{true, false});
    cudaq::sample(use, &s).dump();
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
  return 0;
}

// CHECK: error: kernel {{.*}}Prep{{.*}} has a std::vector<bool> argument
// CHECK-NOT: {{[01]+}}:{{[0-9]+}}
