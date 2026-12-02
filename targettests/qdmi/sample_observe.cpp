/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

// REQUIRES: qdmi
// RUN: nvq++ %s --target qdmi --qdmi-device mqt.ddsim.default -o %t
// RUN: %t | FileCheck %s
// RUN: nvq++ %s --target qdmi --qdmi-device mqt.ddsim.default --emulate \
// RUN:   -o %t.emulate
// RUN: not --crash %t.emulate 2>&1 | FileCheck %s --check-prefix=EMULATE

#include <cudaq.h>
#include <iostream>

struct SparseReadout {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q[2]);
    mz(q[0]);
  }
};

struct Eigenstate {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    h(q[0]);
    h(q[1]);
    s<cudaq::adj>(q[1]);
    x(q[2]);
  }
};

int main() {
  auto counts = cudaq::sample(16, SparseReadout{});
  if (counts.sequential_data() != std::vector<std::string>(16, "10"))
    return 1;
  auto sampled = cudaq::sample_async(16, 0, SparseReadout{});
  if (sampled.get() != counts)
    return 1;
  std::cout << "sample " << counts.count("10") << '\n';

  auto observable = 2.0 * cudaq::spin::x(0) + 3.0 * cudaq::spin::y(1) +
                    5.0 * cudaq::spin::z(2);
  auto future = cudaq::observe_async(16, 0, Eigenstate{}, observable);
  std::cout << "observe " << future.get().expectation() << '\n';
}

// CHECK: sample 16
// CHECK-NEXT: observe -6
// EMULATE: The QDMI target does not support emulation.
