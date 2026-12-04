/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// REQUIRES: qdmi
// clang-format off
// RUN: nvq++ --target qdmi --qdmi-device mqt.ddsim.default --qdmi-program-format qasm2 %s -o %t
// RUN: %t | FileCheck %s
// RUN: nvq++ --target qdmi --qdmi-device mqt.ddsim.default %s -o %t.qir
// RUN: %t.qir | FileCheck %s
// clang-format on

#include <cudaq.h>
#include <iostream>
#include <sstream>

struct implicit_sample {
  void operator()() __qpu__ {
    cudaq::qvector q(65);
    x(q[1]);
    x(q[64]);
  }
};

struct subset_sample {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    h(q[0]);
    s<cudaq::ctrl>(!q[1], q[0]);
    s<cudaq::ctrl>(!q[1], q[0]);
    h(q[0]);
    mz(q[2]);
    mz(q[0]);
  }
};

struct eigenstate {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q);
    s<cudaq::adj>(q[1]);
  }
};

struct xy_measurements {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q);
    r1(1.5707963267948966, q[1]);
    r1<cudaq::adj>(1.5707963267948966, q[1]);
    s<cudaq::adj>(q[1]);
    mx(q[0]);
    my(q[1]);
  }
};

int main() {
  auto samples = cudaq::sample_async(8, 0, implicit_sample{});
  auto observation = cudaq::observe_async(8, 0, eigenstate{},
                                          2.0 * cudaq::spin_op::x(0) +
                                              3.0 * cudaq::spin_op::y(1));
  std::stringstream saved;
  saved << samples;
  std::string expected(65, '0');
  expected[1] = expected[64] = '1';
  std::cout << "wide=" << samples.get().count(expected) << '\n';
  std::cout << "expectation=" << observation.get().expectation() << '\n';
  std::cout << "subset=" << cudaq::sample(8, subset_sample{}).count("10")
            << '\n';
  std::cout << "xy=" << cudaq::sample(8, xy_measurements{}).count("01") << '\n';
  saved >> samples;
  try {
    samples.get();
  } catch (const std::runtime_error &error) {
    std::cout << error.what() << '\n';
  }
}

// CHECK: wide=8
// CHECK: expectation=-1
// CHECK: subset=8
// CHECK: xy=8
// CHECK: QDMI device does not support reopening jobs.
