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

#include <cstdio>
#include <cudaq.h>

// `cudaq::sample` of a kernel that declares its output as bits. The kernel
// measures and logs; the sample counts the logged bit strings, in the order of
// the `log_output` calls, with no implicit register and no implicit
// measurements.

// The kernel logs the bits in a different order than it allocated the qubits.
struct Reversed : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    bool b0 = mz(q[0]);
    bool b1 = mz(q[1]);
    bool b2 = mz(q[2]);
    std::vector<bool> bits(3);
    bits[0] = b2;
    bits[1] = b1;
    bits[2] = b0;
    log_output(bits);
  }
};

// An argument selects the state, and a qubit that is not logged is not part of
// the sample.
struct Chosen : cudaq::EntryPoint<std::vector<bool>> {
  void operator()(bool flip) __qpu__ {
    cudaq::qvector q(2);
    if (flip)
      x(q[1]);
    bool b = mz(q[1]);
    std::vector<bool> bits(1);
    bits[0] = b;
    log_output(bits);
  }
};

// The argument selects how many of the qubits are flipped.
struct Flip : cudaq::EntryPoint<std::vector<bool>> {
  void operator()(int n) __qpu__ {
    cudaq::qvector q(3);
    for (int i = 0; i < n; ++i)
      x(q[i]);
    log_output(cudaq::to_bools(mz(q)));
  }
};

int main() {
  // Default shots.
  auto a = cudaq::sample(Reversed{});
  printf("default: %zu %zu\n", a.size(), a.count("001"));

  // Explicit shots.
  auto b = cudaq::sample(40, Reversed{});
  printf("shots: %zu %zu\n", b.size(), b.count("001"));

  // Options. The shot count is honored.
  cudaq::sample_options options;
  options.shots = 25;
  auto c = cudaq::sample(options, Chosen{}, true);
  printf("options: %zu %zu\n", c.size(), c.count("1"));

  // The arguments reach the kernel.
  auto d = cudaq::sample(10, Chosen{}, false);
  printf("args: %zu %zu\n", d.size(), d.count("0"));

  // explicit_measurements has no meaning here.
  options.explicit_measurements = true;
  try {
    cudaq::sample(options, Chosen{}, true);
    printf("no error\n");
  } catch (const std::invalid_argument &e) {
    printf("explicit_measurements rejected\n");
  }

  // Broadcast over argument sets: one sample for each, in order.
  std::vector<int> flips{0, 1, 3};
  auto all = cudaq::sample(Flip{}, cudaq::make_argset(flips));
  printf("broadcast: %zu %zu %zu %zu\n", all.size(), all[0].count("000"),
         all[1].count("100"), all[2].count("111"));
  auto some = cudaq::sample(7, Flip{}, cudaq::make_argset(flips));
  printf("broadcast shots: %zu\n", some[2].count("111"));
  cudaq::sample_options broadcastOptions;
  broadcastOptions.shots = 9;
  auto opts =
      cudaq::sample(broadcastOptions, Flip{}, cudaq::make_argset(flips));
  printf("broadcast options: %zu\n", opts[1].count("100"));

  // Without waiting. The future gives the sample.
  auto f1 = cudaq::sample_async(Reversed{});
  auto r1 = f1.get();
  printf("async: %zu %zu\n", r1.size(), r1.count("001"));

  auto f2 = cudaq::sample_async(0, Chosen{}, true);
  printf("async qpu: %zu\n", f2.get().count("1"));

  auto f3 = cudaq::sample_async(15, 0, Reversed{});
  printf("async shots: %zu\n", f3.get().count("001"));

  // Options: the shot count is honored and the arguments reach the kernel.
  cudaq::sample_options asyncOptions;
  asyncOptions.shots = 12;
  auto f4 = cudaq::sample_async(asyncOptions, 0, Chosen{}, true);
  printf("async options: %zu\n", f4.get().count("1"));

  // An error is raised at the call, not in the task.
  try {
    asyncOptions.explicit_measurements = true;
    cudaq::sample_async(asyncOptions, 0, Chosen{}, true);
    printf("no error\n");
  } catch (const std::invalid_argument &) {
    printf("async explicit_measurements rejected\n");
  }

  // A QPU that does not exist is an error at the call.
  try {
    cudaq::sample_async(99, Chosen{}, true);
    printf("no error\n");
  } catch (const std::invalid_argument &) {
    printf("async bad qpu rejected\n");
  }
  return 0;
}

// CHECK: default: 1 1000
// CHECK: shots: 1 40
// CHECK: options: 1 25
// CHECK: args: 1 10
// CHECK: explicit_measurements rejected
// CHECK: broadcast: 3 1000 1000 1000
// CHECK: broadcast shots: 7
// CHECK: broadcast options: 9
// CHECK: async: 1 1000
// CHECK: async qpu: 1000
// CHECK: async shots: 15
// CHECK: async options: 12
// CHECK: async explicit_measurements rejected
// CHECK: async bad qpu rejected
