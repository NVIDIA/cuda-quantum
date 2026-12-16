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

// The entry point of a wrapped kernel is the first argument, `self`. It may be
// spelled with `auto`, and it may be constrained by a concept: clang
// instantiates the kernel for the type of the entry point, and the bridge
// lowers that instantiation.

// A function template whose entry point is deduced.
template <typename Self>
__qpu__ void flip(Self &self) {
  cudaq::qubit q;
  x(q);
  bool b = mz(q);
  self.log_output(b);
}

template <typename Result>
void print(const char *name, const std::vector<Result> &results) {
  printf("%s:", name);
  for (auto r : results)
    printf(" %d", static_cast<int>(r));
  printf("\n");
}

int main() {
  // A generic lambda. The kernel is only called through the launcher, so clang
  // instantiates it when it instantiates the launcher, after the lambda is
  // seen.
  auto doubled = cudaq::make_entry_point<int>([](auto &self, int n) __qpu__ {
    cudaq::qubit q;
    mz(q);
    self.log_output(n * 2);
  });
  print("auto", cudaq::launch(cudaq::policy::run<int>{2}, doubled, 10));

  // A generic lambda whose entry point is constrained to have an output of int.
  auto next = cudaq::make_entry_point<int>(
      [](cudaq::OutputChannelFor<int> auto &self, int n) __qpu__ {
        cudaq::qubit q;
        mz(q);
        self.log_output(n + 1);
      });
  print("constrained", cudaq::launch(cudaq::policy::run<int>{2}, next, 41));

  // A function template, wrapped. The entry point is the one the wrapper makes.
  auto flipped = cudaq::make_entry_point<bool>(flip<cudaq::EntryPoint<bool>>);
  print("template", cudaq::launch(cudaq::policy::run<bool>{3}, flipped));

  // Two generic lambdas in one program have different entry points.
  auto flag = cudaq::make_entry_point<bool>([](auto &self) __qpu__ {
    cudaq::qubit q;
    x(q);
    bool b = mz(q);
    self.log_output(b);
  });
  print("bool", cudaq::launch(cudaq::policy::run<bool>{2}, flag));

  // Bits, logged whole, to a `sample`.
  auto bits =
      cudaq::make_entry_point<std::vector<bool>>([](auto &self) __qpu__ {
        cudaq::qvector q(4);
        x(q[1]);
        x(q[3]);
        std::vector<bool> b(4);
        for (int i = 0; i < 4; ++i)
          b[i] = mz(q[i]);
        self.log_output(b);
      });
  auto sampled = cudaq::launch(cudaq::policy::sample{10}, bits);
  printf("sample: %zu %zu\n", sampled.size(), sampled.count("0101"));
  return 0;
}

// clang-format off
// CHECK: auto: 20 20
// CHECK: constrained: 42 42
// CHECK: template: 1 1 1
// CHECK: bool: 1 1
// CHECK: sample: 1 10
// clang-format on
