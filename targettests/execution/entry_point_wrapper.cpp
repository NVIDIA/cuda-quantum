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

// A function or a lambda cannot derive from `cudaq::EntryPoint<Output>`, so it
// is wrapped by `cudaq::make_entry_point<Output>`, which gives it an output
// type. The kernel takes the entry point as its first argument, `self`, and
// logs through it. The device function has no such argument.

// A function kernel.
__qpu__ void flip(cudaq::EntryPoint<bool> &self) {
  cudaq::qubit q;
  x(q);
  bool b = mz(q);
  self.log_output(b);
}

int main() {
  // The function, wrapped.
  auto flipped = cudaq::make_entry_point<bool>(flip);
  auto a = cudaq::launch(cudaq::policy::run<bool>{3}, flipped);
  printf("function: %zu", a.size());
  for (bool b : a)
    printf(" %d", static_cast<int>(b));
  printf("\n");

  // A lambda with arguments. The return value is not the output.
  auto doubled = cudaq::make_entry_point<int>(
      [](cudaq::EntryPoint<int> &self, int n, int m) __qpu__ {
        cudaq::qubit q;
        mz(q);
        self.log_output(n * 2 + m);
        return -1;
      });
  auto d = cudaq::launch(cudaq::policy::run<int>{2}, doubled, 5, 3);
  printf("lambda: %zu", d.size());
  for (int v : d)
    printf(" %d", v);
  printf("\n");

  // A lambda that logs a whole vector, in one call.
  auto bits = cudaq::make_entry_point<std::vector<bool>>(
      [](cudaq::EntryPoint<std::vector<bool>> &self) __qpu__ {
        cudaq::qvector q(4);
        x(q[1]);
        x(q[3]);
        std::vector<bool> b(4);
        for (int i = 0; i < 4; ++i)
          b[i] = mz(q[i]);
        self.log_output(b);
      });
  auto s = cudaq::launch(cudaq::policy::sample{10}, bits);
  printf("sample: %zu %zu\n", s.size(), s.count("0101"));
  return 0;
}

// clang-format off
// CHECK: function: 3 1 1 1
// CHECK: lambda: 2 13 13
// CHECK: sample: 1 10
// clang-format on
