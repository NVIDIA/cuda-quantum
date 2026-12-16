/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

#include <cudaq.h>

#include <cstdint>

struct foo_test_result {
  std::int64_t a;
  std::int64_t b;
};

// A struct output takes a call of `log_output` for each member, in order.
__qpu__ void foo_test(cudaq::EntryPoint<foo_test_result> &self, int x) {
  cudaq::qvector q(x);
  h(q[0]);
  for (int i = 1; i < x; i++) {
    cx(q[i - 1], q[i]);
  }
  self.log_output(static_cast<std::int64_t>(9));
  self.log_output(static_cast<std::int64_t>(10));
}

struct bar_test_result {
  bool a;
};

__qpu__ void bar_test(cudaq::EntryPoint<bar_test_result> &self) {
  self.log_output(true);
}

struct baz_test_result {
  bool a;
  int b;
  std::int64_t c;
};

__qpu__ void baz_test(cudaq::EntryPoint<baz_test_result> &self) {
  cudaq::qvector q(5);
  h(q[0]);
  for (int i = 1; i < 5; i++) {
    cx(q[i - 1], q[i]);
  }
  self.log_output(true);
  self.log_output(9);
  self.log_output(static_cast<std::int64_t>(10));
}

int main() {
  {
    const auto results = cudaq::launch(
        cudaq::policy::run<foo_test_result>{5},
        cudaq::make_entry_point<foo_test_result>(foo_test), 2 + 3);
    for (auto i : results)
      printf("%lld, %lld\t", static_cast<long long>(i.a),
             static_cast<long long>(i.b));
    printf("\n");
  }
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<bar_test_result>{4},
                      cudaq::make_entry_point<bar_test_result>(bar_test));
    for (auto i : results)
      printf("%d\t", (int)i.a);
    printf("\n");
  }
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<baz_test_result>{3},
                      cudaq::make_entry_point<baz_test_result>(baz_test));
    for (auto i : results)
      printf("%d, %d, %lld\t", (int)i.a, i.b, static_cast<long long>(i.c));
    printf("\n");
  }
  return 0;
}

// CHECK: 9, 10   9, 10   9, 10   9, 10   9, 10
// CHECK: 1       1       1       1
// CHECK: 1, 9, 10        1, 9, 10        1, 9, 10
