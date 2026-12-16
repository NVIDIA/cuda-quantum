/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t | FileCheck %s

#include <cudaq.h>

struct MyTuple {
  bool boolVal;
  std::int64_t i64Val;
  double f64Val;
};

// Kernels that have no quantum operation: each logs its output and the launcher
// collects it. A struct logs its members one at a time, in order.
auto struct_test = cudaq::make_entry_point<MyTuple>(
    [](cudaq::EntryPoint<MyTuple> &self, bool b, std::int64_t i, double d)
        __qpu__ {
          self.log_output(b);
          self.log_output(i);
          self.log_output(d);
        });
auto simple_test = cudaq::make_entry_point<int>(
    [](cudaq::EntryPoint<int> &self) __qpu__ { self.log_output(42); });
auto int_test = cudaq::make_entry_point<int>(
    [](cudaq::EntryPoint<int> &self, int i) __qpu__ { self.log_output(i); });
auto float_test =
    cudaq::make_entry_point<float>([](cudaq::EntryPoint<float> &self, float f)
                                       __qpu__ { self.log_output(f); });
auto double_test = cudaq::make_entry_point<double>(
    [](cudaq::EntryPoint<double> &self, double d)
        __qpu__ { self.log_output(d); });
auto bool_test = cudaq::make_entry_point<bool>(
    [](cudaq::EntryPoint<bool> &self, bool b) __qpu__ { self.log_output(b); });

int main() {
  int c = 0;
  {
    const auto results = cudaq::launch(cudaq::policy::run<MyTuple>{3},
                                       struct_test, true, 654, 9.123);
    if (results.size() != 3) {
      printf("FAILED! Expected 3 shots. Got %lu\n", results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: {%s, %lld, %.3f}\n", c++, i.boolVal ? "true" : "false",
               static_cast<long long>(i.i64Val), i.f64Val);
      printf("success!\n");
    }
  }
  {
    const auto results = cudaq::launch(cudaq::policy::run<int>{5}, simple_test);
    if (results.size() != 5) {
      printf("FAILED! Expected 5 shots. Got %lu\n", results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: %d\n", c++, i);
      printf("success!\n");
    }
  }
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<int>{4}, int_test, 37);
    if (results.size() != 4) {
      printf("FAILED! Expected 4 shots. Got %lu\n", results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: %d\n", c++, i);
      printf("success!\n");
    }
  }
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<float>{3}, float_test, 2.71828f);
    if (results.size() != 3) {
      printf("FAILED! Expected 3 shots. Got %lu\n", results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: %.3f\n", c++, i);
      printf("success!\n");
    }
  }
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<double>{2}, double_test, 1.41421356);
    if (results.size() != 2) {
      printf("FAILED! Expected 2 shots. Got %lu\n", results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: %.4f\n", c++, i);
      printf("success!\n");
    }
  }
  {
    const auto results =
        cudaq::launch(cudaq::policy::run<bool>{5}, bool_test, true);
    if (results.size() != 5) {
      printf("FAILED! Expected 5 shots. Got %lu\n", results.size());
    } else {
      c = 0;
      for (auto i : results)
        printf("%d: %s\n", c++, i ? "true" : "false");
      printf("success!\n");
    }
  }
  return 0;
}

// CHECK: 0: {true, 654, 9.123}
// CHECK: 1: {true, 654, 9.123}
// CHECK: 2: {true, 654, 9.123}
// CHECK: success!
// CHECK: 0: 42
// CHECK: 1: 42
// CHECK: 2: 42
// CHECK: 3: 42
// CHECK: 4: 42
// CHECK: success!
// CHECK: 0: 37
// CHECK: 1: 37
// CHECK: 2: 37
// CHECK: 3: 37
// CHECK: success!
// CHECK: 0: 2.718
// CHECK: 1: 2.718
// CHECK: 2: 2.718
// CHECK: success!
// CHECK: 0: 1.4142
// CHECK: 1: 1.4142
// CHECK: success!
// CHECK: 0: true
// CHECK: 1: true
// CHECK: 2: true
// CHECK: 3: true
// CHECK: 4: true
// CHECK: success!
