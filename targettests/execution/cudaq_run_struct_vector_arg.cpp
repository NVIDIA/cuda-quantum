/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>

// A vector member is larger in the C++ struct than in the kernel. The members
// after it must reach the kernel intact when the arguments are synthesized into
// the kernel.

struct S {
  int a;
  std::vector<int> v;
  int b;
};

struct read_struct : cudaq::EntryPoint<int> {
  void operator()(S s) __qpu__ {
    log_output(10000 * s.a + 1000 * s.b + 100 * s.v.size() + 10 * s.v[0] +
               s.v[2]);
  }
};

struct read_struct_vector : cudaq::EntryPoint<int> {
  void operator()(std::vector<S> s) __qpu__ {
    log_output(10000 * s.size() + 1000 * s[1].a + 100 * s[1].b +
               10 * s[1].v.size() + s[1].v[3]);
  }
};

int main() {
  S s{3, {4, 5, 6}, 7};
  printf("struct: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, read_struct{}, s)[0]);

  std::vector<S> vec{{1, {8}, 2}, {3, {6, 7, 8, 9}, 5}};
  printf("vector: %d\n", cudaq::launch(cudaq::policy::run<int>{1},
                                       read_struct_vector{}, vec)[0]);
  return 0;
}

// CHECK: struct: 37346
// CHECK: vector: 23549
