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

// A struct larger than 16 bytes is passed in memory. Every member must reach
// the kernel intact with `cudaq::run`.

struct Large {
  int a;
  int b;
  long c;
  long d;
};

struct run_large {
  long operator()(Large s) __qpu__ {
    return 1000 * s.a + 100 * s.b + 10 * s.c + s.d;
  }
};

// The result is returned through a hidden argument.
struct run_large_vector {
  std::vector<long> operator()(Large s) __qpu__ { return {s.a, s.d}; }
};

struct Inner {
  int a;
  int b;
};

struct LargeNested {
  long x;
  Inner in;
  long y;
};

struct run_large_nested {
  long operator()(LargeNested s) __qpu__ {
    return 1000 * s.x + 100 * s.in.a + 10 * s.in.b + s.y;
  }
};

int main() {
  Large s{1, 2, 3, 4};
  printf("large: %ld\n", cudaq::run(1, run_large{}, s)[0]);
  // CHECK: large: 1234

  auto v = cudaq::run(1, run_large_vector{}, s)[0];
  printf("large vector: %ld %ld\n", v[0], v[1]);
  // CHECK: large vector: 1 4

  printf("large nested: %ld\n",
         cudaq::run(1, run_large_nested{}, LargeNested{1, {2, 3}, 4})[0]);
  // CHECK: large nested: 1234

  return 0;
}
