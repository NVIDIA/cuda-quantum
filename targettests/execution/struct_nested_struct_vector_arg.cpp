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

// A struct member that is a struct with a vector member. Every member must
// reach the kernel intact.

struct Inner {
  int a;
  std::vector<int> v;
};

struct Outer {
  int x;
  Inner in;
  int y;
};

struct sample_outer {
  void operator()(Outer o) __qpu__ {
    cudaq::qvector q(2);
    if (o.x == 1 && o.in.a == 2 && o.in.v.size() == 3 && o.in.v[0] == 3 &&
        o.in.v[2] == 5 && o.y == 6)
      x(q);
    mz(q);
  }
};

struct run_outer : cudaq::EntryPoint<int> {
  void operator()(Outer o) __qpu__ {
    int result = 100000 * o.x + 10000 * o.in.a + 1000 * o.in.v.size() +
                 100 * o.in.v[0] + 10 * o.in.v[2] + o.y;
    log_output(result);
  }
};

int main() {
  Outer o{1, {2, {3, 4, 5}}, 6};
  cudaq::sample(sample_outer{}, o).dump();
  // CHECK: { 11:1000 }

  printf("outer: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, run_outer{}, o)[0]);
  // CHECK: outer: 123356

  return 0;
}
