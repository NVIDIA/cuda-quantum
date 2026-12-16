/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s -check-prefix=LOOP
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s -check-prefix=LOG; fi
// clang-format on

#include <cudaq.h>
#include <iostream>

// The entry point that `cudaq::run` calls does not have the object of a kernel
// class, so it cannot read the data members. A kernel class with data members
// can be sampled but not run. Running it must be an error, and not a run with
// the wrong values.

struct WithMembers {
  int n = 4;
  int operator()() __qpu__ { return n + 1; }
};

struct WithoutMembers {
  int operator()() __qpu__ { return 7; }
};

// No default constructor: the members can only be given by the caller.
struct WithCtorMembers {
  int n;
  WithCtorMembers(int n) : n(n) {}
  int operator()() __qpu__ { return n + 1; }
};

int main() {
  auto ok = cudaq::run(2, WithoutMembers{});
  std::cout << "without members: " << ok[0] << '\n';
  try {
    auto bad = cudaq::run(2, WithMembers{});
    std::cout << "ran with " << bad[0] << '\n';
  } catch (const std::exception &e) {
    std::cout << "error: " << e.what() << '\n';
  }
  try {
    auto bad = cudaq::run(2, WithCtorMembers{4});
    std::cout << "ctor ran with " << bad[0] << '\n';
  } catch (const std::exception &e) {
    std::cout << "ctor error: " << e.what() << '\n';
  }
  return 0;
}

// A target that runs the kernel directly calls the object, so the members have
// their values.
// LOOP: without members: 7
// LOOP: ran with 5
// LOOP: ctor ran with 5
//
// A target that reports results through an output log launches an entry point
// that does not have the object, so it refuses the kernel.
// LOG: without members: 7
// LOG: error: {{.*}}cannot be called by cudaq::run
// LOG: ctor error: {{.*}}cannot be called by cudaq::run
// LOG-NOT: ran with
