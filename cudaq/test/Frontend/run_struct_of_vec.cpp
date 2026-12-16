/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake -verify %s
// expected-no-diagnostics

// The bridge accepts a struct with a vector member as a kernel result. Whether
// that can be the output of a launch is not known to the bridge, and is
// reported when the kernel is launched.

#include <cudaq.h>
#include <iostream>

__qpu__ std::vector<std::vector<int>> vec_of_vec() { return {{1, 2}, {3, 4}}; }

struct Foo {
  int bar;
  std::vector<bool> baz;
};

struct Quark {
  Foo operator()() __qpu__ {
    cudaq::qvector q(3);
    return {747, cudaq::to_bools(mz(q))};
  }
};

int main() {
  (void)vec_of_vec;
  (void)Quark{};
  return 0;
}
