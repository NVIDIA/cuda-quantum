/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t | FileCheck %s

#include <cudaq.h>
#include <iostream>

// The launcher calls the kernel as it is written, on the object it is given, so
// a kernel class with data members reads them, as it does when it is sampled.

struct WithMembers : cudaq::EntryPoint<int> {
  int n = 4;
  void operator()() __qpu__ { log_output(n + 1); }
};

struct WithoutMembers : cudaq::EntryPoint<int> {
  void operator()() __qpu__ { log_output(7); }
};

int main() {
  auto without = cudaq::launch(cudaq::policy::run<int>{2}, WithoutMembers{});
  std::cout << "without members: " << without[0] << '\n';
  auto with = cudaq::launch(cudaq::policy::run<int>{2}, WithMembers{});
  std::cout << "with members: " << with[0] << '\n';
  WithMembers changed;
  changed.n = 10;
  auto other = cudaq::launch(cudaq::policy::run<int>{2}, changed);
  std::cout << "changed members: " << other[0] << '\n';
  return 0;
}

// CHECK: without members: 7
// CHECK: with members: 5
// CHECK: changed members: 11
