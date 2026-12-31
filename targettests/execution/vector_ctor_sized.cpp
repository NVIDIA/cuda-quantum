/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ --target qpp-cpu %s -o %t && %t | FileCheck %s

#include <cstdio>
#include <cudaq.h>
#include <vector>

__qpu__ int countNonzero(int n) {
  std::vector<int> ints(n);
  std::vector<double> doubles(n);
  std::vector<bool> bits(n);
  std::vector<int> explicitValues{3, 5, 7};
  int count = 0;
  for (int i = 0; i < n; ++i) {
    if (ints[i] != 0)
      ++count;
    if (doubles[i] != 0.0)
      ++count;
    if (bits[i])
      ++count;
  }
  if (explicitValues[0] != 3 || explicitValues[1] != 5 ||
      explicitValues[2] != 7)
    return -1;
  return count;
}

int hostCount(int n) {
  std::vector<int> ints(n);
  std::vector<double> doubles(n);
  std::vector<bool> bits(n);
  int count = 0;
  for (int i = 0; i < n; ++i)
    count += (ints[i] != 0) + (doubles[i] != 0.0) + bits[i];
  return count;
}

int main() {
  for (int n : {0, 1, 8, 64}) {
    auto result = cudaq::run(1, countNonzero, n);
    std::printf("%d %d %d\n", n, result[0], hostCount(n));
  }
}

// CHECK: 0 0 0
// CHECK-NEXT: 1 0 0
// CHECK-NEXT: 8 0 0
// CHECK-NEXT: 64 0 0
