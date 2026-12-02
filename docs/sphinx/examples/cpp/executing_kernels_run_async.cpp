/*******************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// [Begin `RunAsync`]
#include <cstdio>
#include <cudaq.h>
#include <vector>

// Define a quantum kernel that logs an integer based on measurement. The kernel
// takes `self`, the entry point that it logs its output through.
__qpu__ void simple_count(cudaq::EntryPoint<int> &self, double angle) {
  auto q = cudaq::qubit();
  rx(angle, q);
  int bit = static_cast<bool>(mz(q));
  self.log_output(bit);
}

int main() {
  // Execute the kernel asynchronously with different parameters
  std::vector<float> angles = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4};
  std::vector<std::future<std::vector<int>>> futures;
  for (auto i = 0; i < angles.size(); ++i) {
    futures.push_back(cudaq::launch_async(
        cudaq::policy::run<int>{10}.on_qpu(0),
        cudaq::make_entry_point<int>(simple_count), angles[i]));
  }
  for (auto i = 0; i < futures.size(); ++i) {
    std::vector<int> results = futures[i].get();
    int ones_count = std::accumulate(results.begin(), results.end(), 0);
    printf("Angle %.1f : %d/10 ones measured\n", angles[i], ones_count);
  }
  return 0;
}
// [End `RunAsync`]
/* [Begin `RunAsyncOutput`]
Angle 0.0 : 0/10 ones measured
Angle 0.2 : 1/10 ones measured
Angle 0.4 : 1/10 ones measured
Angle 0.6 : 3/10 ones measured
Angle 0.8 : 0/10 ones measured
Angle 1.0 : 5/10 ones measured
Angle 1.2 : 4/10 ones measured
Angle 1.4 : 3/10 ones measured
[End `RunAsyncOutput`] */
