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

// A std::vector<bool> argument stores bits on the host. It must reach the
// kernel intact when the arguments are synthesized into the kernel.

struct count_true : cudaq::EntryPoint<int> {
  void operator()(std::vector<bool> v) __qpu__ {
    int n = 0;
    for (std::size_t i = 0; i < v.size(); i++)
      if (v[i])
        n++;
    log_output(100 * v.size() + n);
  }
};

struct count_true_nested : cudaq::EntryPoint<int> {
  void operator()(std::vector<std::vector<bool>> v) __qpu__ {
    int n = 0;
    for (std::size_t i = 0; i < v.size(); i++)
      for (std::size_t j = 0; j < v[i].size(); j++)
        if (v[i][j])
          n++;
    log_output(100 * v.size() + n);
  }
};

int main() {
  std::vector<bool> flat = {true, false, true};
  printf("flat: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, count_true{}, flat)[0]);

  // More bits than one word of the host's bit storage.
  std::vector<bool> wide(70, false);
  wide[0] = wide[63] = wide[64] = wide[69] = true;
  printf("wide: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, count_true{}, wide)[0]);

  std::vector<bool> empty;
  printf("empty: %d\n",
         cudaq::launch(cudaq::policy::run<int>{1}, count_true{}, empty)[0]);

  std::vector<std::vector<bool>> nested = {
      {true, false}, {true, true, false}, {}, {true}};
  printf("nested: %d\n", cudaq::launch(cudaq::policy::run<int>{1},
                                       count_true_nested{}, nested)[0]);
  return 0;
}

// CHECK: flat: 302
// CHECK: wide: 7004
// CHECK: empty: 0
// CHECK: nested: 404
