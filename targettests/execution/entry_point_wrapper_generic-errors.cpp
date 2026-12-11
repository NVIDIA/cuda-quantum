/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: not nvq++ %s -o %t 2>&1 | FileCheck %s
// clang-format on

#include <cudaq.h>

// A kernel that constrains its entry point to have an output of one type cannot
// be wrapped with another: it is an error where the kernel is called.

int main() {
  auto kernel = cudaq::make_entry_point<bool>(
      [](cudaq::OutputChannelFor<int> auto &self) __qpu__ {
        cudaq::qubit q;
        mz(q);
        self.log_output(1);
      });
  cudaq::launch(cudaq::policy::run<bool>{2}, kernel);
  return 0;
}

// clang-format off
// CHECK: error: no matching function for call to object of type 'cudaq::EntryPointWrapper<bool,
// CHECK: note: because 'std::invocable<{{.*}}, EntryPoint<bool> &>' evaluated to false
// clang-format on
