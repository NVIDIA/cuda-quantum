/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t 2>&1 | FileCheck %s -check-prefix=FAIL; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --quantinuum-machine Helios-1SC --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

#include <cudaq.h>

__qpu__ void test_kernel(cudaq::EntryPoint<int> &self, int count) {
  unsigned result = 0;
  cudaq::qvector v(count);
  h(v[0]);
  for (int i = 0; i < count - 1; i++)
    cx(v[i], v[i + 1]);
  for (int i = 0; i < count; i++)
    if (mz(v[i]))
      result += 1;
  self.log_output(result);
}

__qpu__ void mz_test(cudaq::EntryPoint<std::vector<bool>> &self, int count) {
  cudaq::qvector v(count);
  h(v);
  self.log_output(cudaq::to_bools(mz(v)));
}

int main() {
  size_t shots = 20;
  int c = 0;
  {
    constexpr int numQubits = 4;
    auto results =
        cudaq::launch(cudaq::policy::run<int>{shots},
                      cudaq::make_entry_point<int>(test_kernel), numQubits);
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results) {
        printf("%d: %d\n", c++, i);
        if (i != 0 && i != 4)
          break;
      }
      if (c == shots)
        printf("success!\n");
    }
  }

  // Also test asynchronous API
  {
    const auto results =
        cudaq::launch_async(
            cudaq::policy::run<std::vector<bool>>{shots}.on_qpu(/*qpu_id=*/0),
            cudaq::make_entry_point<std::vector<bool>>(mz_test), 2)
            .get();
    c = 0;
    if (results.size() != shots) {
      printf("FAILED! Expected %lu shots. Got %lu\n", shots, results.size());
    } else {
      for (auto i : results) {
        printf("%d: %d %d\n", c++, (bool)i[0], (bool)i[1]);
      }
      if (c == shots)
        printf("success async!\n");
    }
  }

  return 0;
}

// FAIL: `run` is not yet supported on this target
// CHECK: success!
// CHECK: success async!
