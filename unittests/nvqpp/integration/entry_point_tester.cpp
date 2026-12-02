/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include <cudaq/algorithm.h>

// Library mode has no compiler and no output channel. A kernel that declares
// its output is an ordinary function there: `log_output` prints, and `sample`
// is the results of the measurements the kernel makes, as it always was.
namespace entry_point_tester {

struct measured_bits : cudaq::EntryPoint<std::vector<bool>> {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    x(q[1]);
    log_output(cudaq::to_bools(mz(q)));
  }
};

struct scalar_output : cudaq::EntryPoint<int> {
  void operator()() __qpu__ {
    cudaq::qubit q;
    log_output(7);
  }
};
} // namespace entry_point_tester

CUDAQ_TEST(EntryPointTester, checkSampleCountsTheMeasurements) {
  auto counts = cudaq::sample(100, entry_point_tester::measured_bits{});
  EXPECT_EQ(counts.size(), 1u);
  EXPECT_EQ(counts.count("01"), 100u);
}

CUDAQ_TEST(EntryPointTester, checkLogOutputPrints) {
  entry_point_tester::scalar_output kernel;
  testing::internal::CaptureStdout();
  kernel();
  EXPECT_EQ(testing::internal::GetCapturedStdout(), "7\n");
}
