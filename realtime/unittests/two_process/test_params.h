/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file test_params.h
/// @brief The parameter a two-process suite runs each case under: how the
///        server dispatches.
///
/// It describes the server only; a fixture turns it into the `LinkConfig` it
/// hands its transport's bring-up function (`cudaq/realtime/testing/links/`).

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include <gtest/gtest.h>
#include <ostream>
#include <string>

namespace cudaq::realtime::testing {

struct TestParams {
  /// The test name suffix.
  const char *name;
  /// The dispatcher's kernel type, which selects the server's `--dispatch=`.
  cudaq_kernel_type_t kernel_type;
  /// The value of the server's `--dispatcher=`, or "" for the dispatcher's own.
  const char *dispatcher;
};

/// Print the name in quotes: byte for byte what `gtest` printed when the
/// parameter was a `const char *`, so the `ctest` ids, which include it, do
/// not change.
inline void PrintTo(const TestParams &params, std::ostream *os) {
  *os << '"' << params.name << '"';
}

/// The `INSTANTIATE_TEST_SUITE_P` name generator: the parameter's name.
inline std::string
testParamsName(const ::testing::TestParamInfo<TestParams> &info) {
  return info.param.name;
}

} // namespace cudaq::realtime::testing
