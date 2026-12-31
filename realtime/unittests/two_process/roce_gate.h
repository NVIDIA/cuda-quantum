/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file roce_gate.h
/// @brief Gate an RDMA test on the RoCE probe (`roce_probe.h`): run, skip, or
///        fail when RoCE tests are required (build option
///        `CUDAQ_REALTIME_REQUIRE_ROCE_TESTS`, environment variable
///        `CUDAQ_REALTIME_REQUIRE_ROCE`).
///
/// A macro, because `FAIL()` and `GTEST_SKIP()` only leave the function they
/// are called from: they have to expand in the fixture body itself.

#include "cudaq/realtime/testing/roce_probe.h"
#include <gtest/gtest.h>

/// Skip or fail the calling test body unless `topology` is usable.
#define CUDAQ_REALTIME_ROCE_GATE(topology)                                     \
  do {                                                                         \
    const ::cudaq::realtime::testing::RoceGate roce_gate_ =                    \
        ::cudaq::realtime::testing::roce_test_gate(topology);                  \
    if (roce_gate_.action == ::cudaq::realtime::testing::RoceGate::Fail)       \
      FAIL() << roce_gate_.reason;                                             \
    if (roce_gate_.action == ::cudaq::realtime::testing::RoceGate::Skip)       \
      GTEST_SKIP() << roce_gate_.reason;                                       \
  } while (0)
