/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file service_expectations.h
/// @brief `gtest` expectations on the service behind a `ServiceLink`.

#include "cudaq/realtime/testing/service_link.h"
#include <gtest/gtest.h>
#include <optional>

namespace cudaq::realtime::testing {

// Shut the server down and check the count it reports on the way out.  Only
// successful HOST_CALL invocations are counted, so an exact match is also
// evidence that nothing else was dispatched.
inline void expectProcessedCount(ServiceLink &link,
                                 unsigned long long expected) {
  const std::optional<unsigned long long> count =
      link.stop_and_read_processed();
  ASSERT_TRUE(count.has_value()) << "no processed-count line; server output:\n"
                                 << link.server().output();
  EXPECT_EQ(expected, *count);
}

} // namespace cudaq::realtime::testing
