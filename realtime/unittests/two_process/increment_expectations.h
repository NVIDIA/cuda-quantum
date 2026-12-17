/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file increment_expectations.h
/// @brief The `gtest` expectation for the `rpc_increment` handler, built on its
///        contract (`cudaq/realtime/testing/handlers/increment.h`).

#include "two_process/ring_expectations.h"
#include "cudaq/realtime/testing/handlers/increment.h"
#include "cudaq/realtime/testing/ring_client.h"
#include <cstdint>
#include <gtest/gtest.h>
#include <string_view>

namespace cudaq::realtime::testing {

// Wait for the next response, verify it is `sent` with every byte
// incremented, and recycle the slot so the RX pump's back-pressure releases.
inline void expectIncrement(RingClient &ring, std::uint32_t request_id,
                            std::string_view sent) {
  RPCResponse response{};
  const std::uint8_t *result = nullptr;
  ASSERT_TRUE(waitResponse(ring, request_id, response, result));
  EXPECT_EQ("", increment::check_result(response, result, sent));
  ring.release_response();
}

} // namespace cudaq::realtime::testing
