/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file ring_expectations.h
/// @brief `gtest` expectations over a `RingClient`, the same for every handler.
///
/// They take the ring client and nothing else: once the caller is connected,
/// the rings are all a test talks to.

#include "cudaq/realtime/testing/ring_client.h"
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <string_view>

namespace cudaq::realtime::testing {

// A round trip over loopback is sub-millisecond; these are backstops, not
// expected waits.
inline constexpr std::chrono::milliseconds kResponseTimeout{5000};
inline constexpr std::chrono::milliseconds kNoResponseWindow{500};

/// Post one request.  Fails when `args` exceeds the ring client's bound.
inline void post(RingClient &ring, const RequestFields &fields,
                 std::string_view args) {
  ASSERT_TRUE(ring.post(fields, args))
      << args.size() << " argument bytes exceed the bound of "
      << ring.max_args();
}

// Wait for the response in the next RX slot and copy its header out.  The
// slot stays claimed until releaseResponse().
/// Checks the fields every handler's response shares, the magic and
/// `request_id`, and points `result` at the result bytes.  Returns false,
/// after a failure, on timeout.
inline bool waitResponse(RingClient &ring, std::uint32_t request_id,
                         RPCResponse &response, const std::uint8_t *&result) {
  const std::uint8_t *slot = ring.wait_response(kResponseTimeout);
  if (!slot) {
    ADD_FAILURE() << "no response in rx slot " << ring.rx_cursor()
                  << " for request " << request_id;
    return false;
  }
  response = read_response(slot);
  result = response_result(slot);
  EXPECT_EQ(RPC_MAGIC_RESPONSE, response.magic);
  EXPECT_EQ(request_id, response.request_id);
  return true;
}

// The dispatcher consumes an undispatchable slot without producing a
// response, so the next RX slot must stay empty.
inline void expectNoResponse(RingClient &ring) {
  EXPECT_TRUE(ring.rx_stays_empty(kNoResponseWindow))
      << "expected no response in rx slot " << ring.rx_cursor();
}

} // namespace cudaq::realtime::testing
