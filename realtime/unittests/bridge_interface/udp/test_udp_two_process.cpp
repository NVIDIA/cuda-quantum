/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file test_udp_two_process.cpp
/// @brief End-to-end two-process test of the UDP transport: a real dispatcher
///        in a child process serving rpc_increment, driven over loopback UDP.
///
/// This is the first test that exercises the whole service path at once --
/// provider, ring buffer, host dispatch loop, RPC framing, HOST_CALL handler --
/// against a caller in a separate process.  The in-process tests either stop at
/// the provider (test_udp_bridge_provider), at the wire (test_udp_transceiver),
/// or at the dispatch loop (test_host_dispatcher).
///
/// The caller is a second UDP transceiver rather than a raw socket, for two
/// reasons: it ships one full slot stride per datagram (getting that wrong is
/// how a hand-rolled client silently loses every request -- see the "Wire
/// behavior" note in udp_wrapper.h), and it gives the same ring contract the
/// production caller uses.  Malformed frames are still expressible, because the
/// test writes the request bytes into the ring slot itself.
///
/// Both rings are strict FIFO, so the fixture tracks a TX and an RX cursor
/// instead of naming slots: a request occupies the next TX slot, a response
/// arrives in the next RX slot.  The two cursors move independently, which is
/// exactly what a dropped request does -- it consumes a TX slot and produces no
/// response -- and it keeps the test bodies free of slot arithmetic.
///
/// CONSEQUENCE FOR THE NEGATIVE CASES: an undispatchable request must be the
/// LAST one a test sends.  The transceiver's TX pump consumes slots in strict
/// cursor order and parks on the first slot whose flag is clear (udp_wrapper.h
/// assumes every slot gets a response, which is true of the device_call caller
/// but not of the dispatcher), while the dispatcher publishes a TX slot only
/// for requests it actually answers.  A drop therefore leaves a permanent gap
/// that stalls every later response on the wire.  The dispatcher itself is
/// unaffected -- it keeps consuming and counting -- so what these tests can
/// verify is that a refused frame produces no response and is not counted as
/// dispatched, measured against a round trip that is known to work.
///
/// That gap is the ring shape's alone: the unified shape publishes by slot
/// index rather than through a FIFO cursor, so a skipped slot costs it
/// nothing.  The tests are written to the stricter of the two anyway, which is
/// what lets one body serve both.
///
/// Parameterized on the dispatch shape, which crosses the process boundary as
/// command-line tokens -- one for the server, one for the bridge.  Every case
/// runs under both: the client half of the wire
/// is byte-identical, since the shape changes only how the server services its
/// own rings -- 3 threads moving bytes between the wire and the ring buffer, or
/// one dispatcher thread driving the wire itself through the provider's
/// rx_poll/tx_publish hooks.  That is the property worth testing here, and the
/// only way to test it is to assert the two are indistinguishable from outside.

#include "handlers/increment.h"
#include "two_process/increment_expectations.h"
#include "two_process/ring_expectations.h"
#include "two_process/service_expectations.h"
#include "two_process/test_params.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/testing/links/udp_link.h"
#include "cudaq/realtime/testing/service_link.h"
#include <cstddef>
#include <gtest/gtest.h>
#include <string>

#ifndef CUDAQ_REALTIME_TEST_SERVER_PATH
#error "CUDAQ_REALTIME_TEST_SERVER_PATH must be defined (path to the server)"
#endif

using cudaq::realtime::fnv1a_hash;
using cudaq::realtime::RPC_MAGIC_REQUEST;
using cudaq::realtime::testing::bring_up_udp;
using cudaq::realtime::testing::expectIncrement;
using cudaq::realtime::testing::expectNoResponse;
using cudaq::realtime::testing::expectProcessedCount;
using cudaq::realtime::testing::LinkConfig;
using cudaq::realtime::testing::post;
using cudaq::realtime::testing::RequestFields;
using cudaq::realtime::testing::ServiceLink;
using cudaq::realtime::testing::TestParams;
using cudaq::realtime::testing::testParamsName;
namespace increment = cudaq::realtime::testing::increment;

namespace {

// Small enough to keep the burst test quick, large enough that the burst wraps
// the ring several times.
constexpr unsigned kNumSlots = 4;
constexpr std::size_t kSlotSize = 256;

class UdpTwoProcess : public ::testing::TestWithParam<TestParams> {
protected:
  void SetUp() override {
    const TestParams &params = GetParam();
    const LinkConfig config{CUDAQ_REALTIME_TEST_SERVER_PATH,
                            params.kernel_type,
                            params.dispatcher,
                            kNumSlots,
                            kSlotSize,
                            /*handlers=*/{increment::kName}};
    std::string error;
    ASSERT_TRUE(bring_up_udp(link, config, error)) << error;
  }

  void TearDown() override { link.stop(); }

  ServiceLink link;
};

// The helpers below fail with ASSERT_*, which only leaves the helper. Wrap each
// call in ASSERT_NO_FATAL_FAILURE so a failure ends the test body instead of
// letting a loop run on with a 5 s response timeout per iteration.
TEST_P(UdpTwoProcess, IncrementsStringPayload) {
  const std::string payload = "hello dispatcher";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));
}

TEST_P(UdpTwoProcess, IncrementsBurstAcrossRingWrap) {
  // Three times around both rings: every slot is reused, so a slot that failed
  // to recycle would stall the run rather than pass.
  const unsigned requests = 3 * kNumSlots;
  for (unsigned i = 0; i < requests; ++i) {
    const std::string payload = "burst-" + std::to_string(i);
    ASSERT_NO_FATAL_FAILURE(
        post(link.ring(), increment::request(/*request_id=*/i + 1), payload));
    ASSERT_NO_FATAL_FAILURE(
        expectIncrement(link.ring(), /*request_id=*/i + 1, payload));
  }
}

TEST_P(UdpTwoProcess, DropsBadMagic) {
  // Round trip first, so the refusal below is measured against a path proven
  // to work rather than against a server that might never have come up.
  const std::string payload = "before bad magic";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));

  RequestFields bad_magic = increment::request(/*request_id=*/2);
  bad_magic.magic = 0xdeadbeefu;
  ASSERT_NO_FATAL_FAILURE(post(link.ring(), bad_magic, "unframed"));
  ASSERT_NO_FATAL_FAILURE(expectNoResponse(link.ring()));

  // Bad framing retires the slot without reaching a handler, so only the
  // well-formed request counts.
  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, 1));
}

TEST_P(UdpTwoProcess, DropsUnknownFunctionId) {
  const std::string payload = "before unknown id";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));

  // Correct framing, no such entry in the function table.
  const RequestFields unknown_id{RPC_MAGIC_REQUEST,
                                 fnv1a_hash("no_such_function"),
                                 /*request_id=*/2};
  ASSERT_NO_FATAL_FAILURE(post(link.ring(), unknown_id, "unroutable"));
  ASSERT_NO_FATAL_FAILURE(expectNoResponse(link.ring()));

  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, 1));
}

TEST_P(UdpTwoProcess, ReportsProcessedCount) {
  constexpr unsigned kRequests = 5;
  for (unsigned i = 0; i < kRequests; ++i) {
    const std::string payload = "counted-" + std::to_string(i);
    ASSERT_NO_FATAL_FAILURE(
        post(link.ring(), increment::request(/*request_id=*/i + 1), payload));
    ASSERT_NO_FATAL_FAILURE(
        expectIncrement(link.ring(), /*request_id=*/i + 1, payload));
  }

  // The dispatcher's counter is only final once its loop has exited, which is
  // why the server reports it during shutdown rather than on request.
  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, kRequests));
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, UdpTwoProcess,
    ::testing::Values(TestParams{"ring", CUDAQ_KERNEL_REGULAR, ""},
                      TestParams{"unified", CUDAQ_KERNEL_UNIFIED, ""}),
    testParamsName);

} // namespace
