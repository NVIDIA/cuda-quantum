/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file test_cpu_roce_two_process.cpp
/// @brief End-to-end two-process test of the cpu_roce transport: a real
///        dispatcher in a child process serving rpc_increment, driven over
///        RoCE by a caller transceiver in this process.
///
/// The twin of test_udp_two_process: same server, same cases, same shape
/// parameter.  The caller plays CpuRoceChannel's part on the wire -- it
/// Writes-with-Imm requests into the service's rx ring and receives the
/// service's Sends into its own -- after the same TCP {qp, rkey, ip}
/// rendezvous the cpu_roce provider serves in its connect().
///
/// Needs RoCE: the fixture probes the topology from roce_test_topology()
/// (testing/roce_probe.h) and, when it is not usable, skips -- or fails, when
/// RoCE tests are required (build option CUDAQ_REALTIME_REQUIRE_ROCE_TESTS,
/// env CUDAQ_REALTIME_REQUIRE_ROCE).  Both endpoints may name the same port
/// (the HCA loops the frame back internally).
///
/// CONSEQUENCE FOR THE NEGATIVE CASES, as for udp: under the ring shape the
/// service's TX pump walks slots in strict cursor order and parks on a slot
/// the dispatcher never answered, so an undispatchable request must be the
/// LAST one a test sends.  The unified shape publishes by slot index and does
/// not have the problem; the tests are written to the stricter of the two.

#include "handlers/increment.h"
#include "two_process/increment_expectations.h"
#include "two_process/ring_expectations.h"
#include "two_process/roce_gate.h"
#include "two_process/service_expectations.h"
#include "two_process/test_params.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/testing/links/cpu_roce_link.h"
#include "cudaq/realtime/testing/roce_probe.h"
#include "cudaq/realtime/testing/service_link.h"
#include <cstddef>
#include <gtest/gtest.h>
#include <string>

#ifndef CUDAQ_REALTIME_TEST_SERVER_PATH
#error "CUDAQ_REALTIME_TEST_SERVER_PATH must be defined (path to the server)"
#endif

using cudaq::realtime::fnv1a_hash;
using cudaq::realtime::RPC_MAGIC_REQUEST;
using cudaq::realtime::testing::bring_up_cpu_roce;
using cudaq::realtime::testing::expectIncrement;
using cudaq::realtime::testing::expectNoResponse;
using cudaq::realtime::testing::expectProcessedCount;
using cudaq::realtime::testing::LinkConfig;
using cudaq::realtime::testing::post;
using cudaq::realtime::testing::RequestFields;
using cudaq::realtime::testing::roce_test_topology;
using cudaq::realtime::testing::RoceTopology;
using cudaq::realtime::testing::ServiceLink;
using cudaq::realtime::testing::TestParams;
using cudaq::realtime::testing::testParamsName;
namespace increment = cudaq::realtime::testing::increment;

namespace {

constexpr unsigned kNumSlots = 4;
constexpr std::size_t kSlotSize = 256;

class CpuRoceTwoProcess : public ::testing::TestWithParam<TestParams> {
protected:
  void SetUp() override {
    const RoceTopology topology = roce_test_topology();
    CUDAQ_REALTIME_ROCE_GATE(topology);

    const TestParams &params = GetParam();
    const LinkConfig config{CUDAQ_REALTIME_TEST_SERVER_PATH,
                            params.kernel_type,
                            params.dispatcher,
                            kNumSlots,
                            kSlotSize,
                            /*handlers=*/{increment::kName}};
    std::string error;
    ASSERT_TRUE(bring_up_cpu_roce(link, config, topology, error)) << error;
  }

  void TearDown() override { link.stop(); }

  ServiceLink link;
};

// The helpers below fail with ASSERT_*, which only leaves the helper. Wrap each
// call in ASSERT_NO_FATAL_FAILURE so a failure ends the test body instead of
// letting a loop run on with a 5 s response timeout per iteration.
TEST_P(CpuRoceTwoProcess, IncrementsStringPayload) {
  const std::string payload = "hello dispatcher";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));
}

TEST_P(CpuRoceTwoProcess, IncrementsBurstAcrossRingWrap) {
  // Three times around both rings, paced one request at a time (the v1
  // contract): a slot whose recv WQE was not re-armed stalls the run.
  const unsigned requests = 3 * kNumSlots;
  for (unsigned i = 0; i < requests; ++i) {
    const std::string payload = "burst-" + std::to_string(i);
    ASSERT_NO_FATAL_FAILURE(
        post(link.ring(), increment::request(/*request_id=*/i + 1), payload));
    ASSERT_NO_FATAL_FAILURE(
        expectIncrement(link.ring(), /*request_id=*/i + 1, payload));
  }
}

TEST_P(CpuRoceTwoProcess, DropsBadMagic) {
  const std::string payload = "before bad magic";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));

  RequestFields bad_magic = increment::request(/*request_id=*/2);
  bad_magic.magic = 0xdeadbeefu;
  ASSERT_NO_FATAL_FAILURE(post(link.ring(), bad_magic, "unframed"));
  ASSERT_NO_FATAL_FAILURE(expectNoResponse(link.ring()));

  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, 1));
}

TEST_P(CpuRoceTwoProcess, DropsUnknownFunctionId) {
  const std::string payload = "before unknown id";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));

  const RequestFields unknown_id{RPC_MAGIC_REQUEST,
                                 fnv1a_hash("no_such_function"),
                                 /*request_id=*/2};
  ASSERT_NO_FATAL_FAILURE(post(link.ring(), unknown_id, "unroutable"));
  ASSERT_NO_FATAL_FAILURE(expectNoResponse(link.ring()));

  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, 1));
}

TEST_P(CpuRoceTwoProcess, ReportsProcessedCount) {
  constexpr unsigned kRequests = 5;
  for (unsigned i = 0; i < kRequests; ++i) {
    const std::string payload = "counted-" + std::to_string(i);
    ASSERT_NO_FATAL_FAILURE(
        post(link.ring(), increment::request(/*request_id=*/i + 1), payload));
    ASSERT_NO_FATAL_FAILURE(
        expectIncrement(link.ring(), /*request_id=*/i + 1, payload));
  }
  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, kRequests));
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, CpuRoceTwoProcess,
    ::testing::Values(TestParams{"ring", CUDAQ_KERNEL_REGULAR, ""},
                      TestParams{"unified", CUDAQ_KERNEL_UNIFIED, ""}),
    testParamsName);

} // namespace
