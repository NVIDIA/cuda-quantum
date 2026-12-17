/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file test_gpu_roce_two_process.cpp
/// @brief End-to-end two-process test of the gpu_roce transport: a DEVICE
///        dispatcher in a child process serving rpc_increment on the GPU,
///        driven over RoCE by a cpu_roce caller in this process.
///
/// The twin of test_cpu_roce_two_process: same server (with --path=device),
/// same cases, same shape parameter.  `ring` is the 3-kernel arrangement (the
/// provider's RX and TX kernels around the dispatch kernel), `unified` the
/// single kernel that drives the provider's device hooks.  The caller plays
/// the FPGA's part on the wire.  `own_dispatcher` is the unified shape with the
/// server's own dispatch kernel in place of the dispatcher's
/// (--dispatcher=single_thread_dispatcher): what an application that brings
/// its own dispatcher wires.  The caller Writes-with-Imm each request into the
/// service's rx ring (registered at IOVA 0, so slot N is at N * stride, with N
/// in the immediate) and receives the service's Sends into its own.
///
/// NO RENDEZVOUS.  gpu_roce takes its peer when it is created and its
/// connect() only prints, so the order is fixed by who learns what first:
///   1. the caller builds its QP (cpu_roce_setup) to learn its QP number;
///   2. it spawns the server with that number and its own IP as the peer;
///   3. it reads the service's QP and rkey from the READY line;
///   4. it moves its QP to RTS against them (cpu_roce_connect).
///
/// Needs RoCE and a GPU: the fixture probes the topology from
/// roce_test_topology() (testing/roce_probe.h) and, when it is not usable,
/// skips -- or fails, when RoCE tests are required (build option
/// CUDAQ_REALTIME_REQUIRE_ROCE_TESTS, env CUDAQ_REALTIME_REQUIRE_ROCE).  The
/// service is the DAEMON endpoint, the caller the CHANNEL one; both may name
/// the same port (the HCA loops the frame back internally).
///
/// THE SHAPES DIFFER ON AN UNDISPATCHABLE FRAME, and the negative cases expect
/// each one's behavior through expectErrorResponse():
///   - ring: the dispatch kernel drops it -- no response, not counted.  The
///     provider's TX kernel walks slots in strict order and parks on the one
///     never answered, so such a request must be the LAST one a test sends.
///   - unified: the kernel answers every frame, with status -1 and no result,
///     and counts it.  The server's own kernel (own_dispatcher) does the same.
///
/// KNOWN ISSUE, ring shape only: the server reports its count but never exits
/// on its own, because HSB's GpuRoceTransceiver destructor waits on an RX
/// kernel that does not end after close() (roce_app --gpu hangs the same way).
/// ServerProcess kills it after its grace period, which costs each ring case
/// about a second and nothing else.

#include "handlers/increment.h"
#include "two_process/increment_expectations.h"
#include "two_process/ring_expectations.h"
#include "two_process/roce_gate.h"
#include "two_process/service_expectations.h"
#include "two_process/test_params.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/testing/links/gpu_roce_link.h"
#include "cudaq/realtime/testing/roce_probe.h"
#include "cudaq/realtime/testing/service_link.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <string>

#ifndef CUDAQ_REALTIME_TEST_SERVER_PATH
#error "CUDAQ_REALTIME_TEST_SERVER_PATH must be defined (path to the server)"
#endif

using cudaq::realtime::fnv1a_hash;
using cudaq::realtime::RPC_MAGIC_REQUEST;
using cudaq::realtime::RPCResponse;
using cudaq::realtime::testing::bring_up_gpu_roce;
using cudaq::realtime::testing::check_gpu_roce_geometry;
using cudaq::realtime::testing::expectIncrement;
using cudaq::realtime::testing::expectNoResponse;
using cudaq::realtime::testing::expectProcessedCount;
using cudaq::realtime::testing::gpu_roce_ring_slots;
using cudaq::realtime::testing::LinkConfig;
using cudaq::realtime::testing::post;
using cudaq::realtime::testing::RequestFields;
using cudaq::realtime::testing::roce_test_topology;
using cudaq::realtime::testing::RoceTopology;
using cudaq::realtime::testing::ServiceLink;
using cudaq::realtime::testing::TestParams;
using cudaq::realtime::testing::testParamsName;
using cudaq::realtime::testing::waitResponse;
namespace increment = cudaq::realtime::testing::increment;

namespace {

// The server's own dispatch kernel, unittests/dispatchers/.
constexpr const char *kOwnDispatcher = "single_thread_dispatcher";

// gpu_roce's --page-size; the caller's slot size must match it, because the
// caller addresses the service's slots by its own stride.
constexpr std::size_t kSlotSize = 256;
// gpu_roce's --payload-size.  Its frames, and so its responses, are
// sizeof(RPCHeader) + this many bytes.
constexpr std::size_t kPayloadSize = 64;

class GpuRoceTwoProcess : public ::testing::TestWithParam<TestParams> {
protected:
  void SetUp() override {
    std::string error;
    ASSERT_TRUE(check_gpu_roce_geometry(numSlots, kSlotSize, error)) << error;

    const RoceTopology topology = roce_test_topology();
    CUDAQ_REALTIME_ROCE_GATE(topology);
    int gpus = 0;
    if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus == 0)
      GTEST_SKIP() << "no CUDA device; the gpu_roce service runs on the GPU";
    const TestParams &params = GetParam();
    unified = params.kernel_type == CUDAQ_KERNEL_UNIFIED;

    const LinkConfig config{CUDAQ_REALTIME_TEST_SERVER_PATH,
                            params.kernel_type,
                            params.dispatcher,
                            numSlots,
                            kSlotSize,
                            /*handlers=*/{increment::kName}};
    ASSERT_TRUE(bring_up_gpu_roce(link, config, topology, kPayloadSize, error))
        << error;
  }

  void TearDown() override { link.stop(); }

  // An undispatchable request: dropped under ring, answered with an error
  // under unified (see the file comment).
  void expectErrorResponse(std::uint32_t request_id) {
    if (!unified) {
      expectNoResponse(link.ring());
      return;
    }
    RPCResponse response{};
    const std::uint8_t *result = nullptr;
    ASSERT_TRUE(waitResponse(link.ring(), request_id, response, result));
    EXPECT_EQ(-1, response.status);
    EXPECT_EQ(0u, response.result_len);
    link.ring().release_response();
  }

  // What the service counts after `handled` good requests and one
  // undispatchable one.
  unsigned long long countWithError(unsigned long long handled) const {
    return unified ? handled + 1 : handled;
  }

  ServiceLink link;
  const std::uint32_t numSlots = gpu_roce_ring_slots(kSlotSize);
  bool unified = false;
};

// The helpers below fail with ASSERT_*, which only leaves the helper. Wrap each
// call in ASSERT_NO_FATAL_FAILURE so a failure ends the test body instead of
// letting a loop run on with a 5 s response timeout per iteration.
TEST_P(GpuRoceTwoProcess, IncrementsStringPayload) {
  const std::string payload = "hello dispatcher";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));
}

TEST_P(GpuRoceTwoProcess, IncrementsBurstAcrossRingWrap) {
  // Three times around both rings, paced one request at a time: a slot whose
  // receive was not re-armed stalls the run.
  const unsigned requests = 3 * numSlots;
  for (unsigned i = 0; i < requests; ++i) {
    const std::string payload = "burst-" + std::to_string(i);
    ASSERT_NO_FATAL_FAILURE(
        post(link.ring(), increment::request(/*request_id=*/i + 1), payload));
    ASSERT_NO_FATAL_FAILURE(
        expectIncrement(link.ring(), /*request_id=*/i + 1, payload));
  }
}

TEST_P(GpuRoceTwoProcess, RejectsBadMagic) {
  const std::string payload = "before bad magic";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));

  RequestFields bad_magic = increment::request(/*request_id=*/2);
  bad_magic.magic = 0xdeadbeefu;
  ASSERT_NO_FATAL_FAILURE(post(link.ring(), bad_magic, "unframed"));
  ASSERT_NO_FATAL_FAILURE(expectErrorResponse(/*request_id=*/2));

  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, countWithError(1)));
}

TEST_P(GpuRoceTwoProcess, RejectsUnknownFunctionId) {
  const std::string payload = "before unknown id";
  ASSERT_NO_FATAL_FAILURE(
      post(link.ring(), increment::request(/*request_id=*/1), payload));
  ASSERT_NO_FATAL_FAILURE(
      expectIncrement(link.ring(), /*request_id=*/1, payload));

  const RequestFields unknown_id{RPC_MAGIC_REQUEST,
                                 fnv1a_hash("no_such_function"),
                                 /*request_id=*/2};
  ASSERT_NO_FATAL_FAILURE(post(link.ring(), unknown_id, "unroutable"));
  ASSERT_NO_FATAL_FAILURE(expectErrorResponse(/*request_id=*/2));

  ASSERT_NO_FATAL_FAILURE(expectProcessedCount(link, countWithError(1)));
}

TEST_P(GpuRoceTwoProcess, ReportsProcessedCount) {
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
    Shapes, GpuRoceTwoProcess,
    ::testing::Values(TestParams{"ring", CUDAQ_KERNEL_REGULAR, ""},
                      TestParams{"unified", CUDAQ_KERNEL_UNIFIED, ""},
                      TestParams{"own_dispatcher", CUDAQ_KERNEL_UNIFIED,
                                 kOwnDispatcher}),
    testParamsName);

} // namespace
