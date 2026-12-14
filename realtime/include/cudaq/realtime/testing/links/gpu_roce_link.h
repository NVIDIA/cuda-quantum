/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file gpu_roce_link.h
/// @brief Bring up one link over RoCE to the gpu_roce provider: a test server
///        with a DEVICE dispatcher on the service endpoint, and a
///        `CpuRoceCaller` on the caller endpoint playing the FPGA's part.
///
/// gpu_roce has no rendezvous and takes its peer when it is created, so the
/// caller comes first: its queue pair number and address go on the server's
/// command line, and the service's queue pair and `rkey` come back on `READY`.
///
/// Its ring geometry is constrained (`check_gpu_roce_geometry`);
/// `gpu_roce_ring_slots` picks a slot count that satisfies it.  Whether RoCE
/// and a GPU are usable at all is the caller's to decide first.

#include "cudaq/realtime/testing/callers/cpu_roce_caller.h"
#include "cudaq/realtime/testing/callers/software_caller.h"
#include "cudaq/realtime/testing/links/link_config.h"
#include "cudaq/realtime/testing/roce_probe.h"
#include "cudaq/realtime/testing/service_link.h"
#include "cudaq/realtime/testing/test_server.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

// Under the ring shape, gpu_roce's TX kernel runs WQE_NUM (64) threads, thread
// j sending slots j, j + 64, ... masked by the slot count: with fewer than 64
// slots, or a count that is not a power of two, several threads send the same
// slot and the caller gets duplicate responses.
inline constexpr std::size_t kGpuRoceMinSlots = 64;

namespace detail {
inline std::size_t host_page_size() {
  const long page = ::sysconf(_SC_PAGESIZE);
  return page > 0 ? static_cast<std::size_t>(page) : 4096;
}
} // namespace detail

// gpu_roce's --num-pages, which the caller's ring matches slot for slot (the
// slot index travels in the immediate).  gpu_roce registers its rx ring as one
// memory region, whose size must be a whole number of host pages, so the ring
// is the fewest whole pages holding kMinSlots: 64 slots (4 pages) with 4 KiB
// pages, 256 slots (1 page) with 64 KiB pages.
inline std::uint32_t gpu_roce_ring_slots(std::size_t slot_size) {
  const std::size_t per_page =
      std::max<std::size_t>(1, detail::host_page_size() / slot_size);
  const std::size_t pages = (kGpuRoceMinSlots + per_page - 1) / per_page;
  return static_cast<std::uint32_t>(per_page * pages);
}

/// Whether gpu_roce can serve a ring of `num_slots` slots of `slot_size`
/// bytes.  Returns false, with `error` set, naming the rule it breaks.
inline bool check_gpu_roce_geometry(std::uint32_t num_slots,
                                    std::size_t slot_size, std::string &error) {
  if (num_slots < kGpuRoceMinSlots)
    error = std::to_string(num_slots) + " slots: gpu_roce needs at least " +
            std::to_string(kGpuRoceMinSlots);
  else if ((num_slots & (num_slots - 1)) != 0)
    error = std::to_string(num_slots) +
            " slots: gpu_roce masks slot indices, so the count must be a "
            "power of two";
  else if ((num_slots * slot_size) % detail::host_page_size() != 0)
    error = "the ring must be a whole number of host pages";
  else
    return true;
  return false;
}

/// Start the server and connect a caller to it, as `config` asks, on
/// `topology`.  `payload_size` is gpu_roce's `--payload-size`: its frames, and
/// so its responses, are `sizeof(RPCHeader)` plus this many bytes, and it
/// bounds the caller's request arguments.  Returns false, with `error` set, at
/// the first step that fails.
inline bool bring_up_gpu_roce(ServiceLink &link, const LinkConfig &config,
                              const RoceTopology &topology,
                              std::size_t payload_size, std::string &error) {
  if (!check_gpu_roce_geometry(config.num_slots, config.slot_size, error))
    return false;
  const std::string slots = std::to_string(config.num_slots);
  const std::string slot_size = std::to_string(config.slot_size);

  // [1] The caller's QP first: the service needs its number at creation.
  auto caller = CpuRoceCaller::create(
      {"--device=" + topology.caller.device, "--local-ip=" + topology.caller.ip,
       "--num-slots=" + slots, "--slot-size=" + slot_size},
      error);
  if (!caller)
    return false;

  // [2] The service, peered with that QP.
  // Bridge options from here on, forwarded verbatim by the server.
  std::vector<std::string> bridge_options = {
      "--device=" + topology.service.device,
      "--peer-ip=" + caller->local_ip(),
      "--remote-qp=" + std::to_string(caller->qp_number()),
      "--gpu=0",
      "--num-pages=" + slots,
      "--page-size=" + slot_size,
      "--payload-size=" + std::to_string(payload_size)};
  if (config.kernel_type == CUDAQ_KERNEL_UNIFIED)
    bridge_options.push_back("--unified");
  if (!link.start_server(test_server_argv(config.server_binary,
                                          detail::server_options(
                                              config, {"--transport=gpu_roce",
                                                       "--path=device"}),
                                          bridge_options),
                         std::chrono::seconds(30), error) ||
      !detail::check_ready(link, config, "gpu_roce", error) ||
      !detail::check_field(link, "path", "device", error) ||
      !detail::check_field(link, "peer_ip", topology.caller.ip, error))
    return false;

  // [3] The service's QP and rkey, from READY.
  std::uint64_t service_qp = 0, service_rkey = 0;
  if (!parse_caller_number(link.field("qp"), UINT32_MAX, service_qp) ||
      !parse_caller_number(link.field("rkey"), UINT32_MAX, service_rkey) ||
      service_qp == 0) {
    error = "unparsable qp/rkey in READY; server output:\n" +
            link.server().output();
    return false;
  }

  // [4] Connect.  The service's rx ring is registered at IOVA 0, which is
  //     the peer_rx_base_addr the caller was created with.
  if (!link.connect(std::move(caller),
                    {"--peer-ip=" + topology.service.ip,
                     "--remote-qp=" + std::to_string(service_qp),
                     "--remote-rkey=" + std::to_string(service_rkey)},
                    payload_size, error))
    return false;

  // UC drops a frame that reaches a QP not yet at RTR, without telling
  // either side.  The server connects and launches its kernels only after
  // READY; give that a moment before the first request.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  return true;
}

} // namespace cudaq::realtime::testing
