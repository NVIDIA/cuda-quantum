/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file cpu_roce_link.h
/// @brief Bring up one link over RoCE to the cpu_roce provider: a test server
///        on the service endpoint and a `CpuRoceCaller` on the caller endpoint,
///        connected through the provider's TCP rendezvous.
///
/// Both endpoints may name the same port (the HCA loops the frames back).
/// Whether RoCE is usable at all is the caller's to decide first
/// (`roce_test_gate` in `roce_probe.h`).

#include "cudaq/realtime/testing/callers/cpu_roce_caller.h"
#include "cudaq/realtime/testing/links/link_config.h"
#include "cudaq/realtime/testing/roce_probe.h"
#include "cudaq/realtime/testing/service_link.h"
#include "cudaq/realtime/testing/test_server.h"
#include <chrono>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

/// Start the server and connect a caller to it, as `config` asks, on
/// `topology`.  Returns false, with `error` set, at the first step that fails.
inline bool bring_up_cpu_roce(ServiceLink &link, const LinkConfig &config,
                              const RoceTopology &topology,
                              std::string &error) {
  const std::string slots = std::to_string(config.num_slots);
  const std::string slot_size = std::to_string(config.slot_size);
  // Bridge options from here on, forwarded verbatim by the server.
  std::vector<std::string> bridge_options = {
      "--device=" + topology.service.device,
      "--local-ip=" + topology.service.ip, "--port=0", "--num-slots=" + slots,
      "--slot-size=" + slot_size};
  if (config.kernel_type == CUDAQ_KERNEL_UNIFIED)
    bridge_options.push_back("--unified");
  if (!link.start_server(test_server_argv(config.server_binary,
                                          detail::server_options(
                                              config, {"--transport=cpu_roce"}),
                                          bridge_options),
                         std::chrono::seconds(15), error) ||
      !detail::check_ready(link, config, "cpu_roce", error))
    return false;
  if (link.server().port() == 0) {
    error = "READY reports no rendezvous port; server output:\n" +
            link.server().output();
    return false;
  }

  auto caller = CpuRoceCaller::create(
      {"--device=" + topology.caller.device, "--local-ip=" + topology.caller.ip,
       "--num-slots=" + slots, "--slot-size=" + slot_size},
      error);
  if (!caller)
    return false;
  if (!link.connect(
          std::move(caller),
          {"--rendezvous=127.0.0.1:" + std::to_string(link.server().port())},
          std::nullopt, error))
    return false;

  // UC drops a frame that reaches a QP not yet at RTR, without telling
  // either side, and the service moves to RTR only after replying to the
  // rendezvous.  Give it that transition before the first request.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  return true;
}

} // namespace cudaq::realtime::testing
