/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file udp_link.h
/// @brief Bring up one link over UDP loopback: a test server on the `udp`
///        provider and a `UdpCaller` connected to it.

#include "cudaq/realtime/testing/callers/udp_caller.h"
#include "cudaq/realtime/testing/links/link_config.h"
#include "cudaq/realtime/testing/service_link.h"
#include "cudaq/realtime/testing/test_server.h"
#include <chrono>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

/// Start the server and connect a caller to it, as `config` asks.  Returns
/// false, with `error` set, at the first step that fails.
inline bool bring_up_udp(ServiceLink &link, const LinkConfig &config,
                         std::string &error) {
  const std::string slots = std::to_string(config.num_slots);
  const std::string slot_size = std::to_string(config.slot_size);
  // Bridge options from here on, forwarded verbatim by the server.
  std::vector<std::string> bridge_options = {"--port=0", "--num-slots=" + slots,
                                             "--slot-size=" + slot_size};
  // The shape's second token, this one for the bridge: --dispatch= wires the
  // server, this puts the provider in the matching mode. Deliberately not
  // synthesized by the server -- see the shape note in its header.
  if (config.kernel_type == CUDAQ_KERNEL_UNIFIED)
    bridge_options.push_back("--unified");
  if (!link.start_server(
          test_server_argv(config.server_binary,
                           detail::server_options(config, {"--transport=udp"}),
                           bridge_options),
          std::chrono::seconds(15), error) ||
      !detail::check_ready(link, config, "udp", error))
    return false;
  if (link.server().port() == 0) {
    error = "READY reports no port; server output:\n" + link.server().output();
    return false;
  }

  auto caller = UdpCaller::create(
      {"--num-slots=" + slots, "--slot-size=" + slot_size}, error);
  if (!caller)
    return false;
  return link.connect(
      std::move(caller),
      {"--host=127.0.0.1", "--port=" + std::to_string(link.server().port())},
      std::nullopt, error);
}

} // namespace cudaq::realtime::testing
