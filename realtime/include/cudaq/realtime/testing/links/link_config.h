/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file link_config.h
/// @brief What a bring-up function (`udp_link.h`, `cpu_roce_link.h`,
///        `gpu_roce_link.h`) is asked for: one service and one caller,
///        connected, in a given dispatch shape and ring geometry.
///
/// A bring-up function is the one place that knows both sides of a link: it
/// builds the server's command line and the caller's arguments from one
/// `LinkConfig`, checks the server's `READY` line against it, and translates
/// that line into the caller's connect arguments.  Tests, replay engines and
/// tools call it once per link instead of repeating the recipe.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/testing/service_link.h"
#include "cudaq/realtime/testing/test_server.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cudaq::realtime::testing {

struct LinkConfig {
  /// Path to the test server: a build of the server source with the handler
  /// files a test chose (`cudaq_realtime_add_test_server`).
  std::string server_binary;
  /// The dispatcher's kernel type: the server's `--dispatch=`, and the
  /// provider's matching mode.
  cudaq_kernel_type_t kernel_type;
  /// The server's `--dispatcher=`, or "" for the dispatcher's own.
  std::string dispatcher;
  /// The ring geometry, given to both ends and checked against `READY`.
  std::uint32_t num_slots;
  std::size_t slot_size;
  /// The names of the handlers the server must serve, checked against
  /// `READY`.  The server's build chooses them; this states what the test
  /// relies on.
  std::vector<std::string> handlers;
};

namespace detail {

/// `transport_options`, then the server options every link shares.
inline std::vector<std::string>
server_options(const LinkConfig &config,
               std::vector<std::string> transport_options) {
  // Server options: how this end is wired, plus a backstop in case a
  // failing test leaves the child unreaped.
  transport_options.push_back("--timeout=120");
  transport_options.push_back(std::string("--dispatch=") +
                              dispatch_name(config.kernel_type));
  if (!config.dispatcher.empty())
    transport_options.push_back("--dispatcher=" + config.dispatcher);
  return transport_options;
}

/// Whether `READY` reports `key=expected`; sets `error` when it does not.
inline bool check_field(const ServiceLink &link, const std::string &key,
                        const std::string &expected, std::string &error) {
  const std::string actual = link.field(key);
  if (actual == expected)
    return true;
  error = "READY reports " + key + "='" + actual + "', expected '" + expected +
          "'; server output:\n" + link.server().output();
  return false;
}

/// Whether `READY` describes the link `config` asked for, on `transport`.
inline bool check_ready(const ServiceLink &link, const LinkConfig &config,
                        const std::string &transport, std::string &error) {
  // The shape the server actually brought up. Both tokens agreeing is what
  // gets us here at all: a mismatch fails the server's wiring step.
  if (!check_field(link, "transport", transport, error) ||
      !check_field(link, "dispatch", dispatch_name(config.kernel_type),
                   error) ||
      !check_field(link, "dispatcher", config.dispatcher, error))
    return false;
  // The handlers the server was built with, against the ones the test calls.
  if (config.handlers.empty()) {
    error = "LinkConfig names no handlers; list the ones the test calls";
    return false;
  }
  if (!check_field(link, "handlers", handlers_field(config.handlers), error))
    return false;
  // Geometry comes from the handshake: both ends must agree on the slot
  // stride or every datagram is dropped as oversized.
  return check_field(link, "slots", std::to_string(config.num_slots), error) &&
         check_field(link, "slot_size", std::to_string(config.slot_size),
                     error);
}

} // namespace detail
} // namespace cudaq::realtime::testing
