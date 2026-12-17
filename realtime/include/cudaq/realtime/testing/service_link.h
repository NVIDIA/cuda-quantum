/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file service_link.h
/// @brief One service and the caller connected to it, for lifecycle only.
///
/// Owns one `cudaq-realtime-test-server` process, one caller and, once the
/// caller is connected, the ring client over its rings.  It reads neither
/// side's arguments: a bring-up function (`links/`) builds both, and this class
/// forwards each to its own side.  Nor does it fix the bring-up order.  UDP and
/// cpu_roce start the service and then connect; gpu_roce creates the caller
/// first, starts the service with the caller's queue pair number and address,
/// then connects.
///
/// It holds no message, handler or shape logic.  Once connected, it hands out
/// the ring client and gets out of the way.  It keeps no global state, so a
/// test or a replay engine can hold several, in a container that does not move
/// its elements (`std::deque`, `std::array`): `ServerProcess` is not movable.

#include "cudaq/realtime/testing/callers/software_caller.h"
#include "cudaq/realtime/testing/ring_client.h"
#include "cudaq/realtime/testing/server_process.h"
#include "cudaq/realtime/testing/test_server.h"
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

class ServiceLink {
public:
  /// Spawn the server with `argv` (see `test_server_argv`) and wait for its
  /// `READY` line.  Returns false, with `error` set, when it does not come.
  bool start_server(const std::vector<std::string> &argv,
                    std::chrono::milliseconds ready_timeout,
                    std::string &error);

  const ServerProcess &server() const { return server_; }

  /// The `READY` field `key`, or an empty string when the line has none.
  std::string field(const std::string &key) const;

  /// Take `caller`, connect it with `connect_args`, then build the ring client
  /// over its rings with the argument bound `max_args` (see `RingClient`).
  /// Returns false, with `error` set, when the caller does not connect.
  bool connect(std::unique_ptr<SoftwareCaller> caller,
               const std::vector<std::string> &connect_args,
               std::optional<std::size_t> max_args, std::string &error);

  /// The ring client.  Only after `connect` succeeded.
  RingClient &ring() { return *ring_; }

  /// Destroy the caller, then stop the server.
  void stop();

  /// Shut the server down and return the count it reports on the way out, or
  /// `std::nullopt` when it reports none (see `server().output()`).
  std::optional<unsigned long long> stop_and_read_processed();

private:
  // Declared in this order so that destruction drops the caller before the
  // server.
  ServerProcess server_;
  std::unique_ptr<SoftwareCaller> caller_;
  std::optional<RingClient> ring_;
};

inline bool ServiceLink::start_server(const std::vector<std::string> &argv,
                                      std::chrono::milliseconds ready_timeout,
                                      std::string &error) {
  if (server_.start(argv, kServerReadyPrefix, ready_timeout))
    return true;
  error = "server did not become ready; output:\n" + server_.output();
  return false;
}

inline std::string ServiceLink::field(const std::string &key) const {
  const auto it = server_.fields().find(key);
  return it == server_.fields().end() ? std::string{} : it->second;
}

inline bool ServiceLink::connect(std::unique_ptr<SoftwareCaller> caller,
                                 const std::vector<std::string> &connect_args,
                                 std::optional<std::size_t> max_args,
                                 std::string &error) {
  if (!caller) {
    error = "no caller to connect";
    return false;
  }
  caller_ = std::move(caller);
  if (!caller_->connect(connect_args, error)) {
    error += "; server output:\n" + server_.output();
    return false;
  }
  ring_.emplace(caller_->rings(), caller_->num_slots(), max_args);
  return true;
}

inline void ServiceLink::stop() {
  // Caller first: no datagrams in flight while the server tears its rings
  // down.
  ring_.reset();
  caller_.reset();
  server_.stop();
}

inline std::optional<unsigned long long>
ServiceLink::stop_and_read_processed() {
  return parse_processed_count(server_.stopAndReadLine(
      kServerProcessedPrefix, std::chrono::seconds(10)));
}

} // namespace cudaq::realtime::testing
