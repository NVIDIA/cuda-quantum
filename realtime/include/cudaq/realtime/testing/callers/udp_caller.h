/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file udp_caller.h
/// @brief A software caller over the UDP transceiver (`udp_wrapper.h`).
///
/// Creation options, all required:
///   `--num-slots=N`   slots on each ring
///   `--slot-size=N`   slot stride in bytes; must equal the service's, since
///                     one datagram carries one full slot
///
/// Connect options, all required:
///   `--host=ADDR`     the service's address
///   `--port=N`        the service's UDP port
///
/// `connect` dials the service and starts the transceiver's pump threads; the
/// destructor destroys the transceiver, which stops them.

#include "cudaq/realtime/cpu_transport/udp_wrapper.h"
#include "cudaq/realtime/testing/callers/software_caller.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cudaq::realtime::testing {

class UdpCaller : public SoftwareCaller {
public:
  /// Create the transceiver from the creation options.  Returns `nullptr`,
  /// with `error` set, on a bad option or a failed creation.
  static std::unique_ptr<UdpCaller> create(const std::vector<std::string> &args,
                                           std::string &error);
  ~UdpCaller() override { cpu_udp_destroy_transceiver(transceiver_); }

  bool connect(const std::vector<std::string> &args,
               std::string &error) override;

private:
  explicit UdpCaller(cpu_udp_transceiver_t transceiver)
      : transceiver_(transceiver) {}

  cpu_udp_transceiver_t transceiver_;
  bool connected_ = false;
};

inline std::unique_ptr<UdpCaller>
UdpCaller::create(const std::vector<std::string> &args, std::string &error) {
  CallerOptions options;
  std::uint64_t num_slots = 0, slot_size = 0;
  if (!parse_caller_options(args, {"--num-slots", "--slot-size"}, options,
                            error) ||
      !caller_option_number(options, "--num-slots", UINT32_MAX, num_slots,
                            error) ||
      !caller_option_number(options, "--slot-size", UINT32_MAX, slot_size,
                            error))
    return nullptr;
  cpu_udp_transceiver_t transceiver =
      cpu_udp_create_transceiver(slot_size, static_cast<unsigned>(num_slots));
  if (!transceiver) {
    error = "cpu_udp_create_transceiver failed";
    return nullptr;
  }
  std::unique_ptr<UdpCaller> caller(new UdpCaller(transceiver));
  caller->set_rings(
      host_rings(
          reinterpret_cast<void *>(cpu_udp_get_rx_ring_flag_addr(transceiver)),
          reinterpret_cast<void *>(cpu_udp_get_tx_ring_flag_addr(transceiver)),
          reinterpret_cast<void *>(cpu_udp_get_rx_ring_data_addr(transceiver)),
          reinterpret_cast<void *>(cpu_udp_get_tx_ring_data_addr(transceiver)),
          slot_size),
      static_cast<std::uint32_t>(num_slots));
  return caller;
}

inline bool UdpCaller::connect(const std::vector<std::string> &args,
                               std::string &error) {
  if (connected_) {
    error = "already connected";
    return false;
  }
  CallerOptions options;
  std::uint64_t port = 0;
  if (!parse_caller_options(args, {"--host", "--port"}, options, error) ||
      !caller_option_number(options, "--port", UINT16_MAX, port, error))
    return false;
  const auto host = options.find("--host");
  if (host == options.end()) {
    error = "missing option '--host'";
    return false;
  }
  if (cpu_udp_connect(transceiver_, host->second.c_str(),
                      static_cast<std::uint16_t>(port)) != 1) {
    error = "cpu_udp_connect to " + host->second + ":" + std::to_string(port) +
            " failed";
    return false;
  }
  if (cpu_udp_start(transceiver_) != 1) {
    error = "cpu_udp_start failed";
    return false;
  }
  connected_ = true;
  return true;
}

} // namespace cudaq::realtime::testing
