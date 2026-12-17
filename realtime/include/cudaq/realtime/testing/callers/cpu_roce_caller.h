/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file cpu_roce_caller.h
/// @brief A software caller over the CPU RoCE transceiver (`roce_wrapper.h`):
///        it writes each request into the service's RX ring with an RDMA
///        write with immediate, and receives the service's sends into its
///        own.
///
/// It reaches both RoCE services: cpu_roce through its TCP rendezvous
/// (`roce_rendezvous.h`), and gpu_roce, which has no rendezvous, with the peer
/// given directly.  gpu_roce takes its peer when it is created, so it must be
/// told this end's `qp_number()` and `local_ip()` before it starts.
///
/// Creation options, all required:
///   `--device=NAME`     RDMA device
///   `--local-ip=ADDR`   IPv4 address this end's RoCEv2 GID carries
///   `--num-slots=N`     slots on each ring
///   `--slot-size=N`     slot stride in bytes
///
/// Connect options, exactly one of the two forms:
///   `--rendezvous=HOST:PORT`
///       the cpu_roce service's TCP rendezvous
///   `--peer-ip=ADDR --remote-qp=N --remote-rkey=N`
///       the peer given directly; N is decimal or `0x` hex
///
/// Created up to the point where its queue pair exists (`cpu_roce_setup`), so
/// `qp_number()` is valid before `connect`.  `connect` brings the queue pair up
/// against the peer and starts the transceiver's monitor thread.  The
/// destructor closes the transceiver, joins the monitor thread, then destroys
/// the transceiver, in that order.

#include "cudaq/realtime/cpu_transport/roce_rendezvous.h"
#include "cudaq/realtime/cpu_transport/roce_wrapper.h"
#include "cudaq/realtime/testing/callers/software_caller.h"
#include <arpa/inet.h>
#include <cstdint>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

class CpuRoceCaller : public SoftwareCaller {
public:
  /// Create the transceiver from the creation options and set up its queue
  /// pair.  Returns `nullptr`, with `error` set, on a bad option or a failed
  /// bring-up.
  static std::unique_ptr<CpuRoceCaller>
  create(const std::vector<std::string> &args, std::string &error);
  ~CpuRoceCaller() override;

  bool connect(const std::vector<std::string> &args,
               std::string &error) override;

  /// This end's queue pair number, valid from creation.
  std::uint32_t qp_number() const {
    return cpu_roce_get_qp_number(transceiver_);
  }

  /// The `--local-ip` this end was created with.
  const std::string &local_ip() const { return local_ip_; }

private:
  CpuRoceCaller(std::string device, std::string local_ip)
      : device_(std::move(device)), local_ip_(std::move(local_ip)) {}

  bool rendezvous(const std::string &endpoint, RendezvousInfo &peer,
                  std::string &error) const;

  // The transceiver keeps the device-name pointer it is created with.
  std::string device_;
  std::string local_ip_;
  cpu_roce_transceiver_t transceiver_ = nullptr;
  std::thread monitor_;
};

inline std::unique_ptr<CpuRoceCaller>
CpuRoceCaller::create(const std::vector<std::string> &args,
                      std::string &error) {
  CallerOptions options;
  std::uint64_t num_slots = 0, slot_size = 0;
  if (!parse_caller_options(
          args, {"--device", "--local-ip", "--num-slots", "--slot-size"},
          options, error) ||
      !caller_option_number(options, "--num-slots", UINT32_MAX, num_slots,
                            error) ||
      !caller_option_number(options, "--slot-size", UINT32_MAX, slot_size,
                            error))
    return nullptr;
  for (const char *required : {"--device", "--local-ip"})
    if (options.find(required) == options.end()) {
      error = std::string("missing option '") + required + "'";
      return nullptr;
    }

  std::unique_ptr<CpuRoceCaller> caller(new CpuRoceCaller(
      options.find("--device")->second, options.find("--local-ip")->second));
  caller->transceiver_ = cpu_roce_create_transceiver(
      caller->device_.c_str(), /*ib_port=*/1, /*tx_ibv_qp=*/0u,
      /*frame_size=*/slot_size, /*page_size=*/slot_size,
      static_cast<unsigned>(num_slots), /*peer_ip=*/"0.0.0.0", /*forward=*/0,
      /*rx_only=*/0, /*tx_only=*/0, /*unified=*/0,
      CPU_ROCE_TX_MODE_RDMA_WRITE_WITH_IMM, /*peer_rx_base_addr=*/0,
      /*peer_rx_rkey=*/0);
  if (!caller->transceiver_) {
    error = "cpu_roce_create_transceiver failed on '" + caller->device_ + "'";
    return nullptr;
  }
  cpu_roce_set_local_ip(caller->transceiver_, caller->local_ip_.c_str());
  if (cpu_roce_setup(caller->transceiver_) != 1) {
    error = "cpu_roce_setup failed on '" + caller->device_ + "' (" +
            caller->local_ip_ + ")";
    return nullptr;
  }
  caller->set_rings(
      host_rings(cpu_roce_get_rx_ring_flag_addr(caller->transceiver_),
                 cpu_roce_get_tx_ring_flag_addr(caller->transceiver_),
                 cpu_roce_get_rx_ring_data_addr(caller->transceiver_),
                 cpu_roce_get_tx_ring_data_addr(caller->transceiver_),
                 slot_size),
      static_cast<std::uint32_t>(num_slots));
  return caller;
}

inline CpuRoceCaller::~CpuRoceCaller() {
  if (transceiver_)
    cpu_roce_close(transceiver_);
  if (monitor_.joinable())
    monitor_.join();
  if (transceiver_)
    cpu_roce_destroy_transceiver(transceiver_);
}

inline bool CpuRoceCaller::connect(const std::vector<std::string> &args,
                                   std::string &error) {
  if (monitor_.joinable()) {
    error = "already connected";
    return false;
  }
  CallerOptions options;
  if (!parse_caller_options(
          args, {"--rendezvous", "--peer-ip", "--remote-qp", "--remote-rkey"},
          options, error))
    return false;
  const bool by_rendezvous = options.count("--rendezvous") != 0;
  const bool direct = options.count("--peer-ip") != 0 ||
                      options.count("--remote-qp") != 0 ||
                      options.count("--remote-rkey") != 0;
  if (by_rendezvous == direct) {
    error = "give exactly one of --rendezvous=HOST:PORT or --peer-ip, "
            "--remote-qp and --remote-rkey";
    return false;
  }

  RendezvousInfo peer;
  if (by_rendezvous) {
    if (!rendezvous(options.find("--rendezvous")->second, peer, error))
      return false;
  } else {
    std::uint64_t qp = 0, rkey = 0;
    const auto peer_ip = options.find("--peer-ip");
    if (peer_ip == options.end()) {
      error = "missing option '--peer-ip'";
      return false;
    }
    if (!caller_option_number(options, "--remote-qp", UINT32_MAX, qp, error) ||
        !caller_option_number(options, "--remote-rkey", UINT32_MAX, rkey,
                              error))
      return false;
    peer = {static_cast<std::uint32_t>(qp), static_cast<std::uint32_t>(rkey),
            peer_ip->second};
  }

  if (cpu_roce_connect(transceiver_, peer.qp_number, peer.ip.c_str(),
                       peer.rkey) != 1) {
    error = "cpu_roce_connect to " + peer.ip + " (qp " +
            std::to_string(peer.qp_number) + ") failed";
    return false;
  }
  cpu_roce_transceiver_t transceiver = transceiver_;
  monitor_ =
      std::thread([transceiver] { cpu_roce_blocking_monitor(transceiver); });
  return true;
}

inline bool CpuRoceCaller::rendezvous(const std::string &endpoint,
                                      RendezvousInfo &peer,
                                      std::string &error) const {
  const std::size_t colon = endpoint.rfind(':');
  std::uint64_t port = 0;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  if (colon == std::string::npos ||
      ::inet_pton(AF_INET, endpoint.substr(0, colon).c_str(), &addr.sin_addr) !=
          1 ||
      !parse_caller_number(endpoint.substr(colon + 1), UINT16_MAX, port)) {
    error =
        "malformed option '--rendezvous=" + endpoint + "' (expected IPv4:PORT)";
    return false;
  }
  addr.sin_port = htons(static_cast<std::uint16_t>(port));

  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    error = "rendezvous socket() failed";
    return false;
  }
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  const RendezvousInfo self{qp_number(), cpu_roce_get_rkey(transceiver_),
                            local_ip_};
  const bool ok =
      ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0 &&
      rendezvous_as_caller(fd, self, peer);
  ::close(fd);
  if (!ok)
    error = "rendezvous with " + endpoint + " failed";
  return ok;
}

} // namespace cudaq::realtime::testing
