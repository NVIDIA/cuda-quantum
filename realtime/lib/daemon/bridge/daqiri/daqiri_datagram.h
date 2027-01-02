/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file daqiri_datagram.h
/// @brief The daqiri bridge provider's datagram link: UDP/IPv4 through
///        the raw ibverbs engine in daqiri (kernel bypass).
///
/// Wire behavior matches the `udp` bridge provider so the two are
/// interchangeable to a peer: one frame carries one full slot stride, requests
/// fill the RX ring in strict arrival order, and each response goes back to
/// the source of the request in its slot.
///
/// Frames are Ethernet + IPv4 + UDP (42 header bytes).  A NIC flow rule
/// steers datagrams for (local IPv4, --port) to this link; everything else on
/// the port, ARP included, stays with the kernel, so a peer reaches it with an
/// ordinary UDP socket.
///
/// Frames shorter than a stride are accepted (the slot's tail is left as it
/// was); longer ones are dropped.  A stride larger than the interface MTU
/// allows is refused up front.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace daqiri_bridge {

struct DatagramOptions {
  std::string local_ip; ///< this host's IPv4 (finds the interface)
  std::string netdev;   ///< interface name; default: the one holding local_ip
  uint16_t port = 4096; ///< destination port served
  uint32_t slots = 64, stride = 256;
  int master_core = 0;
  std::string log_level = "warn";
};

class DatagramLink {
public:
  explicit DatagramLink(const DatagramOptions &options);
  ~DatagramLink();
  DatagramLink(const DatagramLink &) = delete;
  DatagramLink &operator=(const DatagramLink &) = delete;

  /// Initialise daqiri (RX flow rule, TX queue) and allocate the RX ring as
  /// CUDA pinned+mapped host memory, so a GPU consumer can poll it too.
  void prepare();
  /// The RX ring the requests are copied into, and its size.
  uint8_t *ring_base() const;
  std::size_t ring_bytes() const;
  /// If a valid request is waiting, copy it into `slot` and remember its
  /// source as that slot's peer.  Returns false when nothing is waiting.
  bool receive_into(uint32_t slot);
  /// Send `length` bytes as one frame to the peer of `slot`.
  void send(uint32_t slot, const uint8_t *bytes, uint32_t length);
  /// `udp 192.168.0.2:4096 on cx7_bot` description for logs.
  std::string endpoint() const;
  /// JSON object describing the link, for the connect log line.
  std::string metadata() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace daqiri_bridge
