/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file roce_rendezvous.h
/// @brief The TCP rendezvous over which a cpu_roce service and its caller swap
///        `{qp, rkey, ip}` before connecting their queue pairs.
///
/// One definition for both ends, because nothing checks that the two agree on
/// what it fixes: the 12-byte layout, network byte order, and which end speaks
/// first.  The service reads before it writes and the caller writes before it
/// reads; swapped on either side, both ends block in `read()`.  Each half is
/// named for the end that calls it.
///
/// Opening the connection stays with each end, since they do not share it: the
/// service accepts on its listening socket, the caller dials.

#include <arpa/inet.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace cudaq::realtime {

/// What one end tells the other: its queue pair number, the `rkey` of its RX
/// ring, and the IPv4 address its RoCEv2 GID carries, as dotted text.  Host
/// byte order; the halves below convert.
struct RendezvousInfo {
  std::uint32_t qp_number = 0;
  std::uint32_t rkey = 0;
  std::string ip;
};

namespace detail {
// Must match CpuRoceChannel's RendezvousInfo byte-for-byte (network order).
struct RendezvousWire {
  std::uint32_t qp_number = 0;
  std::uint32_t rkey = 0;
  std::uint32_t roce_ipv4 = 0;
};
static_assert(sizeof(RendezvousWire) == 12, "the rendezvous is 12 bytes");

inline bool write_all(int fd, const void *buf, std::size_t len) {
  const auto *p = static_cast<const std::uint8_t *>(buf);
  while (len > 0) {
    const ssize_t n = ::write(fd, p, len);
    if (n <= 0) {
      if (n < 0 && errno == EINTR)
        continue;
      return false;
    }
    p += n;
    len -= static_cast<std::size_t>(n);
  }
  return true;
}

inline bool read_all(int fd, void *buf, std::size_t len) {
  auto *p = static_cast<std::uint8_t *>(buf);
  while (len > 0) {
    const ssize_t n = ::read(fd, p, len);
    if (n <= 0) {
      if (n < 0 && errno == EINTR)
        continue;
      return false;
    }
    p += n;
    len -= static_cast<std::size_t>(n);
  }
  return true;
}

inline bool to_wire(const RendezvousInfo &info, RendezvousWire &wire) {
  in_addr addr{};
  if (::inet_pton(AF_INET, info.ip.c_str(), &addr) != 1)
    return false;
  wire.qp_number = htonl(info.qp_number);
  wire.rkey = htonl(info.rkey);
  wire.roce_ipv4 = addr.s_addr;
  return true;
}

inline bool from_wire(const RendezvousWire &wire, RendezvousInfo &info) {
  in_addr addr{};
  addr.s_addr = wire.roce_ipv4;
  char ip[INET_ADDRSTRLEN] = {0};
  if (!::inet_ntop(AF_INET, &addr, ip, sizeof(ip)))
    return false;
  info.qp_number = ntohl(wire.qp_number);
  info.rkey = ntohl(wire.rkey);
  info.ip = ip;
  return true;
}
} // namespace detail

/// The service's half, on an accepted connection `fd`: read the caller's
/// `{qp, rkey, ip}`, then write `self`.  Returns false on a short read or
/// write, or when either address is not IPv4.
inline bool rendezvous_as_service(int fd, const RendezvousInfo &self,
                                  RendezvousInfo &peer) {
  detail::RendezvousWire ours{}, theirs{};
  return detail::to_wire(self, ours) &&
         detail::read_all(fd, &theirs, sizeof(theirs)) &&
         detail::write_all(fd, &ours, sizeof(ours)) &&
         detail::from_wire(theirs, peer);
}

// The client half of the provider's rendezvous: send ours, read theirs.
/// On a connected socket `fd`.  Returns false on a short read or write, or
/// when either address is not IPv4.
inline bool rendezvous_as_caller(int fd, const RendezvousInfo &self,
                                 RendezvousInfo &peer) {
  detail::RendezvousWire ours{}, theirs{};
  return detail::to_wire(self, ours) &&
         detail::write_all(fd, &ours, sizeof(ours)) &&
         detail::read_all(fd, &theirs, sizeof(theirs)) &&
         detail::from_wire(theirs, peer);
}

} // namespace cudaq::realtime
