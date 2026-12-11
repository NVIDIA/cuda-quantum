/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "daqiri_datagram.h"

#include <daqiri/daqiri.h>

#include <arpa/inet.h>
#include <cuda_runtime_api.h>
#include <ifaddrs.h>
#include <netinet/in.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace daqiri_bridge {
namespace d = daqiri;
namespace {
using Mac = std::array<uint8_t, 6>;
constexpr uint32_t kEthHeader = 14, kIpv4Header = 20, kUdpHeader = 8;
constexpr uint32_t kUdpHeaders = kEthHeader + kIpv4Header + kUdpHeader;
constexpr uint32_t kMinFrame = 60; // FCS excluded
constexpr uint16_t kEtherTypeIpv4 = 0x0800;
constexpr const char *kInterface = "daqiri_bridge";
constexpr uint64_t kTxTimeoutNs = 1000000000ULL;

void check(d::Status status, const char *action) {
  if (status != d::Status::SUCCESS)
    throw std::runtime_error(std::string(action) + " failed: daqiri status " +
                             std::to_string(static_cast<int>(status)));
}
uint64_t now_ns() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
std::string mac_text(const Mac &mac) {
  char text[18];
  std::snprintf(text, sizeof(text), "%02x:%02x:%02x:%02x:%02x:%02x", mac[0],
                mac[1], mac[2], mac[3], mac[4], mac[5]);
  return text;
}
bool parse_mac(const std::string &text, Mac &mac) {
  unsigned v[6];
  if (std::sscanf(text.c_str(), "%x:%x:%x:%x:%x:%x", &v[0], &v[1], &v[2], &v[3],
                  &v[4], &v[5]) != 6)
    return false;
  for (int i = 0; i < 6; ++i) {
    if (v[i] > 255)
      return false;
    mac[i] = uint8_t(v[i]);
  }
  return true;
}
std::string read_sysfs(const std::string &netdev, const char *leaf) {
  std::ifstream in("/sys/class/net/" + netdev + "/" + leaf);
  std::string text;
  if (!(in >> text))
    throw std::runtime_error("Cannot read /sys/class/net/" + netdev + "/" +
                             leaf);
  return text;
}
std::string netdev_for_ipv4(uint32_t address) {
  ifaddrs *list = nullptr;
  if (getifaddrs(&list))
    throw std::runtime_error("getifaddrs failed");
  std::string name;
  for (auto *i = list; i; i = i->ifa_next)
    if (i->ifa_addr && i->ifa_addr->sa_family == AF_INET &&
        reinterpret_cast<sockaddr_in *>(i->ifa_addr)->sin_addr.s_addr ==
            address)
      name = i->ifa_name;
  freeifaddrs(list);
  return name;
}
uint16_t ipv4_checksum(const uint8_t *header) {
  uint32_t sum = 0;
  for (uint32_t i = 0; i < kIpv4Header; i += 2)
    sum += (uint32_t(header[i]) << 8) | header[i + 1];
  while (sum >> 16)
    sum = (sum & 0xffff) + (sum >> 16);
  return uint16_t(~sum);
}
void put16(uint8_t *p, uint16_t v) {
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}
uint16_t get16(const uint8_t *p) {
  return uint16_t((uint16_t(p[0]) << 8) | p[1]);
}
uint32_t round_up(uint32_t v, uint32_t to) { return (v + to - 1) / to * to; }
} // namespace

struct DatagramLink::Impl {
  struct Peer {
    Mac mac{};
    uint32_t ip = 0;   // network order
    uint16_t port = 0; // host order
    bool valid = false;
  };

  DatagramOptions o;
  std::string netdev;
  Mac local{};
  uint32_t local_ip = 0; // network order
  uint32_t mtu = 1500;
  int port_id = -1;
  bool initialized = false;
  uint8_t *ring = nullptr;
  bool ring_cuda = false;
  std::size_t ring_size = 0;
  std::vector<Peer> peers;
  d::BurstParams *burst = nullptr;
  int64_t burst_packets = 0, burst_next = 0;
  uint64_t received = 0, sent = 0, dropped = 0, oversized = 0;
  uint16_t ip_id = 0;

  explicit Impl(const DatagramOptions &options) : o(options) {}

  ~Impl() {
    release_burst();
    if (initialized)
      d::shutdown();
    if (ring_cuda)
      cudaFreeHost(ring);
    else
      std::free(ring);
  }

  void release_burst() {
    if (burst)
      d::free_all_packets_and_burst_rx(burst);
    burst = nullptr;
    burst_packets = burst_next = 0;
  }

  std::string yaml(uint32_t rx_buf_size, uint32_t tx_buf_size) const {
    std::ostringstream y;
    y << "daqiri:\n  cfg:\n    version: 1\n    stream_type: raw\n    engine: "
         "ibverbs\n"
      << "    master_core: " << o.master_core
      << "\n    log_level: " << o.log_level << "\n"
      << "    memory_regions:\n"
      // host_pinned TX buffers let daqiri's direct TX path inline small frames
      // into the WQE (no NIC read of the frame over PCIe).
      << "    - name: dq_tx\n      kind: host_pinned\n      affinity: 0\n      "
         "num_bufs: 64\n"
      << "      buf_size: " << tx_buf_size << "\n"
      << "    - name: dq_rx\n      kind: host\n      affinity: 0\n      "
         "num_bufs: 1024\n"
      << "      buf_size: " << rx_buf_size << "\n"
      << "    interfaces:\n    - name: " << kInterface
      << "\n      address: " << netdev << "\n"
      << "      rx:\n        hardware_timestamps: false\n        "
         "flow_isolation: true\n"
      << "        queues:\n        - name: rx\n          id: 0\n          "
         "poll_mode: direct\n"
      << "          memory_regions:\n          - dq_rx\n"
      << "        flows:\n        - name: requests\n          id: 1\n"
      << "          action:\n            type: queue\n            id: 0\n"
      << "          match:\n";
    in_addr a{};
    a.s_addr = local_ip;
    y << "            ipv4_dst: \"" << inet_ntoa(a) << "\"\n"
      << "            udp_dst: " << o.port << "\n";
    y << "      tx:\n        accurate_send: false\n"
      << "        queues:\n        - name: tx\n          id: 0\n          "
         "poll_mode: direct\n"
      << "          memory_regions:\n          - dq_tx\n";
    return y.str();
  }

  void prepare() {
    in_addr a{};
    if (inet_pton(AF_INET, o.local_ip.c_str(), &a) != 1)
      throw std::runtime_error("Invalid --local-ip " + o.local_ip);
    local_ip = a.s_addr;
    netdev = !o.netdev.empty() ? o.netdev : netdev_for_ipv4(local_ip);
    if (netdev.empty())
      throw std::runtime_error("No network interface has address " +
                               o.local_ip);
    if (!parse_mac(read_sysfs(netdev, "address"), local))
      throw std::runtime_error("Cannot parse the MAC address of " + netdev);
    mtu = uint32_t(std::stoul(read_sysfs(netdev, "mtu")));
    const uint32_t max_payload = mtu - kIpv4Header - kUdpHeader;
    if (o.stride > max_payload)
      throw std::runtime_error("--slot-size " + std::to_string(o.stride) +
                               " exceeds the " + std::to_string(max_payload) +
                               " bytes one UDP datagram carries at " + netdev +
                               "'s MTU " + std::to_string(mtu));
    if (!o.port)
      throw std::runtime_error("--port must be nonzero");

    // RX buffers hold the largest frame this link accepts, a full slot plus
    // headers (longer ones are dropped anyway), not an MTU-sized frame: daqiri
    // refuses RX buffers over 9100 bytes, below a jumbo MTU's frame.
    const uint32_t rx_buf =
        std::max<uint32_t>(2048, round_up(kUdpHeaders + o.stride, 64));
    const uint32_t tx_buf =
        round_up(std::max(kUdpHeaders + o.stride, kMinFrame), 64);
    check(d::daqiri_init_from_yaml_string(yaml(rx_buf, tx_buf)),
          "daqiri_init (datagram)");
    initialized = true;
    port_id = d::get_port_id(kInterface);
    if (port_id < 0)
      throw std::runtime_error("daqiri raw interface not found");

    // The RX ring: CUDA pinned+mapped so a GPU consumer can poll it, plain
    // memory on a host without CUDA.
    ring_size = std::size_t(o.slots) * o.stride;
    void *p = nullptr;
    if (cudaHostAlloc(&p, ring_size, cudaHostAllocMapped) == cudaSuccess) {
      ring_cuda = true;
    } else {
      cudaGetLastError();
      p = std::aligned_alloc(4096, round_up(uint32_t(ring_size), 4096));
      if (!p)
        throw std::runtime_error("RX ring allocation failed");
    }
    ring = static_cast<uint8_t *>(p);
    std::memset(ring, 0, ring_size);
    peers.assign(o.slots, Peer{});
  }

  // Validate one received frame; on success return its payload and source.
  bool parse(const uint8_t *p, uint32_t length, const uint8_t **payload,
             uint32_t *bytes, Peer *source) const {
    if (length < kEthHeader)
      return false;
    std::memcpy(source->mac.data(), p + 6, 6);
    if (length < kUdpHeaders || get16(p + 12) != kEtherTypeIpv4)
      return false;
    const uint8_t *ip = p + kEthHeader;
    const uint32_t ihl = uint32_t(ip[0] & 0x0f) * 4;
    if ((ip[0] >> 4) != 4 || ihl < kIpv4Header || ip[9] != 17)
      return false;
    if (get16(ip + 6) & 0x3fff)
      return false; // a fragment: not carried here
    const uint32_t ip_len = get16(ip + 2);
    if (ip_len < ihl + kUdpHeader || kEthHeader + ip_len > length)
      return false;
    const uint8_t *udph = ip + ihl;
    if (get16(udph + 2) != o.port)
      return false;
    const uint32_t udp_len = get16(udph + 4);
    if (udp_len < kUdpHeader || ihl + udp_len > ip_len)
      return false;
    std::memcpy(&source->ip, ip + 12, 4);
    source->port = get16(udph);
    *payload = udph + kUdpHeader;
    *bytes = udp_len - kUdpHeader;
    return true;
  }

  bool receive_into(uint32_t slot) {
    for (int bursts = 0; bursts < 2; ++bursts) {
      if (!burst) {
        d::BurstParams *b = nullptr;
        if (d::get_rx_burst(&b, port_id, 0) != d::Status::SUCCESS || !b)
          return false;
        burst = b;
        burst_packets = d::get_num_packets(b);
        burst_next = 0;
      }
      while (burst_next < burst_packets) {
        const int i = int(burst_next++);
        const auto *p =
            static_cast<const uint8_t *>(d::get_packet_ptr(burst, i));
        const uint32_t length = d::get_packet_length(burst, i);
        const uint8_t *payload = nullptr;
        uint32_t bytes = 0;
        Peer source;
        if (!p || !parse(p, length, &payload, &bytes, &source)) {
          ++dropped;
          continue;
        }
        if (bytes > o.stride) {
          if (!oversized++)
            std::cerr << "WARNING: daqiri bridge: dropping a " << bytes
                      << "-byte request larger than the " << o.stride
                      << "-byte slot (both ends must use the same slot size)"
                      << std::endl;
          continue;
        }
        std::memcpy(ring + std::size_t(slot) * o.stride, payload, bytes);
        source.valid = true;
        peers[slot] = source;
        ++received;
        if (burst_next == burst_packets)
          release_burst();
        return true;
      }
      release_burst();
    }
    return false;
  }

  void send(uint32_t slot, const uint8_t *bytes, uint32_t length) {
    if (slot >= peers.size() || !peers[slot].valid)
      throw std::runtime_error("response for a slot that holds no request");
    if (length > o.stride)
      throw std::runtime_error("response larger than the slot");
    const Peer &to = peers[slot];
    const uint32_t frame = std::max(kUdpHeaders + length, kMinFrame);
    const uint64_t start = now_ns();
    for (;;) {
      auto *b = d::create_tx_burst_params();
      if (!b)
        throw std::runtime_error("daqiri TX burst metadata exhausted");
      d::set_header(b, uint16_t(port_id), 0, 1, 1);
      if (d::get_tx_packet_burst(b) != d::Status::SUCCESS) {
        d::free_tx_metadata(b);
        if (now_ns() - start > kTxTimeoutNs)
          throw std::runtime_error("daqiri TX buffer timeout");
        continue;
      }
      auto *p = static_cast<uint8_t *>(d::get_packet_ptr(b, 0));
      std::memcpy(p, to.mac.data(), 6);
      std::memcpy(p + 6, local.data(), 6);
      put16(p + 12, kEtherTypeIpv4);
      uint8_t *ip = p + kEthHeader;
      ip[0] = 0x45;
      ip[1] = 0;
      put16(ip + 2, uint16_t(kIpv4Header + kUdpHeader + length));
      put16(ip + 4, ip_id++);
      put16(ip + 6, 0x4000); // DF
      ip[8] = 64;
      ip[9] = 17;
      put16(ip + 10, 0);
      std::memcpy(ip + 12, &local_ip, 4);
      std::memcpy(ip + 16, &to.ip, 4);
      put16(ip + 10, ipv4_checksum(ip));
      uint8_t *udph = ip + kIpv4Header;
      put16(udph, o.port);
      put16(udph + 2, to.port);
      put16(udph + 4, uint16_t(kUdpHeader + length));
      put16(udph + 6, 0); // no checksum (allowed for UDP over IPv4)
      std::memcpy(p + kUdpHeaders, bytes, length);
      if (kUdpHeaders + length < frame)
        std::memset(p + kUdpHeaders + length, 0, frame - kUdpHeaders - length);
      d::set_packet_lengths(b, 0, {int(frame)});
      const auto status = d::send_tx_burst(b); // owns b from here on
      if (status == d::Status::SUCCESS)
        break;
      if (status != d::Status::NO_SPACE_AVAILABLE)
        check(status, "daqiri send");
      if (now_ns() - start > kTxTimeoutNs)
        throw std::runtime_error("daqiri TX queue full");
    }
    ++sent;
  }

  std::string endpoint() const {
    std::ostringstream s;
    s << "udp " << o.local_ip << ":" << o.port << " on " << netdev;
    return s.str();
  }

  std::string metadata() const {
    std::ostringstream s;
    s << "{\"engine\":\"daqiri raw ibverbs\",\"protocol\":\"udp\""
      << ",\"netdev\":\"" << netdev << "\",\"mac\":\"" << mac_text(local)
      << "\",\"mtu\":" << mtu << ",\"local_ip\":\"" << o.local_ip
      << "\",\"port\":" << o.port;
    s << ",\"slots\":" << o.slots << ",\"stride\":" << o.stride << "}";
    return s.str();
  }
};

DatagramLink::DatagramLink(const DatagramOptions &options)
    : impl_(std::make_unique<Impl>(options)) {}
DatagramLink::~DatagramLink() = default;
void DatagramLink::prepare() { impl_->prepare(); }
uint8_t *DatagramLink::ring_base() const { return impl_->ring; }
std::size_t DatagramLink::ring_bytes() const { return impl_->ring_size; }
bool DatagramLink::receive_into(uint32_t slot) {
  return impl_->receive_into(slot);
}
void DatagramLink::send(uint32_t slot, const uint8_t *bytes, uint32_t length) {
  impl_->send(slot, bytes, length);
}
std::string DatagramLink::endpoint() const { return impl_->endpoint(); }
std::string DatagramLink::metadata() const { return impl_->metadata(); }

} // namespace daqiri_bridge
