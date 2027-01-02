/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file fpga_proxy.cpp
/// @brief A daqiri UDP peer that sends `rpc_increment` requests to a
///        bridge provider, checks each response, and reports round trips.
///
/// One request is outstanding at a time.  Each request is one datagram of
/// exactly --slot-size bytes: an RPCHeader
/// (magic 'CUQR', function_id fnv1a("rpc_increment"), arg_len, request_id =
/// sequence, ptp_timestamp = send time) followed by --payload-bytes of a
/// sequence-derived pattern, zero-padded.  The response must carry magic
/// 'CUQS', status 0, the same request_id and every payload byte plus one.
///
/// Round trip: CLOCK_MONOTONIC around send and receive, or with
/// --hw-timestamps the daqiri NIC TX completion timestamp of the request
/// and NIC RX timestamp of the response.
///
///   fpga_proxy --protocol=udp --peer-ip=192.168.0.2 --port=4096

#include "cudaq/realtime/daemon/dispatcher/rpc_wire_format.h"

#include <daqiri/daqiri.h>

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace d = daqiri;

struct __attribute__((packed)) RpcHeader {
  uint32_t magic, function_id, arg_len, request_id;
  uint64_t ptp_timestamp;
};
struct __attribute__((packed)) RpcResponse {
  uint32_t magic;
  int32_t status;
  uint32_t result_len, request_id;
  uint64_t ptp_timestamp;
};
static_assert(sizeof(RpcHeader) == CUDAQ_RPC_HEADER_SIZE, "RPC header size");
static_assert(sizeof(RpcResponse) == CUDAQ_RPC_HEADER_SIZE,
              "RPC response size");

constexpr uint32_t fnv1a(const char *s) {
  uint32_t h = 2166136261u;
  while (*s) {
    h ^= uint32_t(uint8_t(*s++));
    h *= 16777619u;
  }
  return h;
}

struct Options {
  std::string protocol = "udp", peer_ip, local_ip, function = "rpc_increment",
              output;
  uint16_t port = 4096;
  uint32_t slot_size = 256, payload_bytes = 8;
  uint64_t iterations = 10000, warmup = 1000, gap_ns = 10000,
           timeout_ns = 1000000000ULL;
  int cpu = -1, priority = 0;
  bool hw_timestamps = false;
};

[[noreturn]] void usage(const char *program, int code) {
  std::cout << "Usage: " << program << " --peer-ip=ADDR [options]\n\n"
            << "Calls rpc_increment over UDP, one request at a time, and\n"
            << "reports round-trip times.\n\n"
            << "  --protocol=udp       transport                               "
               "  [udp]\n"
            << "  --peer-ip=ADDR       the server's IPv4                       "
               "  (required)\n"
            << "  --port=N             the server's UDP port                   "
               "  [4096]\n"
            << "  --local-ip=ADDR      bind to this address                    "
               "  [any]\n"
            << "  --slot-size=N        bytes per request = the server's slot "
               "size [256]\n"
            << "  --payload-bytes=N    rpc_increment argument bytes            "
               "  [8]\n"
            << "  --function=NAME      RPC function name (hashed, FNV-1a)      "
               "  [rpc_increment]\n"
            << "  --iterations=N       measured requests                       "
               "  [10000]\n"
            << "  --warmup=N           unmeasured requests first               "
               "  [1000]\n"
            << "  --gap-ns=N           idle time after each response           "
               "  [10000]\n"
            << "  --timeout-ms=N       per-request timeout                     "
               "  [1000]\n"
            << "  --cpu=N              pin the thread                          "
               "  [none]\n"
            << "  --priority=N         SCHED_FIFO priority (0: unchanged)      "
               "  [0]\n"
            << "  --hw-timestamps      RTT from daqiri NIC TX completion and "
               "RX timestamps\n"
            << "  --output=FILE        per-request CSV: sequence,rtt_ns\n";
  std::exit(code);
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char *key) -> const char * {
      const size_t n = std::strlen(key);
      return a.compare(0, n, key) == 0 ? a.c_str() + n : nullptr;
    };
    const char *v = nullptr;
    if (a == "--help" || a == "-h")
      usage(argv[0], 0);
    else if ((v = value("--protocol=")))
      o.protocol = v;
    else if ((v = value("--peer-ip=")))
      o.peer_ip = v;
    else if ((v = value("--local-ip=")))
      o.local_ip = v;
    else if ((v = value("--port="))) {
      const auto port = std::stoul(v);
      if (port == 0 || port > UINT16_MAX)
        throw std::runtime_error("--port must be between 1 and 65535");
      o.port = uint16_t(port);
    } else if ((v = value("--slot-size=")))
      o.slot_size = uint32_t(std::stoul(v));
    else if ((v = value("--payload-bytes=")))
      o.payload_bytes = uint32_t(std::stoul(v));
    else if ((v = value("--function=")))
      o.function = v;
    else if ((v = value("--iterations=")))
      o.iterations = std::stoull(v);
    else if ((v = value("--warmup=")))
      o.warmup = std::stoull(v);
    else if ((v = value("--gap-ns=")))
      o.gap_ns = std::stoull(v);
    else if ((v = value("--timeout-ms=")))
      o.timeout_ns = std::stoull(v) * 1000000ULL;
    else if ((v = value("--cpu=")))
      o.cpu = std::stoi(v);
    else if ((v = value("--priority=")))
      o.priority = std::stoi(v);
    else if ((v = value("--output=")))
      o.output = v;
    else if (a == "--hw-timestamps")
      o.hw_timestamps = true;
    else {
      std::cerr << "Unknown option " << a << "\n";
      usage(argv[0], 2);
    }
  }
  if (o.protocol != "udp")
    throw std::runtime_error("--protocol must be udp");
  if (o.peer_ip.empty())
    throw std::runtime_error("--peer-ip is required");
  if (o.slot_size < sizeof(RpcHeader) ||
      o.payload_bytes > o.slot_size - sizeof(RpcHeader))
    throw std::runtime_error(
        "--slot-size must hold the 24-byte RPC header and --payload-bytes");
  return o;
}

uint64_t mono_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000ULL + uint64_t(t.tv_nsec);
}
uint64_t real_ns() {
  timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return uint64_t(t.tv_sec) * 1000000000ULL + uint64_t(t.tv_nsec);
}
[[noreturn]] void fail(const std::string &what) {
  throw std::runtime_error(what + ": " + std::strerror(errno));
}

void check(d::Status status, const char *action) {
  if (status != d::Status::SUCCESS)
    throw std::runtime_error(std::string(action) + " failed: daqiri status " +
                             std::to_string(static_cast<int>(status)));
}

std::string netdev_for(in_addr address) {
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) < 0)
    fail("getifaddrs");
  const std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> addresses(list,
                                                                   freeifaddrs);
  for (auto *entry = addresses.get(); entry; entry = entry->ifa_next) {
    if (entry->ifa_addr && entry->ifa_addr->sa_family == AF_INET &&
        reinterpret_cast<sockaddr_in *>(entry->ifa_addr)->sin_addr.s_addr ==
            address.s_addr)
      return entry->ifa_name;
  }
  throw std::runtime_error("cannot find the interface of the bound address");
}

class Link {
public:
  explicit Link(const Options &options) : options_(options) {}
  ~Link() {
    if (rx_burst_)
      d::free_all_packets_and_burst_rx(rx_burst_);
    forget_tx_timestamp();
    if (initialized_)
      d::shutdown();
    if (endpoint_socket_ >= 0)
      close(endpoint_socket_);
  }

  void prepare() {
    reserve_endpoint();
    socket_transport_ = netdev_ == "lo" || local_addr_ == peer_addr_;
    if (socket_transport_) {
      if (options_.hw_timestamps)
        throw std::runtime_error("--hw-timestamps requires a ConnectX link");
      if (options_.slot_size > 65507)
        throw std::runtime_error(
            "--slot-size exceeds the IPv4 UDP payload limit");
      close(endpoint_socket_);
      endpoint_socket_ = -1;
      initialize(socket_config());
      return;
    }

    std::ifstream mtu_file("/sys/class/net/" + netdev_ + "/mtu");
    uint32_t mtu = 0;
    if (!(mtu_file >> mtu))
      throw std::runtime_error("cannot read the MTU of " + netdev_);
    constexpr uint32_t ip_udp_headers = sizeof(iphdr) + sizeof(udphdr);
    if (mtu <= ip_udp_headers || options_.slot_size > mtu - ip_udp_headers)
      throw std::runtime_error("--slot-size exceeds the UDP payload MTU of " +
                               netdev_);

    const uint32_t frame_size = sizeof(d::UDPIPV4Pkt) + options_.slot_size;
    const uint32_t rx_buffer_size =
        std::max<uint32_t>(2048, (frame_size + 63) / 64 * 64);
    initialize(raw_config(rx_buffer_size));

    std::array<char, ETH_ALEN> mac{};
    check(d::resolve_ipv4_mac(port_id_, options_.peer_ip, mac.data(), 3000),
          "resolve FPGA proxy peer MAC");
    std::array<char, 18> mac_text{};
    std::snprintf(
        mac_text.data(), mac_text.size(), "%02x:%02x:%02x:%02x:%02x:%02x",
        static_cast<unsigned char>(mac[0]), static_cast<unsigned char>(mac[1]),
        static_cast<unsigned char>(mac[2]), static_cast<unsigned char>(mac[3]),
        static_cast<unsigned char>(mac[4]), static_cast<unsigned char>(mac[5]));

    d::RawUdpEndpointConfig endpoint;
    endpoint.name_ = "rpc_peer";
    endpoint.interface_ = interface_name_;
    endpoint.dst_mac_ = mac_text.data();
    endpoint.src_ipv4_ = local_ip_;
    endpoint.dst_ipv4_ = options_.peer_ip;
    endpoint.src_port_ = local_port_;
    endpoint.dst_port_ = options_.port;
    endpoint.mtu_ = frame_size;
    check(d::add_endpoint(endpoint, &endpoint_id_),
          "add FPGA proxy UDP endpoint");
  }

  const std::string &netdev() const { return netdev_; }
  const char *engine() const {
    return socket_transport_ ? "socket" : "ibverbs";
  }

  void send(const uint8_t *bytes, uint32_t length, uint64_t deadline) {
    forget_tx_timestamp();
    while (mono_ns() < deadline) {
      auto *burst = d::create_tx_burst_params();
      if (!burst)
        continue;
      d::set_header(burst, uint16_t(port_id_), 0, 1, 1);
      const auto allocated = d::get_tx_packet_burst(burst);
      if (allocated != d::Status::SUCCESS) {
        d::free_tx_metadata(burst);
        if (allocated == d::Status::NOT_READY ||
            allocated == d::Status::NO_FREE_PACKET_BUFFERS ||
            allocated == d::Status::NO_FREE_BURST_BUFFERS)
          continue;
        check(allocated, "allocate FPGA proxy TX packet");
      }

      std::memcpy(d::get_packet_ptr(burst, 0), bytes, length);
      const auto lengths = d::set_packet_lengths(burst, 0, {int(length)});
      if (lengths != d::Status::SUCCESS) {
        d::free_all_packets_and_burst_tx(burst);
        check(lengths, "set FPGA proxy TX packet length");
      }
      if (options_.hw_timestamps) {
        const auto status = d::request_packet_tx_timestamp(burst, 0, &tx_id_);
        if (status != d::Status::SUCCESS) {
          d::free_all_packets_and_burst_tx(burst);
          check(status, "request FPGA proxy TX timestamp");
        }
      }

      if (socket_transport_) {
        check(d::send_tx_burst(burst), "send FPGA proxy UDP packet");
        return;
      }
      const auto status = d::send_tx_burst(endpoint_id_, 0, burst);
      if (status == d::Status::SUCCESS)
        return;
      forget_tx_timestamp();
      if (status != d::Status::NO_SPACE_AVAILABLE) {
        d::free_all_packets_and_burst_tx(burst);
        check(status, "send FPGA proxy UDP packet");
      }
    }
    throw std::runtime_error(
        "daqiri TX packet allocation or submission timed out");
  }

  uint64_t tx_timestamp(uint64_t deadline) {
    uint64_t timestamp = 0;
    while (tx_id_ && mono_ns() < deadline) {
      const auto status = d::get_packet_tx_timestamp(tx_id_, &timestamp);
      if (status != d::Status::NOT_READY)
        break;
    }
    forget_tx_timestamp();
    return timestamp;
  }

  // A payload pointer remains valid until the next receive call.
  const uint8_t *receive(uint32_t *length, uint64_t deadline, uint64_t *rx_ts) {
    while (mono_ns() < deadline) {
      if (rx_burst_ && rx_next_ == rx_packets_) {
        d::free_all_packets_and_burst_rx(rx_burst_);
        rx_burst_ = nullptr;
      }
      if (!rx_burst_) {
        const auto status = d::get_rx_burst(&rx_burst_, port_id_, 0);
        if (status == d::Status::NOT_READY || status == d::Status::NULL_PTR)
          continue;
        check(status, "poll FPGA proxy RX");
        if (!rx_burst_)
          continue;
        rx_packets_ = d::get_num_packets(rx_burst_);
        rx_next_ = 0;
        continue;
      }
      const int packet = int(rx_next_++);
      const auto *frame =
          static_cast<const uint8_t *>(d::get_packet_ptr(rx_burst_, packet));
      const uint32_t size = d::get_packet_length(rx_burst_, packet);
      if (socket_transport_) {
        *length = size;
        return frame;
      }
      const auto *payload = response_payload(frame, size, length);
      if (!payload)
        continue;
      if (rx_ts) {
        *rx_ts = 0;
        d::get_packet_rx_timestamp(rx_burst_, packet, rx_ts);
      }
      return payload;
    }
    return nullptr;
  }

private:
  void initialize(const std::string &configuration) {
    check(d::daqiri_init_from_yaml_string(configuration),
          "daqiri_init (fpga_proxy)");
    initialized_ = true;
    port_id_ = d::get_port_id(interface_name_);
    if (port_id_ < 0)
      throw std::runtime_error("daqiri FPGA proxy interface not found");
  }

  void reserve_endpoint() {
    // Reserve an ephemeral source port and let Linux select a source IP when
    // --local-ip is omitted. RPC packets use the daqiri queues.
    endpoint_socket_ = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (endpoint_socket_ < 0)
      fail("socket");
    sockaddr_in local{};
    local.sin_family = AF_INET;
    if (!options_.local_ip.empty() &&
        inet_pton(AF_INET, options_.local_ip.c_str(), &local.sin_addr) != 1)
      throw std::runtime_error("invalid --local-ip");
    if (bind(endpoint_socket_, reinterpret_cast<sockaddr *>(&local),
             sizeof(local)) < 0)
      fail("bind");
    sockaddr_in peer{};
    peer.sin_family = AF_INET;
    peer.sin_port = htons(options_.port);
    if (inet_pton(AF_INET, options_.peer_ip.c_str(), &peer.sin_addr) != 1)
      throw std::runtime_error("invalid --peer-ip");
    if (connect(endpoint_socket_, reinterpret_cast<sockaddr *>(&peer),
                sizeof(peer)) < 0)
      fail("connect");
    socklen_t size = sizeof(local);
    if (getsockname(endpoint_socket_, reinterpret_cast<sockaddr *>(&local),
                    &size) < 0)
      fail("getsockname");

    std::array<char, INET_ADDRSTRLEN> text{};
    if (!inet_ntop(AF_INET, &local.sin_addr, text.data(), text.size()))
      fail("inet_ntop");
    local_ip_ = text.data();
    local_addr_ = local.sin_addr.s_addr;
    netdev_ =
        (ntohl(local_addr_) >> 24) == 127 ? "lo" : netdev_for(local.sin_addr);
    peer_addr_ = peer.sin_addr.s_addr;
    local_port_ = ntohs(local.sin_port);
  }

  std::string socket_config() const {
    std::ostringstream yaml;
    yaml << "daqiri:\n  cfg:\n    version: 1\n    stream_type: socket\n"
            "    log_level: warn\n    master_core: -1\n"
            "    memory_regions:\n    - name: proxy_data\n      kind: host\n"
            "      affinity: 0\n      num_bufs: 64\n      buf_size: "
         << options_.slot_size
         << "\n    interfaces:\n    - name: " << interface_name_
         << "\n      address: " << local_ip_
         << "\n      socket_config:\n        mode: client\n";
    if (!options_.local_ip.empty())
      yaml << "        local_addr: \"udp://" << local_ip_ << ":" << local_port_
           << "\"\n";
    yaml << "        remote_addr: \"udp://" << options_.peer_ip << ":"
         << options_.port
         << "\"\n        max_payload_size: " << options_.slot_size
         << "\n      rx:\n        queues:\n        - name: rx\n"
            "          id: 0\n          cpu_core: -1\n          batch_size: 1\n"
            "          memory_regions: [proxy_data]\n"
            "      tx:\n        queues:\n        - name: tx\n"
            "          id: 0\n          cpu_core: -1\n          batch_size: 1\n"
            "          memory_regions: [proxy_data]\n";
    return yaml.str();
  }

  std::string raw_config(uint32_t rx_buffer_size) const {
    const char *timestamps = options_.hw_timestamps ? "true" : "false";
    std::ostringstream yaml;
    yaml
        << "daqiri:\n  cfg:\n    version: 1\n    stream_type: raw\n"
           "    engine: ibverbs\n    log_level: warn\n    master_core: "
        << options_.cpu
        << "\n    memory_regions:\n"
           "    - name: proxy_tx\n      kind: host\n      affinity: 0\n"
           "      num_bufs: 64\n      buf_size: "
        << rx_buffer_size
        << "\n    - name: proxy_rx\n      kind: host\n      affinity: 0\n"
           "      num_bufs: 1024\n      buf_size: "
        << rx_buffer_size
        << "\n    interfaces:\n    - name: " << interface_name_
        << "\n      address: " << netdev_
        << "\n      rx:\n        hardware_timestamps: " << timestamps
        << "\n        flow_isolation: true\n"
           "        queues:\n        - name: rx\n          id: 0\n"
           "          poll_mode: direct\n          memory_regions: [proxy_rx]\n"
           "        flows:\n        - name: replies\n          id: 1\n"
           "          action:\n            type: queue\n            id: 0\n"
           "          match:\n            ipv4_dst: \""
        << local_ip_ << "\"\n            udp_dst: "
        << local_port_
        // With hardware timestamps, use the NIC's real-time clock for both
        // TX completions and RX. No per-packet transmission time is set.
        << "\n      tx:\n        accurate_send: " << timestamps
        << "\n        queues:\n        - name: tx\n          id: 0\n"
           "          poll_mode: direct\n          memory_regions: "
           "[proxy_tx]\n";
    return yaml.str();
  }

  const uint8_t *response_payload(const uint8_t *frame, uint32_t frame_size,
                                  uint32_t *payload_size) const {
    if (!frame || frame_size < sizeof(d::UDPIPV4Pkt))
      return nullptr;
    d::UDPIPV4Pkt headers{};
    std::memcpy(&headers, frame, sizeof(headers));
    if (ntohs(headers.eth.h_proto) != ETH_P_IP || headers.ip.version != 4 ||
        headers.ip.ihl < 5 || headers.ip.protocol != IPPROTO_UDP ||
        (ntohs(headers.ip.frag_off) & 0x3fff) ||
        headers.ip.saddr != peer_addr_ || headers.ip.daddr != local_addr_)
      return nullptr;
    const uint32_t ip_header_size = headers.ip.ihl * 4;
    const uint32_t ip_size = ntohs(headers.ip.tot_len);
    if (ip_size < ip_header_size + sizeof(udphdr) ||
        frame_size < sizeof(ethhdr) + ip_size)
      return nullptr;
    const uint8_t *udp_bytes = frame + sizeof(ethhdr) + ip_header_size;
    udphdr udp{};
    std::memcpy(&udp, udp_bytes, sizeof(udp));
    const uint32_t udp_size = ntohs(udp.len);
    if (ntohs(udp.source) != options_.port || ntohs(udp.dest) != local_port_ ||
        udp_size < sizeof(udphdr) || udp_size > ip_size - ip_header_size)
      return nullptr;
    *payload_size = udp_size - sizeof(udphdr);
    return udp_bytes + sizeof(udphdr);
  }

  void forget_tx_timestamp() {
    if (tx_id_)
      d::release_tx_timestamp(tx_id_);
    tx_id_ = 0;
  }

  static constexpr const char *interface_name_ = "fpga_proxy";
  const Options &options_;
  int endpoint_socket_ = -1;
  int port_id_ = -1;
  bool initialized_ = false, socket_transport_ = false;
  d::EndpointId endpoint_id_ = d::INVALID_ENDPOINT_ID;
  std::string netdev_, local_ip_;
  uint32_t local_addr_ = 0, peer_addr_ = 0;
  uint16_t local_port_ = 0;
  d::TxTimestampId tx_id_ = 0;
  d::BurstParams *rx_burst_ = nullptr;
  int64_t rx_next_ = 0, rx_packets_ = 0;
};

void pin(const Options &o) {
  if (o.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(o.cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
      std::cerr << "WARNING: cannot pin to CPU " << o.cpu << "\n";
  }
  if (o.priority > 0) {
    sched_param p{};
    p.sched_priority = o.priority;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &p) != 0)
      std::cerr << "WARNING: cannot set SCHED_FIFO " << o.priority << "\n";
  }
}

double percentile(const std::vector<uint64_t> &sorted, double q) {
  if (sorted.empty())
    return 0;
  const size_t i = std::min(sorted.size() - 1,
                            size_t(std::ceil(q * double(sorted.size()))) - 1);
  return double(sorted[i]);
}

int run(const Options &o) {
  Link link(o);
  link.prepare();
  // Leave daqiri's socket workers free to run while the proxy polls.
  pin(o);
  const uint32_t function_id = fnv1a(o.function.c_str());
  std::vector<uint8_t> request(o.slot_size, 0);
  std::vector<uint64_t> rtts;
  rtts.reserve(o.iterations);
  std::vector<std::pair<uint64_t, uint64_t>> samples;
  if (!o.output.empty())
    samples.reserve(o.iterations);
  uint64_t errors = 0, timeouts = 0, mismatched = 0;

  std::cout << "FPGA_PROXY transport=daqiri engine=" << link.engine()
            << " protocol=" << o.protocol << " peer=" << o.peer_ip << ":"
            << o.port << " slot_size=" << o.slot_size
            << " payload_bytes=" << o.payload_bytes
            << " function=" << o.function << " timing="
            << (o.hw_timestamps ? "nic(" + link.netdev() + ")"
                                : std::string("host"))
            << std::endl;

  const uint64_t total = o.warmup + o.iterations;
  for (uint64_t seq = 0; seq < total; ++seq) {
    auto *h = reinterpret_cast<RpcHeader *>(request.data());
    h->magic = CUDAQ_RPC_MAGIC_REQUEST;
    h->function_id = function_id;
    h->arg_len = o.payload_bytes;
    h->request_id = uint32_t(seq);
    h->ptp_timestamp = real_ns();
    uint8_t *arg = request.data() + sizeof(RpcHeader);
    for (uint32_t i = 0; i < o.payload_bytes; ++i)
      arg[i] = uint8_t(seq * 7 + i);

    const uint64_t t0 = mono_ns();
    const uint64_t deadline = t0 + o.timeout_ns;
    link.send(request.data(), o.slot_size, deadline);
    uint32_t length = 0;
    uint64_t rx_ts = 0;
    const uint8_t *reply = nullptr;
    for (;;) {
      reply =
          link.receive(&length, deadline, o.hw_timestamps ? &rx_ts : nullptr);
      if (!reply)
        break;
      if (length >= sizeof(RpcResponse) &&
          reinterpret_cast<const RpcResponse *>(reply)->request_id ==
              uint32_t(seq))
        break;
      // Any other request_id: a late response to a timed-out request, or the
      // server answered an older request (e.g. a stale ring slot).  Skipped,
      // but counted and reported.
      if (++mismatched <= 5)
        std::cerr << "response for request "
                  << (length >= sizeof(RpcResponse)
                          ? std::to_string(
                                reinterpret_cast<const RpcResponse *>(reply)
                                    ->request_id)
                          : std::string("?"))
                  << " while waiting for " << seq << "\n";
    }
    const uint64_t t1 = mono_ns();
    if (!reply) {
      ++timeouts;
      if (timeouts <= 5)
        std::cerr << "timeout: request " << seq << "\n";
      continue;
    }
    const auto *r = reinterpret_cast<const RpcResponse *>(reply);
    bool ok = r->magic == CUDAQ_RPC_MAGIC_RESPONSE && r->status == 0 &&
              r->result_len == o.payload_bytes &&
              length >= sizeof(RpcResponse) + o.payload_bytes;
    for (uint32_t i = 0; ok && i < o.payload_bytes; ++i)
      ok = reply[sizeof(RpcResponse) + i] == uint8_t(arg[i] + 1);
    if (!ok) {
      ++errors;
      if (errors <= 5)
        std::cerr << "bad response to request " << seq << "\n";
      continue;
    }
    uint64_t rtt = t1 - t0;
    if (o.hw_timestamps) {
      const uint64_t tx_ts = link.tx_timestamp(mono_ns() + 10000000ULL);
      if (!tx_ts || !rx_ts || rx_ts < tx_ts) {
        ++errors;
        if (errors <= 5)
          std::cerr << "no NIC timestamps for request " << seq << "\n";
        continue;
      }
      rtt = rx_ts - tx_ts;
    }
    if (seq >= o.warmup) {
      rtts.push_back(rtt);
      if (!o.output.empty())
        samples.emplace_back(seq, rtt);
    }
    if (o.gap_ns) {
      const uint64_t until = mono_ns() + o.gap_ns;
      while (mono_ns() < until) {
      }
    }
  }

  if (!o.output.empty()) {
    std::ofstream csv(o.output);
    csv << "sequence,rtt_ns\n";
    for (const auto &[seq, rtt] : samples)
      csv << seq << "," << rtt << "\n";
  }
  std::vector<uint64_t> sorted = rtts;
  std::sort(sorted.begin(), sorted.end());
  double mean = 0, var = 0;
  for (auto v : sorted)
    mean += double(v);
  mean = sorted.empty() ? 0 : mean / double(sorted.size());
  for (auto v : sorted)
    var += (double(v) - mean) * (double(v) - mean);
  const double sd =
      sorted.size() > 1 ? std::sqrt(var / double(sorted.size() - 1)) : 0;
  std::printf(
      "RTT us: min=%.3f median=%.3f mean=%.3f p99=%.3f p99.9=%.3f max=%.3f "
      "stddev=%.3f samples=%zu\n",
      sorted.empty() ? 0 : double(sorted.front()) / 1e3,
      percentile(sorted, 0.5) / 1e3, mean / 1e3, percentile(sorted, 0.99) / 1e3,
      percentile(sorted, 0.999) / 1e3,
      sorted.empty() ? 0 : double(sorted.back()) / 1e3, sd / 1e3,
      sorted.size());
  std::printf("COMPLETE ok=%zu bad_responses=%llu timeouts=%llu "
              "mismatched_responses=%llu\n",
              sorted.size(), static_cast<unsigned long long>(errors),
              static_cast<unsigned long long>(timeouts),
              static_cast<unsigned long long>(mismatched));
  return (errors || timeouts || mismatched || sorted.size() != o.iterations)
             ? 1
             : 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    return run(parse(argc, argv));
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 2;
  }
}
