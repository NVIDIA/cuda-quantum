/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file test_mgpu_scenarios.cpp
/// @brief Multi-GPU validation scenarios (cudaq-spec F-6-VAL-1 to VAL-4 and
///        F-6-AC-4) over gpu_roce, in the shape of the two-process tests.
///
/// A test is (1) start-up orchestration: one lane per GPU it uses
/// (mgpu_lane.h: a test server with one gpu_roce bridge on that GPU and a
/// cpu_roce caller on the RoCE port next to it, through a `ServiceLink`);
/// (2) RPC messages posted and taken through each lane's `RingClient`; and
/// (3) the `mgpu` handler (mgpu_handlers.cu), served by the test server.
/// Nothing else moves data: no peer access, NVSHMEM, NCCL or UDP.
///
/// The test process plays every source.  Sources are open-loop: request r of
/// every source is due at start + r * interval, whether or not earlier ones
/// were answered; a request that cannot leave on time (its source already has
/// `window` requests in flight) leaves as soon as it can and is counted late,
/// and its latency still runs from when it was due.  The test process also
/// carries the coupled scenarios' data from one GPU to the other
/// (mgpu_protocol.h), because no API lets a GPU send to another GPU's bridge.
///
/// Checks, per source: every request gets exactly one correct answer from
/// each GPU it involves, from the expected GPU (UUID from nvidia-smi, not from
/// the server), with the expected bytes; a missing, second or out-of-place
/// answer fails, as does any frame on any lane in the quiet window after the
/// last expected answer (a trailing duplicate).  With a rate: the completion
/// rate is at least 95% of the offered one, at most 5% of requests left late,
/// and the median latency of the last tenth of the timed requests is at
/// most 1.5 times that of the first tenth plus 20 us.  Each server's processed
/// count must equal the answers with status 0 it sent.
///
/// Configuration, from the environment:
///   CUDAQ_REALTIME_MGPU_ROCE         "DEV:IP,DEV:IP,..." the RoCE port of
///                                    GPU 0, 1, ... (required; else skip)
///   CUDAQ_REALTIME_MGPU_INTERVAL_NS  request interval per source [50000]
///   CUDAQ_REALTIME_MGPU_REQUESTS     timed requests per source [2000]
///   CUDAQ_REALTIME_MGPU_WARMUP       untimed requests first [500]
///   CUDAQ_REALTIME_MGPU_DATA         data bytes per request [64]
///   CUDAQ_REALTIME_MGPU_WINDOW       requests in flight per source [32]
///   CUDAQ_REALTIME_MGPU_QUIET_MS     quiet window after the last answer [50]
/// A machine without the ports or GPUs a case needs skips it, or fails it
/// when CUDAQ_REALTIME_REQUIRE_ROCE=1.
///
/// One line per case on stdout, for the job logs:
///   MGPU_RESULT case=... interval_ns=... sources=N lanes=N requests=N
///     correct=N missing=N lost=N duplicates=N trailing=N wrong_gpu=N
///     payload_errors=N status_errors=N late=N p50_ns=... p99_ns=...
///     min_ns=... max_ns=... offered_hz=... rate_hz=... keeps_up=yes|no|na
///     timed_out=0|1 result=PASS|FAIL
/// The Val suite runs the servers in the 3-kernel shape; the Unified suite
/// runs one scenario of each kind in the unified shape.

#include "mgpu_lane.h"
#include "mgpu_protocol.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/testing/rpc_frame.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef MGPU_TEST_SERVER_PATH
#error "MGPU_TEST_SERVER_PATH must be defined (path to mgpu-test-server)"
#endif

using cudaq::realtime::fnv1a_hash;
using cudaq::realtime::RPC_MAGIC_REQUEST;
using cudaq::realtime::RPC_MAGIC_RESPONSE;
using cudaq::realtime::RPCResponse;
using cudaq::realtime::testing::read_response;
using cudaq::realtime::testing::RequestFields;
using cudaq::realtime::testing::response_result;

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::uint32_t kFunctionId = fnv1a_hash(mgpu::kFunctionName);

std::uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
}

unsigned long env_number(const char *name, unsigned long fallback) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::strtoul(v, nullptr, 0) : fallback;
}

bool roce_required() {
  const char *v = std::getenv("CUDAQ_REALTIME_REQUIRE_ROCE");
  return CUDAQ_REALTIME_REQUIRE_ROCE_TESTS || (v && std::string(v) == "1");
}

// GPU UUIDs in nvidia-smi index order: the expected identities, taken
// independently of the servers.
std::vector<std::string> gpu_uuids() {
  std::vector<std::string> out;
  FILE *p = ::popen("nvidia-smi --query-gpu=uuid --format=csv,noheader", "r");
  if (!p)
    return out;
  char line[256];
  while (std::fgets(line, sizeof(line), p)) {
    std::string s(line);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' '))
      s.pop_back();
    if (s.rfind("GPU-", 0) == 0)
      out.push_back(s);
  }
  ::pclose(p);
  return out;
}

std::vector<mgpu::RoceEndpoint> roce_ports() {
  std::vector<mgpu::RoceEndpoint> out;
  const char *v = std::getenv("CUDAQ_REALTIME_MGPU_ROCE");
  if (!v)
    return out;
  std::stringstream ss(v);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const auto colon = item.find(':');
    if (colon == std::string::npos)
      return {};
    out.push_back({item.substr(0, colon), item.substr(colon + 1)});
  }
  return out;
}

// "GPU-xxxxxxxx-xxxx-..." as the 16 raw bytes an MgpuResult carries.
std::string uuid_hex(const std::uint8_t *raw) {
  static const char *digits = "0123456789abcdef";
  std::string s = "GPU-";
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10)
      s += '-';
    s += digits[raw[i] >> 4];
    s += digits[raw[i] & 15];
  }
  return s;
}

// Request data: a different byte for every (source, request, part, byte).
std::uint8_t pattern(unsigned source, std::uint32_t seq, unsigned part,
                     unsigned i) {
  return static_cast<std::uint8_t>(seq * 131u + source * 37u + part * 101u +
                                   i * 7u + 3u);
}

// One lane's request id: the source in the top byte, its sequence below.
std::uint32_t make_id(unsigned source, std::uint32_t seq) {
  return (static_cast<std::uint32_t>(source) << 24) | (seq & 0xffffffu);
}

//===----------------------------------------------------------------------===//
// Lanes
//===----------------------------------------------------------------------===//

/// The machine a case runs on.
struct Machine {
  std::vector<std::string> uuids;
  std::vector<mgpu::RoceEndpoint> ports;
};

/// Skip (or fail) unless GPUs 0 .. max_gpu exist with a RoCE port each.
#define MGPU_REQUIRE(machine, max_gpu)                                         \
  do {                                                                         \
    std::string why_;                                                          \
    if ((machine).ports.empty())                                               \
      why_ = "CUDAQ_REALTIME_MGPU_ROCE names no RoCE ports";                   \
    else if ((machine).uuids.size() <= std::size_t(max_gpu))                   \
      why_ = "needs GPU " + std::to_string(max_gpu) + "; nvidia-smi lists " +  \
             std::to_string((machine).uuids.size());                           \
    else if ((machine).ports.size() <= std::size_t(max_gpu))                   \
      why_ = "CUDAQ_REALTIME_MGPU_ROCE names no port for GPU " +               \
             std::to_string(max_gpu);                                          \
    if (!why_.empty()) {                                                       \
      if (roce_required())                                                     \
        FAIL() << why_;                                                        \
      GTEST_SKIP() << why_;                                                    \
    }                                                                          \
  } while (0)

/// The lanes of one case: one per GPU, in the order first used.
class Lanes {
public:
  explicit Lanes(const Machine &machine,
                 cudaq_kernel_type_t shape = CUDAQ_KERNEL_REGULAR)
      : machine_(machine), shape_(shape) {}
  ~Lanes() { stop(); }

  /// The lane of `gpu`, brought up on first use.
  mgpu::Lane *get(int gpu, std::string &error) {
    for (auto &lane : lanes_)
      if (lane.gpu == gpu)
        return &lane;
    mgpu::Lane &lane = lanes_.emplace_back();
    lane.gpu = gpu;
    lane.uuid = machine_.uuids[gpu];
    if (!mgpu::bring_up_lane(lane, MGPU_TEST_SERVER_PATH, machine_.ports[gpu],
                             shape_, error)) {
      error = "lane on GPU " + std::to_string(gpu) + ": " + error;
      return nullptr;
    }
    return &lane;
  }

  std::deque<mgpu::Lane> &all() { return lanes_; }

  /// Stop every server in parallel and return each one's processed count.
  std::vector<std::optional<unsigned long long>> stop_and_read() {
    std::vector<std::optional<unsigned long long>> counts(lanes_.size());
    std::vector<std::thread> threads;
    std::size_t i = 0;
    for (auto &lane : lanes_) {
      threads.emplace_back([&lane, &counts, i] {
        counts[i] = lane.link.stop_and_read_processed();
      });
      ++i;
    }
    for (auto &t : threads)
      t.join();
    stopped_ = true;
    return counts;
  }

  void stop() {
    if (stopped_)
      return;
    std::vector<std::thread> threads;
    for (auto &lane : lanes_)
      threads.emplace_back([&lane] { lane.link.stop(); });
    for (auto &t : threads)
      t.join();
    stopped_ = true;
  }

private:
  const Machine &machine_;
  cudaq_kernel_type_t shape_;
  // ServiceLink is not movable.
  std::deque<mgpu::Lane> lanes_;
  bool stopped_ = false;
};

/// Frame and post one `mgpu` request.
bool post(mgpu::Lane &lane, std::uint32_t id, const mgpu::MgpuArgs &args,
          const std::uint8_t *data) {
  std::string bytes(sizeof(args) + args.len, '\0');
  std::memcpy(bytes.data(), &args, sizeof(args));
  if (args.len)
    std::memcpy(bytes.data() + sizeof(args), data, args.len);
  return lane.link.ring().post(
      RequestFields{RPC_MAGIC_REQUEST, kFunctionId, id}, bytes);
}

//===----------------------------------------------------------------------===//
// Scenarios under load
//===----------------------------------------------------------------------===//

enum class Kind { Increment, Pool, Exchange, Fanin };

/// A scenario as an assignment of sources to GPUs, as the earlier
/// assignment files had it.
struct Scenario {
  const char *name;
  Kind kind;
  /// Per source: its GPU (Increment, Fanin), its pool (Pool), or its pair
  /// (Exchange).
  std::vector<std::vector<int>> sources;
  /// Fanin: the combining GPU, which receives no source requests.
  int combiner = -1;
  /// The servers' dispatch shape: 3-kernel ring, or unified.
  cudaq_kernel_type_t shape = CUDAQ_KERNEL_REGULAR;
};

void PrintTo(const Scenario &s, std::ostream *os) { *os << s.name; }

struct Config {
  std::uint64_t interval_ns;
  std::uint32_t requests, warmup, data, window;
  std::uint32_t quiet_ms;
  static Config from_env() {
    Config c;
    c.interval_ns = env_number("CUDAQ_REALTIME_MGPU_INTERVAL_NS", 50000);
    c.requests = env_number("CUDAQ_REALTIME_MGPU_REQUESTS", 2000);
    c.warmup = env_number("CUDAQ_REALTIME_MGPU_WARMUP", 500);
    c.data = std::min<unsigned long>(env_number("CUDAQ_REALTIME_MGPU_DATA", 64),
                                     mgpu::kMaxData);
    c.window = std::min<unsigned long>(
        env_number("CUDAQ_REALTIME_MGPU_WINDOW", 32), mgpu::kMailboxDepth / 2);
    c.quiet_ms = env_number("CUDAQ_REALTIME_MGPU_QUIET_MS", 50);
    return c;
  }
};

/// What a posted request is, so its answer can be checked.
struct Posted {
  std::uint32_t id;
  std::uint32_t op;
  unsigned source;
  std::uint32_t seq;
  unsigned part; // which of the request's halves or senders
};

struct SourceStats {
  std::uint64_t correct = 0, missing = 0, lost = 0, duplicates = 0,
                trailing = 0, wrong_gpu = 0, payload_errors = 0,
                status_errors = 0, late = 0;
};

/// A case's outcome, apart from the checks on it, so that a negative test
/// can require a failure.
struct Verdict {
  SourceStats sum;
  bool correct = false, rate_ok = false, timed = false, pass = false;
};

class LoadRun {
public:
  LoadRun(const Scenario &s, const Config &c, Lanes &lanes)
      : s_(s), c_(c), lanes_(lanes) {}

  /// Bring the lanes up.  Returns false, with `error` set, on failure.
  bool bring_up(std::string &error) {
    for (const auto &gpus : s_.sources)
      for (int g : gpus)
        if (!lanes_.get(g, error))
          return false;
    if (s_.combiner >= 0 && !(combiner_ = lanes_.get(s_.combiner, error)))
      return false;
    return true;
  }

  /// Run the sources, then watch every lane for `quiet_ms` more: a frame in
  /// that window (a late duplicate, or an answer already given up on) fails
  /// the case.  `inject_trailing_duplicate` re-posts the last request of
  /// source 0 once everything was answered, 10 ms before the window closes
  /// in on it, which a correct check must catch.
  void execute(bool inject_trailing_duplicate = false);
  /// Print the MGPU_RESULT line and return the outcome.
  Verdict verdict();
  /// The gtest checks: the outcome, and each server's processed count
  /// against the answers with status 0 it sent (`extra` more where a test
  /// injected requests).
  void check(const Verdict &v, std::uint64_t extra = 0);

private:
  struct LaneState {
    mgpu::Lane *lane;
    std::deque<Posted> posted;
    // Posts waiting for room in the ring (the test's relay).
    std::deque<std::pair<Posted, std::vector<std::uint8_t>>> queued;
    std::uint64_t ok_answers = 0;
  };

  unsigned total() const { return c_.warmup + c_.requests; }
  unsigned parts_of(unsigned source) const {
    switch (s_.kind) {
    case Kind::Exchange:
      return 2;
    case Kind::Fanin:
      return source == 0 ? 2 : 1;
    default:
      return 1;
    }
  }
  LaneState &state_of(int gpu) {
    for (auto &ls : states_)
      if (ls.lane->gpu == gpu)
        return ls;
    std::string unused;
    states_.push_back(LaneState{lanes_.get(gpu, unused), {}, {}, 0});
    return states_.back();
  }
  bool room(LaneState &ls) const {
    return ls.posted.size() + 1 < ls.lane->link.ring().num_slots();
  }
  void send(LaneState &ls, const Posted &p, const std::uint8_t *data,
            std::uint32_t len, std::uint32_t aux = 0, std::uint32_t count = 0) {
    mgpu::MgpuArgs args{p.op, p.source, aux, count, len, 0};
    if (room(ls) && ls.queued.empty() && post(*ls.lane, p.id, args, data)) {
      ls.posted.push_back(p);
      return;
    }
    // Encode aux/count into the queued copy through the args prefix.
    std::vector<std::uint8_t> bytes(sizeof(args) + len);
    std::memcpy(bytes.data(), &args, sizeof(args));
    if (len)
      std::memcpy(bytes.data() + sizeof(args), data, len);
    ls.queued.emplace_back(p, std::move(bytes));
  }
  void flush(LaneState &ls) {
    while (!ls.queued.empty() && room(ls)) {
      auto &[p, bytes] = ls.queued.front();
      mgpu::MgpuArgs args;
      std::memcpy(&args, bytes.data(), sizeof(args));
      if (!post(*ls.lane, p.id, args, bytes.data() + sizeof(args)))
        break;
      ls.posted.push_back(p);
      ls.queued.pop_front();
    }
  }
  bool try_send_request(unsigned source, std::uint32_t seq);
  void take(LaneState &ls);
  void part_done(unsigned source, std::uint32_t seq, std::uint64_t at);
  std::vector<std::uint8_t> data(unsigned source, std::uint32_t seq,
                                 unsigned part) const {
    std::vector<std::uint8_t> d(c_.data);
    for (unsigned i = 0; i < c_.data; ++i)
      d[i] = pattern(source, seq, part, i);
    return d;
  }

  const Scenario &s_;
  const Config &c_;
  Lanes &lanes_;
  mgpu::Lane *combiner_ = nullptr;
  std::deque<LaneState> states_;
  std::vector<SourceStats> stats_;
  // Per source and request: when due, when every part was right, parts right.
  std::vector<std::vector<std::uint64_t>> due_, done_;
  std::vector<std::vector<std::uint8_t>> parts_ok_, parts_seen_;
  std::vector<std::uint32_t> next_, in_flight_;
  std::uint64_t start_ = 0;
  bool timed_out_ = false, quiet_ = false;
  // Fan-in: which sequences the combiner has summed, and the lowest not yet
  // summed; no sender starts a sequence `window` or more past it, so no two
  // live sequences share a combiner mailbox entry (window < kMailboxDepth).
  std::vector<std::uint8_t> summed_;
  std::uint32_t summed_low_ = 0;
  std::optional<Posted> last_increment_;
};

bool LoadRun::try_send_request(unsigned source, std::uint32_t seq) {
  const auto &gpus = s_.sources[source];
  const std::uint32_t id = make_id(source, seq);
  if (s_.kind == Kind::Fanin && seq >= summed_low_ + c_.window)
    return false;
  switch (s_.kind) {
  case Kind::Increment:
  case Kind::Fanin: {
    LaneState &ls = state_of(gpus[0]);
    if (!room(ls))
      return false;
    const auto d = data(source, seq, 0);
    send(ls, {id, mgpu::kIncrement, source, seq, 0}, d.data(), c_.data);
    if (source == 0)
      last_increment_ = Posted{id, mgpu::kIncrement, source, seq, 0};
    return true;
  }
  case Kind::Pool: {
    LaneState &ls = state_of(gpus[(seq + source) % gpus.size()]);
    if (!room(ls))
      return false;
    const auto d = data(source, seq, 0);
    send(ls, {id, mgpu::kIncrement, source, seq, 0}, d.data(), c_.data);
    return true;
  }
  case Kind::Exchange: {
    LaneState &a = state_of(gpus[0]), &b = state_of(gpus[1]);
    // Two slots on each: the half now, the peer's half later.
    if (a.posted.size() + 3 >= a.lane->link.ring().num_slots() ||
        b.posted.size() + 3 >= b.lane->link.ring().num_slots())
      return false;
    for (unsigned part = 0; part < 2; ++part) {
      const auto d = data(source, seq, part);
      send(part == 0 ? a : b, {id, mgpu::kExchangeHalf, source, seq, part},
           d.data(), c_.data);
    }
    return true;
  }
  }
  return false;
}

void LoadRun::part_done(unsigned source, std::uint32_t seq, std::uint64_t at) {
  if (++parts_ok_[source][seq] == parts_of(source)) {
    done_[source][seq] = at;
    --in_flight_[source];
  }
}

void LoadRun::take(LaneState &ls) {
  mgpu::Lane &lane = *ls.lane;
  while (lane.response_ready()) {
    const std::uint64_t at = now_ns();
    const std::uint8_t *slot =
        lane.link.ring().wait_response(std::chrono::milliseconds(1));
    if (!slot)
      break;
    const RPCResponse r = read_response(slot);
    // The lane's ring is FIFO: the answer belongs to the oldest request with
    // its id.  Older requests passed over were never answered.
    auto it =
        std::find_if(ls.posted.begin(), ls.posted.end(),
                     [&](const Posted &p) { return p.id == r.request_id; });
    if (r.magic != RPC_MAGIC_RESPONSE || it == ls.posted.end()) {
      const unsigned src =
          (r.request_id >> 24) < stats_.size() ? (r.request_id >> 24) : 0;
      ++(quiet_ ? stats_[src].trailing : stats_[src].duplicates);
      lane.link.ring().release_response();
      continue;
    }
    for (auto lost = ls.posted.begin(); lost != it; ++lost)
      ++stats_[lost->source].lost;
    const Posted p = *it;
    ls.posted.erase(ls.posted.begin(), it + 1);
    SourceStats &st = stats_[p.source];
    if (r.status != 0) {
      ++st.status_errors;
      lane.link.ring().release_response();
      continue;
    }
    ++ls.ok_answers;
    mgpu::MgpuResult res;
    std::memcpy(&res, response_result(slot), sizeof(res));
    const std::uint8_t *out = response_result(slot) + sizeof(res);
    if (res.magic != mgpu::kIdentityMagic || uuid_hex(res.uuid) != lane.uuid) {
      ++st.wrong_gpu;
      lane.link.ring().release_response();
      continue;
    }
    // The bytes this answer must hold, and what it leads to.
    std::vector<std::uint8_t> want(c_.data);
    std::uint32_t want_kind = mgpu::kFinal;
    bool counts_as_part = true;
    switch (p.op) {
    case mgpu::kIncrement:
      for (unsigned i = 0; i < c_.data; ++i)
        want[i] = pattern(p.source, p.seq, 0, i) + 1;
      break;
    case mgpu::kExchangeHalf:
      want_kind = mgpu::kPartial;
      counts_as_part = false;
      for (unsigned i = 0; i < c_.data; ++i)
        want[i] = pattern(p.source, p.seq, p.part, i) + 1;
      break;
    case mgpu::kExchangePeer:
      for (unsigned i = 0; i < c_.data; ++i)
        want[i] = pattern(p.source, p.seq, 0, i) + 1 +
                  pattern(p.source, p.seq, 1, i) + 1;
      break;
    case mgpu::kFaninPush:
      // Only the last sender's push is answered with the sum.
      if (res.kind == mgpu::kAck) {
        want_kind = mgpu::kAck;
        counts_as_part = false;
        want.clear();
      } else {
        for (unsigned i = 0; i < c_.data; ++i) {
          unsigned sum = 0;
          for (unsigned s = 0; s < s_.sources.size(); ++s)
            sum += static_cast<std::uint8_t>(pattern(s, p.seq, 0, i) + 1);
          want[i] = static_cast<std::uint8_t>(sum);
        }
      }
      break;
    }
    const bool ok = res.kind == want_kind && res.len == want.size() &&
                    r.result_len == sizeof(res) + want.size() &&
                    std::equal(want.begin(), want.end(), out);
    if (!ok) {
      ++st.payload_errors;
      lane.link.ring().release_response();
      continue;
    }
    // Hand the coupled scenarios' data to the next GPU.
    if (p.op == mgpu::kExchangeHalf) {
      const int peer = s_.sources[p.source][1 - p.part];
      send(state_of(peer),
           {p.id, mgpu::kExchangePeer, p.source, p.seq, 1 - p.part}, out,
           c_.data);
    } else if (s_.kind == Kind::Fanin && p.op == mgpu::kIncrement) {
      LaneState &comb = state_of(s_.combiner);
      send(comb, {make_id(0, p.seq), mgpu::kFaninPush, 0, p.seq, p.source}, out,
           c_.data, p.source, static_cast<std::uint32_t>(s_.sources.size()));
    }
    lane.link.ring().release_response();
    if (!counts_as_part)
      continue;
    // A sender's sum belongs to source 0; every other answer to its own.
    const unsigned owner = p.op == mgpu::kFaninPush ? 0 : p.source;
    const unsigned part = p.op == mgpu::kFaninPush ? 1 : p.part;
    auto &seen = parts_seen_[owner][p.seq];
    if (seen & (1u << part)) {
      ++stats_[owner].duplicates;
      continue;
    }
    seen |= 1u << part;
    ++stats_[owner].correct;
    part_done(owner, p.seq, at);
    if (p.op == mgpu::kFaninPush) {
      summed_[p.seq] = 1;
      while (summed_low_ < total() && summed_[summed_low_])
        ++summed_low_;
    }
  }
}

void LoadRun::execute(bool inject_trailing_duplicate) {
  const unsigned n = s_.sources.size();
  summed_.assign(total(), 0);
  summed_low_ = 0;
  stats_.assign(n, {});
  due_.assign(n, std::vector<std::uint64_t>(total(), 0));
  done_.assign(n, std::vector<std::uint64_t>(total(), 0));
  parts_ok_.assign(n, std::vector<std::uint8_t>(total(), 0));
  parts_seen_.assign(n, std::vector<std::uint8_t>(total(), 0));
  next_.assign(n, 0);
  in_flight_.assign(n, 0);
  for (auto &lane : lanes_.all())
    state_of(lane.gpu);

  start_ = now_ns() + 10'000'000;
  std::uint64_t last_progress = now_ns();
  for (;;) {
    const std::uint64_t t = now_ns();
    bool all_sent = true;
    for (unsigned s = 0; s < n; ++s) {
      while (next_[s] < total()) {
        const std::uint32_t seq = next_[s];
        const std::uint64_t due = start_ + seq * c_.interval_ns;
        if (due > t || in_flight_[s] >= c_.window || !try_send_request(s, seq))
          break;
        due_[s][seq] = due;
        if (t > due + c_.interval_ns)
          ++stats_[s].late;
        ++in_flight_[s];
        ++next_[s];
        last_progress = t;
      }
      all_sent &= next_[s] == total();
    }
    bool idle = all_sent;
    for (auto &ls : states_) {
      flush(ls);
      const std::size_t before = ls.posted.size();
      take(ls);
      if (ls.posted.size() != before)
        last_progress = now_ns();
      idle &= ls.posted.empty() && ls.queued.empty();
    }
    if (idle)
      break;
    if (now_ns() - last_progress > 5'000'000'000ull) {
      timed_out_ = true;
      break;
    }
  }
  // Nothing more is due on any lane; anything that still arrives is extra.
  quiet_ = true;
  const std::uint64_t quiet_start = now_ns();
  bool injected = false;
  while (now_ns() - quiet_start < std::uint64_t(c_.quiet_ms) * 1'000'000) {
    if (inject_trailing_duplicate && !injected && last_increment_ &&
        now_ns() - quiet_start >= 10'000'000) {
      const Posted &p = *last_increment_;
      const auto d = data(p.source, p.seq, 0);
      const mgpu::MgpuArgs args{p.op, p.source, 0, 0, c_.data, 0};
      post(*state_of(s_.sources[0][0]).lane, p.id, args, d.data());
      injected = true;
    }
    for (auto &ls : states_)
      take(ls);
  }
  // Answers each source should have had and did not get right.
  for (unsigned s = 0; s < n; ++s)
    stats_[s].missing =
        std::uint64_t(total()) * parts_of(s) - stats_[s].correct;
}

Verdict LoadRun::verdict() {
  const unsigned n = s_.sources.size();
  SourceStats sum;
  std::vector<std::uint64_t> latency, first, last;
  bool rate_ok = true, correct = !timed_out_;
  double rate_min = 0;
  for (unsigned s = 0; s < n; ++s) {
    const SourceStats &st = stats_[s];
    sum.correct += st.correct;
    sum.missing += st.missing;
    sum.lost += st.lost;
    sum.duplicates += st.duplicates;
    sum.trailing += st.trailing;
    sum.wrong_gpu += st.wrong_gpu;
    sum.payload_errors += st.payload_errors;
    sum.status_errors += st.status_errors;
    sum.late += st.late;
    const std::uint64_t expected = std::uint64_t(total()) * parts_of(s);
    correct &= st.correct == expected && st.missing == 0 && st.lost == 0 &&
               st.duplicates == 0 && st.trailing == 0 && st.wrong_gpu == 0 &&
               st.payload_errors == 0 && st.status_errors == 0;
    // Timed requests in request order.
    std::vector<std::uint64_t> lat;
    std::uint64_t first_done = 0, last_done = 0;
    for (std::uint32_t seq = c_.warmup; seq < total(); ++seq)
      if (done_[s][seq]) {
        lat.push_back(done_[s][seq] - due_[s][seq]);
        if (!first_done)
          first_done = done_[s][seq];
        last_done = done_[s][seq];
      }
    latency.insert(latency.end(), lat.begin(), lat.end());
    if (c_.interval_ns && lat.size() >= 10) {
      const double offered = 1e9 / c_.interval_ns;
      const double rate =
          last_done > first_done
              ? 1e9 * (lat.size() - 1) / double(last_done - first_done)
              : 0.0;
      const std::size_t tenth = lat.size() / 10;
      auto median = [](std::vector<std::uint64_t> v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
      };
      const std::uint64_t p_first = median({lat.begin(), lat.begin() + tenth});
      const std::uint64_t p_last = median({lat.end() - tenth, lat.end()});
      const bool ok = rate >= 0.95 * offered && st.late <= 0.05 * total() &&
                      p_last <= 1.5 * p_first + 20000;
      rate_ok &= ok;
      rate_min = s == 0 ? rate : std::min(rate_min, rate);
    }
  }
  std::sort(latency.begin(), latency.end());
  auto pct = [&](double q) {
    return latency.empty() ? 0 : latency[std::size_t(q * (latency.size() - 1))];
  };
  const bool timed = c_.interval_ns != 0;
  const bool pass = correct && (!timed || rate_ok);
  std::printf(
      "MGPU_RESULT case=%s interval_ns=%llu sources=%u lanes=%zu "
      "requests=%u correct=%llu missing=%llu lost=%llu duplicates=%llu "
      "trailing=%llu wrong_gpu=%llu payload_errors=%llu status_errors=%llu "
      "late=%llu p50_ns=%llu p99_ns=%llu min_ns=%llu max_ns=%llu "
      "offered_hz=%.0f rate_hz=%.0f keeps_up=%s timed_out=%d "
      "result=%s\n",
      s_.name, (unsigned long long)c_.interval_ns, n, states_.size(), total(),
      (unsigned long long)sum.correct, (unsigned long long)sum.missing,
      (unsigned long long)sum.lost, (unsigned long long)sum.duplicates,
      (unsigned long long)sum.trailing, (unsigned long long)sum.wrong_gpu,
      (unsigned long long)sum.payload_errors,
      (unsigned long long)sum.status_errors, (unsigned long long)sum.late,
      (unsigned long long)pct(0.5), (unsigned long long)pct(0.99),
      (unsigned long long)pct(0.0), (unsigned long long)pct(1.0),
      timed ? 1e9 / c_.interval_ns : 0.0, rate_min,
      timed ? (rate_ok ? "yes" : "no") : "na", timed_out_ ? 1 : 0,
      pass ? "PASS" : "FAIL");
  std::fflush(stdout);
  Verdict v;
  v.sum = sum;
  v.correct = correct;
  v.rate_ok = rate_ok;
  v.timed = timed;
  v.pass = pass;
  return v;
}

void LoadRun::check(const Verdict &v, std::uint64_t extra) {
  EXPECT_TRUE(v.correct)
      << "delivery or payload check failed (see MGPU_RESULT)";
  if (v.timed) {
    EXPECT_TRUE(v.rate_ok) << "did not keep up with the offered rate";
  }
  // Each server counts the requests it answered with status 0.  Frames
  // after the quiet window began are not in ok_answers.
  std::uint64_t ok_total = 0, count_total = 0;
  std::vector<std::uint64_t> ok_answers;
  for (auto &ls : states_)
    ok_answers.push_back(ls.ok_answers);
  const auto counts = lanes_.stop_and_read();
  for (std::size_t i = 0; i < counts.size(); ++i) {
    ASSERT_TRUE(counts[i].has_value())
        << "no processed count from the server on GPU " << lanes_.all()[i].gpu;
    ok_total += ok_answers[i];
    count_total += *counts[i];
    if (!extra) {
      EXPECT_EQ(ok_answers[i], *counts[i])
          << "server on GPU " << lanes_.all()[i].gpu;
    }
  }
  if (extra) {
    EXPECT_EQ(ok_total + extra, count_total);
  }
}

class MgpuScenario : public ::testing::TestWithParam<Scenario> {
protected:
  void SetUp() override {
    machine.uuids = gpu_uuids();
    machine.ports = roce_ports();
  }
  Machine machine;
};

TEST_P(MgpuScenario, KeepsUpExactlyOnceOnTheAssignedGpu) {
  const Scenario &s = GetParam();
  int max_gpu = s.combiner;
  for (const auto &gpus : s.sources)
    for (int g : gpus)
      max_gpu = std::max(max_gpu, g);
  MGPU_REQUIRE(machine, max_gpu);
  ASSERT_LE(s.sources.size(), mgpu::kMaxStreams);

  Lanes lanes(machine, s.shape);
  const Config config = Config::from_env();
  LoadRun run(s, config, lanes);
  std::string error;
  ASSERT_TRUE(run.bring_up(error)) << error;
  run.execute();
  run.check(run.verdict());
}

// The same scenarios with the servers in the unified dispatch shape (one
// kernel does RX, dispatch and TX), the handler linked at run time.
class MgpuScenarioUnified : public MgpuScenario {};

TEST_P(MgpuScenarioUnified, KeepsUpExactlyOnceOnTheAssignedGpu) {
  Scenario s = GetParam();
  s.shape = CUDAQ_KERNEL_UNIFIED;
  int max_gpu = s.combiner;
  for (const auto &gpus : s.sources)
    for (int g : gpus)
      max_gpu = std::max(max_gpu, g);
  MGPU_REQUIRE(machine, max_gpu);
  Lanes lanes(machine, s.shape);
  const Config config = Config::from_env();
  LoadRun run(s, config, lanes);
  std::string error;
  ASSERT_TRUE(run.bring_up(error)) << error;
  run.execute();
  run.check(run.verdict());
}

class MgpuCheck : public ::testing::Test {
protected:
  void SetUp() override {
    machine.uuids = gpu_uuids();
    machine.ports = roce_ports();
  }
  Machine machine;
};

// The exactly-once check must catch a duplicate that arrives after the last
// expected answer: one request is answered twice, 10 ms after the run.
TEST_F(MgpuCheck, DelayedTrailingDuplicateFailsTheCase) {
  MGPU_REQUIRE(machine, 1);
  const Scenario s{"trailing_duplicate", Kind::Increment, {{0}, {1}}};
  Lanes lanes(machine);
  Config config = Config::from_env();
  config.requests = 200;
  config.warmup = 0;
  LoadRun run(s, config, lanes);
  std::string error;
  ASSERT_TRUE(run.bring_up(error)) << error;
  run.execute(/*inject_trailing_duplicate=*/true);
  const Verdict v = run.verdict();
  EXPECT_FALSE(v.correct) << "a trailing duplicate went unnoticed";
  EXPECT_EQ(1u, v.sum.trailing);
  EXPECT_EQ(0u, v.sum.duplicates + v.sum.missing + v.sum.lost +
                    v.sum.wrong_gpu + v.sum.payload_errors +
                    v.sum.status_errors);
  EXPECT_EQ(400u, v.sum.correct);
  run.check({v.sum, true, v.rate_ok, v.timed, v.pass}, /*extra=*/1);
  std::printf("MGPU_RESULT case=trailing_duplicate_detected trailing=%llu "
              "result=%s\n",
              (unsigned long long)v.sum.trailing,
              HasFailure() ? "FAIL" : "PASS");
}

// The assignments of the earlier val*.assign files.  The `_moved` cases are
// the relocation check (F-6-AC-3): the same sources on other GPUs, by the
// assignment alone.
INSTANTIATE_TEST_SUITE_P(
    Val, MgpuScenario,
    ::testing::Values(
        Scenario{"val1_two_gpus", Kind::Increment, {{0}, {1}}},
        Scenario{"val1_one_node", Kind::Increment, {{0}, {1}, {2}, {3}}},
        Scenario{"val1_one_node_moved", Kind::Increment, {{3}, {2}, {1}, {0}}},
        Scenario{"val2_pool_one_source", Kind::Pool, {{0, 1, 2, 3}}},
        Scenario{"val2_pool_two_gpus", Kind::Pool, {{0, 1}, {0, 1}}},
        Scenario{"val2_pool_two_gpus_moved", Kind::Pool, {{2, 3}, {2, 3}}},
        Scenario{"val2_pool_shared",
                 Kind::Pool,
                 {{0, 1, 2, 3},
                  {0, 1, 2, 3},
                  {0, 1, 2, 3},
                  {0, 1, 2, 3},
                  {0, 1, 2, 3},
                  {0, 1, 2, 3}}},
        Scenario{"val3_one_pair", Kind::Exchange, {{0, 1}}},
        Scenario{"val3_two_pairs", Kind::Exchange, {{0, 1}, {2, 3}}},
        Scenario{"val3_shared_pair", Kind::Exchange, {{0, 1}, {0, 1}, {0, 1}}},
        Scenario{"val3_two_pairs_moved", Kind::Exchange, {{1, 2}, {3, 0}}},
        Scenario{"val4_two_senders", Kind::Fanin, {{0}, {1}}, 2},
        Scenario{"val4_three_senders", Kind::Fanin, {{0}, {1}, {2}}, 3},
        Scenario{"val4_three_senders_moved", Kind::Fanin, {{3}, {2}, {1}}, 0}),
    [](const ::testing::TestParamInfo<Scenario> &info) {
      return std::string(info.param.name);
    });

// One scenario of each kind in the unified shape.
INSTANTIATE_TEST_SUITE_P(
    Unified, MgpuScenarioUnified,
    ::testing::Values(Scenario{"val1_two_gpus", Kind::Increment, {{0}, {1}}},
                      Scenario{
                          "val2_pool_two_gpus", Kind::Pool, {{0, 1}, {0, 1}}},
                      Scenario{"val3_one_pair", Kind::Exchange, {{0, 1}}},
                      Scenario{"val4_two_senders", Kind::Fanin, {{0}, {1}}, 2}),
    [](const ::testing::TestParamInfo<Scenario> &info) {
      return std::string(info.param.name);
    });

//===----------------------------------------------------------------------===//
// F-6-AC-4: deferred completion, and the mailbox bound
//===----------------------------------------------------------------------===//

/// Two lanes (GPU 0 and GPU 1) and blocking helpers for the functional cases.
class MgpuPair : public ::testing::Test {
protected:
  void SetUp() override {
    machine.uuids = gpu_uuids();
    machine.ports = roce_ports();
    MGPU_REQUIRE(machine, 1);
    lanes = std::make_unique<Lanes>(machine);
    std::string error;
    ASSERT_TRUE((a = lanes->get(0, error))) << error;
    ASSERT_TRUE((b = lanes->get(1, error))) << error;
  }
  void TearDown() override {
    if (lanes)
      lanes->stop();
  }

  static std::vector<std::uint8_t> bytes(std::uint32_t id, unsigned part) {
    std::vector<std::uint8_t> d(16);
    for (unsigned i = 0; i < d.size(); ++i)
      d[i] = pattern(0, id, part, i);
    return d;
  }

  void post_op(mgpu::Lane *lane, std::uint32_t op, std::uint32_t id,
               const std::vector<std::uint8_t> &d) {
    const mgpu::MgpuArgs args{op, 0, 0, 0, std::uint32_t(d.size()), 0};
    ASSERT_TRUE(post(*lane, id, args, d.data()));
  }

  /// The next answer on `lane`: its status, result header and data.
  struct Answer {
    int status = -1;
    std::uint32_t id = 0;
    mgpu::MgpuResult result{};
    std::vector<std::uint8_t> data;
  };
  Answer next(mgpu::Lane *lane) {
    Answer a;
    const std::uint8_t *slot =
        lane->link.ring().wait_response(std::chrono::milliseconds(5000));
    if (!slot) {
      ADD_FAILURE() << "no answer from the lane on GPU " << lane->gpu;
      return a;
    }
    const RPCResponse r = read_response(slot);
    a.status = r.status;
    a.id = r.request_id;
    if (r.status == 0 && r.result_len >= sizeof(a.result)) {
      std::memcpy(&a.result, response_result(slot), sizeof(a.result));
      const std::uint8_t *out = response_result(slot) + sizeof(a.result);
      a.data.assign(out, out + a.result.len);
      EXPECT_EQ(lane->uuid, uuid_hex(a.result.uuid));
    }
    lane->link.ring().release_response();
    return a;
  }

  static std::vector<std::uint8_t> sum_of_halves(std::uint32_t id) {
    std::vector<std::uint8_t> s(16);
    const auto x = bytes(id, 0), y = bytes(id, 1);
    for (unsigned i = 0; i < s.size(); ++i)
      s[i] = static_cast<std::uint8_t>(x[i] + 1 + y[i] + 1);
    return s;
  }

  /// B's half of `id`, through B (kExchangeHalf), then handed to A as the
  /// deferred exchange's peer half.  Returns A's final answer.
  Answer complete_deferred(std::uint32_t id) {
    post_op(b, mgpu::kExchangeHalf, id, bytes(id, 1));
    Answer half = next(b);
    EXPECT_EQ(0, half.status);
    // B keeps its half for an exchange it never completes here; release it
    // by sending A's half as B's peer half.
    post_op(b, mgpu::kExchangePeer, id, std::vector<std::uint8_t>(16, 0));
    EXPECT_EQ(0, next(b).status);
    post_op(a, mgpu::kDeferredPeer, id, half.data);
    return next(a);
  }

  Machine machine;
  std::unique_ptr<Lanes> lanes;
  mgpu::Lane *a = nullptr, *b = nullptr;
};

// AC-4: A acknowledges a deferred exchange at once and serves other requests
// while it waits for the peer's half; the sum follows when the half arrives.
TEST_F(MgpuPair, DeferredExchangeServesOthersWhileWaiting) {
  constexpr std::uint32_t kWaiting = 200;
  ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kDeferred, 1, bytes(1, 0)));
  const Answer ack = next(a);
  ASSERT_EQ(0, ack.status);
  EXPECT_EQ(mgpu::kAck, ack.result.kind);
  EXPECT_EQ(1u, ack.result.pending);
  for (std::uint32_t i = 0; i < kWaiting; ++i) {
    const auto d = bytes(1000 + i, 0);
    ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kIncrement, 1000 + i, d));
    const Answer inc = next(a);
    ASSERT_EQ(0, inc.status);
    EXPECT_EQ(mgpu::kFinal, inc.result.kind);
    EXPECT_EQ(1u, inc.result.pending) << "the exchange is still waiting";
    for (unsigned j = 0; j < d.size(); ++j)
      ASSERT_EQ(std::uint8_t(d[j] + 1), inc.data[j]);
  }
  const Answer sum = complete_deferred(1);
  ASSERT_EQ(0, sum.status);
  EXPECT_EQ(mgpu::kFinal, sum.result.kind);
  EXPECT_EQ(0u, sum.result.pending);
  EXPECT_EQ(sum_of_halves(1), sum.data);
  std::printf("MGPU_RESULT case=ac4_deferred served_while_waiting=%u "
              "result=%s\n",
              kWaiting, HasFailure() ? "FAIL" : "PASS");
}

// AC-4: many more exchanges than the queue holds, completed in rounds, wrap
// every entry several times.
TEST_F(MgpuPair, DeferredQueueWraps) {
  constexpr std::uint32_t kRounds = 40, kPerRound = 62;
  std::uint32_t summed = 0;
  for (std::uint32_t r = 0; r < kRounds; ++r) {
    const std::uint32_t base = r * kPerRound;
    for (std::uint32_t k = 0; k < kPerRound; ++k) {
      ASSERT_NO_FATAL_FAILURE(
          post_op(a, mgpu::kDeferred, base + k, bytes(base + k, 0)));
      ASSERT_EQ(0, next(a).status) << "exchange " << base + k;
    }
    for (std::uint32_t k = 0; k < kPerRound; ++k) {
      const Answer sum = complete_deferred(base + k);
      ASSERT_EQ(0, sum.status) << "exchange " << base + k;
      ASSERT_EQ(sum_of_halves(base + k), sum.data);
      ++summed;
    }
  }
  EXPECT_EQ(kRounds * kPerRound, summed);
  std::printf("MGPU_RESULT case=ac4_wrap summed=%u of %u result=%s\n", summed,
              kRounds * kPerRound, HasFailure() ? "FAIL" : "PASS");
}

// AC-4: with the peers' halves withheld, A takes kMailboxDepth exchanges and
// answers busy to the rest, changing nothing; after the halves arrive every
// accepted exchange sums right and the refused ones can start again.
TEST_F(MgpuPair, DeferredQueueFullAnswersBusyWithoutSideEffects) {
  constexpr std::uint32_t kOffered = 80;
  std::uint32_t accepted = 0, busy = 0;
  for (std::uint32_t id = 0; id < kOffered; ++id) {
    ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kDeferred, id, bytes(id, 0)));
    const Answer ans = next(a);
    if (ans.status == 0)
      ++accepted;
    else if (ans.status == mgpu::kStatusBusy)
      ++busy;
    else
      ADD_FAILURE() << "exchange " << id << ": status " << ans.status;
  }
  EXPECT_EQ(mgpu::kMailboxDepth, accepted);
  EXPECT_EQ(kOffered - mgpu::kMailboxDepth, busy);
  // A refused exchange left nothing behind: its peer half finds no half.
  ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kDeferredPeer,
                                  mgpu::kMailboxDepth + 1,
                                  bytes(mgpu::kMailboxDepth + 1, 1)));
  EXPECT_EQ(mgpu::kStatusNoHalf, next(a).status);
  std::uint32_t summed = 0;
  for (std::uint32_t id = 0; id < mgpu::kMailboxDepth; ++id) {
    const Answer sum = complete_deferred(id);
    ASSERT_EQ(0, sum.status) << "exchange " << id;
    ASSERT_EQ(sum_of_halves(id), sum.data);
    ++summed;
  }
  // The refused ones start again under new ids, and complete.
  std::uint32_t recovered = 0;
  for (std::uint32_t id = 1000; id < 1000 + busy; ++id) {
    ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kDeferred, id, bytes(id, 0)));
    ASSERT_EQ(0, next(a).status);
    const Answer sum = complete_deferred(id);
    ASSERT_EQ(0, sum.status);
    ASSERT_EQ(sum_of_halves(id), sum.data);
    ++recovered;
  }
  std::printf("MGPU_RESULT case=ac4_full accepted=%u busy=%u summed=%u "
              "recovered=%u result=%s\n",
              accepted, busy, summed, recovered,
              HasFailure() ? "FAIL" : "PASS");
}

// The mailbox bound of the coupled scenarios: a source window above
// kMailboxDepth is refused with busy, and the earlier exchanges are intact.
TEST_F(MgpuPair, ExchangeWindowAboveMailboxDepthIsRefused) {
  for (std::uint32_t id = 0; id < mgpu::kMailboxDepth; ++id) {
    ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kExchangeHalf, id, bytes(id, 0)));
    ASSERT_EQ(0, next(a).status) << "half " << id;
  }
  ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kExchangeHalf, mgpu::kMailboxDepth,
                                  bytes(mgpu::kMailboxDepth, 0)));
  EXPECT_EQ(mgpu::kStatusBusy, next(a).status)
      << "a half one mailbox ahead must not overwrite a waiting one";
  // Entry 0 still holds exchange 0, not the refused one.
  std::vector<std::uint8_t> peer(16);
  const auto y = bytes(0, 1);
  for (unsigned i = 0; i < 16; ++i)
    peer[i] = static_cast<std::uint8_t>(y[i] + 1);
  ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kExchangePeer, 0, peer));
  const Answer sum = next(a);
  ASSERT_EQ(0, sum.status);
  EXPECT_EQ(sum_of_halves(0), sum.data);
  std::printf("MGPU_RESULT case=window_bound result=%s\n",
              HasFailure() ? "FAIL" : "PASS");
}

// The same bound for fan-in: a push one mailbox ahead of an incomplete
// aggregate is refused and leaves the aggregate (sum, senders, count) as it
// was; a second push from one sender is refused too; the aggregate then
// completes with the exact sum, and its entry serves the next id.
TEST_F(MgpuPair, FaninPushAboveMailboxDepthIsRefused) {
  constexpr std::uint32_t kSenders = 2;
  auto push = [&](std::uint32_t id, std::uint32_t sender,
                  const std::vector<std::uint8_t> &d) {
    const mgpu::MgpuArgs args{mgpu::kFaninPush,        0, sender, kSenders,
                              std::uint32_t(d.size()), 0};
    EXPECT_TRUE(post(*a, id, args, d.data()));
    return next(a);
  };
  const std::uint32_t ahead = mgpu::kMailboxDepth;
  const auto x0 = bytes(0, 0), x1 = bytes(0, 1);
  const auto y0 = bytes(ahead, 0), y1 = bytes(ahead, 1);
  auto sum = [](const std::vector<std::uint8_t> &p,
                const std::vector<std::uint8_t> &q) {
    std::vector<std::uint8_t> s(p.size());
    for (unsigned i = 0; i < s.size(); ++i)
      s[i] = static_cast<std::uint8_t>(p[i] + q[i]);
    return s;
  };
  Answer first = push(0, 0, x0);
  ASSERT_EQ(0, first.status);
  EXPECT_EQ(mgpu::kAck, first.result.kind);
  EXPECT_EQ(mgpu::kStatusBusy, push(ahead, 0, y0).status)
      << "a push one mailbox ahead must not take an incomplete aggregate";
  EXPECT_EQ(mgpu::kStatusBusy, push(ahead, 1, y1).status);
  EXPECT_EQ(mgpu::kStatusBadRequest, push(0, 0, x0).status)
      << "a sender counted twice";
  const Answer done = push(0, 1, x1);
  ASSERT_EQ(0, done.status);
  EXPECT_EQ(mgpu::kFinal, done.result.kind);
  EXPECT_EQ(sum(x0, x1), done.data) << "the refused pushes changed the sum";
  // The entry is free again: the id one mailbox ahead now sums.
  EXPECT_EQ(mgpu::kAck, push(ahead, 1, y1).result.kind);
  const Answer next_done = push(ahead, 0, y0);
  ASSERT_EQ(0, next_done.status);
  EXPECT_EQ(sum(y0, y1), next_done.data);
  std::printf("MGPU_RESULT case=fanin_window_bound result=%s\n",
              HasFailure() ? "FAIL" : "PASS");
}

// Malformed requests are refused, and the lane keeps serving.
TEST_F(MgpuPair, RefusesMalformedRequests) {
  const auto d = bytes(1, 0);
  ASSERT_NO_FATAL_FAILURE(post_op(a, 99, 1, d));
  EXPECT_EQ(mgpu::kStatusBadRequest, next(a).status);
  const mgpu::MgpuArgs bad_stream{
      mgpu::kIncrement, mgpu::kMaxStreams, 0, 0, 16, 0};
  ASSERT_TRUE(post(*a, 2, bad_stream, d.data()));
  EXPECT_EQ(mgpu::kStatusBadRequest, next(a).status);
  ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kExchangePeer, 3, d));
  EXPECT_EQ(mgpu::kStatusNoHalf, next(a).status);
  ASSERT_NO_FATAL_FAILURE(post_op(a, mgpu::kIncrement, 4, d));
  const Answer inc = next(a);
  ASSERT_EQ(0, inc.status);
  EXPECT_EQ(std::uint8_t(d[0] + 1), inc.data[0]);
}

} // namespace
