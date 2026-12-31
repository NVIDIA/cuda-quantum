/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file app_example.cpp
/// @brief Reference design: wiring a CUDA-Q Realtime dispatcher to a transport
///        bridge, built against an INSTALLED cudaq-realtime package.
///
/// Meant to be read.  The numbered steps in `main` are the whole API sequence,
/// in order, with nothing hidden behind a helper -- copy them.  Everything
/// else in this file is scaffolding: the one RPC handler being served, and a
/// plain-sockets caller so the example checks itself.
///
/// TRANSPORT-AGNOSTIC BY CONSTRUCTION
///
/// Every transport is reached through the same bridge vtable
/// (bridge_interface.h), and each provider owns its own bring-up, so there is
/// no per-transport code here.  `--transport=udp` is the default because the
/// UDP provider needs no hardware and no RoCE dependencies: it binds a
/// loopback socket in create() and moves datagrams on its own threads.  Point
/// `--transport=` at another provider and the sequence below is unchanged.
///
/// TWO COMMAND LINES, ONE ARGV
///
///     app_example [application options] [-- bridge options]
///
/// `--` is the boundary: before it are this program's options, after it are
/// the provider's, forwarded verbatim and never read here.  That is how
/// `--port=`, `--num-slots=` and `--slot-size=` reach the provider that
/// understands them.  Sharing one namespace would mean a misspelled option of
/// OURS was silently forwarded and served the default.
///
/// THE SHAPE HAS TO REACH BOTH SIDES
///
///     --dispatch=unified   (default)
///     --dispatch=ring
///
/// `--dispatch=` wires THIS PROGRAM: `unified` means one loop does RX,
/// dispatch and TX through the provider's rx_poll/tx_publish hooks; `ring`
/// means the dispatcher polls the provider's rings while the provider moves
/// bytes to the wire on its own threads.  A provider parses its own arguments
/// in create() and cannot see this flag, so it needs its own token for the
/// same shape: `--unified`, which every shipped provider understands.  This
/// program appends that token itself, for the reason it also takes the ring
/// geometry from the provider in [2] -- the application and the transport
/// must not be able to disagree about how they are wired.
///
/// The dispatch loop runs on the host and the handler is a plain C++ function
/// (CUDAQ_DISPATCH_HOST_CALL), which needs no GPU.  A GPU dispatch kernel is
/// the other path (CUDAQ_DISPATCH_PATH_DEVICE); it additionally links
/// cudaq::cudaq-realtime-dispatch and is out of scope here.

#include "cudaq/realtime/daemon/bridge/bridge_interface.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include <arpa/inet.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

using cudaq::realtime::fnv1a_hash;
using cudaq::realtime::RPC_MAGIC_REQUEST;
using cudaq::realtime::RPC_MAGIC_RESPONSE;
using cudaq::realtime::RPCHeader;
using cudaq::realtime::RPCResponse;

/// Functions are addressed on the wire by the FNV-1a hash of their name, which
/// is what a caller puts in RPCHeader::function_id and what the dispatcher
/// matches against the function table.
constexpr std::uint32_t kIncrementFunctionId = fnv1a_hash("rpc_increment");

/// The one RPC this server serves, in CUDAQ_DISPATCH_HOST_CALL form: read the
/// request out of the RX slot, write the response into the TX slot.  The two
/// slots are distinct buffers on separate rings, so every field the caller
/// expects back has to be written here, the echoed ones included.
///
/// `slot_size` bounds the response, so a malformed arg_len cannot write past
/// the TX slot.
void increment_handler(const void *rx_slot, void *tx_slot,
                       std::size_t slot_size) {
  const auto *request = static_cast<const RPCHeader *>(rx_slot);
  if (request->magic != RPC_MAGIC_REQUEST)
    return;
  const std::size_t capacity =
      slot_size > sizeof(RPCResponse) ? slot_size - sizeof(RPCResponse) : 0;
  const std::uint32_t length = request->arg_len < capacity
                                   ? request->arg_len
                                   : static_cast<std::uint32_t>(capacity);
  const auto *in =
      static_cast<const std::uint8_t *>(rx_slot) + sizeof(RPCHeader);
  auto *out = static_cast<std::uint8_t *>(tx_slot) + sizeof(RPCResponse);
  for (std::uint32_t i = 0; i < length; ++i)
    out[i] = static_cast<std::uint8_t>(in[i] + 1);

  auto *response = static_cast<RPCResponse *>(tx_slot);
  response->magic = RPC_MAGIC_RESPONSE;
  response->status = 0;
  response->result_len = length;
  response->request_id = request->request_id;
  response->ptp_timestamp = request->ptp_timestamp;
}

struct Config {
  std::string transport = "udp";
  bool unified = true;
  std::uint32_t requests = 16;
  std::uint32_t payload_size = 8;
  // The provider's own command line: the tokens after `--`, forwarded verbatim
  // and never interpreted here.  Points into main's argv, which outlives
  // create().
  int bridge_argc = 0;
  char **bridge_argv = nullptr;
};

bool starts_with(const std::string &s, const char *prefix) {
  const std::size_t n = std::strlen(prefix);
  return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

void print_usage(const char *program) {
  std::cout
      << "Usage: " << program
      << " [application options] [-- bridge options]\n\n"
      << "Serves one RPC over a transport bridge, then calls itself over that\n"
      << "transport to check the round trip.\n\n"
      << "Application options (before --):\n"
      << "  --transport=NAME    provider to load: a bare name resolved to\n"
      << "                      libcudaq-realtime-bridge-<name>.so, or a\n"
      << "                      path to a provider .so        [default udp]\n"
      << "  --dispatch=SHAPE    unified | ring            [default unified]\n"
      << "                      wires this program AND the bridge: the\n"
      << "                      provider's own --unified is appended for it\n"
      << "  --requests=N        round trips to perform          [default 16]\n"
      << "  --payload-size=N    request payload bytes            [default "
         "8]\n\n"
      << "Bridge options (after --) are forwarded verbatim, e.g. --port=N,\n"
      << "--num-slots=N, --slot-size=N.\n\n"
      << "Examples:\n"
      << "  " << program << "\n"
      << "  " << program << " --dispatch=ring -- --port=5000 --slot-size=512\n";
}

bool parse_args(int argc, char **argv, Config &cfg, bool &help) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i] ? argv[i] : "";
    if (a == "--help" || a == "-h") {
      help = true;
      return false;
    }
    // `--` ends our options; the rest is the provider's, untouched, including
    // tokens that look like ours.
    if (a == "--") {
      cfg.bridge_argv = argv + i + 1;
      cfg.bridge_argc = argc - i - 1;
      return true;
    }
    try {
      if (starts_with(a, "--transport="))
        cfg.transport = a.substr(12);
      else if (a == "--dispatch=ring")
        cfg.unified = false;
      else if (a == "--dispatch=unified")
        cfg.unified = true;
      else if (starts_with(a, "--requests="))
        cfg.requests = std::stoul(a.substr(11));
      else if (starts_with(a, "--payload-size="))
        cfg.payload_size = std::stoul(a.substr(15));
      else {
        std::cerr << "ERROR: unknown server option '" << a
                  << "'; bridge options go after '--'" << std::endl;
        return false;
      }
    } catch (const std::exception &) {
      std::cerr << "ERROR: bad numeric value in '" << a << "'" << std::endl;
      return false;
    }
  }
  return true;
}

/// Read one `key=value` field out of a provider's endpoint description.  The
/// fields are space-separated and the key is matched whole, so `port` does not
/// match the `port=` that sits inside `transport=`.
bool endpoint_value(const char *endpoint, const char *key, std::string &out) {
  const std::string text = endpoint;
  const std::string needle = std::string(key) + "=";
  for (std::size_t begin = 0; begin < text.size();) {
    const std::size_t end = text.find(' ', begin);
    const std::string field = text.substr(begin, end - begin);
    if (field.size() > needle.size() &&
        field.compare(0, needle.size(), needle) == 0) {
      out = field.substr(needle.size());
      return true;
    }
    if (end == std::string::npos)
      break;
    begin = end + 1;
  }
  return false;
}

/// A bare `--transport=` name is the shipped provider's soname, which the
/// bridge API resolves next to libcudaq-realtime itself; anything with a '/'
/// is a caller-supplied path.  Provider names are snake_case while the sonames
/// are hyphenated.
std::string resolve_provider_lib(const std::string &transport) {
  if (transport.find('/') != std::string::npos)
    return transport;
  std::string hyphenated = transport;
  for (char &c : hyphenated)
    if (c == '_')
      c = '-';
  return "libcudaq-realtime-bridge-" + hyphenated + ".so";
}

/// Reverse-order teardown, so any early `return 1` releases the transport too.
/// The dispatcher goes first: its loop reads the provider's rings (and under
/// the unified shape calls straight into the provider), so it must be stopped
/// before the bridge is disconnected.
struct Resources {
  cudaq_realtime_bridge_handle_t bridge = nullptr;
  cudaq_dispatch_manager_t *manager = nullptr;
  cudaq_dispatcher_t *dispatcher = nullptr;

  ~Resources() {
    if (dispatcher) {
      cudaq_dispatcher_stop(dispatcher);
      cudaq_dispatcher_destroy(dispatcher);
    }
    if (manager)
      cudaq_dispatch_manager_destroy(manager);
    if (bridge) {
      cudaq_bridge_disconnect(bridge);
      cudaq_bridge_destroy(bridge);
    }
  }
};

/// The caller side, on plain UDP sockets, standing in for a control system.
/// It is here only so the example checks itself; nothing about the wiring in
/// `main` depends on it.
///
/// One datagram carries one full slot stride in both directions, so every
/// request is padded to `slot_size` and every reply arrives that size.  The
/// provider binds loopback and answers the source of the most recent inbound
/// datagram, so one request is sent at a time and its reply awaited.
bool run_client(std::uint16_t port, std::uint32_t slot_size,
                std::uint32_t payload_size, std::uint32_t requests) {
  const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) {
    std::cerr << "ERROR: client socket failed" << std::endl;
    return false;
  }
  timeval receive_timeout{};
  receive_timeout.tv_sec = 10;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &receive_timeout,
               sizeof(receive_timeout));
  sockaddr_in peer{};
  peer.sin_family = AF_INET;
  peer.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &peer.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&peer), sizeof(peer)) != 0) {
    std::cerr << "ERROR: client connect to port " << port << " failed"
              << std::endl;
    ::close(fd);
    return false;
  }

  std::vector<std::uint8_t> request(slot_size, 0);
  std::vector<std::uint8_t> reply(slot_size, 0);
  bool ok = true;
  for (std::uint32_t i = 0; i < requests && ok; ++i) {
    auto *header = reinterpret_cast<RPCHeader *>(request.data());
    header->magic = RPC_MAGIC_REQUEST;
    header->function_id = kIncrementFunctionId;
    header->arg_len = payload_size;
    header->request_id = i;
    header->ptp_timestamp = 0;
    for (std::uint32_t b = 0; b < payload_size; ++b)
      request[sizeof(RPCHeader) + b] = static_cast<std::uint8_t>(i + b);

    if (::send(fd, request.data(), request.size(), 0) !=
        static_cast<ssize_t>(request.size())) {
      std::cerr << "ERROR: request " << i << " was not sent" << std::endl;
      ok = false;
      break;
    }
    if (::recv(fd, reply.data(), reply.size(), 0) !=
        static_cast<ssize_t>(reply.size())) {
      std::cerr << "ERROR: no reply to request " << i << std::endl;
      ok = false;
      break;
    }

    const auto *response = reinterpret_cast<const RPCResponse *>(reply.data());
    if (response->magic != RPC_MAGIC_RESPONSE || response->status != 0 ||
        response->request_id != i || response->result_len != payload_size) {
      std::cerr << "ERROR: reply " << i << " has status " << response->status
                << ", request_id " << response->request_id << " and "
                << response->result_len << " result bytes" << std::endl;
      ok = false;
      break;
    }
    for (std::uint32_t b = 0; b < payload_size && ok; ++b) {
      const auto expected =
          static_cast<std::uint8_t>(request[sizeof(RPCHeader) + b] + 1);
      if (reply[sizeof(RPCResponse) + b] != expected) {
        std::cerr << "ERROR: reply " << i << " byte " << b << " is "
                  << static_cast<unsigned>(reply[sizeof(RPCResponse) + b])
                  << ", expected " << static_cast<unsigned>(expected)
                  << std::endl;
        ok = false;
      }
    }
  }
  ::close(fd);
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  Config cfg;
  bool help = false;
  if (!parse_args(argc, argv, cfg, help)) {
    if (help) {
      print_usage(argv[0]);
      return 0;
    }
    return 1;
  }

  Resources res;

  // [1] Load the provider and hand it its own command line: the tokens after
  //     `--`, verbatim, plus the one token that says which shape to serve.
  //     That token is the only thing this program adds, and it adds it so the
  //     application and the transport cannot be wired differently.
  std::string shape_flag = "--unified";
  std::vector<char *> bridge_args(cfg.bridge_argv,
                                  cfg.bridge_argv + cfg.bridge_argc);
  if (cfg.unified)
    bridge_args.push_back(shape_flag.data());

  const std::string library = resolve_provider_lib(cfg.transport);
  if (cudaq_bridge_create_from_library(&res.bridge, library.c_str(),
                                       static_cast<int>(bridge_args.size()),
                                       bridge_args.data()) != CUDAQ_OK) {
    std::cerr << "ERROR: cannot create a bridge from '" << library
              << "' (--transport=" << cfg.transport << ")" << std::endl;
    return 1;
  }

  // [2] Take the ring geometry and the endpoint from the provider rather than
  //     configuring them here, so the dispatcher and the transport cannot
  //     disagree about slot count or stride, and so the caller below dials the
  //     port the provider actually bound (--port=0 picks an ephemeral one).
  std::uint32_t num_slots = 0, slot_size = 0;
  if (cudaq_bridge_get_ring_geometry(res.bridge, &num_slots, &slot_size) !=
          CUDAQ_OK ||
      num_slots == 0 || slot_size == 0) {
    std::cerr << "ERROR: provider '" << library
              << "' did not report a usable ring geometry" << std::endl;
    return 1;
  }
  char endpoint[512] = {0};
  if (cudaq_bridge_get_endpoint_info(res.bridge, endpoint, sizeof(endpoint)) !=
      CUDAQ_OK) {
    std::cerr << "ERROR: provider '" << library
              << "' does not report endpoint info" << std::endl;
    return 1;
  }
  if (cfg.payload_size + sizeof(RPCHeader) > slot_size) {
    std::cerr << "ERROR: --payload-size=" << cfg.payload_size << " does not fit"
              << " in a " << slot_size
              << "-byte slot; raise --slot-size=" << std::endl;
    return 1;
  }

  // [3] Dispatcher: where the loop runs, how the handler is invoked, and the
  //     shape -- the one place any of that appears.  Geometry is left at 0 for
  //     the bridge to supply in [4].
  if (cudaq_dispatch_manager_create(&res.manager) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatch_manager_create failed" << std::endl;
    return 1;
  }
  cudaq_dispatcher_config_t dcfg{};
  dcfg.dispatch_path = CUDAQ_DISPATCH_PATH_HOST;
  dcfg.dispatch_mode = CUDAQ_DISPATCH_HOST_CALL;
  dcfg.kernel_type = cfg.unified ? CUDAQ_KERNEL_UNIFIED : CUDAQ_KERNEL_REGULAR;
  if (cudaq_dispatcher_create(res.manager, &dcfg, &res.dispatcher) !=
      CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatcher_create failed" << std::endl;
    return 1;
  }

  // [4] Wire the transport to the dispatcher.  The dispatcher asks the bridge
  //     for the data plane the shape needs -- rings it polls, or the two hooks
  //     it drives itself -- and fails here if the provider serves the other.
  if (cudaq_dispatcher_set_bridge(res.dispatcher, res.bridge) != CUDAQ_OK) {
    std::cerr << "ERROR: provider '" << library << "' cannot serve the "
              << (cfg.unified ? "unified" : "ring") << " shape" << std::endl;
    return 1;
  }

  // [5] Function table: the handlers this dispatcher serves, addressed by
  //     function_id.  A HOST_CALL table lives in plain host memory, because
  //     the host loop is what reads it.
  cudaq_function_entry_t entries[1] = {};
  entries[0].handler.host_fn = &increment_handler;
  entries[0].function_id = kIncrementFunctionId;
  entries[0].dispatch_mode = CUDAQ_DISPATCH_HOST_CALL;
  entries[0].schema.num_args = 1;
  entries[0].schema.num_results = 1;
  entries[0].schema.args[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  entries[0].schema.results[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  cudaq_function_table_t table{};
  table.entries = entries;
  table.count = 1;
  if (cudaq_dispatcher_set_function_table(res.dispatcher, &table) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatcher_set_function_table failed"
              << std::endl;
    return 1;
  }

  // [6] Start polling, on a thread the dispatcher owns.  A HOST_CALL-only
  //     table needs no graph engine and therefore no GPU.
  if (cudaq_dispatcher_start(res.dispatcher) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatcher_start failed" << std::endl;
    return 1;
  }

  // [7] Connect: a no-op for a connectionless transport, a blocking wait for
  //     the peer on a rendezvous one.  A server with a separate caller
  //     publishes `endpoint` BEFORE this point, because the caller waits for
  //     the endpoint before dialing and this call waits for the caller.
  if (cudaq_bridge_connect(res.bridge) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_bridge_connect failed" << std::endl;
    return 1;
  }

  // [8] Hand the provider its go-ahead, last, once the dispatcher is already
  //     polling.
  if (cudaq_bridge_launch(res.bridge) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_bridge_launch failed" << std::endl;
    return 1;
  }

  std::cout << "serving " << endpoint << " slots=" << num_slots
            << " dispatch=" << (cfg.unified ? "unified" : "ring") << std::endl;

  // [9] Everything is wired; drive it.  A real deployment serves until it is
  //     told to stop, and the caller is another machine.
  std::string port_text;
  if (!endpoint_value(endpoint, "port", port_text)) {
    std::cerr << "ERROR: endpoint '" << endpoint << "' reports no port"
              << std::endl;
    return 1;
  }
  const unsigned long port = std::strtoul(port_text.c_str(), nullptr, 10);
  if (port == 0 || port > 65535) {
    std::cerr << "ERROR: endpoint '" << endpoint << "' reports no usable port"
              << std::endl;
    return 1;
  }
  const bool ok = run_client(static_cast<std::uint16_t>(port), slot_size,
                             cfg.payload_size, cfg.requests);

  // [10] Stop the dispatch loop, then read the count it accumulated: only
  //      final once the loop has exited.  Resources unwinds the rest.
  cudaq_dispatcher_stop(res.dispatcher);
  std::uint64_t processed = 0;
  cudaq_dispatcher_get_processed(res.dispatcher, &processed);
  std::cout << "processed " << processed << " of " << cfg.requests
            << " requests" << std::endl;
  if (!ok || processed != cfg.requests)
    return 1;
  std::cout << "OK" << std::endl;
  return 0;
}
