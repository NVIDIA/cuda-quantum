/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file daqiri_bridge.cpp
/// @brief daqiri bridge provider (libcudaq-realtime-bridge-daqiri.so).
///
/// Puts daqiri (https://github.com/NVIDIA/daqiri) behind the transport-provider
/// interface (bridge_interface.h), so a consumer that speaks only
/// cudaq_bridge_* / cudaq_dispatcher_* serves RPCs through daqiri's kernel-
/// bypass engines with no transport-specific code.  --protocol picks the wire:
///
///   udp   daqiri's raw ibverbs engine, UDP/IPv4.  Same wire behavior as the
///         `udp` provider: one datagram per slot stride, requests fill the
///         ring in arrival order, each response goes to its request's source.
///         A NIC flow rule takes (--local-ip, --port) off the kernel; ARP and
///         all other traffic stay with it.
///
/// Arguments accepted by create() (unrecognized ones are ignored so callers
/// can forward their full transport argument list):
///   --protocol=P           udp                                      [udp]
///   --local-ip=ADDR        this host's IPv4 on the NIC              (required)
///   --netdev=NAME          interface (default: the one holding --local-ip)
///   --port=N               UDP port                                 [4096]
///   --num-slots=N          ring slots                               [64]
///   --slot-size=N          slot stride in bytes                     [256]
///   --master-core=N        daqiri master core                       [0]
///   --log-level=L          daqiri log level                         [warn]
///   --unified              serve the single-thread unified shape: no
///                          provider thread, the dispatcher drives the wire
///                          through rx_poll / tx_publish.  Otherwise the
///                          ring shape: connect() starts one thread that
///                          raises rx_flags on arrivals and sends slots whose
///                          tx_flags the dispatcher set (address-as-flag).
///                          The same thread serves the GPU data plane
///                          (get_gpu_dataplane, daqiri_bridge_device.cu): a
///                          GPU dispatcher polls the flags, which live in
///                          mapped pinned memory.
///   --gpu=N                CUDA device for the mapped rings          [0]
///   --rx-timestamps --tx-timestamps  accepted and ignored: the serving side
///                          never timestamps
///
/// Threads: daqiri's direct queues belong to the first thread that posts or
/// polls them, so the thread that drives the data path performs the connect:
/// the dispatcher's own thread through rx_poll (unified; start the dispatcher
/// before connecting), or this provider's pump thread (ring shape).
///
/// Lifecycle: create() initialises daqiri and the RX ring (its address is
/// what the dispatcher wires before the peer arrives); connect() returns at
/// once (the wire is connectionless); launch() starts the ring-shape pump;
/// disconnect() stops it; destroy() shuts daqiri down.
#include "daqiri_bridge_device.h"
#include "daqiri_datagram.h"
#include "cudaq/realtime/daemon/bridge/bridge_interface.h"
#include "cudaq/realtime/daemon/dispatcher/rpc_wire_format.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
struct DaqiriBridgeContext {
  daqiri_bridge::DatagramOptions options;
  bool unified = false;
  std::string protocol = "udp"; // --protocol
  std::unique_ptr<daqiri_bridge::DatagramLink> datagram;
  // Requests fill the RX ring in strict arrival order; a slot is busy from
  // its request's arrival until its response has been sent, and the next
  // request waits in the NIC until the slot at the cursor is free.
  std::vector<uint8_t> slot_busy;
  uint32_t rx_cursor = 0;
  int gpu = 0;
  // The dispatcher's view: RX data is the datagram link's ring, TX data and
  // both flag arrays are ours, in mapped pinned memory so a GPU dispatcher
  // can poll and write them too.
  uint8_t *tx_data = nullptr, *tx_data_dev = nullptr;
  uint64_t *rx_flags = nullptr, *tx_flags = nullptr;
  uint64_t *rx_flags_dev = nullptr, *tx_flags_dev = nullptr;
  uint8_t *rx_data_dev = nullptr;
  daqiri_dev_ctx *device_ctx = nullptr;
  cudaq_device_image_t device_code{};
  // daqiri's direct queues are single-owner: the first thread that posts or
  // polls owns them.  The thread that will drive the data path therefore
  // performs the connect: the dispatcher's own thread through rx_poll
  // (unified), or this provider's pump thread (ring shape).
  std::atomic<bool> connect_requested{false};
  std::atomic<bool> connected{false};
  std::atomic<bool> connect_failed{false};
  std::thread pump;
  std::atomic<bool> running{false};
  uint32_t tx_cursor = 0;
};

bool starts_with(const std::string &s, const char *prefix) {
  const size_t n = std::strlen(prefix);
  return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}
// Take the next request into the slot at the cursor, if that slot is free
// and a request is waiting.
bool datagram_receive(DaqiriBridgeContext *ctx, uint32_t *out_slot) {
  const uint32_t slot = ctx->rx_cursor;
  if (ctx->slot_busy[slot] || !ctx->datagram->receive_into(slot))
    return false;
  ctx->slot_busy[slot] = 1;
  ctx->rx_cursor = (slot + 1) % ctx->options.slots;
  *out_slot = slot;
  return true;
}
// Send the response in TX slot `slot`: one frame back to the source of the
// request in that slot, which frees the slot.
void send_response(DaqiriBridgeContext *ctx, uint32_t slot) {
  const uint8_t *bytes = ctx->tx_data + size_t(slot) * ctx->options.stride;
  ctx->datagram->send(slot, bytes, ctx->options.stride);
  ctx->slot_busy[slot] = 0;
}
template <typename T>
bool alloc_mapped(T **host, T **device, size_t bytes) {
  void *h = nullptr, *d = nullptr;
  if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) != cudaSuccess)
    return false;
  std::memset(h, 0, bytes);
  if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
    cudaFreeHost(h);
    return false;
  }
  *host = static_cast<T *>(h);
  *device = static_cast<T *>(d);
  return true;
}

void release_rings(DaqiriBridgeContext *ctx) {
  if (ctx->device_ctx)
    daqiri_bridge_device_ctx_destroy(ctx->device_ctx);
  cudaFreeHost(ctx->tx_data);
  cudaFreeHost(ctx->rx_flags);
  cudaFreeHost(ctx->tx_flags);
  ctx->device_ctx = nullptr;
  ctx->tx_data = nullptr;
  ctx->rx_flags = ctx->tx_flags = nullptr;
}

// Connect on the calling thread (which becomes daqiri's owner thread).
// Connectionless: nothing to wait for; each response goes back to the source
// of its request.
void connect_here(DaqiriBridgeContext *ctx) {
  std::cout << "daqiri bridge serving " << ctx->datagram->endpoint() << ": "
            << ctx->datagram->metadata() << std::endl;
  ctx->connected.store(true, std::memory_order_release);
}

// One step of the ring shape: arrivals raise rx_flags, raised tx_flags are
// sent and lowered.  Returns true when something happened.
bool pump_once(DaqiriBridgeContext *ctx) {
  bool busy = false;
  uint32_t slot = 0;
  if (datagram_receive(ctx, &slot)) {
    auto *data =
        ctx->datagram->ring_base() + size_t(slot) * ctx->options.stride;
    __atomic_store_n(&ctx->rx_flags[slot], reinterpret_cast<uint64_t>(data),
                     __ATOMIC_RELEASE);
    busy = true;
  }
  // Responses are usually published in request order: start at the cursor,
  // fall back to a full scan so an out-of-order response is never stranded.
  const uint32_t slots = ctx->options.slots;
  for (uint32_t n = 0; n < slots; ++n) {
    const uint32_t tx_slot = (ctx->tx_cursor + n) % slots;
    if (__atomic_load_n(&ctx->tx_flags[tx_slot], __ATOMIC_ACQUIRE) == 0)
      continue;
    send_response(ctx, tx_slot);
    __atomic_store_n(&ctx->tx_flags[tx_slot], uint64_t(0), __ATOMIC_RELEASE);
    ctx->tx_cursor = (tx_slot + 1) % slots;
    busy = true;
    break;
  }
  return busy;
}

void fill_ring(DaqiriBridgeContext *ctx, cudaq_ringbuffer_t *ring) {
  // Device views for a GPU consumer, host views for the host loops.
  ring->rx_flags = ctx->rx_flags_dev;
  ring->tx_flags = ctx->tx_flags_dev;
  ring->rx_data = ctx->rx_data_dev;
  ring->tx_data = ctx->tx_data_dev;
  ring->rx_flags_host = ctx->rx_flags;
  ring->tx_flags_host = ctx->tx_flags;
  ring->rx_data_host = ctx->datagram->ring_base();
  ring->tx_data_host = ctx->tx_data;
  ring->rx_stride_sz = ring->tx_stride_sz = ctx->options.stride;
}
// Rings and the device context, once the datagram link has its RX ring.
bool setup_rings(DaqiriBridgeContext *ctx) {
  const auto &o = ctx->options;
  if (cudaSetDevice(ctx->gpu) != cudaSuccess) {
    std::cerr << "ERROR: daqiri bridge: cudaSetDevice(" << ctx->gpu
              << ") failed" << std::endl;
    return false;
  }
  if (!alloc_mapped(&ctx->tx_data, &ctx->tx_data_dev,
                    size_t(o.slots) * o.stride) ||
      !alloc_mapped(&ctx->rx_flags, &ctx->rx_flags_dev,
                    size_t(o.slots) * sizeof(uint64_t)) ||
      !alloc_mapped(&ctx->tx_flags, &ctx->tx_flags_dev,
                    size_t(o.slots) * sizeof(uint64_t))) {
    std::cerr << "ERROR: daqiri bridge: mapped ring allocation failed"
              << std::endl;
    return false;
  }
  uint8_t *ring = ctx->datagram->ring_base();
  void *d = nullptr;
  if (cudaHostGetDevicePointer(&d, ring, 0) != cudaSuccess) {
    // Not registered with CUDA as mapped: on a coherent system (GH200) the
    // GPU can still read the host address directly.
    cudaGetLastError();
    d = ring;
  }
  ctx->rx_data_dev = static_cast<uint8_t *>(d);
  daqiri_dev_ctx dev{};
  dev.rx_data = ctx->rx_data_dev;
  dev.tx_data = ctx->tx_data_dev;
  dev.rx_flags = ctx->rx_flags_dev;
  dev.tx_flags = ctx->tx_flags_dev;
  dev.num_slots = o.slots;
  dev.slot_size = o.stride;
  ctx->device_ctx = daqiri_bridge_device_ctx_create(&dev);
  if (!ctx->device_ctx) {
    std::cerr << "ERROR: daqiri bridge: device context allocation failed"
              << std::endl;
    return false;
  }
  return true;
}
} // namespace

extern "C" {

static cudaq_status_t
daqiri_bridge_create(cudaq_realtime_bridge_handle_t *handle, int argc,
                     char **argv) {
  if (!handle)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = new DaqiriBridgeContext();
  auto &o = ctx->options;
  try {
    for (int i = 0; i < argc; ++i) {
      const std::string a = argv[i] ? argv[i] : "";
      if (starts_with(a, "--protocol="))
        ctx->protocol = a.substr(11);
      else if (starts_with(a, "--netdev="))
        o.netdev = a.substr(9);
      else if (starts_with(a, "--local-ip="))
        o.local_ip = a.substr(11);
      else if (starts_with(a, "--port="))
        o.port = uint16_t(std::stoul(a.substr(7)));
      else if (starts_with(a, "--num-slots="))
        o.slots = uint32_t(std::stoul(a.substr(12)));
      else if (starts_with(a, "--slot-size="))
        o.stride = uint32_t(std::stoul(a.substr(12)));
      else if (starts_with(a, "--master-core="))
        o.master_core = std::stoi(a.substr(14));
      else if (starts_with(a, "--log-level="))
        o.log_level = a.substr(12);
      else if (starts_with(a, "--gpu="))
        ctx->gpu = std::stoi(a.substr(6));
      else if (a == "--rx-timestamps" || a == "--tx-timestamps") {
        // The reply side never timestamps; accepted for old command lines.
      } else if (a == "--unified")
        ctx->unified = true;
      // Unrecognized arguments belong to other providers or the consumer.
    }
    if (ctx->protocol != "udp")
      throw std::runtime_error("--protocol must be udp");
    if (o.local_ip.empty())
      throw std::runtime_error("--local-ip=ADDR is required");
    if (!o.slots || o.stride < CUDAQ_RPC_HEADER_SIZE)
      throw std::runtime_error("invalid --num-slots / --slot-size");
    ctx->datagram = std::make_unique<daqiri_bridge::DatagramLink>(o);
    ctx->datagram->prepare();
    ctx->slot_busy.assign(o.slots, 0);
    if (!setup_rings(ctx))
      throw std::runtime_error("ring setup failed");
  } catch (const std::exception &e) {
    std::cerr << "ERROR: daqiri bridge: " << e.what() << std::endl;
    release_rings(ctx);
    delete ctx;
    return CUDAQ_ERR_INVALID_ARG;
  }
  *handle = ctx;
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_destroy(cudaq_realtime_bridge_handle_t handle) {
  if (!handle)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  ctx->running = false;
  ctx->connect_failed = true;
  if (ctx->pump.joinable())
    ctx->pump.join();
  ctx->datagram.reset(); // daqiri shutdown
  release_rings(ctx);
  delete ctx;
  return CUDAQ_OK;
}

static cudaq_status_t daqiri_bridge_get_transport_context(
    cudaq_realtime_bridge_handle_t handle,
    cudaq_realtime_transport_context_t context_type, void *out_context) {
  if (!handle || !out_context)
    return CUDAQ_ERR_INVALID_ARG;
  // Deprecated entry, kept for the UNIFIED answer only; the rings are served by
  // daqiri_bridge_get_ring_buffer, which the API forwards RING_BUFFER to.
  if (context_type != UNIFIED)
    return CUDAQ_ERR_UNSUPPORTED;
  // No launch override: the host unified loop (--unified) or the library's
  // unified GPU kernel over get_gpu_dataplane drives this provider.
  auto *unified_ctx =
      reinterpret_cast<cudaq_unified_dispatch_ctx_t *>(out_context);
  unified_ctx->launch_fn = nullptr;
  unified_ctx->transport_ctx = nullptr;
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_get_ring_buffer(cudaq_realtime_bridge_handle_t handle,
                              cudaq_ringbuffer_t *out_ring) {
  if (!handle || !out_ring)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  // The ring shape only: under --unified the dispatcher's own thread drives
  // the wire (get_cpu_dataplane).
  if (ctx->unified)
    return CUDAQ_ERR_UNSUPPORTED;
  fill_ring(ctx, out_ring);
  return CUDAQ_OK;
}

// Unified data plane: the dispatcher's thread polls daqiri and publishes.
static cudaq_rx_status_t daqiri_dp_rx_poll(void *p, uint32_t *out_slot) {
  auto *ctx = static_cast<DaqiriBridgeContext *>(p);
  if (!ctx->connected.load(std::memory_order_acquire)) {
    if (ctx->connect_requested.exchange(false))
      connect_here(ctx);
    return CUDAQ_RX_EMPTY;
  }
  try {
    return datagram_receive(ctx, out_slot) ? CUDAQ_RX_READY : CUDAQ_RX_EMPTY;
  } catch (const std::exception &e) {
    std::cerr << "ERROR: daqiri bridge rx_poll: " << e.what() << std::endl;
  }
  return CUDAQ_RX_EMPTY;
}
static cudaq_status_t daqiri_dp_tx_publish(void *p, uint32_t slot) {
  auto *ctx = static_cast<DaqiriBridgeContext *>(p);
  if (slot >= ctx->options.slots ||
      !ctx->connected.load(std::memory_order_acquire))
    return CUDAQ_ERR_INVALID_ARG;
  try {
    send_response(ctx, slot);
  } catch (const std::exception &e) {
    std::cerr << "ERROR: daqiri bridge tx_publish: " << e.what() << std::endl;
    return CUDAQ_ERR_INTERNAL;
  }
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_get_cpu_dataplane(cudaq_realtime_bridge_handle_t handle,
                                cudaq_cpu_dataplane_t *out) {
  if (!handle || !out)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  if (!ctx->unified)
    return CUDAQ_ERR_UNSUPPORTED;
  fill_ring(ctx, &out->ring);
  out->ctx = ctx;
  out->rx_poll = daqiri_dp_rx_poll;
  out->tx_publish = daqiri_dp_tx_publish;
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_connect(cudaq_realtime_bridge_handle_t handle) {
  if (!handle)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  if (ctx->connected)
    return CUDAQ_OK;
  ctx->connect_failed = false;
  if (ctx->unified) {
    // The dispatcher's thread is already spinning in rx_poll (the consumer
    // starts its dispatcher before connecting); it performs the connect and
    // thereby becomes daqiri's owner thread.  Without a poller for a while,
    // connect here and let the caller's thread own the queues.
    ctx->connect_requested.store(true, std::memory_order_release);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ctx->connected && !ctx->connect_failed) {
      if (ctx->connect_requested.load(std::memory_order_acquire) &&
          std::chrono::steady_clock::now() > deadline) {
        if (ctx->connect_requested.exchange(false)) {
          std::cerr
              << "WARNING: daqiri bridge: no dispatcher polled within 2 s; "
                 "connecting on "
                 "the calling thread, which must then drive rx_poll/tx_publish"
              << std::endl;
          connect_here(ctx);
        }
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  } else {
    // Ring shape: the pump thread connects and then owns the data path.
    ctx->pump = std::thread([ctx] {
      connect_here(ctx);
      while (!ctx->running.load(std::memory_order_acquire)) {
        if (ctx->connect_failed)
          return; // destroy() before launch()
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      try {
        while (ctx->running.load(std::memory_order_relaxed)) {
          if (!pump_once(ctx)) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield");
#endif
          }
        }
      } catch (const std::exception &e) {
        std::cerr << "ERROR: daqiri bridge pump: " << e.what() << std::endl;
      }
    });
    while (!ctx->connected && !ctx->connect_failed)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (!ctx->connected) {
    if (ctx->pump.joinable())
      ctx->pump.join();
    return CUDAQ_ERR_INTERNAL;
  }
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_launch(cudaq_realtime_bridge_handle_t handle) {
  if (!handle)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  if (!ctx->connected)
    return CUDAQ_ERR_INTERNAL;
  ctx->running =
      true; // the ring pump starts moving; nothing to do when unified
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_disconnect(cudaq_realtime_bridge_handle_t handle) {
  if (!handle)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  ctx->running = false;
  ctx->connect_failed = true; // releases a pump still waiting for launch()
  if (ctx->pump.joinable())
    ctx->pump.join();
  ctx->connected = false;
  return CUDAQ_OK;
}

// The GPU data plane: the hooks' context and this library's device code.
// Served by the ring pump (no --unified), which raises and consumes the flags
// the kernel polls and writes.
static cudaq_status_t
daqiri_bridge_get_gpu_dataplane(cudaq_realtime_bridge_handle_t handle,
                                cudaq_gpu_dataplane_t *out) {
  if (!handle || !out)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  if (ctx->unified || !ctx->device_ctx)
    return CUDAQ_ERR_UNSUPPORTED;
  if (daqiri_bridge_device_code(&ctx->device_code) != 0)
    return CUDAQ_ERR_UNSUPPORTED;
  out->ctx = ctx->device_ctx;
  out->device_code = &ctx->device_code;
  out->device_code_count = 1;
  return CUDAQ_OK;
}

static cudaq_status_t
daqiri_bridge_get_endpoint_info(cudaq_realtime_bridge_handle_t handle,
                                char *buf, size_t buf_len) {
  if (!handle || !buf || !buf_len)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  const int n = std::snprintf(
      buf, buf_len,
      "transport=daqiri protocol=%s endpoint=\"%s\" shape=%s ring=pinned",
      ctx->protocol.c_str(), ctx->datagram->endpoint().c_str(),
      ctx->unified ? "unified" : "ring");
  return (n > 0 && size_t(n) < buf_len) ? CUDAQ_OK : CUDAQ_ERR_INVALID_ARG;
}

static cudaq_status_t
daqiri_bridge_get_ring_geometry(cudaq_realtime_bridge_handle_t handle,
                                uint32_t *out_num_slots,
                                uint32_t *out_slot_size) {
  if (!handle || !out_num_slots || !out_slot_size)
    return CUDAQ_ERR_INVALID_ARG;
  auto *ctx = reinterpret_cast<DaqiriBridgeContext *>(handle);
  *out_num_slots = ctx->options.slots;
  *out_slot_size = ctx->options.stride;
  return CUDAQ_OK;
}

cudaq_realtime_bridge_interface_t *cudaq_realtime_get_bridge_interface() {
  static cudaq_realtime_bridge_interface_t iface = {
      CUDAQ_REALTIME_BRIDGE_INTERFACE_VERSION,
      daqiri_bridge_create,
      daqiri_bridge_destroy,
      daqiri_bridge_get_transport_context,
      daqiri_bridge_connect,
      daqiri_bridge_launch,
      daqiri_bridge_disconnect,
      daqiri_bridge_get_cpu_dataplane,
      daqiri_bridge_get_endpoint_info,
      daqiri_bridge_get_ring_geometry,
      /*set_function_table=*/nullptr,
      daqiri_bridge_get_gpu_dataplane,
      daqiri_bridge_get_ring_buffer,
  };
  return &iface;
}

} // extern "C"
