/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file mgpu_handlers.cu
/// @brief The device handler of the multi-GPU tests (mgpu_protocol.h), and the
///        function table the test server serves it from.
///
/// INTERIM: the test server builds its device table by calling
/// setup_rpc_increment_function_table(), one entry, and has no way to be
/// handed another table.  mgpu-test-server is that server's source compiled
/// unchanged and linked with this file, which defines the same two symbols
/// for the `mgpu` handler instead of the increment.  Once the test server
/// takes an external function table, this file keeps the handler and drops
/// the borrowed symbol names.  One entry is all the server builds, so the
/// operations share one function id and the operation travels in MgpuArgs.
///
/// Every thread of the dispatch block calls the handler and thread 0's return
/// value is the status (DeviceRPCFunction).  The requests are small, so
/// thread 0 does all of the work and the others return at once.
///
/// Lane state lives in device globals of the module the handler runs in: one
/// server process serves one GPU, and the sources on it are kept apart by
/// stream.  Both dispatch shapes are served: the 3-kernel one from this
/// binary's module, the unified one from the module the dispatcher links at
/// run time (mgpu_init_state).

#include "driver_launch.h"
#include "mgpu_protocol.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_modes.h"
#include "cudaq/realtime/device_code/device_code.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

using cudaq::realtime::RPCHeader;
using cudaq::realtime::RPCResponse;

namespace {

struct Entry {
  std::uint64_t seq; // 0 free, otherwise request id + 1
  std::uint32_t len;
  std::uint32_t count;    // kFaninPush: senders summed so far
  std::uint32_t senders;  // kFaninPush: bitmask of senders summed
  std::uint32_t deferred; // 1 when the entry holds a kDeferred half
  std::uint8_t data[mgpu::kMaxData];
};

__device__ Entry g_mailbox[mgpu::kMaxStreams][mgpu::kMailboxDepth];
__device__ std::uint32_t g_pending[mgpu::kMaxStreams]; // kDeferred halves held
__device__ std::uint8_t g_uuid[16];

__device__ int reply(void *tx_slot, std::uint32_t stream, std::uint32_t kind,
                     const std::uint8_t *a, const std::uint8_t *b,
                     std::uint32_t len, int add_one) {
  auto *response = static_cast<RPCResponse *>(tx_slot);
  auto *result = reinterpret_cast<mgpu::MgpuResult *>(response + 1);
  result->kind = kind;
  result->magic = mgpu::kIdentityMagic;
  for (int i = 0; i < 16; ++i)
    result->uuid[i] = g_uuid[i];
  result->pending = g_pending[stream];
  result->len = len;
  auto *out = reinterpret_cast<std::uint8_t *>(result + 1);
  for (std::uint32_t i = 0; i < len; ++i)
    out[i] =
        static_cast<std::uint8_t>((a ? a[i] : 0) + (b ? b[i] : 0) + add_one);
  response->result_len = sizeof(mgpu::MgpuResult) + len;
  return 0;
}

} // namespace

__device__ int mgpu_handler(const void *rx_slot, void *tx_slot,
                            std::size_t slot_size) {
  if (threadIdx.x != 0)
    return 0;
  const auto *header = static_cast<const RPCHeader *>(rx_slot);
  const auto *args = reinterpret_cast<const mgpu::MgpuArgs *>(header + 1);
  const auto *in = reinterpret_cast<const std::uint8_t *>(args + 1);
  const std::uint32_t id = header->request_id;
  const std::uint32_t len = args->len;
  if (header->arg_len < sizeof(mgpu::MgpuArgs) ||
      header->arg_len < sizeof(mgpu::MgpuArgs) + len || len > mgpu::kMaxData ||
      slot_size < sizeof(RPCResponse) + sizeof(mgpu::MgpuResult) + len ||
      args->stream >= mgpu::kMaxStreams)
    return mgpu::kStatusBadRequest;
  const std::uint32_t stream = args->stream;
  Entry &e = g_mailbox[stream][id % mgpu::kMailboxDepth];
  std::uint32_t &pending = g_pending[stream];

  switch (args->op) {
  case mgpu::kIncrement:
    return reply(tx_slot, stream, mgpu::kFinal, in, nullptr, len, 1);

  case mgpu::kExchangeHalf:
  case mgpu::kDeferred: {
    const bool deferred = args->op == mgpu::kDeferred;
    if (e.seq != 0 || (deferred && pending >= mgpu::kMailboxDepth))
      return mgpu::kStatusBusy;
    for (std::uint32_t i = 0; i < len; ++i)
      e.data[i] = static_cast<std::uint8_t>(in[i] + 1);
    e.len = len;
    e.deferred = deferred;
    e.seq = std::uint64_t(id) + 1;
    if (deferred) {
      ++pending;
      return reply(tx_slot, stream, mgpu::kAck, nullptr, nullptr, 0, 0);
    }
    return reply(tx_slot, stream, mgpu::kPartial, e.data, nullptr, len, 0);
  }

  case mgpu::kExchangePeer:
  case mgpu::kDeferredPeer: {
    const bool deferred = args->op == mgpu::kDeferredPeer;
    if (e.seq != std::uint64_t(id) + 1 || e.deferred != (deferred ? 1u : 0u))
      return mgpu::kStatusNoHalf;
    if (e.len != len)
      return mgpu::kStatusBadRequest;
    e.seq = 0;
    if (deferred)
      --pending;
    return reply(tx_slot, stream, mgpu::kFinal, e.data, in, len, 0);
  }

  case mgpu::kFaninPush: {
    const std::uint32_t sender = args->aux, senders = args->count;
    if (senders == 0 || senders > mgpu::kMaxSenders || sender >= senders)
      return mgpu::kStatusBadRequest;
    if (e.seq == 0) {
      e.seq = std::uint64_t(id) + 1;
      e.len = len;
      e.count = 0;
      e.senders = 0;
      e.deferred = 0;
      for (std::uint32_t i = 0; i < len; ++i)
        e.data[i] = 0;
    } else if (e.seq != std::uint64_t(id) + 1) {
      return mgpu::kStatusBusy;
    }
    if (e.len != len || (e.senders & (1u << sender)))
      return mgpu::kStatusBadRequest;
    for (std::uint32_t i = 0; i < len; ++i)
      e.data[i] = static_cast<std::uint8_t>(e.data[i] + in[i]);
    e.senders |= 1u << sender;
    if (++e.count < senders)
      return reply(tx_slot, stream, mgpu::kAck, nullptr, nullptr, 0, 0);
    e.seq = 0;
    return reply(tx_slot, stream, mgpu::kFinal, e.data, nullptr, len, 0);
  }

  default:
    return mgpu::kStatusBadRequest;
  }
}

CUDAQ_REALTIME_EXPORT_DEVICE_FUNCTION(mgpu_handler)

// Sets the lane state of the module it runs in: the GPU's UUID (so a response
// names the GPU whose handler wrote it) and no deferred halves held.  In the
// 3-kernel shape that is this binary's own module; in the unified shape the
// dispatcher links the handler into a module of its own, whose globals only a
// kernel of that module reaches, so it is looked up there
// (cudaq_dispatcher_get_device_kernel) and launched like any other.
extern "C" __global__ void mgpu_init_state(std::uint32_t u0, std::uint32_t u1,
                                           std::uint32_t u2, std::uint32_t u3) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;
  const std::uint32_t words[4] = {u0, u1, u2, u3};
  std::memcpy(g_uuid, words, 16);
  for (std::uint32_t s = 0; s < mgpu::kMaxStreams; ++s)
    g_pending[s] = 0;
}

namespace {

constexpr std::uint32_t kFunctionId =
    cudaq::realtime::fnv1a_hash(mgpu::kFunctionName);

__host__ __device__ void fill_entry(cudaq_function_entry_t &e, void *handler) {
  std::memset(&e, 0, sizeof(e));
  e.handler.device_fn_ptr = handler;
  e.function_id = kFunctionId;
  e.dispatch_mode = CUDAQ_DISPATCH_DEVICE_CALL;
  e.schema.num_args = 1;
  e.schema.num_results = 1;
  e.schema.args[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  e.schema.results[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
}

__global__ void init_function_table_kernel(cudaq_function_entry_t *entries) {
  if (threadIdx.x == 0 && blockIdx.x == 0)
    fill_entry(entries[0], reinterpret_cast<void *>(&mgpu_handler));
}

// The current GPU's UUID as mgpu_init_state's arguments.  The test server
// selects no device; the GPU is the one CUDA_VISIBLE_DEVICES leaves it,
// device 0.
bool uuid_words(std::uint32_t (&words)[4]) {
  int device = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&prop, device) != cudaSuccess)
    return false;
  std::memcpy(words, prop.uuid.bytes, 16);
  return true;
}

} // namespace

// INTERIM, see the file comment: the name the test server calls for its
// device table (3-kernel shape).
extern "C" void
setup_rpc_increment_function_table(cudaq_function_entry_t *d_entries) {
  std::uint32_t w[4];
  if (!uuid_words(w)) {
    std::fprintf(stderr, "mgpu: cannot read the GPU identity\n");
    return;
  }
  mgpu_init_state<<<1, 1>>>(w[0], w[1], w[2], w[3]);
  init_function_table_kernel<<<1, 1>>>(d_entries);
  cudaDeviceSynchronize();
}

// INTERIM, as above (unified shape): the handler's address and the lane state
// both in the module the dispatcher links.
extern "C" cudaq_status_t
setup_rpc_increment_function_table_linked(cudaq_function_entry_t *d_entries,
                                          cudaq_dispatcher_t *dispatcher) {
  void *fn = nullptr;
  cudaKernel_t init = nullptr;
  std::uint32_t w[4];
  cudaq_status_t status =
      cudaq_dispatcher_get_device_handler(dispatcher, "mgpu_handler", &fn);
  if (status == CUDAQ_OK)
    status = cudaq_dispatcher_get_device_kernel(dispatcher, "mgpu_init_state",
                                                &init);
  if (status != CUDAQ_OK) {
    std::fprintf(stderr, "mgpu: linked module lookup failed (%d)\n",
                 static_cast<int>(status));
    return status;
  }
  if (!uuid_words(w))
    return CUDAQ_ERR_CUDA;
  void *args[] = {&w[0], &w[1], &w[2], &w[3]};
  CUlaunchConfig launch{};
  launch.gridDimX = launch.gridDimY = launch.gridDimZ = 1;
  launch.blockDimX = launch.blockDimY = launch.blockDimZ = 1;
  status = cudaq::realtime::testing::launch_kernel_ex(&launch, init, args);
  if (status != CUDAQ_OK)
    return status;
  if (cudaDeviceSynchronize() != cudaSuccess)
    return CUDAQ_ERR_CUDA;
  cudaq_function_entry_t entry;
  fill_entry(entry, fn);
  return cudaMemcpy(d_entries, &entry, sizeof(entry), cudaMemcpyHostToDevice) ==
                 cudaSuccess
             ? CUDAQ_OK
             : CUDAQ_ERR_CUDA;
}
