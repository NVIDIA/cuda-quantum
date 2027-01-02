/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file daqiri_bridge_device.cu
/// @brief The daqiri bridge's GPU data plane: the three device hooks the
/// unified GPU dispatch kernel calls (unified_device_transport.cuh), and the
/// host helpers that build their context and hand over this library's
/// relocatable device code.
///
/// The GPU cannot poll daqiri's completion queue, so this is a CPU-assist
/// data plane: the provider's pump thread turns each arrival (a UDP datagram
/// copied into the ring) into a raised `rx_flags[slot]` in mapped pinned host
/// memory and sends the TX slot whose `tx_flags[slot]` the kernel raised; the
/// kernel polls the flags at system scope.  The request bytes are
/// read from the provider's pinned ring; the response is written into a
/// mapped pinned TX slot the CPU can send from.  One hop CPU->GPU and one hop GPU->CPU per request.
#include "cudaq/realtime/daemon/bridge/bridge_interface.h"
#include "cudaq/realtime/daemon/dispatcher/unified_device_transport.cuh"
#include "cudaq/realtime/device_code/device_code_reader.h"
#include "daqiri_bridge_device.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace {
struct daqiri_session {
  daqiri_dev_ctx *ctx;
  volatile int *shutdown_flag;
};
static_assert(sizeof(daqiri_session) <= CUDAQ_DEV_TRANSPORT_SESSION_BYTES &&
                  alignof(daqiri_session) <= CUDAQ_DEV_TRANSPORT_SESSION_ALIGN,
              "daqiri_session must fit the kernel's session storage");

__device__ __forceinline__ std::uint64_t load_acquire_sys(const volatile std::uint64_t *p) {
  std::uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void store_release_sys(volatile std::uint64_t *p, std::uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
} // namespace

extern "C" __device__ void *cudaq_dev_enter_kernel(void *storage, void *ctx,
                                                   volatile int *shutdown_flag) {
  auto *s = static_cast<daqiri_session *>(storage);
  s->ctx = static_cast<daqiri_dev_ctx *>(ctx);
  s->shutdown_flag = shutdown_flag;
  return s->ctx ? s : nullptr;
}

extern "C" __device__ cudaq_rx_dev_status_t
cudaq_dev_rx_poll(void *session, void **out_request, void **out_response) {
  auto *s = static_cast<daqiri_session *>(session);
  daqiri_dev_ctx *ctx = s->ctx;
  // Requests arrive in slot order (the peer writes slot seq % slots); the
  // cursor lives in the context so a relaunched kernel resumes where it was.
  const std::uint32_t slot = ctx->cursor;
  unsigned spins = 0;
  while (load_acquire_sys(&ctx->rx_flags[slot]) == 0) {
    // The shutdown flag is host memory: poll it rarely.
    if ((++spins & 255) == 0 && *s->shutdown_flag) return CUDAQ_RX_DEV_SHUTDOWN;
  }
  *out_request = ctx->rx_data + static_cast<std::size_t>(slot) * ctx->slot_size;
  *out_response = ctx->tx_data + static_cast<std::size_t>(slot) * ctx->slot_size;
  ctx->cursor = (slot + 1) % ctx->num_slots;
  return CUDAQ_RX_DEV_READY;
}

extern "C" __device__ void cudaq_dev_tx_publish(void *session, void *response) {
  auto *s = static_cast<daqiri_session *>(session);
  const daqiri_dev_ctx *ctx = s->ctx;
  const auto slot = static_cast<std::uint32_t>(
      (static_cast<std::uint8_t *>(response) - ctx->tx_data) / ctx->slot_size);
  // The response bytes (mapped host memory) must be visible to the CPU
  // before the flag; the release store orders them at system scope.
  __threadfence_system();
  ctx->rx_flags[slot] = 0; // the slot may be re-announced
  store_release_sys(&ctx->tx_flags[slot], 1);
}

//==============================================================================
// Host helpers (compiled into this library, so the device-code reader sees
// this binary's relocatable code)
//==============================================================================

extern "C" int daqiri_bridge_device_code(cudaq_device_image_t *image) {
  return cudaq_device_code_of_this_binary(image) == CUDAQ_OK ? 0 : -1;
}

extern "C" daqiri_dev_ctx *daqiri_bridge_device_ctx_create(const daqiri_dev_ctx *host_copy) {
  daqiri_dev_ctx *d = nullptr;
  if (cudaMalloc(&d, sizeof(*d)) != cudaSuccess) return nullptr;
  if (cudaMemcpy(d, host_copy, sizeof(*d), cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(d);
    return nullptr;
  }
  return d;
}

extern "C" void daqiri_bridge_device_ctx_destroy(daqiri_dev_ctx *d) { cudaFree(d); }
