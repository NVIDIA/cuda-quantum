/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file gpu_roce_unified_transport.cu
/// @brief GpuRoceTransceiver/DOCA implementation of the unified dispatch
/// device data plane (gpu_roce_device_transport.cuh), which the bridge's
/// adapters in gpu_roce_device_hooks.cu hand to the unified dispatch kernel.
/// It includes no CUDA-Q realtime header.
///
/// This is the only TU in the unified path that sees DOCA.  The kernel itself
/// lives in dispatcher/unified_dispatch_kernel.cu, compiled without any DOCA
/// or HSB include path; it reaches the wire exclusively through the three
/// hooks below.  They are built with -rdc into the bridge library, which hands
/// them to the dispatcher through get_gpu_dataplane; the dispatcher links them
/// with the kernel and the consumer's handlers at run time.
///
/// Two TX paths selected at runtime via the use_bf flag:
///   dGPU: send_bf (BlueFlame, shared-memory WQE) -- lowest latency.
///   iGPU: send (NIC_HANDLER_AUTO -> CPU proxy) -- required because the
///         GPU cannot ring the NIC doorbell directly on integrated GPUs.
///

#include "gpu_roce_device_transport.cuh"
#include "cudaq/realtime/daemon/bridge/gpu_roce/gpu_roce_doca_transport_ctx.h"
#include <cstdint>
#include <cuda_runtime.h>
#include "gpu_roce_transceiver.cuh"

//==============================================================================
// Device-side session
//
// Holds what were kernel locals before the transport split: the derived DOCA
// handles and the RX/TX cursors.  Built in the kernel's local session storage
// (see gpu_roce_dev_enter_kernel), which keeps it in registers once the hooks
// are inlined, so it must stay trivially constructible -- no member
// initializers, no constructors.  The BlueFlame WQE is the one piece that has
// to be in shared memory; the session only points at it.
//==============================================================================

namespace {

struct gpu_roce_session {
  struct doca_gpu_dev_verbs_qp *qp;
  struct doca_gpu_dev_verbs_cq *cq_rq;
  std::uint8_t *cqe;
  std::uint32_t cqe_mask;

  std::uint8_t *rx_buf;
  std::size_t rx_stride_sz;
  std::uint32_t rx_stride_num;
  std::uint8_t *tx_buf;
  std::size_t tx_stride_sz;
  std::size_t frame_size;

  int use_bf;      ///< Non-zero: BlueFlame TX (dGPU)
  bool use_inline; ///< Frame fits in an inline WQE

  volatile int *shutdown_flag;
  /// Completion polls so far, across requests: poll_receive reads the
  /// shutdown flag once every kShutdownPollInterval of them.
  std::uint32_t polls;

  doca_gpu_dev_verbs_ticket_t cq_ticket;
  std::uint64_t sq_wqe_idx;

  /// Pre-built send WQE for the BlueFlame path, in shared memory.  `send_bf`
  /// indexes it by threadIdx.x, which is always 0 here: the hooks run on
  /// thread 0 only (THREADING in unified_device_transport.cuh).
  struct doca_gpu_dev_verbs_wqe *wqe_sh;
};

static_assert(sizeof(gpu_roce_session) <= GPU_ROCE_DEV_SESSION_BYTES &&
                  alignof(gpu_roce_session) <= GPU_ROCE_DEV_SESSION_ALIGN,
              "gpu_roce_session must fit the kernel's session storage");

/// Completion polls between two reads of the shutdown flag, which the host
/// writes.
constexpr std::uint32_t kShutdownPollInterval = 1024;

/// Spin-poll the CQE owner bit with periodic shutdown_flag checks.  Inlines
/// the DOCA CQ state update (fence + consumer-index advance) to avoid the
/// double CQE read that calling poll_cq_at would cause.  Returns UINT32_MAX
/// on shutdown or on an error CQE; otherwise returns the stride from the CQE
/// immediate field.
__device__ inline std::uint32_t poll_receive(gpu_roce_session &s) {
  auto *cqe64 = reinterpret_cast<struct mlx5_cqe64 *>(
      s.cqe + ((s.cq_ticket & s.cqe_mask) * DOCA_GPUNETIO_VERBS_CQE_SIZE));
  std::uint32_t cqe_num = s.cqe_mask + 1;
  std::uint8_t opown;
  do {
    // Count every poll, the ones that find a request too, and read the flag
    // before the CQE: with a request ready at every poll, the kernel still
    // sees the flag, and leaves without taking the request.
    if ((++s.polls % kShutdownPollInterval) == 0 && *s.shutdown_flag)
      return UINT32_MAX;
    opown = doca_gpu_dev_verbs_load_relaxed_sys_global(
        reinterpret_cast<std::uint8_t *>(&cqe64->op_own));
  } while ((opown & MLX5_CQE_OWNER_MASK) ^ !!(s.cq_ticket & cqe_num));
  // An error CQE: the QP is in the error state, which completes every receive
  // posted from now on with an error too, so no request can come anymore.
  // Its immediate is not a page index.  Leave as on shutdown, without taking
  // the CQE.
  if ((opown >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT) == MLX5_CQE_RESP_ERR)
    return UINT32_MAX;
  doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
  doca_gpu_dev_verbs_atomic_max<std::uint64_t,
                                DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
      &s.cq_rq->cqe_ci, s.cq_ticket + 1);
  return doca_gpu_dev_verbs_bswap32(cqe64->imm_inval_pkey) & 0xFFF;
}

/// Hand the NIC back the receive WQE just consumed and step the completion
/// cursor to the next one.  The doorbell goes WQE_NUM past the consumed count,
/// so every WQE of the queue stays posted, as start() left them: one posted
/// only a single WQE ahead leaves none between a request's arrival and its
/// repost, and UC silently drops a request that lands then.
__device__ inline void recycle_receive(gpu_roce_session &s) {
  s.sq_wqe_idx++;
  repost_receive(s.qp, s.sq_wqe_idx + WQE_NUM - 1);
  s.cq_ticket = s.sq_wqe_idx;
}

/// Post a NOP at the send index of a request that has no response.  The sends
/// go out in index order: doca_gpu_dev_verbs_mark_wqes_ready(), in send_bf()
/// and send(), waits until the index before is posted.  Only this thread
/// posts, so a send index left out would block every later send forever.
__device__ inline void post_nop(gpu_roce_session &s) {
  if (s.use_bf)
    send_bf_nop(s.qp, s.wqe_sh, s.sq_wqe_idx);
  else
    send_nop(s.qp, s.sq_wqe_idx);
}

} // namespace

//==============================================================================
// Device data-plane hooks
//==============================================================================

extern "C" __device__ void *
gpu_roce_dev_enter_kernel(void *storage, void *ctx,
                          volatile int *shutdown_flag) {
  // Statically allocated per block.  Declaring it here rather than in the
  // kernel is what keeps doca_gpu_dev_verbs_wqe out of the core TU.
  __shared__ alignas(16) struct doca_gpu_dev_verbs_wqe wqe_sh;

  auto &s = *static_cast<gpu_roce_session *>(storage);
  s.wqe_sh = &wqe_sh;

  auto *tctx = static_cast<gpu_roce_doca_transport_ctx *>(ctx);
  if (tctx == nullptr)
    return nullptr;

  auto *qp = static_cast<struct doca_gpu_dev_verbs_qp *>(tctx->gpu_dev_qp);
  if (qp == nullptr)
    return nullptr;

  s.qp = qp;
  s.cq_rq = doca_gpu_dev_verbs_qp_get_cq_rq(qp);
  s.cqe = reinterpret_cast<std::uint8_t *>(
      __ldg(reinterpret_cast<uintptr_t *>(&s.cq_rq->cqe_daddr)));
  s.cqe_mask = __ldg(&s.cq_rq->cqe_num) - 1;

  s.rx_buf = tctx->rx_ring_data;
  s.rx_stride_sz = tctx->rx_ring_stride_sz;
  s.rx_stride_num = tctx->rx_ring_stride_num;
  s.tx_buf = tctx->tx_ring_data;
  s.tx_stride_sz = tctx->tx_ring_stride_sz;
  s.frame_size = tctx->frame_size;

  s.use_bf = tctx->use_bf;
  s.use_inline = (tctx->frame_size <= MAX_SEND_INLINE_WQE);
  s.shutdown_flag = shutdown_flag;
  s.polls = 0;

  // start() after stop() launches the kernel again on the same QP, so resume
  // where the last launch left: 0 on the first one.  Each request taken got
  // one send or one NOP, at the send index equal to its completion index,
  // and poll_receive() leaves without taking a CQE.  So the sends posted,
  // which the QP counts in sq_ready_index, are also the CQEs taken.
  s.sq_wqe_idx = qp->sq_ready_index;
  s.cq_ticket = s.sq_wqe_idx;

  // Receive WQEs are pre-posted by the host (GpuRoceTransceiverPrepareKernel
  // in start() on dGPU, or gpu_roce_prepare_receive_send() on iGPU).  Sends
  // read from the TX ring, so its key is the one the WQE needs: the BlueFlame
  // WQE in shared memory gets it here, and on iGPU,
  // gpu_roce_prepare_receive_send() gave it to the WQEs of the send queue.
  // Do not call prepare_receive_send() here: it would post a 65th receive to
  // the queue of 64.  DOCA waits for the first request before it posts that
  // receive, so the kernel could not stop without traffic, and 65 requests
  // could then complete before the kernel reads the first completion, which
  // the 65th would overwrite.
  if (s.use_bf)
    prepare_send_shared(qp, s.wqe_sh, s.frame_size, tctx->tx_ring_mkey);

  return &s;
}

extern "C" __device__ gpu_roce_dev_rx_status_t
gpu_roce_dev_rx_poll(void *session, void **out_request, void **out_response) {
  auto &s = *static_cast<gpu_roce_session *>(session);

  while (true) {
    std::uint32_t stride = poll_receive(s);
    // Only reachable once the shutdown flag is set, or once the QP has failed
    // and no request can come anymore; poll_receive spins otherwise.
    if (stride == UINT32_MAX)
      return GPU_ROCE_DEV_RX_SHUTDOWN;

    // An out-of-range stride addresses no slot, so there is nothing to
    // dispatch: post a NOP at its send index, recycle the receive WQE and
    // keep waiting rather than surface a frame the caller could not read.
    if (stride >= s.rx_stride_num) {
      post_nop(s);
      recycle_receive(s);
      continue;
    }

    auto *request =
        s.rx_buf + static_cast<std::uint64_t>(stride) * s.rx_stride_sz;
    auto *response =
        s.tx_buf + static_cast<std::uint64_t>(stride) * s.tx_stride_sz;
    // Both rings are device global memory.  The pointers reach the kernel
    // through the context, so without this they stay generic, and send_bf's
    // inline copy must order each frame load after the previous shared-memory
    // WQE store instead of issuing them together.
    __builtin_assume(__isGlobal(request));
    __builtin_assume(__isGlobal(response));
    *out_request = request;
    *out_response = response;
    return GPU_ROCE_DEV_RX_READY;
  }
}

extern "C" __device__ void gpu_roce_dev_tx_publish(void *session,
                                                   void *response) {
  auto &s = *static_cast<gpu_roce_session *>(session);

  // The send descriptor wants the response's offset into the TX ring's
  // registered region (registered at IOVA 0), which rx_poll already turned
  // into an address; recover it by difference rather than keeping a parallel
  // slot index.
  auto buffer_addr = static_cast<std::uint64_t>(
      static_cast<std::uint8_t *>(response) - s.tx_buf);

  if (s.use_bf) {
    // dGPU: send first, then repost.  Reposting before send adds ~400ns by
    // serializing a PCIe write ahead of BlueFlame.
    if (!s.use_inline) {
      send_bf<GPU_ROCE_MAX_FRAME_SIZE_0B>(s.qp, s.wqe_sh, s.sq_wqe_idx,
                                          buffer_addr);
    } else {
      send_bf<GPU_ROCE_MAX_FRAME_SIZE_44B>(
          s.qp, s.wqe_sh, s.sq_wqe_idx,
          reinterpret_cast<std::uint64_t>(response));
    }
    recycle_receive(s);
  } else {
    // iGPU: repost first, then send.  The CPU proxy may batch doorbell
    // writes, so ensure the NIC has a fresh receive WQE before any delay.
    recycle_receive(s);
    if (!s.use_inline) {
      send<GPU_ROCE_MAX_FRAME_SIZE_0B>(s.qp, s.sq_wqe_idx - 1, buffer_addr);
    } else {
      send<GPU_ROCE_MAX_FRAME_SIZE_44B>(
          s.qp, s.sq_wqe_idx - 1, reinterpret_cast<std::uint64_t>(response));
    }
  }
}
