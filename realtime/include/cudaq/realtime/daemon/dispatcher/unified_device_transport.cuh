/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file unified_device_transport.cuh
/// @brief Device-side data-plane a transport provides to the unified GPU
/// dispatch kernel.
///
/// The unified kernel (`unified_dispatch_kernel.cu`) does RDMA RX, RPC dispatch
/// and RDMA TX in one persistent kernel, a single block of `threads_per_block`
/// threads.  Everything transport-specific reaches it through the three
/// `__device__` hooks below plus an opaque `void *ctx`, so the loop itself
/// compiles with no transport headers -- no DOCA, no verbs, no mlx5.
///
/// `rx_poll` and `tx_publish` deliberately mirror `cudaq_cpu_rx_poll_fn_t` and
/// `cudaq_cpu_tx_publish_fn_t` in `bridge/bridge_interface.h`, which serve the
/// equivalent host-side loop.  The one behavioural difference is documented on
/// `cudaq_dev_rx_poll`.
///
/// THREADING.  Exactly one thread calls the hooks: thread 0 of the single
/// block.  The other threads only run DEVICE_CALL handlers; while thread 0 is
/// inside a hook they are parked in the kernel's own __syncthreads().  A hook
/// must therefore not use block- or warp-wide barriers (__syncthreads,
/// __syncwarp, the DOCA *_warp helpers): a warp barrier would never complete
/// and a block barrier would collide with the one the block is waiting in.
/// `__shared__` state a transport declares is touched by thread 0 only.
/// A dispatch kernel the application launches itself
/// (cudaq_dispatcher_set_unified_launch) keeps the rule in whatever grid it
/// runs: one thread, the same for the whole launch, calls the hooks, so a hook
/// must not use cluster- or grid-wide barriers either.
///
/// LINKAGE.  These are `extern __device__` functions with fixed names, NOT
/// function pointers: a device function pointer is only valid inside the
/// module that defines it, so the implementations must be linked into the
/// same CUDA module as the kernel.  The same holds for the DEVICE_CALL
/// handlers the kernel reaches through the function table.  The dispatcher
/// does that link at run time, with nvJitLink: the transport builds its hooks
/// with -rdc into its bridge library and hands that relocatable code over
/// through `cudaq_gpu_dataplane_t`, so a device data plane is selected at run
/// time like any other bridge.  Built as LTO-IR, the hooks are inlined into
/// the kernel; see realtime/docs/device_code_contract.md.

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// Result of a device-side RX poll.
///
/// Deliberately not `cudaq_rx_status_t`, which the host data plane uses: that
/// enum carries CUDAQ_RX_EMPTY for "nothing yet, ask again", which a blocking
/// poll can never mean.  Keeping the types apart makes the value the device
/// contract forbids impossible to return, rather than something the dispatch
/// loop has to detect and reject.
typedef enum {
  CUDAQ_RX_DEV_READY = 0,    ///< A request is ready in `*out_frame`
  CUDAQ_RX_DEV_SHUTDOWN = 1, ///< Shutdown signalled; leave the loop
} cudaq_rx_dev_status_t;

/// Size and alignment of the session storage the kernel hands to
/// `cudaq_dev_enter_kernel`.  A transport's session must fit; check it with a
/// static_assert.
#define CUDAQ_DEV_TRANSPORT_SESSION_BYTES 256
#define CUDAQ_DEV_TRANSPORT_SESSION_ALIGN 16

/// Open the transport's device-side session.  Called once per launch, by
/// thread 0 (see THREADING), at kernel entry before any other hook.
///
/// The implementation materialises whatever state it needs (derived handles,
/// cursors) from `ctx` into `storage`.  The other two hooks receive `storage`
/// itself as their session.
///
///   - `storage`       : CUDAQ_DEV_TRANSPORT_SESSION_BYTES of kernel-local
///                       memory, aligned to CUDAQ_DEV_TRANSPORT_SESSION_ALIGN,
///                       valid for the kernel's lifetime.  Kernel-local rather
///                       than `__shared__` so that, once the hooks are inlined
///                       (device LTO), the session's fields can live in
///                       registers instead of being reloaded around every
///                       volatile access in the poll loop.  State that must be
///                       in shared memory the transport declares itself.
///   - `ctx`           : device-accessible transport context, forwarded
///                       verbatim from the launch wrapper.  Opaque here.
///   - `shutdown_flag` : device-visible flag `cudaq_dispatcher_stop` writes.
///                       The transport retains it, because `rx_poll` blocks
///                       and is therefore the only place it can be observed.
///
/// Returns `storage`, or `nullptr` if the transport cannot run (the kernel
/// then exits immediately).  Any other non-null value is treated as `storage`:
/// the kernel passes the storage, not the returned pointer, so that the
/// session can stay in registers.
extern __device__ void *cudaq_dev_enter_kernel(void *storage, void *ctx,
                                               volatile int *shutdown_flag);

/// Claim the next inbound request, and the frame its response goes in.
///
/// Behavior: block until a request is ready, then point `*out_request` at its
/// RPC header and `*out_response` at the TX frame paired with it, and return
/// CUDAQ_RX_DEV_READY.  Return CUDAQ_RX_DEV_SHUTDOWN instead, leaving both
/// outputs unchanged, once the shutdown flag handed to
/// `cudaq_dev_enter_kernel` is set, or once the transport can receive no more
/// requests (a connection error, for example).
/// Frames the transport itself cannot dispatch (bad descriptors, out-of-range
/// slots) are recycled internally and never surface.
///
/// The two frames are distinct: the request stays intact while the handler
/// writes its result, as on every other dispatch path.  Frame pointers, not
/// slot indices, are the handles: they are what the loop must dereference,
/// and handing them over directly keeps the transport's slot addressing --
/// bases, strides, count -- private inside `ctx`.  Pass the response back
/// verbatim to `tx_publish`.  Both frames MUST be global memory (device
/// memory, or mapped host memory through its device pointer); the kernel
/// tells the compiler so, which lets the transport's send issue the frame
/// loads without ordering them after its own shared-memory stores.
///
/// Contract: MUST observe the shutdown flag while it waits, since the dispatch
/// loop cannot check it meanwhile.  Blocking here is intentional and is the
/// one divergence from `cudaq_cpu_rx_poll_fn_t`, which must not block: the
/// host loop checks the shutdown flag between polls, whereas this path runs
/// device calls only and has no other work to interleave.  Returning on every
/// empty poll would also put a cross-TU call in the spin, so the wait stays
/// inside the implementation.
extern __device__ cudaq_rx_dev_status_t cudaq_dev_rx_poll(void *session,
                                                          void **out_request,
                                                          void **out_response);

/// Transmit the response the dispatch loop has written into `response`, and
/// return the receive credit of the request it answers to the transport.
///
/// Behavior: whatever it takes to put the frame on the wire -- ordering
/// fences, descriptor preparation, ringing the doorbell -- plus re-arming the
/// slot to receive again.  Coupling the two is what keeps the transport's
/// receive bookkeeping out of the dispatch loop; it is also why a frame may
/// not be dropped silently.
///
/// Contract: `response` MUST be a response frame `rx_poll` handed out, and
/// MUST be passed here exactly once -- INCLUDING for requests the dispatcher
/// could not dispatch (unknown function, bad framing), whose response frame
/// must still be written so that stale bytes never go on the wire.  Skipping
/// one leaks that slot's receive credit, and the transport stalls once every
/// slot has leaked.
extern __device__ void cudaq_dev_tx_publish(void *session, void *response);

#ifdef __cplusplus
}
#endif
