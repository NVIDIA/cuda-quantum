/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file mgpu_protocol.h
/// @brief What the multi-GPU tests and their handlers (mgpu_handlers.cu) agree
///        on: the arguments and results of the one `mgpu` RPC.
///
/// Every lane is one test-server process with one gpu_roce bridge on one GPU,
/// reached by the test through its own `ServiceLink`; a test has one lane per
/// GPU it uses, and its sources share that lane as streams.  A request's
/// arguments start with an `MgpuArgs` naming the operation; a successful
/// response's result starts with an `MgpuResult` carrying the identity of the
/// GPU that ran the handler, read from that GPU's memory:
///
///   request  = RPCHeader | MgpuArgs | data[len]
///   response = RPCResponse | MgpuResult | data[len]     (status 0)
///   response = RPCResponse                               (status != 0)
///
/// A GPU cannot send to another GPU's bridge (gpu_roce sends RDMA SEND and
/// receives only RDMA WRITE with immediate), and a handler can only answer the
/// request it was given.  So the coupled scenarios take two steps, and the
/// test carries the data between them through its rings:
///
///   VAL-3 exchange   kExchangeHalf(x) to A and kExchangeHalf(y) to B; each
///                    keeps its half h = arg + 1 and answers it (kPartial).
///                    The test posts kExchangePeer(h_B) to A and
///                    kExchangePeer(h_A) to B; each answers h_A + h_B
///                    (kFinal) and frees its entry.
///   VAL-4 fan-in     kIncrement(x_s) to each sender s answers x_s + 1; the
///                    test posts kFaninPush(x_s + 1) for each sender to the
///                    combining GPU, which answers kAck until the last one,
///                    then the sum over senders (kFinal).
///   AC-4 deferred    kDeferred(x) to A keeps A's half and answers kAck at
///                    once, or status kStatusBusy with no side effects when
///                    its stream holds kMailboxDepth exchanges on A or the
///                    entry for that id is taken.  A serves other requests in
///                    the meantime.  The test posts kDeferredPeer(h_B) once B
///                    answered its half; A then answers h_A + h_B (kFinal).
///
/// Ordering: a lane's ring is FIFO and its dispatcher serves one request at a
/// time, so a kExchangePeer posted after the lane's own kExchangeHalf for the
/// same id always finds the half there.  The test posts both halves of an id
/// before it can see either answer, which guarantees that order.
///
/// Mailboxes: a lane keeps the halves it waits on in kMailboxDepth entries per
/// stream, entry `id % kMailboxDepth`.  A half that would overwrite an entry
/// still in use is refused with kStatusBusy and changes nothing, so a source
/// window of more than kMailboxDepth ids in flight fails loudly instead of
/// corrupting a sum.  All sums are bytewise modulo 256.

#include <cstddef>
#include <cstdint>

namespace mgpu {

/// Name hashed (FNV-1a) into the RPC function_id.
inline constexpr const char *kFunctionName = "mgpu";

enum Op : std::uint32_t {
  kIncrement = 1,
  kExchangeHalf = 2,
  kExchangePeer = 3,
  kFaninPush = 4,
  kDeferred = 5,
  kDeferredPeer = 6,
};

/// First bytes of the arguments.  `stream` selects the mailboxes (the source,
/// 0 .. kMaxStreams - 1).  `aux` is the sender index and `count` the number of
/// senders (kFaninPush); zero otherwise.
struct MgpuArgs {
  std::uint32_t op;
  std::uint32_t stream;
  std::uint32_t aux;
  std::uint32_t count;
  std::uint32_t len; ///< data bytes that follow
  std::uint32_t reserved;
};
static_assert(sizeof(MgpuArgs) == 24, "MgpuArgs is a wire format");

/// 'MGID', marks a well-formed identity record.
inline constexpr std::uint32_t kIdentityMagic = 0x4449474du;

enum Kind : std::uint32_t { kFinal = 1, kPartial = 2, kAck = 3 };

/// First bytes of a successful result.  The UUID is what the test checks:
/// device ordinals repeat and are renumbered by CUDA_VISIBLE_DEVICES.
struct MgpuResult {
  std::uint32_t kind;
  std::uint32_t magic;
  std::uint8_t uuid[16];
  std::uint32_t pending; ///< deferred exchanges the stream holds after this
  std::uint32_t len;     ///< data bytes that follow
};
static_assert(sizeof(MgpuResult) == 32, "MgpuResult is a wire format");

/// Status of a refused request: no state changed, no result.
inline constexpr int kStatusBusy = 2;
/// Status of a peer half with no matching half on the lane.
inline constexpr int kStatusNoHalf = 3;
/// Status of a malformed request (bad op, length, or sender index).
inline constexpr int kStatusBadRequest = 4;

inline constexpr std::uint32_t kMailboxDepth = 64;
inline constexpr std::uint32_t kMaxStreams = 8;
inline constexpr std::uint32_t kMaxData = 96;
inline constexpr std::uint32_t kMaxSenders = 32;

/// gpu_roce geometry every lane uses: frames are sizeof(RPCHeader) +
/// kPayloadSize bytes both ways, so request and result both fit.
inline constexpr std::size_t kSlotSize = 256;
inline constexpr std::size_t kPayloadSize = sizeof(MgpuResult) + kMaxData;
static_assert(sizeof(MgpuArgs) + kMaxData <= kPayloadSize);

} // namespace mgpu
