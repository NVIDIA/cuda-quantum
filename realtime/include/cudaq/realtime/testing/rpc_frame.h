/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file rpc_frame.h
/// @brief Write an RPC request into a ring slot and read the response out of
///        one, with every request header field in the caller's hands.
///
/// Refusing a malformed frame is half of what a service is tested on, so no
/// field is hidden or defaulted: a frame the service must refuse is built with
/// the wrong field set, not requested through an override.

#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace cudaq::realtime::testing {

/// The request header fields a caller chooses.  `arg_len` follows from the
/// arguments and `ptp_timestamp` is 0.
struct RequestFields {
  std::uint32_t magic;
  std::uint32_t function_id;
  std::uint32_t request_id;
};

/// Write an `RPCHeader` followed by `args` verbatim at `slot`, and zero the
/// rest of its `capacity` bytes.  Returns the frame's size, or 0 when it does
/// not fit `capacity`, in which case nothing is written.
inline std::size_t write_request(std::uint8_t *slot, std::size_t capacity,
                                 const RequestFields &fields,
                                 std::string_view args) {
  const std::size_t size = sizeof(RPCHeader) + args.size();
  if (size > capacity)
    return 0;
  std::memset(slot, 0, capacity);

  RPCHeader header{};
  header.magic = fields.magic;
  header.function_id = fields.function_id;
  header.arg_len = static_cast<std::uint32_t>(args.size());
  header.request_id = fields.request_id;
  header.ptp_timestamp = 0;
  std::memcpy(slot, &header, sizeof(header));
  if (!args.empty())
    std::memcpy(slot + sizeof(header), args.data(), args.size());
  return size;
}

/// The response header at the start of `slot`.
inline RPCResponse read_response(const std::uint8_t *slot) {
  RPCResponse response{};
  std::memcpy(&response, slot, sizeof(response));
  return response;
}

/// The result bytes, which follow the response header in `slot`.
inline const std::uint8_t *response_result(const std::uint8_t *slot) {
  return slot + sizeof(RPCResponse);
}

} // namespace cudaq::realtime::testing
