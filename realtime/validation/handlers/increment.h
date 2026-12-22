/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file increment.h
/// @brief The caller's side of the `rpc_increment` handler: its function id, a
///        well-formed request, and a check of its result.  Independent of
///        transport and of `gtest`.  The service's side is in
///        increment_host.cpp and increment_device.cu.
///
/// Every handler's `<name>.h` in this directory has the same shape, a
/// namespace named for the handler holding `kName`, `kFunctionId`, `request()`
/// and `check_result()`, so code that runs several handlers can treat them
/// alike.

#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/testing/rpc_frame.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace cudaq::realtime::testing::increment {

/// The name the service registers the handler under and reports on `READY`.
inline constexpr const char *kName = "rpc_increment";
inline constexpr std::uint32_t kFunctionId = fnv1a_hash(kName);

/// A well-formed request for this handler.
inline RequestFields request(std::uint32_t request_id) {
  return RequestFields{RPC_MAGIC_REQUEST, kFunctionId, request_id};
}

/// Check the response to a request that carried `args`: status 0, and a result
/// of every byte of `args` plus one.  Returns an empty string on a match,
/// otherwise what differs.
inline std::string check_result(const RPCResponse &response,
                                const std::uint8_t *result,
                                std::string_view args) {
  if (response.status != 0)
    return "status " + std::to_string(response.status) + ", expected 0";
  if (response.result_len != args.size())
    return "result_len " + std::to_string(response.result_len) + ", expected " +
           std::to_string(args.size());
  std::string expected(args.size(), '\0');
  for (std::size_t i = 0; i < args.size(); ++i)
    expected[i] = static_cast<char>(args[i] + 1);
  const std::string actual(reinterpret_cast<const char *>(result), args.size());
  if (actual != expected)
    return "result \"" + actual + "\", expected \"" + expected + "\"";
  return {};
}

} // namespace cudaq::realtime::testing::increment
