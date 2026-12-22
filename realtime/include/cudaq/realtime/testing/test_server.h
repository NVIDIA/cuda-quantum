/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file test_server.h
/// @brief What a test needs to know about the test server
///        (`unittests/test_server/`): its command line and the two lines it
///        prints.
///
/// The server takes two namespaces separated by `--`: its own options before,
/// the bridge's after, forwarded verbatim.  `test_server_argv` is the one place
/// that puts that boundary.
///
/// The `READY` line describes the endpoint in `key=value` fields, which
/// `ServerProcess` (`server_process.h`) parses, among them the handlers the
/// server serves (`handlers_field`).  The `PROCESSED` line is printed at
/// shutdown, once the dispatcher's count is final.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace cudaq::realtime::testing {

inline constexpr const char *kServerReadyPrefix = "CUDAQ_REALTIME_SERVER_READY";
inline constexpr const char *kServerProcessedPrefix =
    "CUDAQ_REALTIME_SERVER_PROCESSED";

/// The server's name for a dispatch kernel type: the value of its
/// `--dispatch=` and of the `READY` line's `dispatch=`.  `ring` for
/// `CUDAQ_KERNEL_REGULAR`, `unified` for `CUDAQ_KERNEL_UNIFIED`.
inline const char *dispatch_name(cudaq_kernel_type_t kernel_type) {
  return kernel_type == CUDAQ_KERNEL_UNIFIED ? "unified" : "ring";
}

/// The value of the `READY` line's `handlers=` for the handler names `names`:
/// sorted, so it does not depend on the order the server registered them in,
/// and comma-separated.
inline std::string handlers_field(std::vector<std::string> names) {
  std::sort(names.begin(), names.end());
  std::string field;
  for (const std::string &name : names)
    field += (field.empty() ? "" : ",") + name;
  return field;
}

/// `binary` and `server_options`, then `--` and `bridge_options` verbatim.
/// `--` is left out when there are no bridge options.
inline std::vector<std::string>
test_server_argv(const std::string &binary,
                 const std::vector<std::string> &server_options,
                 const std::vector<std::string> &bridge_options) {
  std::vector<std::string> argv{binary};
  argv.insert(argv.end(), server_options.begin(), server_options.end());
  if (!bridge_options.empty()) {
    argv.push_back("--");
    argv.insert(argv.end(), bridge_options.begin(), bridge_options.end());
  }
  return argv;
}

/// The count in a `PROCESSED` line, or `std::nullopt` when `line` is not one.
inline std::optional<unsigned long long>
parse_processed_count(const std::string &line) {
  const std::string format =
      std::string(kServerProcessedPrefix) + " count=%llu";
  unsigned long long count = 0;
  if (std::sscanf(line.c_str(), format.c_str(), &count) != 1)
    return std::nullopt;
  return count;
}

} // namespace cudaq::realtime::testing
