/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/RecordDecoder.h"
#include <cstddef>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudaq {

/// @brief One classical value published by a kernel with `cudaq::record`, or a
/// batch. See `cudaq::records::Record`.
using launch_record = records::Record;

enum class launch_status { succeeded, failed, indeterminate };

/// @brief The records of one kernel execution and how it ended.
struct launch_result {
  launch_status status = launch_status::indeterminate;
  /// Why the execution failed, if it did.
  std::optional<std::string> error;
  /// The complete records the execution produced, in order. After a failure,
  /// these are the records produced before it.
  std::vector<launch_record> records;

  bool succeeded() const { return status == launch_status::succeeded; }

  /// Throw `std::runtime_error` unless the execution succeeded.
  void throw_if_failed() const {
    if (status == launch_status::succeeded)
      return;
    throw std::runtime_error(
        error ? *error
              : std::string("the kernel execution did not complete "
                            "successfully"));
  }
};

/// @brief A kernel execution in flight, returned by `cudaq::launch`.
class launch_handle {
public:
  explicit launch_handle(std::future<launch_result> future)
      : future(std::move(future)) {}

  /// Wait for the execution to finish and return its result. Can be called
  /// once.
  launch_result get() { return future.get(); }

  /// Whether `get` can still be called.
  bool valid() const { return future.valid(); }

private:
  std::future<launch_result> future;
};

} // namespace cudaq
