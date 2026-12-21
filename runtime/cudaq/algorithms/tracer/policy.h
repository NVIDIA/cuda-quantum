/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CompileOptions.h"
#include "common/Trace.h"
#include <string>

namespace cudaq {

class noise_model;

/// @brief The result of launching a kernel under the `tracer_policy`.
struct tracer_result {
  /// The quantum instructions the kernel executed, in execution order.
  Trace trace;

  /// Whether the kernel branches on measurement results.
  bool hasConditionalsOnMeasureResults = false;
};

/// @brief Tag and options for tracing the quantum instructions of a kernel.
struct tracer_policy {
  static constexpr char name[] = "tracer";
  using result_type = tracer_result;

  std::string kernelName;

  /// Noise model used to resolve the channels of `apply_noise` calls within the
  /// kernel. Only used by PTSBE.
  const noise_model *noiseModel = nullptr;

  friend CompileOptions get_compile_options_impl(const tracer_policy &);
};

} // namespace cudaq
