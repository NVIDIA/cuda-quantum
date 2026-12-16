/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/ExecutionContext.h"
#include "common/SampleResult.h"
#include "common/Timing.h"
#include "cudaq/algorithms/broadcast.h"
#include "cudaq/algorithms/launch.h"
#include "cudaq/algorithms/run/policy.h"
#include "cudaq/concepts.h"
#include "cudaq/host_config.h"
#include "cudaq/platform.h"
#include "cudaq/platform/QuantumExecutionQueue.h"
#include "cudaq/qis/kernel_utils.h"
#include "cudaq/utils/cudaq_utils.h"
#include <cstdint>

namespace cudaq {

namespace detail {
/// A scalar record of an output log: its type, `BOOL`, `INT` or `DOUBLE`, and
/// its value as text.
using LogScalar = std::pair<std::string, std::string>;

/// What one shot of a kernel logs, as its declared output type says: one scalar
/// record, one whole vector, which is an `ARRAY` record that gives the number
/// of elements and then that many scalar records, or a fixed number of scalar
/// records, one for each member of a struct.
enum class OutputShape { Unknown, Scalar, Vector, Fixed };

/// Split the output log of a launch into the scalar records of each shot, in
/// the order they were logged. A launch that ran the shots one at a time says
/// where each ends (`run_result::shotEnds`). Otherwise the log frames each shot
/// with `START` and `END`, and a shot that ends with a nonzero status has no
/// output and is dropped.
///
/// The log of a launch that ran all the shots at once, as an emulator or a
/// remote target does, may have neither. The output type says what a shot
/// logs, \p shape, and every shape ends where it says it does: a scalar is one
/// record, a vector is an `ARRAY` record and the elements it counts, and a
/// struct is \p records scalar records. So the shots can be found by reading
/// the log in turn. Pass `Unknown` when the
/// output type is not known, and such a log is an error.
std::vector<std::vector<LogScalar>>
shotRecords(const run_result &log, OutputShape shape = OutputShape::Unknown,
            std::size_t records = 0);

// Launch a runnable \p kernel \p shots times and return the raw output log.
//
// This is deliberately defined in the header so that the `detail::launch`
// machinery (which references the JIT `compileModule`) is instantiated in the
// caller's translation unit rather than in libcudaq, which does not link the
// JIT compiler runtime.
inline run_result launchRun(std::function<void()> kernel,
                            quantum_platform &platform,
                            const std::string &kernel_name, std::size_t shots,
                            std::size_t qpu_id) {
  ScopedTraceWithContext(cudaq::TIMING_RUN, "launchRun");

  // Some platforms do not support run yet, emit error.
  if (!platform.get_codegen_config().outputLog)
    throw std::runtime_error("`run` is not yet supported on this target.");

  run_result result;
  run_policy policy;
  policy.kernelName = kernel_name;
  policy.noiseModel = platform.get_noise(qpu_id);
  if (platform.is_remote()) {
    cudaq::ExecutionContext ctx("run", shots, qpu_id);
    ctx.kernelName = kernel_name;
    ctx.noiseModel = policy.noiseModel;
    policy.shots = shots;
    async_run_policy asyncPolicy;
    asyncPolicy.inner = policy;
    result =
        detail::launch(asyncPolicy, qpu_id, ctx, platform, std::move(kernel))
            .get();
  } else if (platform.is_emulated()) {
    // In a remote simulator execution or hardware emulation environment, set
    // the `run` context name and number of iterations (shots)
    cudaq::ExecutionContext ctx("run", shots, qpu_id);
    ctx.kernelName = kernel_name;
    ctx.noiseModel = policy.noiseModel;
    policy.shots = shots;
    // Launch the kernel a single time to post the 'run' request to the remote
    // server or emulation executor.
    result = detail::launch(policy, qpu_id, ctx, platform, std::move(kernel));
  } else {
    cudaq::ExecutionContext ctx("run", 1, qpu_id);
    ctx.kernelName = kernel_name;
    ctx.noiseModel = policy.noiseModel;
    for (std::size_t i = 0; i < shots; ++i) {
      auto shotResult = detail::launch(policy, qpu_id, ctx, platform, kernel);
      result.outputLog += shotResult.outputLog;
      result.shotEnds.push_back(result.outputLog.size());
    }
  }
  return result;
}

} // namespace detail

// `cudaq::run` and `cudaq::run_async` are in `entry_point_launch.h`: a kernel
// that is run declares the type of its output.
} // namespace cudaq
