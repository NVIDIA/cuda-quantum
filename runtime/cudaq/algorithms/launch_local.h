/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CompileOptions.h"
#include "common/CompiledModule.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/algorithms/launch_result.h"
#include <cstddef>
#include <future>
#include <utility>

namespace cudaq {
class quantum_platform;
}

namespace cudaq::detail {

// The steps of `launch` that the C++ template and the Python binding share.

/// Throw unless `launch` can run on QPU \p qpu_id of \p platform.
void checkLaunchSupported(quantum_platform &platform, std::size_t qpu_id);

/// The compile target and options for a kernel started with `launch` on QPU
/// \p qpu_id. The compiled module has the argument values built in, so it runs
/// without arguments.
std::pair<CompileTarget, CompileOptions>
getLaunchCompileConfig(quantum_platform &platform, std::size_t qpu_id);

/// Execute one launch of \p module on the local simulator at \p qpu_id, on the
/// calling thread. Return its completion status and any records it produced.
launch_result launchLocal(const CompiledModule &module, std::size_t qpu_id,
                          std::size_t decodedRecordBudgetBytes);

/// Run \p module once with `launchLocal` on the queue of QPU \p qpu_id and
/// return the future of its result. The module is destroyed before the result
/// is delivered: destroying a JIT-compiled module runs code generation for its
/// destructors, which must not race with the caller receiving the result and
/// the program exiting.
std::future<launch_result> submitLaunch(CompiledModule module,
                                        std::size_t qpu_id,
                                        std::size_t decodedRecordBudgetBytes);

} // namespace cudaq::detail
