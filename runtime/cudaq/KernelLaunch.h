/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// The runtime's kernel launch API.

#include "common/CompiledModule.h"
#include "common/InvocationContext.h"
#include "common/KernelArgs.h"
#include "common/ThunkInterface.h"

namespace cudaq {

/// Claim the invocation context that the algorithm calling the kernel pushed,
/// or, if there is none, the default invocation context of the active
/// platform.
///
/// Call it exactly once per kernel launch. Throws if the algorithm that is
/// running on this thread has launched its kernel already.
[[nodiscard]] InvocationContext claimInvocationContext();

/// Launch the compiled \p module with \p args on \p endpoint, as configured
/// by \p launchOptions.
[[nodiscard]] KernelThunkResultType
launchKernel(const CompiledModule &module, KernelArgs args,
             const LaunchOptions &launchOptions, RuntimeEndpoint &endpoint);

} // namespace cudaq
