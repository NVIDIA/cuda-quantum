/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/KernelLaunch.h"
#include "cudaq/platform.h"
#include "cudaq/runtime/logger/logger.h"
#include <stdexcept>
#include <type_traits>
#include <variant>

cudaq::InvocationContext cudaq::claimInvocationContext() {
  if (auto ctx = popInvocationContext())
    return *std::move(ctx);
  if (isInvocationContextClaimed())
    throw std::runtime_error(
        "An algorithm must launch exactly one kernel, but a second kernel was "
        "launched while the algorithm was running. To chain several kernels, "
        "call them from a single outer kernel.");
  return getQuantumPlatformInternal()->defaultInvocationContext();
}

cudaq::KernelThunkResultType
cudaq::launchKernel(const CompiledModule &module, KernelArgs args,
                    const LaunchOptions &launchOptions,
                    RuntimeEndpoint &endpoint) {
  if (launchOptions.policy) {
    CUDAQ_INFO("Launching kernel on QPU {}.", launchOptions.qpuId);
    std::visit(
        [&](const auto &policy) {
          using Policy = std::decay_t<decltype(policy)>;
          auto *result =
              static_cast<typename Policy::result_type *>(launchOptions.result);
          *result = endpoint.launchKernel(policy, module, args);
        },
        *launchOptions.policy);
    return {};
  }
  auto *qpu = endpoint.getQPU();
  if (qpu == nullptr)
    throw std::runtime_error(
        "This runtime endpoint does not support launching a kernel without a "
        "launch policy");
  return qpu->launchKernel(other_policies{}, module, args);
}
