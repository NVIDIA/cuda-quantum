/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/BaseRemoteRESTQPU.h"
#include "common/CompiledModule.h"

namespace cudaq {

/// @brief The RemoteRESTQPU is a subtype of QPU that enables the
/// execution of CUDA-Q kernels on remotely hosted quantum computing
/// services via a REST Client / Server interaction.
class RemoteRESTQPU : public BaseRemoteRESTQPU {
public:
  // Overrides the `sample`/`observe` `launchKernel` overloads but inherits
  // others (eg `launchKernel(dem_policy)`) from `BaseRemoteRESTQPU`.
  using BaseRemoteRESTQPU::launchKernel;

  RemoteRESTQPU() : BaseRemoteRESTQPU() {}
  RemoteRESTQPU(RemoteRESTQPU &&) = delete;
  ~RemoteRESTQPU() override;

  using QPU::launchKernel;
  /// @brief Launch the compiled kernel outside of a launch policy. Handle all
  /// pertinent modifications for the execution context as well as
  /// asynchronous or synchronous invocation.
  KernelThunkResultType launchKernel(const other_policies &policy,
                                     const CompiledModule &module,
                                     KernelArgs args) override;

  sample_result launchKernel(const sample_policy &policy,
                             const CompiledModule &module,
                             KernelArgs args) override;

  async_sample_result launchKernel(const async_sample_policy &policy,
                                   const CompiledModule &module,
                                   KernelArgs args) override;

  observe_result launchKernel(const observe_policy &policy,
                              const CompiledModule &module,
                              KernelArgs args) override;

  run_result launchKernel(const run_policy &policy,
                          const CompiledModule &module,
                          KernelArgs args) override;

  async_run_result launchKernel(const async_run_policy &policy,
                                const CompiledModule &module,
                                KernelArgs args) override;

  async_observe_result launchKernel(const async_observe_policy &policy,
                                    const CompiledModule &module,
                                    KernelArgs args) override;
};

} // namespace cudaq
