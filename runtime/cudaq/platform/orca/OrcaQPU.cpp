
/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// #include "common/ExecutionContext.h"
// #include "common/Future.h"
#include "orca_qpu.h"
#include "cudaq/algorithms/launch.h"
#include "cudaq/platform.h"

namespace cudaq::orca {

cudaq::sample_result runSampling(TBIParameters &parameters,
                                 std::size_t qpu_id = 0) {
  orca::sample_policy policy;
  ExecutionContext ctx(orca::sample_policy::name, parameters.n_samples, qpu_id);
  auto &platform = cudaq::get_platform();
  return detail::launch(policy, qpu_id, ctx, platform, [&]() {
    // ORCA programs are not JIT-compiled: launch them as they are.
    const auto invocation = cudaq::claimInvocationContext();
    [[maybe_unused]] auto dynamicResult = cudaq::launchKernel(
        CompiledModule{SourceModule{orca::sample_policy::kernelName,
                                    KernelThunkType(nullptr)}},
        KernelArgs::PackedArgs{&parameters, sizeof(TBIParameters), 0},
        invocation.launchOptions, *invocation.endpoint);
  });
}

async_sample_result runAsyncSampling(TBIParameters &parameters,
                                     std::size_t qpu_id = 0) {
  // Indicate that this is an async exec
  orca::async_sample_policy policy{orca::sample_policy{}};
  async_sample_result futureResult;
  ExecutionContext ctx(orca::sample_policy::name, parameters.n_samples, qpu_id);
  auto &platform = cudaq::get_platform();
  return detail::launch(policy, qpu_id, ctx, platform, [&]() {
    // ORCA programs are not JIT-compiled: launch them as they are.
    const auto invocation = cudaq::claimInvocationContext();
    [[maybe_unused]] auto dynamicResult = cudaq::launchKernel(
        CompiledModule{SourceModule{orca::sample_policy::kernelName,
                                    KernelThunkType(nullptr)}},
        KernelArgs::PackedArgs{&parameters, sizeof(TBIParameters), 0},
        invocation.launchOptions, *invocation.endpoint);
  });
}

cudaq::sample_result sample(std::vector<std::size_t> &input_state,
                            std::vector<std::size_t> &loop_lengths,
                            std::vector<double> &bs_angles,
                            std::vector<double> &ps_angles, int n_samples,
                            std::size_t qpu_id) {
  TBIParameters parameters{input_state, loop_lengths, bs_angles, ps_angles,
                           n_samples};
  return runSampling(parameters, qpu_id);
}

cudaq::sample_result sample(std::vector<std::size_t> &input_state,
                            std::vector<std::size_t> &loop_lengths,
                            std::vector<double> &bs_angles, int n_samples,
                            std::size_t qpu_id) {
  std::vector<double> ps_angles = {};
  TBIParameters parameters{input_state, loop_lengths, bs_angles, ps_angles,
                           n_samples};
  return runSampling(parameters, qpu_id);
}

async_sample_result sample_async(std::vector<std::size_t> &input_state,
                                 std::vector<std::size_t> &loop_lengths,
                                 std::vector<double> &bs_angles,
                                 std::vector<double> &ps_angles, int n_samples,
                                 std::size_t qpu_id) {
  TBIParameters parameters{input_state, loop_lengths, bs_angles, ps_angles,
                           n_samples};
  return runAsyncSampling(parameters, qpu_id);
}

async_sample_result sample_async(std::vector<std::size_t> &input_state,
                                 std::vector<std::size_t> &loop_lengths,
                                 std::vector<double> &bs_angles, int n_samples,
                                 std::size_t qpu_id) {
  std::vector<double> ps_angles = {};
  TBIParameters parameters{input_state, loop_lengths, bs_angles, ps_angles,
                           n_samples};
  return runAsyncSampling(parameters, qpu_id);
}

} // namespace cudaq::orca
