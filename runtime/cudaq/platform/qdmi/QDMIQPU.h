/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/platform/qpu.h"

#include <cstddef>
#include <memory>
#include <string>

namespace cudaq {

class QDMIState;

class QDMIQPU final : public QPU {
public:
  QDMIQPU();
  ~QDMIQPU() override;

  void enqueue(QuantumTask &task) override;
  bool isSimulator() override { return false; }
  void setShots(int shots) override;
  void clearShots() override;
  bool isRemote() override { return true; }
  void setNoiseModel(const noise_model *model) override;
  void setTargetBackend(const std::string &backend) override;

  [[nodiscard]] CompileTarget
  getCompileTarget(const RuntimeTarget * = nullptr) override;

  using QPU::launchKernel;
  sample_result launchKernel(const sample_policy &policy,
                             const CompiledModule &module,
                             KernelArgs args) override;
  async_sample_result launchKernel(const async_sample_policy &policy,
                                   const CompiledModule &module,
                                   KernelArgs args) override;
  observe_result launchKernel(const observe_policy &policy,
                              const CompiledModule &module,
                              KernelArgs args) override;
  async_observe_result launchKernel(const async_observe_policy &policy,
                                    const CompiledModule &module,
                                    KernelArgs args) override;

private:
  std::size_t nShots = 1000;
  std::unique_ptr<QDMIState> state;
};

} // namespace cudaq
