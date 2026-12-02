/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "CoreBridge.h"
#include "common/CompiledModule.h"
#include "common/Future.h"
#include "common/KernelArgs.h"
#include "common/ObserveResult.h"
#include "common/Registry.h"
#include "common/SampleResult.h"
#include "cudaq_internal/compiler/CompiledModuleHelper.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/algorithms/observe/policy.h"
#include "cudaq/algorithms/sample/policy.h"
#include "cudaq/platform/QuantumExecutionQueue.h"
#include "cudaq/platform/qpu.h"
#include "cudaq/platform/qpu_utils.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OperationSupport.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cudaq {
namespace {
using cudaq_internal::compiler::CompiledModuleHelper;

std::string printQuake(const CompiledModule::MlirArtifact &artifact) {
  std::string text;
  llvm::raw_string_ostream output(text);
  mlir::ModuleOp module = CompiledModuleHelper::getMlirModuleOp(artifact);
  module->print(output, mlir::OpPrintingFlags().printGenericOpForm());
  return text;
}

struct Options {
  std::string device;
  std::string format;
  std::array<std::optional<std::string>, 5> custom;
};

class Request {
public:
  Request(const CompiledModule &module, bool observe) {
    for (const auto &[name, artifact] : module.getMlirArtifacts()) {
      quake.push_back(printQuake(artifact));
      samples.emplace_back(observe ? name : GlobalRegisterName);
    }
  }

  sample_result execute(const Options &options, std::size_t shots) {
    if (quake.empty()) {
      return {};
    }
    llvm::SmallVector<MqtCudaqQdmiText, 1> programs;
    programs.reserve(quake.size());
    for (const auto &source : quake) {
      programs.push_back({.data = source.data(), .size = source.size()});
    }
    MqtCudaqQdmiRequest request{
        .device = options.device.c_str(),
        .format = options.format.c_str(),
        .custom = {},
        .programs = programs.data(),
        .programCount = programs.size(),
        .shots = shots,
    };
    for (std::size_t i = 0; i < options.custom.size(); ++i) {
      if (options.custom[i]) {
        request.custom[i] = options.custom[i]->c_str();
      }
    }
    mqtCudaqQdmiExecute(&request, this, receive);
    if (failure) {
      std::rethrow_exception(failure);
    }
    sample_result result;
    for (auto &sample : samples) {
      result.append(std::move(sample));
    }
    return result;
  }

private:
  static void receive(void *context, uint8_t kind, std::size_t program,
                      MqtCudaqQdmiText text, std::size_t count) noexcept {
    auto &request = *static_cast<Request *>(context);
    if (request.failure) {
      return;
    }
    try {
      if (kind == MqtCudaqQdmiError) {
        throw std::runtime_error(std::string(text.data, text.size));
      }
      auto &sample = request.samples[program];
      if (kind == MqtCudaqQdmiShot) {
        sample.appendResult(std::string(text.data, text.size), count);
      } else {
        sample.counts[std::string(text.data, text.size)] += count;
      }
    } catch (...) {
      request.failure = std::current_exception();
    }
  }

  llvm::SmallVector<std::string, 1> quake;
  std::vector<ExecutionResult> samples;
  std::exception_ptr failure;
};

detail::future submit(Options options, Request request, std::size_t shots,
                      std::launch policy = std::launch::async) {
  return detail::future{std::async(
      policy, [options = std::move(options), request = std::move(request),
               shots]() mutable { return request.execute(options, shots); })};
}

class QDMIQPU final : public QPU {
public:
  void enqueue(QuantumTask &task) override { execution_queue->enqueue(task); }

  bool isRemote() override { return true; }
  bool isSimulator() override { return false; }
  void setShots(int shots) override { defaultShots = shots > 0 ? shots : 1000; }
  void clearShots() override { defaultShots = 1000; }

  void setTargetBackend(const std::string &backend) override {
    if (detail::getBackendConfigOption(backend, "emulate") == "true") {
      throw std::runtime_error("The QDMI target does not support emulation.");
    }
    if (detail::getBackendConfigOption(backend, "disable_qubit_mapping") ==
            "true" ||
        detail::getBackendConfigOption(backend, "mapping_file")) {
      throw std::runtime_error("The QDMI compiler manages qubit mapping.");
    }
    target = CompileTarget::createFromConfig(
        detail::resolveTargetConfig(backend).config, {});
    target.noiseSupport = NoiseSupport::unsupported;
    target.supportConditionalsOnMeasureResults = false;
    target.supportObservableMeasurements = false;
    target.supportSampleWithoutMeasurements = false;
    target.supportExplicitMeasurements = false;
    target.replaceStateWithKernel = true;
    target.overrideAOTCompilation = true;

    auto device = detail::getBackendConfigOption(backend, "device");
    if (!device || device->empty()) {
      throw std::runtime_error(
          "Specify a QDMI device ID with the device option.");
    }
    options.device = *device;
    options.format = detail::getBackendConfigOption(backend, "program_format")
                         .value_or("auto");
    for (std::size_t i = 0; i < options.custom.size(); ++i) {
      options.custom[i] = detail::getBackendConfigOption(
          backend, "job_custom" + std::to_string(i + 1));
    }
  }

  CompileTarget getCompileTarget(const RuntimeTarget * /*rt*/) override {
    return target;
  }

  using QPU::launchKernel;

  sample_result launchKernel(const sample_policy &policy,
                             const CompiledModule &module,
                             KernelArgs /*args*/) override {
    const auto shots = policy.options.shots;
    return Request(module, false)
        .execute(options, shots != 0 ? shots : defaultShots);
  }

  async_sample_result launchKernel(const async_sample_policy &policy,
                                   const CompiledModule &module,
                                   KernelArgs /*args*/) override {
    const auto shots = policy.inner.options.shots;
    return async_sample_result{submit(options, Request(module, false),
                                      shots != 0 ? shots : defaultShots)};
  }

  observe_result launchKernel(const observe_policy &policy,
                              const CompiledModule &module,
                              KernelArgs /*args*/) override {
    const auto shots = policy.options.shots;
    return async_observe_result{submit(options, Request(module, true),
                                       shots > 0 ? shots : defaultShots,
                                       std::launch::deferred),
                                &policy.spin}
        .get();
  }

  async_observe_result launchKernel(const async_observe_policy &policy,
                                    const CompiledModule &module,
                                    KernelArgs /*args*/) override {
    const auto shots = policy.inner.options.shots;
    return async_observe_result{submit(options, Request(module, true),
                                       shots > 0 ? shots : defaultShots),
                                &policy.inner.spin};
  }

private:
  CompileTarget target;
  Options options;
  std::size_t defaultShots = 1000;
};
} // namespace
} // namespace cudaq

CUDAQ_REGISTER_TYPE(cudaq::QPU, cudaq::QDMIQPU, qdmi)
