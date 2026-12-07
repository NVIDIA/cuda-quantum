/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CoreBridge.h"
#include "common/CompiledModule.h"
#include "common/Future.h"
#include "common/KernelArgs.h"
#include "common/ObserveResult.h"
#include "common/Registry.h"
#include "common/RuntimeTarget.h"
#include "common/SampleResult.h"
#include "cudaq_internal/compiler/CompiledModuleHelper.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/algorithms/observe/policy.h"
#include "cudaq/algorithms/sample/options.h"
#include "cudaq/algorithms/sample/policy.h"
#include "cudaq/platform/QuantumExecutionQueue.h"
#include "cudaq/platform/qpu.h"
#include "cudaq/platform/qpu_utils.h"

#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <exception>
#include <future>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace cudaq {
namespace {
using cudaq_internal::compiler::CompiledModuleHelper;

struct Options {
  std::string manifests;
  std::string device;
  std::string format;
  std::array<std::optional<std::string>, 5> custom;
};

class Request {
public:
  Request(const CompiledModule &module, bool observe, std::size_t shots)
      : shots(shots) {
    mlir::BytecodeWriterConfig config;
    // Version 4 encodes operation properties as generic attributes.
    config.setDesiredBytecodeVersion(4);
    for (const auto &[name, artifact] : module.getMlirArtifacts()) {
      llvm::raw_string_ostream output(quake.emplace_back());
      if (mlir::failed(mlir::writeBytecodeToFile(
              CompiledModuleHelper::getMlirModuleOp(artifact), output, config)))
        throw std::runtime_error("Failed to serialize specialized Quake MLIR.");
      registers.emplace_back(observe ? name : GlobalRegisterName);
    }
  }

  sample_result execute(const Options &options) {
    if (quake.empty()) {
      return {};
    }
    llvm::SmallVector<MQT_CUDAQ_Buffer, 1> programs;
    programs.reserve(quake.size());
    for (const auto &source : quake) {
      programs.push_back({.data = source.data(), .size = source.size()});
    }
    MQT_CUDAQ_Request request{
        .manifests = {options.manifests.data(), options.manifests.size()},
        .device = options.device.c_str(),
        .format = options.format.c_str(),
        .custom = {},
        .programs = programs.data(),
        .programCount = programs.size(),
        .shots = shots,
    };
    for (std::size_t i = 0; i < options.custom.size(); ++i) {
      if (const auto &custom = options.custom[i]) {
        request.custom[i] = {custom->data(), custom->size()};
      }
    }
    executeMQTCUDAQRequestV1(&request, this, receive);
    if (failure) {
      std::rethrow_exception(failure);
    }
    return std::move(result);
  }

private:
  static int receive(void *context, std::size_t program,
                     const MQT_CUDAQ_Readout *readout,
                     const char *error) noexcept {
    auto &request = *static_cast<Request *>(context);
    try {
      if (error)
        throw std::runtime_error(error);
      ExecutionResult sample(std::move(request.registers[program]));
      sample.counts.reserve(readout->outcomeCount);
      llvm::SmallVector<const std::string *> keys(
          readout->orderSize ? readout->outcomeCount : 0);
      for (std::size_t i = 0; i < readout->outcomeCount; ++i) {
        const auto [bits, count] = readout->getOutcome(readout->outcomes, i);
        const auto &key = sample.counts.try_emplace(bits, count).first->first;
        if (!keys.empty())
          keys[i] = &key;
      }
      if (keys.size() == 1) {
        sample.sequentialData.assign(readout->orderSize, *keys.front());
      } else {
        const auto rows = std::span(readout->order, readout->orderSize) |
                          std::views::transform(
                              [&](std::size_t index) -> const std::string & {
                                return *keys[index];
                              });
        sample.sequentialData.assign(rows.begin(), rows.end());
      }
      request.result.append(std::move(sample));
      return 1;
    } catch (...) {
      request.failure = std::current_exception();
      return 0;
    }
  }

  llvm::SmallVector<std::string, 1> quake;
  llvm::SmallVector<std::string, 1> registers;
  sample_result result;
  std::size_t shots;
  std::exception_ptr failure;
};

class QDMIQPU final : public QPU {
public:
  void enqueue(QuantumTask &task) override { execution_queue->enqueue(task); }

  bool isRemote() override { return true; }
  bool isSimulator() override { return false; }
  void setShots(int shots) override {
    defaultShots = shots > 0 ? shots : DEFAULT_NUM_SHOTS;
  }
  void clearShots() override { defaultShots = DEFAULT_NUM_SHOTS; }

  void setTargetBackend(const std::string &backend) override {
    if (detail::getBackendConfigOption(backend, "emulate") == "true") {
      throw std::runtime_error("The QDMI target does not support emulation.");
    }
    if (detail::getBackendConfigOption(backend, "disable_qubit_mapping") ==
            "true" ||
        detail::getBackendConfigOption(backend, "mapping_file")) {
      throw std::runtime_error("The QDMI compiler manages qubit mapping.");
    }
    auto device = detail::getBackendConfigOption(backend, "device");
    if (!device || device->empty()) {
      throw std::runtime_error(
          "Specify a QDMI device ID with the device option.");
    }
    if (device->find('\0') != std::string::npos) {
      throw std::runtime_error("QDMI device ID must not contain null bytes.");
    }
    options.manifests =
        detail::getBackendConfigOption(backend, "__qdmi_manifests")
            .value_or("");
    options.device = *device;
    options.format = detail::getBackendConfigOption(backend, "program_format")
                         .value_or("auto");
    if (options.format.find('\0') != std::string::npos) {
      throw std::runtime_error(
          "QDMI program format must not contain null bytes.");
    }
    for (std::size_t i = 0; i < options.custom.size(); ++i) {
      options.custom[i] = detail::getBackendConfigOption(
          backend, "job_custom" + std::to_string(i + 1));
    }
  }

  CompileTarget getCompileTarget(const RuntimeTarget *rt) override {
    assert(rt && "The default platform supplies the resolved QDMI target");
    auto target = CompileTarget::createFromConfig(rt->config, {});
    target.noiseSupport = NoiseSupport::unsupported;
    target.supportConditionalsOnMeasureResults = false;
    target.supportObservableMeasurements = false;
    target.supportSampleWithoutMeasurements = false;
    target.supportExplicitMeasurements = false;
    target.replaceStateWithKernel = true;
    target.overrideAOTCompilation = true;
    return target;
  }

  using QPU::launchKernel;

  sample_result launchKernel(const sample_policy &policy,
                             const CompiledModule &module,
                             KernelArgs /*args*/) override {
    return Request(module, false, resolveShots(policy.options.shots))
        .execute(options);
  }

  async_sample_result launchKernel(const async_sample_policy &policy,
                                   const CompiledModule &module,
                                   KernelArgs /*args*/) override {
    return async_sample_result{submit(
        Request(module, false, resolveShots(policy.inner.options.shots)))};
  }

  observe_result launchKernel(const observe_policy &policy,
                              const CompiledModule &module,
                              KernelArgs /*args*/) override {
    return async_observe_result{
        submit(Request(module, true, resolveShots(policy.options.shots)),
               std::launch::deferred),
        &policy.spin}
        .get();
  }

  async_observe_result launchKernel(const async_observe_policy &policy,
                                    const CompiledModule &module,
                                    KernelArgs /*args*/) override {
    return async_observe_result{
        submit(Request(module, true, resolveShots(policy.inner.options.shots))),
        &policy.inner.spin};
  }

private:
  std::size_t resolveShots(auto shots) const {
    return shots > 0 ? shots : defaultShots;
  }

  detail::future submit(Request request,
                        std::launch policy = std::launch::async) const {
    // CUDA-Q discards queued tasks when the target changes. This request owns
    // the kernel and options, so its future can outlive the QPU.
    return detail::future{std::async(
        policy, [options = options, request = std::move(request)]() mutable {
          return request.execute(options);
        })};
  }

  Options options;
  std::size_t defaultShots = DEFAULT_NUM_SHOTS;
};
} // namespace
} // namespace cudaq

CUDAQ_REGISTER_TYPE(cudaq::QPU, cudaq::QDMIQPU, qdmi)
