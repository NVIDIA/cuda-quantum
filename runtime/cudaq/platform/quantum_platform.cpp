/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/platform/quantum_platform.h"
#include "algorithms/policies.h"
#include "common/CompiledModule.h"
#include "common/Environment.h"
#include "common/ExecutionContext.h"
#include "common/PluginUtils.h"
#include "common/RuntimeTarget.h"
#include "cudaq/Target/TargetConfig.h"
#include "cudaq/algorithms/policy_dispatch.h"
#include "cudaq/platform/qpu.h"
#include "cudaq/platform/qpu_utils.h"
#include "cudaq/runtime/logger/logger.h"
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_set>

using namespace cudaq_internal::compiler;

// The current ABI version of the runtime. This ensures that an nvq++-produced
// binary compiled for an outdated (or future) version of the runtime fails at
// link time.
extern "C" const unsigned __cudaq_runtime_abi_v1 = 0;

CUDAQ_INSTANTIATE_REGISTRY(cudaq::QPU::RegistryType)

// Bridge so the Python extension can register QPU subtypes (e.g. RemoteRESTQPU)
// into this DSO's registry. Same pattern as cudaq_add_module_launcher_node.
extern "C" void cudaq_add_qpu_node(void *node_ptr) {
  using Node = cudaq::Registry<cudaq::QPU>::node;
  cudaq::Registry<cudaq::QPU>::add_node(static_cast<Node *>(node_ptr));
}

namespace cudaq {

namespace detail {
/// Track live platforms so their QPUs can be released before plugin shutdown.
class PlatformRegistry {
public:
  void add(quantum_platform &platform) {
    std::lock_guard lock(mutex);
    platforms.insert(&platform);
  }

  void remove(quantum_platform &platform) {
    std::lock_guard lock(mutex);
    platforms.erase(&platform);
  }

  void clearQPUs() {
    std::lock_guard lock(mutex);
    for (auto *platform : platforms)
      platform->clearQPUs();
  }

private:
  std::mutex mutex;
  std::unordered_set<quantum_platform *> platforms;
};
} // namespace detail

namespace {
detail::PlatformRegistry &platformRegistry() {
  // Keep the registry alive through static destruction.
  static auto *registry = new detail::PlatformRegistry;
  return *registry;
}
} // namespace

quantum_platform::quantum_platform() { platformRegistry().add(*this); }

quantum_platform::~quantum_platform() { platformRegistry().remove(*this); }

void detail::registerPlatformCleanup() {
  if (std::atexit([] {
        detail::shutdownExecutionQueues();
        platformRegistry().clearQPUs();
      }) != 0)
    throw std::runtime_error("Unable to register platform cleanup.");
}

// These functions are defined elsewhere, but
// we are going to use them here.
std::string get_quake(const std::string &);

static quantum_platform *platform;
static constexpr std::string_view GetQuantumPlatformSymbol =
    "getQuantumPlatform";

static void (*platformInitCallback)() = nullptr;

extern "C" void setQuantumPlatformInitCallback(void (*callback)()) {
  platformInitCallback = callback;
}

void setQuantumPlatformInternal(quantum_platform *p) {
  info("external caller setting the platform.");
  platform = p;
}

/// @brief Get the provided platform plugin
/// @return
quantum_platform *getQuantumPlatformInternal() {
  if (platform)
    return platform;

  if (platformInitCallback) {
    auto callback = platformInitCallback;
    platformInitCallback = nullptr;
    callback();
    if (platform)
      return platform;
  }

  platform =
      getUniquePluginInstance<quantum_platform>(GetQuantumPlatformSymbol);
  return platform;
}

void quantum_platform::set_noise(const noise_model *model, std::size_t qpu_id) {
  validateQpuId(qpu_id);
  auto platformQPU = runtimeEndpoints[qpu_id].getQPU();
  if (platformQPU == nullptr)
    throw std::runtime_error("This QPU does not support set_noise");
  platformQPU->setNoiseModel(model);
}

const noise_model *quantum_platform::get_noise(std::size_t qpu_id) {
  validateQpuId(qpu_id);
  auto platformQPU = runtimeEndpoints[qpu_id].getQPU();
  if (platformQPU == nullptr)
    return nullptr;

  ExecutionContext *executionContext = getExecutionContext();
  if (executionContext != nullptr)
    return executionContext->noiseModel;

  return platformQPU->getNoiseModel();
}

void quantum_platform::reset_noise(std::size_t qpu_id) {
  validateQpuId(qpu_id);
  auto platformQPU = runtimeEndpoints[qpu_id].getQPU();
  if (platformQPU)
    platformQPU->setNoiseModel(nullptr);
}

cudaq::CompileTarget createDefaultCompileTarget(const RuntimeTarget *rt) {
  const bool enablePythonCodegenDump =
      cudaq::getEnvBool("CUDAQ_PYTHON_CODEGEN_DUMP", false);
  if (enablePythonCodegenDump) {
    CUDAQ_WARN("CUDAQ_PYTHON_CODEGEN_DUMP is no longer supported. Use "
               "CUDAQ_MLIR_PRINT_EACH_PASS=argsynth instead.");
  }
  cudaq::config::TargetConfig targetConfig;
  std::map<std::string, std::string> runtimeConfig;
  if (rt) {
    targetConfig = rt->config;
    runtimeConfig = rt->runtimeConfig;
  }
  auto ct = cudaq::CompileTarget::createFromConfig(targetConfig, runtimeConfig);

  ct.supportDeviceCalls = true;
  ct.argumentSynthChangeSemantics = false;
  ct.overrideAOTCompilation = false;
  return ct;
}

cudaq::CompileTarget
createDefaultCompileTarget(const quantum_platform *platform) {
  if (!platform)
    platform = getQuantumPlatformInternal();

  return createDefaultCompileTarget(platform->get_runtime_target());
}

std::future<sample_result>
quantum_platform::enqueueAsyncTask(const std::size_t qpu_id,
                                   KernelExecutionTask &task) {
  std::promise<sample_result> promise;
  auto f = promise.get_future();
  QuantumTask wrapped = detail::make_copyable_function(
      [p = std::move(promise), t = task]() mutable {
        try {
          p.set_value(t());
        } catch (...) {
          p.set_exception(std::current_exception());
        }
      });

  enqueueAsyncTask(qpu_id, wrapped);
  return f;
}

void quantum_platform::enqueueAsyncTask(const std::size_t qpu_id,
                                        std::function<void()> &f) {
  validateQpuId(qpu_id);
  auto platformQPU = runtimeEndpoints[qpu_id].getQPU();
  if (platformQPU == nullptr)
    throw std::runtime_error("This QPU does not support enqueueAsyncTask");
  platformQPU->enqueue(f);
}

void quantum_platform::validateQpuId(std::size_t qpuId) const {
  assert(compileTargets.size() == runtimeEndpoints.size());
  if (compileTargets.empty())
    throw std::runtime_error("No QPUs are available for this target.");
  if (qpuId >= compileTargets.size()) {
    throw std::invalid_argument(
        "Invalid QPU ID: " + std::to_string(qpuId) +
        ". Number of QPUs: " + std::to_string(compileTargets.size()));
  }
}

// [remove at]: runtime refactor release
// Deprecated: Use with_execution_context instead.
void quantum_platform::set_exec_ctx(ExecutionContext *ctx) {
  configureExecutionContext(*ctx);
  detail::setExecutionContext(ctx);
  beginExecution();
}

// [remove at]: runtime refactor release
// Deprecated: Use with_execution_context instead.
void quantum_platform::reset_exec_ctx() {
  auto *ctx = getExecutionContext();
  if (ctx == nullptr)
    return;

  detail::try_finally([this, ctx] { finalizeExecutionContext(*ctx); },
                      [this] {
                        endExecution();
                        detail::resetExecutionContext();
                      });
}

// Specify the execution context for this platform.
// This delegates to the targeted QPU
void quantum_platform::configureExecutionContext(ExecutionContext &ctx) const {
  std::size_t qid = ctx.qpuId;
  validateQpuId(qid);
  prepareExecution(qid);
  auto platformQPU = runtimeEndpoints[qid].getQPU();
  if (platformQPU == nullptr)
    throw std::runtime_error(
        "This QPU does not support configureExecutionContext");
  platformQPU->configureExecutionContext(ctx);
}

void quantum_platform::beginExecution() {
  auto qid = cudaq::getCurrentQpuId();
  auto platformQPU = runtimeEndpoints[qid].getQPU();
  if (platformQPU == nullptr)
    throw std::runtime_error("This QPU does not support beginExecution");

  platformQPU->beginExecution();
}

void quantum_platform::endExecution() {
  auto qid = cudaq::getCurrentQpuId();
  auto platformQPU = runtimeEndpoints[qid].getQPU();
  if (platformQPU == nullptr)
    throw std::runtime_error("This QPU does not support endExecution");

  platformQPU->endExecution();
}

/// Reset the execution context for this platform.
void quantum_platform::finalizeExecutionContext(ExecutionContext &ctx) const {
  std::size_t qid = ctx.qpuId;
  auto platformQPU = runtimeEndpoints[qid].getQPU();
  if (platformQPU == nullptr)
    throw std::runtime_error(
        "This QPU does not support finalizeExecutionContext");
  platformQPU->finalizeExecutionContext(ctx);
}

bool quantum_platform::is_simulator(std::size_t qpu_id) const {
  validateQpuId(qpu_id);
  return runtimeEndpoints[qpu_id].isSimulator;
}

bool quantum_platform::is_remote(std::size_t qpu_id) const {
  validateQpuId(qpu_id);
  return runtimeEndpoints[qpu_id].isRemote;
}

bool quantum_platform::is_emulated(std::size_t qpu_id) const {
  validateQpuId(qpu_id);
  return runtimeEndpoints[qpu_id].isEmulated;
}

bool quantum_platform::runs_all_shots(std::size_t qpu_id) const {
  validateQpuId(qpu_id);
  return runtimeEndpoints[qpu_id].runsAllShots;
}

bool quantum_platform::supports_jit(std::size_t qpu_id) const {
  validateQpuId(qpu_id);
  return runtimeEndpoints[qpu_id].supportsJit;
}

cudaq::CompileTarget
quantum_platform::getCompileTarget(std::size_t qpu_id) const {
  validateQpuId(qpu_id);
  return compileTargets[qpu_id];
}

bool quantum_platform::supports_explicit_measurements(
    std::size_t qpu_id) const {
  return getCompileTarget(qpu_id).supportExplicitMeasurements;
}

void quantum_platform::resolveCompileOptions(cudaq::CompileOptions &options,
                                             const RuntimeEndpoint &endpoint) {
  options.emulate = endpoint.isEmulated;
  options.emitJit |= !endpoint.isRemote;
  if (!endpoint.supportsJit)
    options.emitJit = false;
  // Only remote QPUs (and their emulators) submit target code.
  options.emitTargetCode &= endpoint.isRemote || endpoint.isEmulated;
  options.boolVecBitPacked = !endpoint.isRemote && !endpoint.isEmulated;
}

KernelThunkResultType
quantum_platform::compileAndLaunchKernel(const AnyModule &module,
                                         KernelArgs args, std::size_t qpu_id) {
  validateQpuId(qpu_id);
  auto qpu = runtimeEndpoints[qpu_id].getQPU();
  if (qpu == nullptr)
    throw std::runtime_error(
        "This QPU does not support compileAndLaunchKernel");
  // TODO: Ideally at this point someone would have called `compile(kernel)` and
  // we'd have a `CompiledModule` to launch. However, kernel launches coming
  // straight from C++ have not been compiled at this point and
  // `quantum_platform` cannot drive the compilation as it does not link in the
  // JIT compiler.
  return qpu->compileAndLaunchKernel(
      module, args, compileTargets[qpu_id],
      getCompileOptions(other_policies{}, qpu_id));
}

QPU &quantum_platform::addQPU(std::unique_ptr<QPU> qpu) {
  if (!qpu)
    throw std::invalid_argument("Cannot add a null QPU to the platform.");

  compileTargets.push_back(qpu->getCompileTarget(runtimeTarget.get()));
  runtimeEndpoints.push_back(RuntimeEndpoint::fromQPU(std::move(qpu)));
  return *runtimeEndpoints.back().getQPU();
}

void quantum_platform::addQPU(const CompileTarget &target,
                              const RuntimeEndpoint &endpoint) {
  compileTargets.push_back(target);
  runtimeEndpoints.push_back(endpoint);
}

void quantum_platform::clearQPUs() { clearQPUs({}); }

void quantum_platform::clearQPUs(
    const std::vector<RuntimeEndpoint> &retainedEndpoints) {
  // Stop removed QPUs before releasing their resources. Compile-target
  // overrides reinstall the same endpoints, so their queues must stay usable.
  std::unordered_set<const QPU *> retained;
  for (const auto &endpoint : retainedEndpoints)
    if (auto *qpu = endpoint.getQPU())
      retained.insert(qpu);
  for (auto &endpoint : runtimeEndpoints)
    if (auto *qpu = endpoint.getQPU())
      if (!retained.contains(qpu))
        qpu->shutdownExecutionQueue();
  runtimeEndpoints.clear();
  compileTargets.clear();
}

RuntimeEndpoint &quantum_platform::getRuntimeEndpoint(std::size_t qpuId) {
  validateQpuId(qpuId);
  return runtimeEndpoints[qpuId];
}

std::optional<std::size_t>
quantum_platform::getQpuIdForExecutionThread() const {
  const auto thisThread = std::this_thread::get_id();
  for (std::size_t qpuId = 0; qpuId < runtimeEndpoints.size(); ++qpuId) {
    const auto *qpu = runtimeEndpoints[qpuId].getQPU();
    if (qpu && qpu->getExecutionThreadId() == thisThread)
      return qpuId;
  }
  return std::nullopt;
}

void quantum_platform::prepareCurrentWorkerForSeed() {
  // A worker already has a platform. Leave lazy initialization on the calling
  // thread to NVQIR, which may initialize both the simulator and the platform.
  if (!platform)
    return;
  if (auto qpuId = platform->getQpuIdForExecutionThread())
    platform->prepareExecution(*qpuId);
}

void quantum_platform::onRandomSeedSet(std::size_t seed) {
  if (auto qpuId = getQpuIdForExecutionThread()) {
    runtimeEndpoints[*qpuId].getQPU()->onRandomSeedSet(seed);
    return;
  }
  // Send on the notification to all QPUs.
  for (std::size_t qpuId = 0; qpuId < runtimeEndpoints.size(); ++qpuId) {
    auto *qpu = runtimeEndpoints[qpuId].getQPU();
    if (!qpu)
      continue;
    qpu->onRandomSeedSet(seed);
  }
}

cudaq::CodeGenConfig quantum_platform::get_codegen_config() {
  if (runtimeTarget &&
      !runtimeTarget->config.getCodeGenSpec(runtimeTarget->runtimeConfig)
           .empty()) {
    auto config = cudaq::parseCodeGenTranslation(
        runtimeTarget->config.getCodeGenSpec(runtimeTarget->runtimeConfig));
    return config;
  }

  // The target config doesn't specify a codegen setting
  CodeGenConfig config = {.profile = "qir-adaptive",
                          .isQIRProfile = true,
                          .version = QirVersion::version_1_0,
                          .qir_major_version = 1,
                          .qir_minor_version = 0,
                          .isAdaptiveProfile = true,
                          .isBaseProfile = false,
                          .integerComputations = true,
                          .floatComputations = true,
                          .outputLog = !is_remote(),
                          .eraseStackBounding = false,
                          .eraseRecordCalls = false,
                          .allowAllInstructions = true};

  return config;
}

const RuntimeTarget *quantum_platform::get_runtime_target() const {
  return runtimeTarget.get();
}

bool quantum_platform::is_library_mode() const {
  if (libraryModeOverride > 0)
    return true;
  const auto *rt = get_runtime_target();
  if (!rt || !rt->config.BackendConfig)
    return false;
  auto &bc = rt->config.BackendConfig.value();
  return !bc.LibraryModeExecutionManager.empty();
}
} // namespace cudaq

cudaq::KernelThunkResultType
cudaq::altLaunchKernel(const char *kernelName,
                       cudaq::KernelThunkType kernelFunc, void *kernelArgs,
                       std::uint64_t argsSize, std::uint64_t resultOffset) {
  ScopedTraceWithContext("altLaunchKernel", kernelName, argsSize);
  auto &platform = *getQuantumPlatformInternal();
  std::string kernName = kernelName;
  KernelArgs args{KernelArgs::PackedArgs{kernelArgs, argsSize, resultOffset}};
  SourceModule src{kernName, kernelFunc};
  auto ctx = cudaq::getExecutionContext();
  if (ctx && ctx->executeKernelApi) {
    ctx->executeKernelApi(src, args);
    return {};
  }
  std::size_t qpu_id = cudaq::getCurrentQpuId();
  return platform.compileAndLaunchKernel(src, args, qpu_id);
}

cudaq::KernelThunkResultType
cudaq::streamlinedLaunchKernel(const char *kernelName,
                               const std::vector<void *> &rawArgs) {
  std::size_t argsSize = rawArgs.size();
  ScopedTraceWithContext("streamlinedLaunchKernel", kernelName, argsSize);
  std::string kernName = kernelName;
  KernelArgs args{rawArgs};
  SourceModule src{kernName};
  auto ctx = cudaq::getExecutionContext();
  if (ctx && ctx->executeKernelApi) {
    ctx->executeKernelApi(src, args);
    return {};
  }
  auto &platform = *getQuantumPlatformInternal();
  std::size_t qpu_id = cudaq::getCurrentQpuId();
  [[maybe_unused]] auto r = platform.compileAndLaunchKernel(src, args, qpu_id);
  // NB: The streamlined launch will never return results. Use alt or hybrid if
  // the kernel returns results.
  return {};
}

cudaq::KernelThunkResultType
cudaq::streamlinedLaunchModule(const CompiledModule &compiled,
                               const std::vector<void *> &rawArgs) {
  ScopedTraceWithContext("streamlinedLaunchModule", compiled.getName(),
                         rawArgs.size());

  auto ctx = cudaq::getExecutionContext();
  if (ctx && ctx->executeKernelApi) {
    ctx->executeKernelApi(compiled, {rawArgs});
    return {};
  }
  auto &platform = *getQuantumPlatformInternal();
  std::size_t qpu_id = getCurrentQpuId();
  return platform.compileAndLaunchKernel(compiled, {rawArgs}, qpu_id);
}

cudaq::KernelThunkResultType
cudaq::hybridLaunchKernel(const char *kernelName, cudaq::KernelThunkType kernel,
                          void *args, std::uint64_t argsSize,
                          std::uint64_t resultOffset,
                          const std::vector<void *> &rawArgs) {
  ScopedTraceWithContext("hybridLaunchKernel", kernelName);
  auto &platform = *getQuantumPlatformInternal();
  const std::string kernName = kernelName;
  std::size_t qpu_id = cudaq::getCurrentQpuId();
  SourceModule src{kernName, kernel};

  KernelArgs kargs = platform.is_remote(qpu_id)
                         ? KernelArgs{rawArgs}
                         : KernelArgs{{args, argsSize, resultOffset}, rawArgs};

  auto ctx = cudaq::getExecutionContext();
  if (ctx && ctx->executeKernelApi) {
    ctx->executeKernelApi(src, kargs);
    return {};
  }

  if (platform.is_remote(qpu_id)) {
    // This path should never call a kernel that returns results.
    [[maybe_unused]] auto r =
        platform.compileAndLaunchKernel(src, kargs, qpu_id);
    return {};
  }
  return platform.compileAndLaunchKernel(src, kargs, qpu_id);
}
