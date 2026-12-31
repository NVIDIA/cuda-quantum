/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/CompiledModule.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/algorithms/dem/policy.h"
#include "cudaq/algorithms/msm/policy.h"
#include "cudaq/algorithms/observe/policy.h"
#include "cudaq/algorithms/policies.h"
#include "cudaq/algorithms/run/policy.h"
#include "cudaq/algorithms/sample/policy.h"
#include "cudaq/platform/QuantumExecutionQueue.h"
#include "cudaq/platform/RuntimeEndpoint.h"
#include "cudaq/platform/qpu.h"
#include "cudaq/platform/qpu_utils.h"
#include "cudaq/platform/quantum_platform.h"
#include "cudaq/ptsbe/policy.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cxxabi.h>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace cudaq;

TEST(QuantumExecutionQueueTester, canEnqueueWhileCompletedTaskIsDestroyed) {
  // Simulate a destructor waiting for the submitting thread to release the GIL.
  struct Task {
    std::promise<void> &destroying;
    std::future<void> &submitted;
    bool ran = false;

    void operator()() { ran = true; }
    ~Task() {
      if (!ran)
        return;
      destroying.set_value();
      EXPECT_EQ(submitted.wait_for(std::chrono::seconds(5)),
                std::future_status::ready);
    }
  };

  std::promise<void> destroying, submitted, finished;
  auto submission = submitted.get_future();
  QuantumExecutionQueue queue;
  QuantumTask first = Task{destroying, submission};
  QuantumTask second = [&] { finished.set_value(); };
  queue.enqueue(first);
  ASSERT_EQ(destroying.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  queue.enqueue(second);
  submitted.set_value();
  EXPECT_EQ(finished.get_future().wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
}

// The flags live outside the QPU so the test never reads freed memory.
TEST(QuantumPlatformTester, clearWaitsForActiveTaskBeforeDestroyingQPU) {
  std::atomic<bool> destroyed = false;
  std::promise<void> entered;
  std::promise<bool> observedDestruction;
  class QueuedQPU : public QPU {
    std::atomic<bool> &destroyed;

  public:
    explicit QueuedQPU(std::atomic<bool> &flag) : destroyed(flag) {}
    ~QueuedQPU() override { destroyed = true; }
    CompileTarget getCompileTarget(const RuntimeTarget *) override {
      return {};
    }
    void enqueue(QuantumTask &task) override { execution_queue->enqueue(task); }
    KernelThunkResultType launchKernel(const other_policies &,
                                       const CompiledModule &,
                                       KernelArgs) override {
      return {};
    }
  };
  class QueueTestPlatform : public quantum_platform {
  public:
    using quantum_platform::addQPU;
    using quantum_platform::clearQPUs;
  } platform;
  auto qpu = std::make_unique<QueuedQPU>(destroyed);
  QuantumTask task = [&] {
    entered.set_value();
    // Without shutting down the execution queue first, clearQPUs destroys the
    // QPU during this window.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (!destroyed && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    observedDestruction.set_value(destroyed.load());
  };
  qpu->enqueue(task);
  entered.get_future().wait();
  platform.addQPU(std::move(qpu));
  platform.clearQPUs();
  EXPECT_FALSE(observedDestruction.get_future().get());
  EXPECT_TRUE(destroyed);
}

namespace {

class CompileTargetTestQPU : public QPU {
public:
  /// Number of times `launchKernel(sample_policy)` was called on this QPU.
  std::size_t sampleLaunchCount = 0;

  CompileTarget getCompileTarget(const RuntimeTarget *) override {
    CompileTarget ct;
    config::CustomPipelineLowering lowering;
    lowering.highLevelPipeline = "custom_pipeline";
    ct.stages.push_back(
        config::CompilationStage{.irOutputProfile = config::UncheckedProfile{},
                                 .lowering = std::move(lowering)});
    ct.fullySpecialize = false;
    ct.overrideAOTCompilation = true;
    ct.supportExplicitMeasurements = true;
    return ct;
  }

  sample_result launchKernel(const sample_policy &, const CompiledModule &,
                             KernelArgs) override {
    ++sampleLaunchCount;
    return {};
  }

  void enqueue(QuantumTask &) override {}
  KernelThunkResultType launchKernel(const other_policies &,
                                     const CompiledModule &,
                                     KernelArgs) override {
    return {};
  }
};

class TestPlatform : public quantum_platform {
public:
  explicit TestPlatform(std::size_t numQpus = 1) { resetQpus(numQpus); }

  CompileTargetTestQPU *getQpu(std::size_t qpuId) {
    if (qpuId >= qpuPtrs.size() || qpuPtrs[qpuId] == nullptr)
      throw std::out_of_range("No legacy QPU at id " + std::to_string(qpuId));
    return qpuPtrs[qpuId];
  }

  void resetQpus(std::size_t numQpus = 1) {
    clearQPUs();
    qpuPtrs.clear();
    for (std::size_t i = 0; i < numQpus; ++i)
      addTestQpu();
  }

  void addTestQpu() {
    auto qpu = std::make_unique<CompileTargetTestQPU>();
    auto *raw = qpu.get();
    addQPU(std::move(qpu));
    qpuPtrs.resize(num_qpus(), nullptr);
    qpuPtrs[num_qpus() - 1] = raw;
  }

  void setEndpoint(const CompileTarget &target, RuntimeEndpoint endpoint) {
    clearQPUs();
    qpuPtrs.clear();
    addQPU(target, endpoint);
  }

  void addCustomQpu(const CompileTarget &target, RuntimeEndpoint endpoint) {
    addQPU(target, endpoint);
  }

private:
  std::vector<CompileTargetTestQPU *> qpuPtrs;
};

CompileTarget makePlatformCompileTarget() {
  CompileTarget ct;
  config::CustomPipelineLowering lowering;
  lowering.highLevelPipeline = "custom_platform";
  ct.stages.push_back(
      config::CompilationStage{.irOutputProfile = config::UncheckedProfile{},
                               .lowering = std::move(lowering)});
  ct.fullySpecialize = true;
  ct.overrideAOTCompilation = false;
  ct.supportDeviceCalls = true;
  return ct;
}

/// The custom pipeline lowering of a compile target's single stage.
const config::CustomPipelineLowering &
getCustomPipelineLowering(const CompileTarget &ct) {
  EXPECT_EQ(ct.stages.size(), 1u);
  const auto &lowering = ct.stages.at(0).lowering;
  EXPECT_TRUE(std::holds_alternative<config::CustomPipelineLowering>(lowering));
  return std::get<config::CustomPipelineLowering>(lowering);
}

sample_result taggedSampleFn(std::any &impl, const sample_policy &,
                             const CompiledModule &, KernelArgs) {
  EXPECT_EQ(std::any_cast<int>(impl), 99);
  return {};
}

/// A launch function that counts its invocations in the endpoint state, to
/// check that writes to `impl` stick across launches.
sample_result countingSampleFn(std::any &impl, const sample_policy &,
                               const CompiledModule &, KernelArgs) {
  impl = std::any_cast<int>(impl) + 1;
  return {};
}

template <typename Policy>
void setLaunchFn(RuntimeEndpoint &endpoint, detail::launch_fn_type<Policy> fn) {
  endpoint.dispatch.set<Policy>(fn);
}

template <typename Policy>
typename Policy::result_type
recordDispatchFn(std::any &impl, const Policy &policy, const CompiledModule &,
                 KernelArgs) {
  EXPECT_EQ(std::any_cast<int>(impl), 42);
  impl = get_policy_name(policy);
  return typename Policy::result_type{};
}

template <typename Policy>
void testPolicyDispatch(const Policy &policy) {
  RuntimeEndpoint endpoint{.impl = 42};
  setLaunchFn<Policy>(endpoint, recordDispatchFn<Policy>);

  CompiledModule module;
  (void)endpoint.launchKernel(policy, module, {});

  EXPECT_EQ(std::any_cast<std::string>(endpoint.impl), get_policy_name(policy));
}

/// A test utility that expects `fn` to throw an exception of type `E` but
/// handles the case where RTTI mismatches and exception type is lost.
template <typename E, typename Fn>
std::optional<std::string> expectThrows(Fn &&fn,
                                        std::string_view exception_type) {
  try {
    fn();
  } catch (const E &e) {
    return e.what();
  } catch (...) {
    // Fallback when RTTI mismatches and exception type is lost.
    int status = -1;
    char *demangled = nullptr;

    if (auto *tinfo = abi::__cxa_current_exception_type()) {
      demangled = abi::__cxa_demangle(tinfo->name(), nullptr, nullptr, &status);
    }

    if (status != 0 || !demangled) {
      std::cerr << "\033[33m[  WARNING ]\033[0m Got exception as expected but "
                   "failed to demangle exception type. Ignoring test\n";
      return std::nullopt;
    }
    std::string type_name = demangled;
    std::free(demangled);

    // Assert that an exception was indeed thrown and its type string contains
    // 'runtime_error'
    EXPECT_NE(type_name.find(exception_type), std::string::npos)
        << "Caught unexpected exception. Expected '" << exception_type
        << "' but got '" << type_name << "'";
    return std::nullopt;
  }
  ADD_FAILURE() << "expected exception of type " << exception_type;
  return std::nullopt;
}

template <typename Fn>
void expectUnsupported(Fn &&fn, const std::string &what) {
  auto msg = expectThrows<std::runtime_error>(fn, "runtime_error");
  if (msg) {
    EXPECT_NE(msg->find(what), std::string::npos) << *msg;
    EXPECT_NE(msg->find("This QPU does not support"), std::string::npos)
        << *msg;
  }
}

} // namespace

TEST(QuantumPlatformLifetimeDeathTest, ReleasesEndpointsBeforePluginGlobals) {
  // Re-exec to avoid inheriting locked runtime mutexes.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        static int released = 0;
        static TestPlatform first(0);
        static TestPlatform second(0);

        // Both platforms must release resources before plugin shutdown.
        std::atexit([] {
          if (released != 2)
            std::_Exit(1);
        });
        detail::registerPlatformCleanup();
        // Repeated cleanup must be safe.
        detail::registerPlatformCleanup();
        {
          RuntimeEndpoint endpoint;
          endpoint.impl = std::shared_ptr<int>(new int(0), [](int *value) {
            ++released;
            delete value;
          });
          first.setEndpoint({}, endpoint);
          endpoint.impl = std::shared_ptr<int>(new int(0), [](int *value) {
            ++released;
            delete value;
          });
          second.setEndpoint({}, endpoint);
          // Destroyed platforms must leave the registry.
          TestPlatform temporary(0);
        }
        if (released != 0)
          std::_Exit(2);
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(QuantumPlatformCompileTargetTester, legacyEmulationNeedsJitNotTargetCode) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(),
                       RuntimeEndpoint{.isEmulated = true});

  auto options = platform.getCompileOptions(other_policies{});
  EXPECT_TRUE(options.emulate);
  EXPECT_TRUE(options.emitJit);
  EXPECT_FALSE(options.emitTargetCode);
  EXPECT_TRUE(platform.getCompileOptions(sample_policy{}).emitTargetCode);
}

TEST(QuantumPlatformCompileTargetTester, fallsBackToQpuWhenUnset) {
  TestPlatform platform;

  auto ct = platform.getCompileTarget();
  EXPECT_EQ(getCustomPipelineLowering(ct).highLevelPipeline, "custom_pipeline");
  EXPECT_FALSE(ct.fullySpecialize);
  EXPECT_TRUE(ct.overrideAOTCompilation);
}

TEST(QuantumPlatformCompileTargetTester, usesPlatformOverrideWhenSet) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(), RuntimeEndpoint{.impl = 0});

  auto ct = platform.getCompileTarget();
  EXPECT_EQ(getCustomPipelineLowering(ct).highLevelPipeline, "custom_platform");
  EXPECT_TRUE(ct.fullySpecialize);
  EXPECT_FALSE(ct.overrideAOTCompilation);
  EXPECT_TRUE(ct.supportDeviceCalls);
}

TEST(QuantumPlatformCompileTargetTester,
     capabilityQueriesReportCompileTargetFlags) {
  TestPlatform platform;
  EXPECT_TRUE(platform.supports_explicit_measurements());

  platform.setEndpoint(CompileTarget{.supportExplicitMeasurements = false},
                       RuntimeEndpoint{.impl = 0});

  EXPECT_FALSE(platform.supports_explicit_measurements());
}

TEST(QuantumPlatformCompileTargetTester, otherPoliciesFallsBackToQpuWhenUnset) {
  TestPlatform platform;

  auto ct = platform.getCompileTarget();
  EXPECT_EQ(getCustomPipelineLowering(ct).highLevelPipeline, "custom_pipeline");
}

TEST(QuantumPlatformCompileTargetTester, otherPoliciesUsesPlatformOverride) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(), RuntimeEndpoint{.impl = 0});

  auto ct = platform.getCompileTarget();
  EXPECT_EQ(getCustomPipelineLowering(ct).highLevelPipeline, "custom_platform");
  EXPECT_TRUE(ct.fullySpecialize);
}

TEST(QuantumPlatformCompileTargetTester, newRandomSeedKeepsEndpointTarget) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(), RuntimeEndpoint{.impl = 0});

  platform.onRandomSeedSet(42);

  auto ct = platform.getCompileTarget();
  EXPECT_EQ(getCustomPipelineLowering(ct).highLevelPipeline, "custom_platform");
  EXPECT_TRUE(getCustomPipelineLowering(ct).lowLevelPipeline.empty());
}

TEST(QuantumPlatformCompileTargetTester, rejectsInvalidQpuId) {
  TestPlatform platform;

  expectThrows<std::invalid_argument>(
      [&] { (void)platform.getCompileTarget(/*qpu_id=*/1); },
      "invalid_argument");
}

TEST(QuantumPlatformRuntimeEndpointTester, fallsBackToQpuWhenUnset) {
  TestPlatform platform;
  auto &endpoint = platform.getRuntimeEndpoint(/*qpuId=*/0);

  auto *qpu = endpoint.getQPU();
  ASSERT_NE(qpu, nullptr);
  EXPECT_EQ(qpu, platform.getQpu(0));
  EXPECT_NE(endpoint.dispatch.get<sample_policy>(), nullptr);
}

TEST(QuantumPlatformRuntimeEndpointTester, usesPlatformOverrideWhenSet) {
  TestPlatform platform;
  RuntimeEndpoint override;
  override.dispatch.set<sample_policy>(taggedSampleFn);
  override.impl = 42;
  platform.setEndpoint(makePlatformCompileTarget(), std::move(override));

  auto &endpoint = platform.getRuntimeEndpoint(/*qpuId=*/0);
  EXPECT_EQ(std::any_cast<int>(endpoint.impl), 42);
  EXPECT_EQ(endpoint.dispatch.get<sample_policy>(), taggedSampleFn);
}

TEST(QuantumPlatformRuntimeEndpointTester, returnsPerQpuOverrides) {
  TestPlatform platform(0);
  platform.addCustomQpu(makePlatformCompileTarget(),
                        RuntimeEndpoint{.impl = 10});
  platform.addCustomQpu(makePlatformCompileTarget(),
                        RuntimeEndpoint{.impl = 20});

  EXPECT_EQ(std::any_cast<int>(platform.getRuntimeEndpoint(0).impl), 10);
  EXPECT_EQ(std::any_cast<int>(platform.getRuntimeEndpoint(1).impl), 20);
}

TEST(QuantumPlatformRuntimeEndpointTester, rejectsInvalidQpuId) {
  TestPlatform platform;
  expectThrows<std::invalid_argument>(
      [&] { platform.getRuntimeEndpoint(/*qpuId=*/1); }, "invalid_argument");
}

// The platform owns its endpoints and hands them out by reference, so state
// written into `impl` by a launch must be visible to the next launch.
TEST(QuantumPlatformRuntimeEndpointTester,
     endpointStatePersistsAcrossLaunches) {
  TestPlatform platform;
  RuntimeEndpoint counting;
  counting.dispatch.set<sample_policy>(countingSampleFn);
  counting.impl = 0;
  platform.setEndpoint(makePlatformCompileTarget(), std::move(counting));

  CompiledModule module;
  (void)platform.getRuntimeEndpoint().launchKernel(sample_policy{}, module, {});
  (void)platform.getRuntimeEndpoint().launchKernel(sample_policy{}, module, {});

  EXPECT_EQ(std::any_cast<int>(platform.getRuntimeEndpoint().impl), 2);
}

// The lazily-created QPU fallback endpoint must be cached, too: otherwise each
// `getRuntimeEndpoint` call would hand out a fresh copy.
TEST(QuantumPlatformRuntimeEndpointTester, fallbackEndpointIsStable) {
  TestPlatform platform;
  auto *first = &platform.getRuntimeEndpoint(/*qpuId=*/0);
  auto *second = &platform.getRuntimeEndpoint(/*qpuId=*/0);
  EXPECT_EQ(first, second);
}

// Changing the target destroys the platform's QPUs and creates new ones. The
// endpoints wrap the QPUs by reference, so replacing the QPUs must reset them
// rather than leave a wrapper pointing at a destroyed QPU.
TEST(QuantumPlatformRuntimeEndpointTester, recreatingQpusResetsEndpoints) {
  TestPlatform platform;
  RuntimeEndpoint endpoint;
  endpoint.dispatch.set<sample_policy>(taggedSampleFn);
  endpoint.impl = 42;
  platform.setEndpoint(makePlatformCompileTarget(), std::move(endpoint));
  ASSERT_EQ(std::any_cast<int>(platform.getRuntimeEndpoint().impl), 42);

  platform.resetQpus();
  EXPECT_EQ(platform.getRuntimeEndpoint().getQPU(), platform.getQpu(0));
  EXPECT_NE(platform.getRuntimeEndpoint().dispatch.get<sample_policy>(),
            taggedSampleFn);
}

// Appending a QPU takes the next free ID, so the endpoints keyed by the
// existing IDs keep describing the same QPUs and must survive.
TEST(QuantumPlatformRuntimeEndpointTester, addingAQpuPreservesEndpoints) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(),
                       RuntimeEndpoint{.impl = 42});

  platform.addTestQpu();

  EXPECT_EQ(std::any_cast<int>(platform.getRuntimeEndpoint(0).impl), 42);
  EXPECT_EQ(platform.getRuntimeEndpoint(1).getQPU(), platform.getQpu(1));
}

// After the QPUs are replaced, launches must reach the current QPU.
TEST(QuantumPlatformRuntimeEndpointTester, launchesReachRecreatedQpu) {
  TestPlatform platform;
  CompiledModule module;

  (void)platform.getRuntimeEndpoint(/*qpuId=*/0)
      .launchKernel(sample_policy{}, module, {});
  EXPECT_EQ(platform.getQpu(0)->sampleLaunchCount, 1u);

  platform.resetQpus();

  // The replacement QPU has not been launched on yet.
  ASSERT_EQ(platform.getQpu(0)->sampleLaunchCount, 0u);
  (void)platform.getRuntimeEndpoint(/*qpuId=*/0)
      .launchKernel(sample_policy{}, module, {});
  EXPECT_EQ(platform.getQpu(0)->sampleLaunchCount, 1u);
}

TEST(RuntimeEndpointWrapQpuTester, forwardsLaunchToQpu) {
  auto qpu = std::make_unique<CompileTargetTestQPU>();
  auto endpoint = RuntimeEndpoint::fromQPU(std::move(qpu));
  auto *qpuPtr = endpoint.getQPU<CompileTargetTestQPU>();
  ASSERT_NE(qpuPtr, nullptr);

  CompiledModule module;
  (void)endpoint.launchKernel(sample_policy{}, module, {});
  (void)endpoint.launchKernel(sample_policy{}, module, {});

  EXPECT_EQ(qpuPtr->sampleLaunchCount, 2u);
}

TEST(RuntimeEndpointWrapQpuTester, forwardsLaunchThroughPlatformFallback) {
  TestPlatform platform;
  CompiledModule module;

  (void)platform.getRuntimeEndpoint(/*qpuId=*/0)
      .launchKernel(sample_policy{}, module, {});

  EXPECT_EQ(platform.getQpu(0)->sampleLaunchCount, 1u);
}

TEST(RuntimeEndpointLaunchKernelTester, throwsWhenFnUnset) {
  RuntimeEndpoint endpoint;
  CompiledModule module;
  expectThrows<std::runtime_error>(
      [&] { endpoint.launchKernel(sample_policy{}, module, {}); },
      "runtime_error");
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesSamplePolicy) {
  testPolicyDispatch(sample_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesAsyncSamplePolicy) {
  testPolicyDispatch(async_sample_policy{.inner = {}});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesObservePolicy) {
  testPolicyDispatch(observe_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesAsyncObservePolicy) {
  testPolicyDispatch(async_observe_policy{.inner = {}});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesRunPolicy) {
  testPolicyDispatch(run_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesAsyncRunPolicy) {
  testPolicyDispatch(async_run_policy{.inner = {}});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesMsmSizePolicy) {
  testPolicyDispatch(msm_size_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesMsmPolicy) {
  testPolicyDispatch(msm_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesDemPolicy) {
  testPolicyDispatch(dem_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesPtsbeSamplePolicy) {
  testPolicyDispatch(ptsbe::sample_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesEstimatePolicy) {
  testPolicyDispatch(estimate_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesTracerPolicy) {
  testPolicyDispatch(tracer_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesOrcaSamplePolicy) {
  testPolicyDispatch(orca::sample_policy{});
}

TEST(RuntimeEndpointLaunchKernelTester, dispatchesOrcaAsyncSamplePolicy) {
  testPolicyDispatch(orca::async_sample_policy{.inner = {}});
}

TEST(QuantumPlatformCustomEndpointTester, noiseModelOpsThrowWhenEndpointSet) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(), RuntimeEndpoint{.impl = 0});

  expectUnsupported([&] { platform.set_noise(nullptr); }, "set_noise");
  EXPECT_NO_THROW(platform.reset_noise());
}

// The launch preamble queries these on every kernel run, so they must not
// throw when an endpoint override is set.
TEST(QuantumPlatformCustomEndpointTester,
     capabilityQueriesReturnDefaultsWhenEndpointSet) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(), RuntimeEndpoint{.impl = 0});

  EXPECT_TRUE(platform.is_simulator());
  EXPECT_FALSE(platform.is_remote());
  EXPECT_FALSE(platform.is_emulated());
  EXPECT_FALSE(platform.supports_batched_run());
  EXPECT_TRUE(platform.supports_explicit_measurements());
  EXPECT_EQ(platform.get_noise(), nullptr);
}

// The endpoint's own flags are reported, not the (now detached) QPU's.
TEST(QuantumPlatformCustomEndpointTester,
     capabilityQueriesReportEndpointFlags) {
  TestPlatform platform;
  RuntimeEndpoint endpoint{.impl = 0};
  endpoint.isSimulator = false;
  endpoint.isRemote = true;
  endpoint.isEmulated = true;
  endpoint.supportsBatchedRun = true;
  platform.setEndpoint(makePlatformCompileTarget(), std::move(endpoint));

  EXPECT_FALSE(platform.is_simulator());
  EXPECT_TRUE(platform.is_remote());
  EXPECT_TRUE(platform.is_emulated());
  EXPECT_TRUE(platform.supports_batched_run());
}

// Unless set, batching follows the remote and emulated flags.
TEST(QuantumPlatformCustomEndpointTester, supportsBatchedRunDefaultsFromFlags) {
  TestPlatform remote;
  RuntimeEndpoint remoteEndpoint{.impl = 0};
  remoteEndpoint.isRemote = true;
  remote.setEndpoint(makePlatformCompileTarget(), std::move(remoteEndpoint));
  EXPECT_TRUE(remote.supports_batched_run());

  TestPlatform emulated;
  emulated.setEndpoint(makePlatformCompileTarget(),
                       RuntimeEndpoint{.isEmulated = true});
  EXPECT_TRUE(emulated.supports_batched_run());

  // An explicit value overrides the default.
  TestPlatform explicitOff;
  RuntimeEndpoint offEndpoint{.isEmulated = true};
  offEndpoint.supportsBatchedRun = false;
  explicitOff.setEndpoint(makePlatformCompileTarget(), std::move(offEndpoint));
  EXPECT_FALSE(explicitOff.supports_batched_run());
}

// Batching `run` shots is independent of emulation, which changes compilation.
TEST(QuantumPlatformCustomEndpointTester,
     supportsBatchedRunDoesNotImplyEmulation) {
  TestPlatform platform;
  RuntimeEndpoint endpoint{.impl = 0};
  endpoint.supportsBatchedRun = true;
  platform.setEndpoint(makePlatformCompileTarget(), std::move(endpoint));

  EXPECT_TRUE(platform.supports_batched_run());
  EXPECT_FALSE(platform.is_emulated());
  EXPECT_FALSE(platform.getCompileOptions(other_policies{}).emulate);
}

TEST(QuantumPlatformCustomEndpointTester, guardSilentWhenNoEndpointOverride) {
  TestPlatform platform;

  EXPECT_NO_THROW(platform.set_noise(nullptr));
  EXPECT_TRUE(platform.is_simulator());
  EXPECT_FALSE(platform.is_remote());
}

TEST(QuantumPlatformCustomEndpointTester, errorMessageIdentifiesOperation) {
  TestPlatform platform;
  platform.setEndpoint(makePlatformCompileTarget(), RuntimeEndpoint{.impl = 0});

  expectUnsupported([&] { platform.set_noise(nullptr); }, "set_noise");
}

TEST(QuantumPlatformTester, retainedEndpointsKeepTheirExecutionQueues) {
  class QueuedQPU : public CompileTargetTestQPU {
  public:
    void enqueue(QuantumTask &task) override { execution_queue->enqueue(task); }
  };
  class QueueTestPlatform : public quantum_platform {
  public:
    using quantum_platform::addQPU;
    using quantum_platform::clearQPUs;
  } platform;
  auto removed = RuntimeEndpoint::fromQPU(std::make_unique<QueuedQPU>());
  auto reused = RuntimeEndpoint::fromQPU(std::make_unique<QueuedQPU>());
  CompileTarget target;
  platform.addQPU(target, removed);
  platform.addQPU(target, reused);
  // Compile-target overrides copy endpoints, clear the platform, then reinstall
  // the same QPUs. Match QPU identity even when its index changes.
  std::vector<RuntimeEndpoint> retained{reused, RuntimeEndpoint{.impl = 0}};
  platform.clearQPUs(retained);
  for (const auto &endpoint : retained)
    platform.addQPU(target, endpoint);

  std::promise<void> executed;
  auto completed = executed.get_future();
  QuantumTask task = [&] { executed.set_value(); };
  ASSERT_NO_THROW(reused.getQPU()->enqueue(task));
  EXPECT_EQ(completed.wait_for(std::chrono::seconds(5)),
            std::future_status::ready);
  // Removed QPUs are stopped even if another endpoint still owns them.
  EXPECT_THROW(removed.getQPU()->enqueue(task), std::runtime_error);
  platform.clearQPUs();
  EXPECT_THROW(reused.getQPU()->enqueue(task), std::runtime_error);
}
