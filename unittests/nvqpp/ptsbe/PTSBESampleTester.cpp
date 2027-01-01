/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// PTSBE sample tests use the tracer context which behaves identically across
// all backends. Run only on qpp to avoid redundant test execution.
#if !defined(CUDAQ_BACKEND_DM) && !defined(CUDAQ_BACKEND_STIM) &&              \
    !defined(CUDAQ_BACKEND_TENSORNET) &&                                       \
    !defined(CUDAQ_BACKEND_CUSTATEVEC_FP32)

#include "CUDAQTestUtils.h"
#include "cudaq/algorithms/sample.h"
#include "cudaq/ptsbe/NoiseExtractor.h"
#include "cudaq/ptsbe/PTSBEExecutionData.h"
#include "cudaq/ptsbe/PTSBEOptions.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include "cudaq/ptsbe/PTSBESampleResult.h"
#include "cudaq/ptsbe/ShotAllocationStrategy.h"
#include "cudaq/ptsbe/strategies/ExhaustiveSamplingStrategy.h"

using namespace cudaq::ptsbe;

namespace ptsbe_sample_tester {

auto bellKernel = []() __qpu__ {
  cudaq::qvector q(2);
  h(q[0]);
  x<cudaq::ctrl>(q[0], q[1]);
  mz(q);
};

auto rotationKernel = [](double theta) __qpu__ {
  cudaq::qvector q(2);
  rx(theta, q[0]);
  ry(theta * 2, q[1]);
  mz(q);
};

auto ghzKernel = []() __qpu__ {
  cudaq::qvector q(3);
  h(q[0]);
  x<cudaq::ctrl>(q[0], q[1]);
  x<cudaq::ctrl>(q[1], q[2]);
  mz(q);
};

auto emptyKernel = []() __qpu__ {};

auto separatedMeasureKernel = []() __qpu__ {
  cudaq::qvector q(4);
  h(q[0]);
  x(q[2]);
  // Measure non-contiguous qubits: 0 and 2 (skip 1 and 3)
  mz(q[0]);
  mz(q[2]);
};

struct xOp {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
  }
};

auto inlineNoiseKernel = []() __qpu__ {
  cudaq::qubit q;
  x(q);
  cudaq::apply_noise<cudaq::depolarization_channel>(0.1, q);
  mz(q);
};

auto branchingKernel = []() __qpu__ {
  cudaq::qvector q(2);
  h(q[0]);
  if (mz(q[0]))
    x(q[1]);
};

auto resetKernel = []() __qpu__ {
  cudaq::qvector q(2);
  h(q[0]);
  reset(q[0]);
  x(q[1]);
  reset(q[1]);
  mz(q);
};

auto measureTwiceKernel = []() __qpu__ {
  cudaq::qubit q;
  h(q);
  mz(q);
  h(q);
  mz(q);
};

} // namespace ptsbe_sample_tester

using namespace ptsbe_sample_tester;

// ============================================================================
// TRACE CAPTURE TESTS
// ============================================================================

// The warning is emitted once per process, so this test must run before any
// other test that calls `execution_data()`: on macOS all tests of this
// executable run in one process.
CUDAQ_TEST(PTSBESampleTest, ExecutionDataWarningEmittedOnceOnlyWhenAccessed) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  sample_options noDataOptions;
  noDataOptions.shots = 1;
  noDataOptions.noise = noise;

  testing::internal::CaptureStdout();
  auto noDataResult = sample(noDataOptions, bellKernel);
  EXPECT_FALSE(noDataResult.has_execution_data());
  auto noWarning = testing::internal::GetCapturedStdout();
  constexpr std::string_view warningToken = "PTSBE execution data API is "
                                            "experimental";
  EXPECT_EQ(noWarning.find(warningToken), std::string::npos);

  sample_options withDataOptions;
  withDataOptions.shots = 1;
  withDataOptions.noise = noise;
  withDataOptions.ptsbe.return_execution_data = true;

  testing::internal::CaptureStdout();
  auto withDataResult1 = sample(withDataOptions, bellKernel);
  ASSERT_TRUE(withDataResult1.has_execution_data());
  EXPECT_NO_THROW((void)withDataResult1.execution_data());
  EXPECT_NO_THROW((void)withDataResult1.execution_data());

  auto withDataResult2 = sample(withDataOptions, bellKernel);
  ASSERT_TRUE(withDataResult2.has_execution_data());
  EXPECT_NO_THROW((void)withDataResult2.execution_data());
  auto warningOutput = testing::internal::GetCapturedStdout();

  const auto first = warningOutput.find(warningToken);
  ASSERT_NE(first, std::string::npos) << "Expected warning was not emitted.";
  const auto second =
      warningOutput.find(warningToken, first + warningToken.size());
  EXPECT_EQ(second, std::string::npos) << "Warning emitted more than once.";
}

CUDAQ_TEST(PTSBESampleTest, TracePTSBatchCapturesBellCircuit) {
  auto batch = detail::tracePTSBatch(bellKernel);
  // Bell circuit: h, x gates + mz measurements
  EXPECT_EQ(countInstructions(batch.trace, TraceInstructionType::Gate), 2);
}

CUDAQ_TEST(PTSBESampleTest, TracePTSBatchPreservesGateNames) {
  auto batch = detail::tracePTSBatch(bellKernel);

  // Find Gate instructions
  std::vector<const TraceInstruction *> gates;
  for (const auto &inst : batch.trace)
    if (inst.type == TraceInstructionType::Gate)
      gates.push_back(&inst);

  ASSERT_GE(gates.size(), 2u);
  EXPECT_EQ(gates[0]->name, "h");
  EXPECT_EQ(gates[1]->name, "x");
}

CUDAQ_TEST(PTSBESampleTest, TracePTSBatchHandlesKernelArgs) {
  auto batch = detail::tracePTSBatch(rotationKernel, 1.57);

  ASSERT_FALSE(batch.trace.empty());
  EXPECT_EQ(batch.trace[0].name, "rx");
  EXPECT_NEAR(batch.trace[0].params[0], 1.57, 0.01);
}

CUDAQ_TEST(PTSBESampleTest, TracePTSBatchHandlesEmptyKernel) {
  auto batch = detail::tracePTSBatch(emptyKernel);
  EXPECT_TRUE(batch.trace.empty());
}

// ============================================================================
// MCM DETECTION TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, ValidateKernelThrowsForMCMTrace) {
  cudaq::tracer_result traced;
  traced.hasConditionalsOnMeasureResults = true;
  try {
    detail::validatePTSBEKernel("testKernel", traced);
    FAIL() << "Expected an exception for MCM trace";
  } catch (...) {
  }
}

CUDAQ_TEST(PTSBESampleTest, TracerDetectsConditionalFeedback) {
  auto &platform = cudaq::get_platform();
  auto traced = cudaq::detail::launch(cudaq::tracer_policy{}, /*qpu_id=*/0,
                                      platform, branchingKernel);
  EXPECT_TRUE(traced.hasConditionalsOnMeasureResults);
  EXPECT_THROW(detail::tracePTSBatch(branchingKernel), std::runtime_error);
}

CUDAQ_TEST(PTSBESampleTest, TracerReportsNoConditionalFeedback) {
  auto &platform = cudaq::get_platform();
  auto traced = cudaq::detail::launch(cudaq::tracer_policy{}, /*qpu_id=*/0,
                                      platform, bellKernel);
  EXPECT_FALSE(traced.hasConditionalsOnMeasureResults);
}

CUDAQ_TEST(PTSBESampleTest, ValidateKernelNoThrowForValidTrace) {
  cudaq::tracer_result traced;
  EXPECT_NO_THROW(detail::validatePTSBEKernel("testKernel", traced));
}

CUDAQ_TEST(PTSBESampleTest, ValidateTraceAcceptsFinalMeasurements) {
  const std::vector<TraceInstruction> trace{
      {TraceInstructionType::Gate, "h", {0}, {}, {}},
      {TraceInstructionType::Measurement, "mz", {0}, {}, {}},
      {TraceInstructionType::Measurement, "mz", {1}, {}, {}}};
  EXPECT_NO_THROW(detail::validatePTSBETrace("testKernel", trace));
}

CUDAQ_TEST(PTSBESampleTest, ValidateTraceAllowsReset) {
  const std::vector<TraceInstruction> trace{
      {TraceInstructionType::Gate, "h", {1}, {}, {}},
      {TraceInstructionType::Reset, "reset", {1}, {}, {}},
      {TraceInstructionType::Measurement, "mz", {1}, {}, {}}};
  EXPECT_NO_THROW(detail::validatePTSBETrace("testKernel", trace, false));
  EXPECT_NO_THROW(detail::validatePTSBETrace("testKernel", trace, true));
}

CUDAQ_TEST(PTSBESampleTest, ValidateTraceMidCircuitNeedsExplicitMeasurements) {
  const std::vector<TraceInstruction> trace{
      {TraceInstructionType::Measurement, "mz", {0}, {}, {}},
      {TraceInstructionType::Gate, "h", {0}, {}, {}},
      {TraceInstructionType::Measurement, "mz", {0}, {}, {}}};
  try {
    detail::validatePTSBETrace("testKernel", trace, false);
    FAIL() << "Expected an exception for a mid-circuit measurement without "
              "explicit_measurements";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("explicit_measurements"),
              std::string::npos)
        << e.what();
    EXPECT_NE(
        std::string(e.what()).find("Kernel 'testKernel' measures qubit 0"),
        std::string::npos)
        << e.what();
  }
  EXPECT_NO_THROW(detail::validatePTSBETrace("testKernel", trace, true));
}

/// Expect `call` to throw a std::runtime_error whose message contains `text`.
template <typename Call>
void expectRuntimeError(Call &&call, const std::string &text) {
  try {
    call();
    FAIL() << "Expected an exception containing: " << text;
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
  }
}

// Only kernels that return void are accepted.
template <typename Kernel>
concept PTSBESampleCallable =
    requires(const cudaq::noise_model &noise, Kernel kernel) {
      cudaq::ptsbe::sample(noise, 10, kernel);
      cudaq::ptsbe::sample_async(noise, 10, kernel);
    };
static_assert(PTSBESampleCallable<void (*)()>);
static_assert(!PTSBESampleCallable<bool (*)()>);

CUDAQ_TEST(PTSBESampleTest, SampleSupportsReset) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
  const auto result = sample(noise, 50, resetKernel);
  EXPECT_EQ(result.get_total_shots(), 50);
  EXPECT_EQ(result.count("00"), 50);
}

CUDAQ_TEST(PTSBESampleTest, SampleMidCircuitNeedsExplicitMeasurements) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
  expectRuntimeError([&] { sample(noise, 10, measureTwiceKernel); },
                     "explicit_measurements");

  sample_options options{.shots = 40, .noise = noise};
  options.ptsbe.explicit_measurements = true;
  const auto result = sample(options, measureTwiceKernel);
  EXPECT_EQ(result.get_total_shots(), 40);
  EXPECT_EQ(result.sequential_data().size(), 40);
  for (const auto &bits : result.sequential_data())
    EXPECT_EQ(bits.size(), 2);
}

/// `explicit_measurements` gives the bits in measurement order, as in
/// `cudaq::sample`.
CUDAQ_TEST(PTSBESampleTest, ExplicitMeasurementsMatchSample) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    mz(q[2]);
    mz(q[0]);
    mz(q[1]);
  };
  const auto expected = cudaq::sample(
      cudaq::sample_options{.shots = 20, .explicit_measurements = true},
      kernel);

  sample_options options{.shots = 20};
  options.ptsbe.explicit_measurements = true;
  const auto result = sample(options, kernel);
  EXPECT_EQ(result.to_map(), expected.to_map());
  EXPECT_EQ(result.count("010"), 20);
  EXPECT_EQ(result.sequential_data(), expected.sequential_data());

  // Without the option the bits are by qubit index.
  const auto sorted = sample(sample_options{.shots = 20}, kernel);
  EXPECT_EQ(sorted.to_map(), cudaq::sample(20, kernel).to_map());
  EXPECT_EQ(sorted.count("100"), 20);
}

CUDAQ_TEST(PTSBESampleTest, ExplicitMeasurementsNeedMeasurement) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
  };
  sample_options options{.shots = 10};
  options.ptsbe.explicit_measurements = true;
  expectRuntimeError([&] { sample(options, kernel); },
                     "not supported on a kernel without any measurement");
}

/// With `explicit_measurements`, a qubit measured twice is listed twice.
CUDAQ_TEST(PTSBESampleTest, ExplicitMeasureQubitsKeepDuplicates) {
  using Type = TraceInstructionType;
  const std::vector<TraceInstruction> trace{
      {Type::Measurement, "mz", {1}, {}, {}},
      {Type::Gate, "h", {1}, {}, {}},
      {Type::Measurement, "mz", {0}, {}, {}},
      {Type::Measurement, "mz", {1}, {}, {}}};
  EXPECT_EQ(detail::extractMeasureQubits(trace),
            (std::vector<std::size_t>{0, 1}));
  EXPECT_EQ(detail::extractMeasureQubits(trace, true),
            (std::vector<std::size_t>{1, 0, 1}));
}

CUDAQ_TEST(PTSBESampleTest, SampleAsyncRejectsReset) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
  auto future = sample_async(noise, 10, resetKernel);
  expectRuntimeError([&] { future.get(); },
                     "`sample_async` does not support `reset`");
}

CUDAQ_TEST(PTSBESampleTest, SampleAsyncRejectsMidCircuitMeasurement) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
  auto future = sample_async(noise, 10, measureTwiceKernel);
  expectRuntimeError(
      [&] { future.get(); },
      "`sample_async` does not support mid-circuit measurements");
}

CUDAQ_TEST(PTSBESampleTest, SampleAsyncRejectsGeneralNoise) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::amplitude_damping_channel(0.1));
  auto future = sample_async(noise, 10, bellKernel);
  expectRuntimeError(
      [&] { future.get(); },
      "`sample_async` does not support noise channels that are not unitary");
}

/// `sample_async` has its own check for reset and mid-circuit measurement.
CUDAQ_TEST(PTSBESampleTest, AsyncTraceCheck) {
  using Type = TraceInstructionType;
  const std::vector<TraceInstruction> withReset{
      {Type::Gate, "x", {0}, {}, {}},
      {Type::Reset, "reset", {0}, {}, {}},
      {Type::Measurement, "mz", {0}, {}, {}}};
  expectRuntimeError([&] { detail::validatePTSBEAsyncTrace("k", withReset); },
                     "`sample_async` does not support `reset`");

  const std::vector<TraceInstruction> measuredTwice{
      {Type::Measurement, "mz", {0}, {}, {}},
      {Type::Gate, "h", {0}, {}, {}},
      {Type::Measurement, "mz", {0}, {}, {}}};
  expectRuntimeError(
      [&] { detail::validatePTSBEAsyncTrace("k", measuredTwice); },
      "`sample_async` does not support mid-circuit measurements");

  const std::vector<TraceInstruction> plain{
      {Type::Gate, "h", {0}, {}, {}}, {Type::Measurement, "mz", {0}, {}, {}}};
  EXPECT_NO_THROW(detail::validatePTSBEAsyncTrace("k", plain));
}

/// `sample_async` rejects a channel that is not a unitary mixture.
CUDAQ_TEST(PTSBESampleTest, AsyncNoiseCheckRejectsResidualNoise) {
  using Type = TraceInstructionType;
  auto mixture = cudaq::depolarization_channel(0.1);
  mixture.generateUnitaryParameters();
  const std::vector<TraceInstruction> unitary{
      {Type::Gate, "h", {0}, {}, {}},
      {Type::Noise, "depolarization", {0}, {}, {}, mixture},
      {Type::Measurement, "mz", {0}, {}, {}}};
  EXPECT_NO_THROW(detail::validatePTSBEAsyncNoise("k", unitary));

  auto damping = cudaq::amplitude_damping_channel(0.2);
  damping.generateUnitaryParameters();
  ASSERT_FALSE(damping.is_unitary_mixture());
  const std::vector<TraceInstruction> residual{
      {Type::Gate, "h", {0}, {}, {}},
      {Type::Noise, "amplitude_damping", {0}, {}, {}, damping},
      {Type::Measurement, "mz", {0}, {}, {}}};
  expectRuntimeError([&] { detail::validatePTSBEAsyncNoise("k", residual); },
                     "`sample_async` does not support noise channels");
}

CUDAQ_TEST(PTSBESampleTest, NamedRegistersRejected) {
  // No name or `__global__`: accepted
  cudaq::Trace globalTrace;
  globalTrace.appendMeasurement("mz", {{2, 0}});
  globalTrace.appendMeasurement("mz", {{2, 1}}, "__global__");
  EXPECT_NO_THROW(detail::validateNamedRegisters("testKernel", globalTrace));

  // Named register: rejected
  cudaq::Trace namedTrace;
  namedTrace.appendMeasurement("mz", {{2, 0}}, "my_register");
  try {
    detail::validateNamedRegisters("testKernel", namedTrace);
    FAIL() << "Expected an exception for a named register";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find(
                  "PTSBE does not support named measurement results. Kernel "
                  "'testKernel' stores a measurement in 'my_register'"),
              std::string::npos)
        << e.what();
  }
}

CUDAQ_TEST(PTSBESampleTest, SampleRejectsNamedRegister) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    // Library mode has no named `mz`, so name the register directly.
    cudaq::getExecutionManager()->measure({2, q[0].id()}, "first");
    mz(q[1]);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
  try {
    sample(noise, 10, kernel);
    FAIL() << "Expected an exception for a named register";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("stores a measurement in 'first'"),
              std::string::npos)
        << e.what();
  }
}

// ============================================================================
// PTSBATCH CONSTRUCTION TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, PTSBatchHasCorrectMeasureQubits) {
  auto batch = detail::tracePTSBatch(bellKernel);
  EXPECT_EQ(batch.measureQubits.size(), 2);
  EXPECT_EQ(batch.measureQubits[0], 0);
  EXPECT_EQ(batch.measureQubits[1], 1);
}

CUDAQ_TEST(PTSBESampleTest, PTSBatchFromGHZHas3Qubits) {
  auto batch = detail::tracePTSBatch(ghzKernel);
  EXPECT_EQ(numQubits(batch.trace), 3);
  EXPECT_EQ(batch.measureQubits.size(), 3);
}

CUDAQ_TEST(PTSBESampleTest, PTSBatchTrajectoriesEmptyForPOC) {
  auto batch = detail::tracePTSBatch(bellKernel);
  EXPECT_TRUE(batch.trajectories.empty());
}

// Kernel allocates 4 qubits but only measures q[0] and q[2].
// extractMeasureQubits derives the list from Measurement entries,
// so only the actually-measured qubits appear, by qubit index.
CUDAQ_TEST(PTSBESampleTest, PTSBatchSeparatedMeasureQubits) {
  auto batch = detail::tracePTSBatch(separatedMeasureKernel);
  EXPECT_EQ(batch.measureQubits.size(), 2);
  EXPECT_EQ(batch.measureQubits[0], 0);
  EXPECT_EQ(batch.measureQubits[1], 2);
}

CUDAQ_TEST(PTSBESampleTest, PTSBatchQubitInfoPreserved) {
  auto batch = detail::tracePTSBatch(bellKernel);

  // Find Gate instructions
  std::vector<const TraceInstruction *> gates;
  for (const auto &inst : batch.trace)
    if (inst.type == TraceInstructionType::Gate)
      gates.push_back(&inst);

  ASSERT_GE(gates.size(), 2u);
  // H gate targets qubit 0
  EXPECT_EQ(gates[0]->targets.size(), 1);
  EXPECT_EQ(gates[0]->targets[0], 0);
  // CNOT: control qubit 0, target qubit 1
  EXPECT_EQ(gates[1]->controls.size(), 1);
  EXPECT_EQ(gates[1]->controls[0], 0);
  EXPECT_EQ(gates[1]->targets.size(), 1);
  EXPECT_EQ(gates[1]->targets[0], 1);
}

// ============================================================================
// DISPATCH TESTS
// ============================================================================

// ptsbe::sample with matching noise model produces non-empty results
CUDAQ_TEST(PTSBESampleTest, SampleWithPTSBEReturnsResults) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  auto result = sample(noise, 50, bellKernel);
  // With noise matching circuit gates, trajectories are generated
  EXPECT_GT(result.size(), 0);
  EXPECT_EQ(result.get_total_shots(), 50);
}

// Kernel with no explicit mz() should implicitly measure all qubits,
// matching standard cudaq::sample() behavior.
CUDAQ_TEST(PTSBESampleTest, SampleImplicitMeasureAllQubits) {
  cudaq::noise_model noise;
  noise.add_channel<cudaq::types::x>({0}, cudaq::bit_flip_channel(0.1));

  auto result = sample(noise, 50, xOp{});
  EXPECT_EQ(result.get_total_shots(), 50);
  EXPECT_GT(result.size(), 0u);
}

// The implicit measurement covers allocated qubits that no gate acts on.
CUDAQ_TEST(PTSBESampleTest, SampleImplicitMeasureIdleQubits) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
  };

  // No noise site: the noise-free result.
  auto noiseFree = sample(cudaq::noise_model{}, 50, kernel);
  EXPECT_EQ(noiseFree.count("100"), 50);

  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::bit_flip_channel(0.1));
  auto noisy = sample(noise, 50, kernel);
  EXPECT_EQ(noisy.count("100") + noisy.count("000"), 50);
}

// The shot allocation is independent of the trajectory sampling.
CUDAQ_TEST(PTSBESampleTest, UniformAllocationIsUnbiasedOverSeeds) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::bit_flip_channel(0.5));

  // Three shots for two trajectories: one of them gets the extra shot.
  std::size_t ones = 0;
  for (std::size_t seed = 1; seed <= 100; ++seed) {
    cudaq::set_random_seed(seed);
    sample_options opts{.shots = 3, .noise = noise};
    opts.ptsbe.shot_allocation =
        ShotAllocationStrategy(ShotAllocationStrategy::Type::UNIFORM);
    ones += sample(opts, kernel).count("1");
  }
  // About 150 of the 300 shots are expected to give 1.
  EXPECT_GT(ones, 120);
  EXPECT_LT(ones, 180);
}

// Test that a batch with valid trace but no trajectories returns empty results
CUDAQ_TEST(PTSBESampleTest, ExecuteWithEmptyTrajectoriesReturnsEmpty) {
  // Capture a valid trace first
  auto batch = detail::tracePTSBatch(bellKernel);
  // Clear trajectories (they're already empty from tracePTSBatch)
  EXPECT_TRUE(batch.trajectories.empty());

  // No trajectories - should return empty results
  auto results = detail::samplePTSBEWithLifecycle(batch);
  EXPECT_TRUE(results.empty());
}

CUDAQ_TEST(PTSBESampleTest, FullInterceptFlowCapturesTrace) {
  auto batch = detail::tracePTSBatch(bellKernel);
  EXPECT_FALSE(batch.trace.empty());
  EXPECT_FALSE(batch.measureQubits.empty());

  // With no trajectories, should return empty (not throw)
  auto results = detail::samplePTSBEWithLifecycle(batch);
  EXPECT_TRUE(results.empty());
}

// ============================================================================
// PTSBE SAMPLE API TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, RunSamplingPTSBEAcceptsShotAllocationStrategy) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::depolarization_channel(0.01));

  auto &platform = cudaq::get_platform();
  platform.set_noise(&noise);

  PTSBEOptions ptsbe_opts;
  ptsbe_opts.shot_allocation =
      ShotAllocationStrategy(ShotAllocationStrategy::Type::UNIFORM);
  auto result = detail::runSamplingPTSBE([]() { bellKernel(); }, platform,
                                         cudaq::getKernelName(bellKernel), 50,
                                         ptsbe_opts);

  platform.reset_noise();
  (void)result;
}

CUDAQ_TEST(PTSBESampleTest, PTSBESampleWithShotAllocationOption) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.02));

  sample_options options;
  options.shots = 100;
  options.noise = noise;
  options.ptsbe.shot_allocation =
      ShotAllocationStrategy(ShotAllocationStrategy::Type::UNIFORM);

  auto result = sample(options, bellKernel);
  (void)result;
}

CUDAQ_TEST(PTSBESampleTest, EstimatedProbabilityIsShareOfWeight) {
  std::vector<cudaq::KrausTrajectory> trajectories(3);
  trajectories[0].weight = 6;
  trajectories[1].weight = 3;
  trajectories[2].weight = 1;
  detail::setEstimatedProbabilities(trajectories);
  EXPECT_DOUBLE_EQ(trajectories[0].estimated_probability, 0.6);
  EXPECT_DOUBLE_EQ(trajectories[1].estimated_probability, 0.3);
  EXPECT_DOUBLE_EQ(trajectories[2].estimated_probability, 0.1);
}

/// Reweighting UNIFORM counts gives back the circuit's statistics.
CUDAQ_TEST(PTSBESampleTest, UniformAllocationReweightsToCircuitStatistics) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::bit_flip_channel(0.2));

  sample_options options{.shots = 100, .noise = noise};
  options.ptsbe.return_execution_data = true;
  options.ptsbe.strategy = std::make_shared<ExhaustiveSamplingStrategy>();
  options.ptsbe.shot_allocation =
      ShotAllocationStrategy(ShotAllocationStrategy::Type::UNIFORM);
  const auto result = sample(options, kernel);

  // The counts are 50/50, not the circuit's 80/20.
  EXPECT_EQ(result.count("1"), 50);

  const auto &trajectories = result.execution_data().trajectories;
  ASSERT_EQ(trajectories.size(), 2);
  double total = 0.0, one = 0.0;
  for (const auto &trajectory : trajectories) {
    EXPECT_EQ(trajectory.num_shots, 50);
    EXPECT_NEAR(trajectory.estimated_probability, trajectory.probability,
                1e-12);
    total += trajectory.estimated_probability;
    const auto ones = trajectory.measurement_counts.find("1");
    if (ones != trajectory.measurement_counts.end())
      one += trajectory.estimated_probability * ones->second /
             trajectory.num_shots;
  }
  EXPECT_NEAR(total, 1.0, 1e-12);
  EXPECT_NEAR(one, 0.8, 1e-12);
}

CUDAQ_TEST(PTSBESampleTest, EstimatedProbabilityFromDraws) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.2));

  sample_options options{.shots = 200, .noise = noise};
  options.ptsbe.return_execution_data = true;
  const auto result = sample(options, bellKernel);

  // Trajectories without shots are not listed, so compare ratios.
  const auto &trajectories = result.execution_data().trajectories;
  ASSERT_FALSE(trajectories.empty());
  const auto &first = trajectories.front();
  EXPECT_GT(first.estimated_probability, 0.0);
  for (const auto &trajectory : trajectories)
    EXPECT_NEAR(trajectory.estimated_probability * first.multiplicity,
                first.estimated_probability * trajectory.multiplicity, 1e-12);
}

// Test that tracePTSBatch correctly captures GHZ circuit structure
CUDAQ_TEST(PTSBESampleTest, TracePTSBatchCapturesGHZCircuit) {
  auto batch = detail::tracePTSBatch(ghzKernel);
  // GHZ has 3 gates (h, cx, cx)
  EXPECT_EQ(countInstructions(batch.trace, TraceInstructionType::Gate), 3);
  // 3 qubits
  EXPECT_EQ(batch.measureQubits.size(), 3);
}

// Test that tracePTSBatch correctly handles parameterized kernels
CUDAQ_TEST(PTSBESampleTest, TracePTSBatchHandlesParameterizedKernel) {
  auto batch = detail::tracePTSBatch(rotationKernel, 1.57);
  // rotationKernel has 2 gates (rx, ry)
  EXPECT_EQ(countInstructions(batch.trace, TraceInstructionType::Gate), 2);
  // 2 qubits
  EXPECT_EQ(batch.measureQubits.size(), 2);
}

// End-to-end test for PTSBE pipeline.

// Pipeline:
// 1. capture trace
// 2. extract noise sites
// 3. generate trajectories
// 4. allocate shots
// 5. run PTSBE execution
// 6. aggregate results
// 7. verify allocation, verify total counts equals total shots.
CUDAQ_TEST(PTSBESampleTest, E2E_GenerateTrajectoriesAllocateShotsRunSample) {
  // Noise model: depolarization on "h"
  cudaq::noise_model noise;
  noise.add_channel("h", {0}, cudaq::depolarization_channel(0.01));

  // Capture raw trace from kernel
  auto &platform = cudaq::get_platform();
  auto traced = cudaq::detail::launch(cudaq::tracer_policy{}, /*qpu_id=*/0,
                                      platform, [&]() { bellKernel(); });
  detail::cleanupTracerQubits(traced.trace);

  // Build PTSBE trace with noise model and extract noise sites
  PTSBatch batch;
  batch.trace = detail::buildPTSBETrace(traced.trace, noise);
  batch.measureQubits = detail::extractMeasureQubits(batch.trace);
  EXPECT_FALSE(batch.trace.empty());
  EXPECT_FALSE(batch.measureQubits.empty());

  auto extraction = detail::extractNoiseSites(batch.trace);
  ASSERT_GT(extraction.noise_sites.size(), 0)
      << "Expected at least one noise site for h gate";
  EXPECT_TRUE(extraction.all_unitary_mixtures);

  // Generate trajectories
  ExhaustiveSamplingStrategy strategy;
  const std::size_t max_trajectories = 24;
  auto trajectories =
      strategy.generateTrajectories(extraction.noise_sites, max_trajectories);
  ASSERT_GT(trajectories.size(), 0) << "Expected at least one trajectory";

  // Assign to batch
  batch.trajectories = std::move(trajectories);

  // Allocate shots across trajectories
  const std::size_t total_shots = 50;
  ShotAllocationStrategy shot_strategy(
      ShotAllocationStrategy::Type::PROPORTIONAL);
  allocateShots(batch.trajectories, total_shots, shot_strategy);

  // Verify allocation
  std::size_t sum_shots = 0;
  for (const auto &t : batch.trajectories)
    sum_shots += t.num_shots;
  EXPECT_EQ(sum_shots, total_shots);

  // Execute PTSBE and aggregate
  auto results = detail::samplePTSBEWithLifecycle(batch);
  EXPECT_EQ(results.size(), batch.trajectories.size());

  auto result = detail::aggregateResults(results);

  // Total counts should equal total shots
  EXPECT_EQ(result.get_total_shots(), total_shots);
}

// ============================================================================
// EXECUTION DATA INTEGRATION TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, SampleWithExecutionDataPopulatesData) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  sample_options options;
  options.shots = 100;
  options.noise = noise;
  options.ptsbe.return_execution_data = true;

  auto result = sample(options, bellKernel);

  ASSERT_TRUE(result.has_execution_data());
  const auto &data = result.execution_data();

  EXPECT_GT(data.instructions.size(), 0);
  // Bell circuit: h, x -> 2 gates
  EXPECT_EQ(data.count_instructions(TraceInstructionType::Gate), 2);
  // Noise on h gate -> at least 1 noise instruction
  EXPECT_GE(data.count_instructions(TraceInstructionType::Noise), 1);
  // 2 qubits measured
  EXPECT_EQ(data.count_instructions(TraceInstructionType::Measurement), 2);

  // First instruction should be the h gate
  EXPECT_EQ(data.instructions[0].type, TraceInstructionType::Gate);
  EXPECT_EQ(data.instructions[0].name, "h");

  // Noise instructions should have a channel attached
  for (const auto &inst : data.instructions) {
    if (inst.type == TraceInstructionType::Noise) {
      EXPECT_TRUE(inst.channel.has_value());
      EXPECT_TRUE(inst.channel->is_unitary_mixture());
    }
  }
}

CUDAQ_TEST(PTSBESampleTest, SampleWithoutExecutionDataHasNoData) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  sample_options options;
  options.shots = 100;
  options.noise = noise;
  // return_execution_data defaults to false

  auto result = sample(options, bellKernel);

  EXPECT_FALSE(result.has_execution_data());
}

// ============================================================================
// PTSBE SAMPLE RESULT TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, SampleResultDefaultConstruction) {
  sample_result r;
  EXPECT_FALSE(r.has_execution_data());
}

CUDAQ_TEST(PTSBESampleTest, SampleResultMoveFromBaseResult) {
  cudaq::CountsDictionary counts;
  counts["00"] = 50;
  counts["11"] = 50;
  cudaq::sample_result baseResult{cudaq::ExecutionResult(counts)};

  sample_result r(std::move(baseResult));
  EXPECT_FALSE(r.has_execution_data());
  // Inherited data should be accessible
  EXPECT_GT(r.size(), 0);
}

CUDAQ_TEST(PTSBESampleTest, SampleResultConstructionWithExecutionData) {
  cudaq::CountsDictionary counts;
  counts["00"] = 40;
  counts["11"] = 60;
  cudaq::sample_result baseResult{cudaq::ExecutionResult(counts)};

  PTSBEExecutionData executionData;
  executionData.instructions.push_back(
      TraceInstruction{TraceInstructionType::Gate, "h", {0}, {}, {}});
  executionData.instructions.push_back(
      TraceInstruction{TraceInstructionType::Measurement, "mz", {0}, {}, {}});

  sample_result r(std::move(baseResult), std::move(executionData));

  ASSERT_TRUE(r.has_execution_data());
  EXPECT_EQ(r.execution_data().instructions.size(), 2);
  EXPECT_EQ(r.execution_data().instructions[0].name, "h");
  EXPECT_EQ(r.execution_data().instructions[0].type,
            TraceInstructionType::Gate);
  EXPECT_EQ(r.execution_data().instructions[1].type,
            TraceInstructionType::Measurement);
}

CUDAQ_TEST(PTSBESampleTest, SampleResultInheritedAccess) {
  cudaq::CountsDictionary counts;
  counts["00"] = 50;
  counts["11"] = 50;
  cudaq::sample_result baseResult{cudaq::ExecutionResult(counts)};

  sample_result r(std::move(baseResult));

  EXPECT_GT(r.size(), 0);
  auto mp = r.most_probable();
  EXPECT_TRUE(mp == "00" || mp == "11");
}

CUDAQ_TEST(PTSBESampleTest, SampleResultExecutionDataThrowsWhenNotPresent) {
  sample_result r;
  try {
    r.execution_data();
    FAIL() << "expected an exception when execution data is not present";
  } catch (...) {
    // Expected: any exception
  }
}

CUDAQ_TEST(PTSBESampleTest, SampleResultSetExecutionData) {
  sample_result r;
  EXPECT_FALSE(r.has_execution_data());

  PTSBEExecutionData executionData;
  executionData.instructions.push_back(
      TraceInstruction{TraceInstructionType::Gate, "h", {0}, {}, {}});
  executionData.instructions.push_back(TraceInstruction{
      TraceInstructionType::Noise, "depolarizing", {0}, {}, {0.01}});
  executionData.instructions.push_back(
      TraceInstruction{TraceInstructionType::Measurement, "mz", {0}, {}, {}});

  r.set_execution_data(std::move(executionData));

  ASSERT_TRUE(r.has_execution_data());
  EXPECT_EQ(r.execution_data().instructions.size(), 3);
  EXPECT_EQ(r.execution_data().instructions[0].name, "h");
  EXPECT_EQ(r.execution_data().instructions[1].name, "depolarizing");
  EXPECT_EQ(r.execution_data().instructions[2].name, "mz");
}

CUDAQ_TEST(PTSBESampleTest, SampleAsyncWithOptions) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  sample_options options;
  options.shots = 50;
  options.noise = noise;
  options.ptsbe.return_execution_data = true;

  auto future = sample_async(options, bellKernel);
  auto result = future.get();

  EXPECT_EQ(result.get_total_shots(), 50);
  ASSERT_TRUE(result.has_execution_data());
  EXPECT_GT(result.execution_data().instructions.size(), 0);
}

// Noise model goes out of scope before .get() -- must not crash because
// runSamplingAsyncPTSBE copies the noise model into the async lambda.
CUDAQ_TEST(PTSBESampleTest, SampleAsyncNoiseModelDestroyed) {
  async_sample_result future;
  {
    cudaq::noise_model noise;
    noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
    future = sample_async(noise, 50, bellKernel);
  }
  auto result = future.get();
  EXPECT_EQ(result.get_total_shots(), 50);
  EXPECT_GT(result.size(), 0u);
}

// Exceptions thrown inside the async lambda must propagate to .get(),
// not cause std::terminate or std::future_error.
CUDAQ_TEST(PTSBESampleTest, SampleAsyncPropagatesException) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  auto &platform = cudaq::get_platform();

  auto future = detail::runSamplingAsyncPTSBE(
      []() { throw std::runtime_error("injected async failure"); }, platform,
      "test_kernel", 10, PTSBEOptions{}, /*qpu_id=*/0, noise);

  try {
    [[maybe_unused]] auto result = future.get();
    FAIL() << "Expected exception from async PTSBE sampling";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("injected async failure"),
              std::string::npos);
  } catch (const std::exception &e) {
    FAIL() << "Expected std::runtime_error, got: " << e.what();
  }
}

CUDAQ_TEST(PTSBESampleTest, BroadcastReturnsMultipleResults) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("rx", cudaq::depolarization_channel(0.01));
  noise.add_all_qubit_channel("ry", cudaq::depolarization_channel(0.01));

  sample_options options;
  options.shots = 100;
  options.noise = noise;

  auto params = cudaq::make_argset(std::vector<double>{0.1, 0.5, 1.0});
  auto results = sample(options, rotationKernel, params);

  EXPECT_EQ(results.size(), 3);
  for (auto &r : results) {
    EXPECT_EQ(r.get_total_shots(), 100);
    EXPECT_FALSE(r.to_map().empty());
  }
}

CUDAQ_TEST(PTSBESampleTest, BroadcastResultCountMatchesParams) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("rx", cudaq::depolarization_channel(0.01));
  noise.add_all_qubit_channel("ry", cudaq::depolarization_channel(0.01));

  sample_options options;
  options.shots = 50;
  options.noise = noise;

  std::vector<double> angles = {0.0, 0.25, 0.5, 0.75, 1.0};
  auto params = cudaq::make_argset(angles);
  auto results = sample(options, rotationKernel, params);

  EXPECT_EQ(results.size(), angles.size());
}

CUDAQ_TEST(PTSBESampleTest, NoiseCheckSimple) {
  cudaq::set_random_seed(13);
  cudaq::kraus_channel depol({cudaq::complex{0.99498743710662, 0.0},
                              {0.0, 0.0},
                              {0.0, 0.0},
                              {0.99498743710662, 0.0}},
                             {cudaq::complex{0.0, 0.0},
                              {0.05773502691896258, 0.0},
                              {0.05773502691896258, 0.0},
                              {0.0, 0.0}},
                             {cudaq::complex{0.0, 0.0},
                              {0.0, -0.05773502691896258},
                              {0.0, 0.05773502691896258},
                              {0.0, 0.0}},
                             {cudaq::complex{0.05773502691896258, 0.0},
                              {0.0, 0.0},
                              {0.0, 0.0},
                              {-0.05773502691896258, 0.0}});
  cudaq::noise_model noise;
  noise.add_channel<cudaq::types::x>({0}, depol);

  auto result = sample(noise, 500, xOp{});
  EXPECT_EQ(result.get_total_shots(), 500);
  EXPECT_EQ(result.size(), 2);

  // No noise location: the noise-free result.
  cudaq::noise_model emptyNoise;
  result = sample(emptyNoise, 500, xOp{});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result.count("1"), 500);
}

// A kernel with no noise location gives the noise-free counts.
CUDAQ_TEST(PTSBESampleTest, NoNoiseLocationsGivesNoiseFreeResult) {
  cudaq::set_random_seed(13);

  cudaq::noise_model emptyNoise;
  auto result = sample(emptyNoise, 1000, bellKernel);
  EXPECT_EQ(result.get_total_shots(), 1000);
  EXPECT_EQ(result.size(), 2);
  EXPECT_EQ(result.count("00") + result.count("11"), 1000);
  EXPECT_GT(result.count("00"), 400);
  EXPECT_GT(result.count("11"), 400);

  // A noise model that matches no gate of the kernel.
  cudaq::noise_model noMatch;
  noMatch.add_all_qubit_channel("z", cudaq::bit_flip_channel(0.5));
  result = sample(noMatch, 1000, bellKernel);
  EXPECT_EQ(result.get_total_shots(), 1000);
  EXPECT_EQ(result.count("00") + result.count("11"), 1000);
}

// ============================================================================
// READOUT NOISE TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, SampleWithMzNoiseBitFlipFullFlip) {
  cudaq::set_random_seed(42);
  cudaq::noise_model noise;
  noise.add_channel("mz", {0}, cudaq::bit_flip_channel(1.0));

  auto result = sample(noise, 50, xOp{});

  // X|0>=|1>, BitFlip(1.0) on mz flips to "0"
  EXPECT_GT(result.count("0"), 40u);
  EXPECT_EQ(result.get_total_shots(), 50u);
}

CUDAQ_TEST(PTSBESampleTest, ExecutionDataIncludesMzNoise) {
  cudaq::noise_model noise;
  noise.add_channel("mz", {0}, cudaq::bit_flip_channel(0.1));

  sample_options options;
  options.shots = 100;
  options.noise = noise;
  options.ptsbe.return_execution_data = true;

  auto result = sample(options, xOp{});

  ASSERT_TRUE(result.has_execution_data());
  const auto &data = result.execution_data();

  EXPECT_EQ(data.count_instructions(TraceInstructionType::Gate), 1);
  EXPECT_GE(data.count_instructions(TraceInstructionType::Noise), 1);
  EXPECT_EQ(data.count_instructions(TraceInstructionType::Measurement), 1);
}

// ============================================================================
// POPULATE EXECUTION DATA TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, PopulateExecutionDataFiltersZeroShotTrajectories) {
  PTSBEExecutionData executionData;
  executionData.instructions.push_back(
      {TraceInstructionType::Noise, "depolarization", {0}, {}, {}});

  std::vector<cudaq::KrausTrajectory> trajectories;
  auto t0 = cudaq::KrausTrajectory(0, {}, 0.7, 0);
  t0.num_shots = 50;
  auto t1 = cudaq::KrausTrajectory(1, {}, 0.2, 0);
  t1.num_shots = 0;
  auto t2 = cudaq::KrausTrajectory(2, {}, 0.1, 0);
  t2.num_shots = 30;
  trajectories.push_back(std::move(t0));
  trajectories.push_back(std::move(t1));
  trajectories.push_back(std::move(t2));

  cudaq::CountsDictionary counts0{{"00", 30}, {"11", 20}};
  cudaq::CountsDictionary counts2{{"00", 20}, {"11", 10}};
  std::vector<cudaq::sample_result> results;
  results.push_back(cudaq::sample_result{cudaq::ExecutionResult{counts0}});
  results.push_back(
      cudaq::sample_result{cudaq::ExecutionResult{cudaq::CountsDictionary{}}});
  results.push_back(cudaq::sample_result{cudaq::ExecutionResult{counts2}});

  detail::populateExecutionDataTrajectories(
      executionData, std::move(trajectories), std::move(results));

  EXPECT_EQ(executionData.trajectories.size(), 2u);
  EXPECT_EQ(executionData.trajectories[0].trajectory_id, 0u);
  EXPECT_EQ(executionData.trajectories[1].trajectory_id, 2u);
}

CUDAQ_TEST(PTSBESampleTest, ZeroShotTrajectoriesNotReturnedInE2E) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));

  sample_options options;
  options.shots = 10;
  options.noise = noise;
  options.ptsbe.return_execution_data = true;
  options.ptsbe.max_trajectories = 1000;

  auto result = sample(options, bellKernel);

  ASSERT_TRUE(result.has_execution_data());
  const auto &data = result.execution_data();

  for (const auto &traj : data.trajectories) {
    EXPECT_GT(traj.num_shots, 0u)
        << "Trajectory " << traj.trajectory_id << " has 0 shots in output";
  }
}

CUDAQ_TEST(PTSBESampleTest, InlineApplyNoise) {
  sample_options options;
  options.shots = 50;
  options.ptsbe.return_execution_data = true;

  auto result = sample(options, inlineNoiseKernel);

  EXPECT_EQ(result.get_total_shots(), 50u);
  EXPECT_GT(result.size(), 0u);

  ASSERT_TRUE(result.has_execution_data());
  const auto &data = result.execution_data();

  auto gateCount = data.count_instructions(TraceInstructionType::Gate);
  EXPECT_EQ(gateCount, 1u);

  auto noiseCount = data.count_instructions(TraceInstructionType::Noise);
  EXPECT_GE(noiseCount, 1u);
}

// `apply_noise` acts after the gates before it: a phase flip between two
// Hadamard gates flips the qubit.
CUDAQ_TEST(PTSBESampleTest, InlineApplyNoiseKeepsItsPlace) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    cudaq::apply_noise<cudaq::phase_flip_channel>(1.0, q);
    h(q);
    mz(q);
  };

  auto result = sample(sample_options{.shots = 50}, kernel);
  EXPECT_EQ(result.count("1"), 50);
}

// Qubits allocated from an initial state are rejected.
CUDAQ_TEST(PTSBESampleTest, RejectsInitialState) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(std::vector<cudaq::complex>{0.0, 1.0});
    mz(q);
  };
  try {
    sample(sample_options{.shots = 10}, kernel);
    FAIL() << "Expected an error for the initial state.";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("initial state"), std::string::npos);
  }
}

// ============================================================================
// SEQUENTIAL DATA TESTS
// ============================================================================

CUDAQ_TEST(PTSBESampleTest, SequentialDataEmptyByDefault) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::depolarization_channel(0.05));
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.05));

  sample_options options;
  options.shots = 10;
  options.noise = noise;

  auto result = sample(options, bellKernel);
  EXPECT_EQ(result.get_total_shots(), 10u);
  auto seq = result.sequential_data();
  EXPECT_TRUE(seq.empty())
      << "sequential_data should be empty by default for PTSBE";
}

CUDAQ_TEST(PTSBESampleTest, SequentialDataPopulatedWhenRequested) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::depolarization_channel(0.05));
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.05));

  const std::size_t shots = 10;
  sample_options options;
  options.shots = shots;
  options.noise = noise;
  options.ptsbe.include_sequential_data = true;

  auto result = sample(options, bellKernel);
  EXPECT_EQ(result.get_total_shots(), shots);

  auto seq = result.sequential_data();
  EXPECT_EQ(seq.size(), shots)
      << "sequential_data length should equal shots when requested";

  auto countsMap = result.to_map();
  for (const auto &bitstring : seq) {
    EXPECT_FALSE(bitstring.empty());
    EXPECT_EQ(bitstring.size(), 2u) << "Bell circuit has 2 measured qubits";
    EXPECT_TRUE(countsMap.count(bitstring) > 0)
        << "Every sequential bitstring must appear in counts: " << bitstring;
  }
}

CUDAQ_TEST(PTSBESampleTest, SequentialDataWithGHZ) {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::depolarization_channel(0.01));
  noise.add_all_qubit_channel("x", cudaq::depolarization_channel(0.01));

  const std::size_t shots = 10;
  sample_options options;
  options.shots = shots;
  options.noise = noise;
  options.ptsbe.include_sequential_data = true;

  auto result = sample(options, ghzKernel);
  EXPECT_EQ(result.get_total_shots(), shots);

  auto seq = result.sequential_data();
  EXPECT_EQ(seq.size(), shots);

  for (const auto &bitstring : seq) {
    EXPECT_EQ(bitstring.size(), 3u) << "GHZ circuit has 3 measured qubits";
  }
}

#endif // !CUDAQ_BACKEND_DM && !CUDAQ_BACKEND_STIM && !CUDAQ_BACKEND_TENSORNET
       // && !CUDAQ_BACKEND_CUSTATEVEC_FP32
