/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/NoiseModel.h"
#include "common/Trace.h"
#include "cudaq/ptsbe/NoiseExtractor.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include "cudaq/ptsbe/strategies/ProbabilisticSamplingStrategy.h"
#include "cudaq/qis/execution_manager.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <utility>

using namespace cudaq::ptsbe;

/// Build PTSBE trace then extract noise sites (the two-step pipeline).
static detail::NoiseExtractionResult
buildAndExtract(const cudaq::Trace &trace, const cudaq::noise_model &noise) {
  auto ptsbe = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise);
  return cudaq::ptsbe::detail::extractNoiseSites(ptsbe);
}

cudaq::Trace createSimpleCircuit() {
  cudaq::Trace trace;
  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("x", {}, {cudaq::QuditInfo(2, 0)},
                          {cudaq::QuditInfo(2, 1)});
  trace.appendMeasurement("mz", {cudaq::QuditInfo(2, 0)});
  trace.appendMeasurement("mz", {cudaq::QuditInfo(2, 1)});
  return trace;
}

TEST(NoiseExtractorTest, EmptyCircuit) {
  cudaq::Trace empty_trace;
  cudaq::noise_model noise_model;

  auto result = buildAndExtract(empty_trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 0);
  EXPECT_EQ(result.total_instructions, 0);
  EXPECT_EQ(result.noisy_instructions, 0);
  EXPECT_TRUE(result.all_unitary_mixtures);
}

TEST(NoiseExtractorTest, NoNoiseModel) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 0);
  // Gate(h), Gate(x), Measurement(mz q0), Measurement(mz q1)
  EXPECT_EQ(result.total_instructions, 4);
  EXPECT_EQ(result.noisy_instructions, 0);
  EXPECT_TRUE(result.all_unitary_mixtures);
}

TEST(NoiseExtractorTest, SingleQubitDepolarization) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 1);
  // Gate(h), Noise(depol), Gate(x), Meas(q0), Meas(q1)
  EXPECT_EQ(result.total_instructions, 5);
  EXPECT_EQ(result.noisy_instructions, 1);
  EXPECT_TRUE(result.all_unitary_mixtures);

  const auto &np = result.noise_sites[0];
  EXPECT_EQ(np.circuit_location, 1);
  EXPECT_EQ(np.qubits.size(), 1);
  EXPECT_EQ(np.qubits[0], 0);
  EXPECT_EQ(np.channel.size(), 4);
  EXPECT_EQ(np.channel.probabilities.size(), 4);
  EXPECT_TRUE(np.channel.is_unitary_mixture());
}

TEST(NoiseExtractorTest, TwoQubitDepolarization) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("x", {0, 1}, cudaq::depolarization2(0.05));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 1);
  EXPECT_EQ(result.noisy_instructions, 1);
  EXPECT_TRUE(result.all_unitary_mixtures);

  const auto &np = result.noise_sites[0];
  // Gate(h), Gate(x), Noise(depol2), Meas, Meas
  EXPECT_EQ(np.circuit_location, 2);
  EXPECT_GE(np.qubits.size(), 1);
  EXPECT_TRUE(np.channel.is_unitary_mixture());
}

TEST(NoiseExtractorTest, MultipleNoiseSites) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("x", {0, 1}, cudaq::depolarization2(0.02));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 2);
  EXPECT_EQ(result.noisy_instructions, 2);
  EXPECT_TRUE(result.all_unitary_mixtures);

  // Gate(h), Noise(depol), Gate(x), Noise(depol2), Meas, Meas
  EXPECT_EQ(result.noise_sites[0].circuit_location, 1);
  EXPECT_EQ(result.noise_sites[1].circuit_location, 3);
}

TEST(NoiseExtractorTest, BitFlipChannelIsUnitaryMixture) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::bit_flip_channel(0.1));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 1);
  EXPECT_TRUE(result.all_unitary_mixtures);
  EXPECT_TRUE(result.noise_sites[0].channel.is_unitary_mixture());
}

TEST(NoiseExtractorTest, PhaseFlipChannelIsUnitaryMixture) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::phase_flip_channel(0.05));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 1);
  EXPECT_TRUE(result.all_unitary_mixtures);
  EXPECT_TRUE(result.noise_sites[0].channel.is_unitary_mixture());
}

TEST(NoiseExtractorTest, AmplitudeDampingBuildsBatchWithResidual) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::amplitude_damping_channel(0.1));

  auto ptsbe = detail::buildPTSBETrace(trace, noise_model);
  PTSBEOptions options;
  options.strategy = std::make_shared<ProbabilisticSamplingStrategy>(42, 200);
  auto batch = detail::buildPTSBatchFromTrace(std::move(ptsbe), options, 100);
  EXPECT_EQ(batch.totalShots(), 100);
  EXPECT_FALSE(batch.trajectories.empty());
  bool sawResidual = false;
  for (const auto &traj : batch.trajectories)
    for (const auto &sel : traj.kraus_selections)
      sawResidual |= sel.is_residual;
  EXPECT_TRUE(sawResidual);
}

TEST(NoiseExtractorTest, GeneralChannelFlagsScaledIdentity) {
  // 90% identity and 10% amplitude damping with gamma = 0.5.
  const double a = std::sqrt(0.9), b = std::sqrt(0.1), c = std::sqrt(0.5);
  const cudaq::kraus_channel channel(std::vector<cudaq::kraus_op>{
      cudaq::kraus_op{{a, 0., 0., a}}, cudaq::kraus_op{{b, 0., 0., b * c}},
      cudaq::kraus_op{{0., b * c, 0., 0.}}});
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;
  noise_model.add_channel("h", {0}, channel);

  auto result = buildAndExtract(trace, noise_model);
  ASSERT_EQ(result.noise_sites.size(), 1);
  const auto &site = result.noise_sites[0].channel;
  EXPECT_FALSE(site.is_unitary_mixture());
  EXPECT_TRUE(site.is_identity_op(0));
  EXPECT_FALSE(site.is_identity_op(1));
  EXPECT_FALSE(site.is_identity_op(2));
}

TEST(NoiseExtractorTest, PreservesInstructionOrder) {
  cudaq::Trace trace;

  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("x", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("y", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("z", {}, {}, {cudaq::QuditInfo(2, 0)});

  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("x", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("y", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("z", {0}, cudaq::depolarization_channel(0.01));

  auto result = buildAndExtract(trace, noise_model);

  ASSERT_EQ(result.noise_sites.size(), 4);

  // Noise entries are interleaved: G,N,G,N,G,N,G,N -> locations 1,3,5,7
  EXPECT_EQ(result.noise_sites[0].circuit_location, 1);
  EXPECT_EQ(result.noise_sites[1].circuit_location, 3);
  EXPECT_EQ(result.noise_sites[2].circuit_location, 5);
  EXPECT_EQ(result.noise_sites[3].circuit_location, 7);

  // Verify strictly increasing order
  for (std::size_t i = 1; i < result.noise_sites.size(); ++i)
    EXPECT_GT(result.noise_sites[i].circuit_location,
              result.noise_sites[i - 1].circuit_location);
}

TEST(NoiseExtractorTest, HandlesGapsInNoisyInstructions) {
  cudaq::Trace trace;

  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("x", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("y", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("z", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendMeasurement("mz", {cudaq::QuditInfo(2, 0)});

  cudaq::noise_model noise_model;
  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("z", {0}, cudaq::depolarization_channel(0.01));

  auto result = buildAndExtract(trace, noise_model);

  ASSERT_EQ(result.noise_sites.size(), 2);
  // Gate(h), Noise, Gate(x), Gate(y), Gate(z), Noise, Measurement = 7
  EXPECT_EQ(result.total_instructions, 7);
  EXPECT_EQ(result.noisy_instructions, 2);

  EXPECT_EQ(result.noise_sites[0].circuit_location, 1);
  EXPECT_EQ(result.noise_sites[1].circuit_location, 5);
}

TEST(NoiseExtractorTest, GracefulValidation_ValidChannels) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;
  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));

  auto result = buildAndExtract(trace, noise_model);

  ASSERT_EQ(result.noise_sites.size(), 1);
  EXPECT_TRUE(result.all_unitary_mixtures);
}

TEST(NoiseExtractorTest, SingleQubitGateTracksQubit) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;
  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));

  auto result = buildAndExtract(trace, noise_model);

  ASSERT_EQ(result.noise_sites.size(), 1);
  EXPECT_EQ(result.noise_sites[0].qubits.size(), 1);
  EXPECT_EQ(result.noise_sites[0].qubits[0], 0);
}

TEST(NoiseExtractorTest, TwoQubitGateTracksQubits) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  noise_model.add_channel("x", {0, 1}, cudaq::depolarization2(0.01));

  auto result = buildAndExtract(trace, noise_model);

  ASSERT_EQ(result.noise_sites.size(), 1);

  const auto &qubits = result.noise_sites[0].qubits;
  EXPECT_GE(qubits.size(), 1);

  bool has_qubit_0 = std::find(qubits.begin(), qubits.end(), 0) != qubits.end();
  bool has_qubit_1 = std::find(qubits.begin(), qubits.end(), 1) != qubits.end();

  EXPECT_TRUE(has_qubit_0 || has_qubit_1);
}

TEST(NoiseExtractorTest, LargeCircuit) {
  constexpr std::size_t NUM_QUBITS = 10;
  constexpr std::size_t NUM_GATES = 100;

  cudaq::Trace trace;
  for (std::size_t i = 0; i < NUM_GATES; ++i) {
    trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, i % NUM_QUBITS)});
  }
  for (std::size_t q = 0; q < NUM_QUBITS; ++q) {
    trace.appendMeasurement("mz", {cudaq::QuditInfo(2, q)});
  }

  cudaq::noise_model noise_model;
  for (std::size_t q = 0; q < NUM_QUBITS; ++q) {
    noise_model.add_channel("h", {q}, cudaq::depolarization_channel(0.01));
  }

  auto result = buildAndExtract(trace, noise_model);

  // 100 gates + 100 noise + 10 measurements = 210
  EXPECT_EQ(result.total_instructions, NUM_GATES * 2 + NUM_QUBITS);
  EXPECT_EQ(result.noise_sites.size(), NUM_GATES);
  EXPECT_EQ(result.noisy_instructions, NUM_GATES);
  EXPECT_TRUE(result.all_unitary_mixtures);
}

TEST(NoiseExtractorTest, KrausConversion) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;
  noise_model.add_channel("h", {0}, cudaq::bit_flip_channel(0.1));

  auto result = buildAndExtract(trace, noise_model);

  ASSERT_EQ(result.noise_sites.size(), 1);

  const auto &kraus_ops = result.noise_sites[0].channel.get_ops();

  EXPECT_EQ(kraus_ops.size(), 2);

  for (const auto &op : kraus_ops) {
    EXPECT_EQ(op.data.size(), 4);
  }

  for (const auto &op : kraus_ops) {
    for (const auto &elem : op.data) {
      EXPECT_TRUE(std::isfinite(elem.real()));
      EXPECT_TRUE(std::isfinite(elem.imag()));
    }
  }
}

TEST(NoiseExtractorTest, RoundedZeroResidualBuildsBaseOnlyBatch) {
  auto trace = createSimpleCircuit();
  cudaq::noise_model noise_model;

  // Rounding the residual to zero leaves unitary_ops empty, so the channel
  // still routes through the walker with base-only tokens.
  noise_model.add_channel("h", {0}, cudaq::amplitude_damping_channel(5e-10));

  auto ptsbe = detail::buildPTSBETrace(trace, noise_model);
  auto batch = detail::buildPTSBatchFromTrace(std::move(ptsbe), {}, 10);
  EXPECT_EQ(batch.totalShots(), 10);
  ASSERT_FALSE(batch.trajectories.empty());
  for (const auto &traj : batch.trajectories)
    for (const auto &sel : traj.kraus_selections)
      EXPECT_FALSE(sel.is_residual);
}

TEST(NoiseExtractorTest, Integration_MultipleChannelsSameInstruction) {
  cudaq::Trace trace;
  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 0)});

  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::bit_flip_channel(0.01));
  noise_model.add_channel("h", {0}, cudaq::phase_flip_channel(0.01));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_GE(result.noise_sites.size(), 1);
  EXPECT_TRUE(result.all_unitary_mixtures);
}

TEST(NoiseExtractorTest, Integration_DifferentNoiseTypes) {
  cudaq::Trace trace;

  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("x", {}, {}, {cudaq::QuditInfo(2, 1)});
  trace.appendInstruction("y", {}, {}, {cudaq::QuditInfo(2, 2)});
  trace.appendInstruction("z", {}, {}, {cudaq::QuditInfo(2, 3)});

  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("x", {1}, cudaq::bit_flip_channel(0.02));
  noise_model.add_channel("y", {2}, cudaq::phase_flip_channel(0.015));
  noise_model.add_channel("z", {3}, cudaq::depolarization_channel(0.025));

  auto result = buildAndExtract(trace, noise_model);

  EXPECT_EQ(result.noise_sites.size(), 4);
  EXPECT_EQ(result.noisy_instructions, 4);
  EXPECT_TRUE(result.all_unitary_mixtures);

  // Interleaved: G,N,G,N,G,N,G,N -> locations 1,3,5,7
  for (std::size_t i = 1; i < result.noise_sites.size(); ++i)
    EXPECT_GT(result.noise_sites[i].circuit_location,
              result.noise_sites[i - 1].circuit_location);
}

TEST(NoiseExtractorTest, Integration_ComplexCircuitStructure) {
  cudaq::Trace trace;

  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 1)});
  trace.appendInstruction("x", {}, {cudaq::QuditInfo(2, 0)},
                          {cudaq::QuditInfo(2, 1)});
  trace.appendInstruction("y", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("z", {}, {cudaq::QuditInfo(2, 1)},
                          {cudaq::QuditInfo(2, 2)});
  trace.appendInstruction("h", {}, {}, {cudaq::QuditInfo(2, 2)});
  trace.appendMeasurement("mz", {cudaq::QuditInfo(2, 0)});
  trace.appendMeasurement("mz", {cudaq::QuditInfo(2, 1)});
  trace.appendMeasurement("mz", {cudaq::QuditInfo(2, 2)});

  cudaq::noise_model noise_model;

  noise_model.add_channel("h", {0}, cudaq::depolarization_channel(0.01));
  noise_model.add_channel("x", {0, 1}, cudaq::depolarization2(0.02));
  noise_model.add_channel("h", {2}, cudaq::bit_flip_channel(0.015));

  auto result = buildAndExtract(trace, noise_model);

  // Gate(h,q0), Noise, Gate(h,q1), Gate(x), Noise, Gate(y), Gate(z),
  // Gate(h,q2), Noise, Mz(q0), Mz(q1), Mz(q2) = 12
  EXPECT_EQ(result.total_instructions, 12);
  EXPECT_EQ(result.noise_sites.size(), 3);
  EXPECT_TRUE(result.all_unitary_mixtures);

  EXPECT_EQ(result.noise_sites[0].circuit_location, 1);
  EXPECT_EQ(result.noise_sites[1].circuit_location, 4);
  EXPECT_EQ(result.noise_sites[2].circuit_location, 8);
}

TEST(NoiseExtractorTest, ImplicitMeasurementPerQubitNoise) {
  cudaq::Trace trace;
  trace.appendInstruction("x", {}, {}, {cudaq::QuditInfo(2, 0)});
  trace.appendInstruction("x", {}, {}, {cudaq::QuditInfo(2, 1)});

  cudaq::noise_model noise_model;
  noise_model.add_channel("mz", {0}, cudaq::bit_flip_channel(0.1));
  noise_model.add_channel("mz", {1}, cudaq::bit_flip_channel(0.2));

  auto ptsbe = cudaq::ptsbe::detail::buildPTSBETrace(trace, noise_model);

  std::size_t measCount = 0;
  std::size_t noiseCount = 0;
  for (const auto &inst : ptsbe) {
    if (inst.type == TraceInstructionType::Measurement)
      ++measCount;
    if (inst.type == TraceInstructionType::Noise)
      ++noiseCount;
  }
  EXPECT_EQ(measCount, 2);
  EXPECT_EQ(noiseCount, 2);

  auto result = cudaq::ptsbe::detail::extractNoiseSites(ptsbe);
  EXPECT_EQ(result.noise_sites.size(), 2);
  EXPECT_NE(result.noise_sites[0].qubits, result.noise_sites[1].qubits);
}

static detail::NoiseExtractionResult extractChannel(
    const cudaq::kraus_channel &channel,
    const std::optional<KrausRemixingOptions> &remixing = std::nullopt) {
  const PTSBETrace trace{
      {TraceInstructionType::Noise, "test", {0}, {}, {}, channel}};
  return detail::extractNoiseSites(trace, remixing);
}

static const std::optional<KrausRemixingOptions> remixingModes[] = {
    std::nullopt, KrausRemixingOptions{}};

TEST(NoiseExtractorTest, DepolarizationHasNoResidual) {
  for (const auto &remixing : remixingModes) {
    const auto result =
        extractChannel(cudaq::depolarization_channel(0.3), remixing);
    const auto &site = result.noise_sites.at(0);
    EXPECT_TRUE(result.all_unitary_mixtures);
    EXPECT_TRUE(site.lower_bound_probabilities.empty());
    EXPECT_DOUBLE_EQ(site.residual_probability, 0.0);
    EXPECT_FALSE(site.residual_operators);
    ASSERT_EQ(site.channel.probabilities.size(), 4);
    EXPECT_DOUBLE_EQ(site.channel.probabilities[0], 0.7);
    for (int i = 1; i < 4; ++i)
      EXPECT_DOUBLE_EQ(site.channel.probabilities[i], 0.1);
  }
}

TEST(NoiseExtractorTest, PreservesCudaqUnitaryMixtureClassification) {
  // Each operator passes CUDA-Q's scaled-unitary check, although the sum
  // of the two squared minimum singular values is 1 - 2e-7.
  const double a = std::sqrt(0.5 + 1e-7);
  const double b = std::sqrt(0.5 - 1e-7);
  const cudaq::kraus_channel channel({a, 0., 0., b}, {b, 0., 0., a});
  ASSERT_TRUE(channel.is_unitary_mixture());
  for (const auto &remixing : remixingModes) {
    const auto result = extractChannel(channel, remixing);
    const auto &site = result.noise_sites.at(0);
    EXPECT_TRUE(result.all_unitary_mixtures);
    EXPECT_TRUE(site.lower_bound_probabilities.empty());
    EXPECT_DOUBLE_EQ(site.residual_probability, 0.0);
    EXPECT_EQ(site.channel.probabilities, channel.probabilities);
  }
}

TEST(NoiseExtractorTest, RemixingLeavesAmplitudeDampingUnchanged) {
  for (const auto &remixing : remixingModes) {
    const auto result =
        extractChannel(cudaq::amplitude_damping_channel(0.3), remixing);
    const auto &site = result.noise_sites.at(0);
    EXPECT_FALSE(result.all_unitary_mixtures);
    ASSERT_EQ(site.lower_bound_probabilities.size(), 2);
    EXPECT_DOUBLE_EQ(site.lower_bound_probabilities[0], 0.7);
    EXPECT_DOUBLE_EQ(site.lower_bound_probabilities[1], 0.0);
    EXPECT_DOUBLE_EQ(site.residual_probability, 0.3);
    ASSERT_TRUE(site.residual_operators);
    const auto &povm = *site.residual_operators;
    ASSERT_EQ(povm.size(), 2);
    // The two residual operators are the projectors |0><0| and |1><1|.
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 4; ++j) {
        EXPECT_DOUBLE_EQ(povm[i].data[j].real(), j == 3 * i ? 1.0 : 0.0);
        EXPECT_DOUBLE_EQ(povm[i].data[j].imag(), 0.0);
      }
  }
}

// Round the Kraus entries to FP32 even in a double-precision build.
static cudaq::kraus_channel singlePrecisionDamping(float gamma) {
  using Matrix = std::vector<std::complex<float>>;
  return cudaq::kraus_channel(
      std::vector<cudaq::kraus_op>{Matrix{1, 0, 0, std::sqrt(1 - gamma)},
                                   Matrix{0, std::sqrt(gamma), 0, 0}});
}

TEST(NoiseExtractorTest, AcceptsSinglePrecisionAmplitudeDamping) {
  const float gamma = 0.001f;
  auto channel = singlePrecisionDamping(gamma);
  const auto result = extractChannel(channel);
  const auto &site = result.noise_sites.at(0);
  EXPECT_NEAR(site.residual_probability, gamma,
              std::numeric_limits<float>::epsilon());
  ASSERT_TRUE(site.residual_operators);
  const auto &povm = *site.residual_operators;
  ASSERT_EQ(povm.size(), 2);
  // FP32 rounding makes the jump probability differ slightly from gamma.
  const double jumpProbability = std::norm(channel[1].data[1]);
  EXPECT_DOUBLE_EQ(povm[1].data[3].real(),
                   jumpProbability / site.residual_probability);
}

TEST(NoiseExtractorTest, NormalizesSmallSinglePrecisionResidual) {
  const float gamma = 1e-5f;
  const auto result = extractChannel(singlePrecisionDamping(gamma));
  const auto &site = result.noise_sites.at(0);
  EXPECT_NEAR(site.residual_probability, gamma,
              std::numeric_limits<float>::epsilon());
  ASSERT_TRUE(site.residual_operators);
  const auto &povm = *site.residual_operators;
  ASSERT_EQ(povm.size(), 2);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) {
      EXPECT_DOUBLE_EQ(povm[i].data[j].real(), j == 3 * i ? 1.0 : 0.0);
      EXPECT_DOUBLE_EQ(povm[i].data[j].imag(), 0.0);
    }
}

TEST(NoiseExtractorTest, RejectsResidualErrorBeyondSinglePrecisionRoundoff) {
  auto channel = singlePrecisionDamping(1e-5f);
  // Squaring this entry makes the completeness error exceed one FP32 epsilon.
  channel[0].data[0] = 1.0f + std::numeric_limits<float>::epsilon();
  EXPECT_ANY_THROW((void)extractChannel(channel));
}

TEST(NoiseExtractorTest, BatchUsesRemixedChannelForReplay) {
  cudaq::noise_model noise;
  noise.add_channel("h", {0}, cudaq::phase_damping(1e-6));
  auto trace = detail::buildPTSBETrace(createSimpleCircuit(), noise);
  PTSBEOptions options;
  options.kraus_remixing = KrausRemixingOptions{};
  const auto result = detail::extractNoiseSites(trace, options.kraus_remixing);
  const auto &site = result.noise_sites.at(0);
  ASSERT_FALSE(trace.at(site.circuit_location).channel->is_unitary_mixture());
  ASSERT_TRUE(site.channel.is_unitary_mixture());

  const auto batch =
      detail::buildPTSBatchFromTrace(std::move(trace), options, 1);
  ASSERT_FALSE(batch.trajectories.empty());
  const auto &replay = batch.trace.at(site.circuit_location).channel.value();
  EXPECT_EQ(replay.unitary_ops, site.channel.unitary_ops);
  EXPECT_EQ(replay.probabilities, site.channel.probabilities);
}

TEST(NoiseExtractorTest, PhaseDampingRemixingIsOptIn) {
  EXPECT_FALSE(PTSBEOptions{}.kraus_remixing);
  const cudaq::phase_damping channel(0.4);
  const PTSBETrace trace{
      {TraceInstructionType::Noise, "phase", {0}, {}, {}, channel}};
  const auto original = detail::extractNoiseSites(trace);
  const auto &site = original.noise_sites.at(0);
  EXPECT_DOUBLE_EQ(site.residual_probability, 0.4);
  ASSERT_EQ(site.lower_bound_probabilities.size(), 2);
  EXPECT_DOUBLE_EQ(site.lower_bound_probabilities[0], 0.6);
  EXPECT_DOUBLE_EQ(site.lower_bound_probabilities[1], 0.0);

  const auto optimized =
      detail::extractNoiseSites(trace, KrausRemixingOptions{});
  const auto &mixed = optimized.noise_sites.at(0);
  EXPECT_LT(mixed.residual_probability, site.residual_probability);
  // Check the complete Choi matrix, independently of the search path.
  constexpr double choiTolerance = 1e-10;
  const auto before = channel.get_ops();
  const auto after = mixed.channel.get_ops();
  ASSERT_EQ(after.size(), before.size());
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      std::complex<double> diff = 0.0;
      for (std::size_t k = 0; k < before.size(); ++k)
        diff += before[k].data[i] * std::conj(before[k].data[j]) -
                after[k].data[i] * std::conj(after[k].data[j]);
      EXPECT_LE(std::abs(diff), choiTolerance);
    }
}

TEST(NoiseExtractorTest, ValidatesRemixingOptions) {
  const double infinity = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_TRUE(KrausRemixingOptions{}.valid());
  EXPECT_TRUE(KrausRemixingOptions{.num_starts = 0}.valid());
  EXPECT_TRUE(KrausRemixingOptions{.num_steps = 0}.valid());
  const KrausRemixingOptions fixedStep{
      .initial_step = 1.0, .step_decay = 1.0, .min_step = 1.0};
  EXPECT_TRUE(fixedStep.valid());

  const KrausRemixingOptions reversedSteps{.initial_step = 1.0,
                                           .min_step = 2.0};
  EXPECT_FALSE(reversedSteps.valid());
  EXPECT_FALSE(KrausRemixingOptions{.initial_step = infinity}.valid());
  EXPECT_FALSE(KrausRemixingOptions{.min_step = 0.0}.valid());
  EXPECT_FALSE(KrausRemixingOptions{.step_decay = 0.0}.valid());
  EXPECT_FALSE(KrausRemixingOptions{.step_decay = 2.0}.valid());
  EXPECT_FALSE(KrausRemixingOptions{.step_decay = nan}.valid());
  EXPECT_FALSE(KrausRemixingOptions{.normalization_floor = 0.0}.valid());
  EXPECT_FALSE(KrausRemixingOptions{.normalization_floor = infinity}.valid());
}

TEST(NoiseExtractorTest, HonorsRemixingOptions) {
  const cudaq::phase_damping channel(0.4);
  // Only the original representation is evaluated with one start and no steps.
  KrausRemixingOptions options{.num_starts = 1, .num_steps = 0};
  const auto result = extractChannel(channel, options);
  EXPECT_DOUBLE_EQ(result.noise_sites.at(0).residual_probability, 0.4);

  options.step_decay = -1.0;
  EXPECT_THROW((void)extractChannel(channel, options), std::invalid_argument);
}

TEST(NoiseExtractorTest, RemixingFallsBackForIncompleteResidual) {
  // A trace preservation error of one FP32 epsilon passes the residual
  // check at 0.4 but exceeds the tolerance after remixing reduces the residual.
  cudaq::phase_damping channel(0.4);
  channel[0].data[0] = std::sqrt(1.0 + std::numeric_limits<float>::epsilon());
  const auto result = extractChannel(channel, KrausRemixingOptions{});
  const auto &site = result.noise_sites.at(0);
  EXPECT_DOUBLE_EQ(site.residual_probability, 0.4);
  EXPECT_EQ(site.channel.get_ops()[0].data, channel[0].data);
}

TEST(NoiseExtractorTest, FoldsTinyResidualAndNormalizes) {
  const auto result = extractChannel(cudaq::amplitude_damping_channel(5e-10));
  const auto &site = result.noise_sites.at(0);
  EXPECT_TRUE(result.all_unitary_mixtures);
  EXPECT_DOUBLE_EQ(site.residual_probability, 0.0);
  EXPECT_FALSE(site.residual_operators);
  EXPECT_EQ(site.lower_bound_probabilities, (std::vector<double>{1.0, 0.0}));
}

TEST(NoiseExtractorTest, RejectsIncompleteResidual) {
  cudaq::amplitude_damping_channel channel(2e-9);
  channel[0].data[0] = std::sqrt(1.0 + 5e-10);
  EXPECT_THROW((void)extractChannel(channel), std::invalid_argument);
}

TEST(NoiseExtractorTest, RejectsIncompleteChannelAssembledWithPushBack) {
  cudaq::kraus_channel channel;
  channel.push_back(cudaq::kraus_op({2., 0., 0., 2.}));
  cudaq::noise_model noise;
  noise.add_channel("h", {0}, channel);
  EXPECT_THROW((void)buildAndExtract(createSimpleCircuit(), noise),
               std::runtime_error);
}

TEST(NoiseExtractorTest, AcceptsMixtureValidatedByNoiseModel) {
  // CUDA-Q accepts this scaled identity as a unitary mixture. Extraction
  // should preserve the probability computed by the noise model.
  const double a = std::sqrt(1.0 + 2e-9);
  const cudaq::kraus_channel channel({a, 0., 0., a});
  ASSERT_TRUE(channel.is_unitary_mixture());
  const auto result = extractChannel(channel);
  const auto &site = result.noise_sites.at(0);
  EXPECT_EQ(site.channel.probabilities, channel.probabilities);
  EXPECT_TRUE(site.lower_bound_probabilities.empty());
  EXPECT_FALSE(site.residual_operators);
}

TEST(NoiseExtractorTest, ReusesDistinctChannelsAcrossSites) {
  PTSBETrace trace;
  for (const double gamma : {0.1, 0.2, 0.1}) {
    const cudaq::kraus_channel custom(
        cudaq::amplitude_damping_channel(gamma).get_ops());
    trace.push_back(
        {TraceInstructionType::Noise, "custom", {0}, {}, {}, custom});
  }
  const auto result = detail::extractNoiseSites(trace);
  const auto &sites = result.noise_sites;
  ASSERT_EQ(sites.size(), 3);
  ASSERT_TRUE(sites[0].residual_operators);
  EXPECT_EQ(sites[0].residual_operators, sites[2].residual_operators);
  EXPECT_NE(sites[0].residual_operators, sites[1].residual_operators);
  EXPECT_DOUBLE_EQ(sites[1].residual_probability, 0.2);
}
