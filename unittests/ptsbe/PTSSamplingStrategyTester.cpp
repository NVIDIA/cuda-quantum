/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/NoiseModel.h"
#include "cudaq/ptsbe/PTSSamplingStrategy.h"
#include "cudaq/ptsbe/strategies/ConditionalSamplingStrategy.h"
#include "cudaq/ptsbe/strategies/ExhaustiveSamplingStrategy.h"
#include "cudaq/ptsbe/strategies/OrderedSamplingStrategy.h"
#include "cudaq/ptsbe/strategies/ProbabilisticSamplingStrategy.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <set>

using namespace cudaq::ptsbe;
using NoisePoint = cudaq::ptsbe::detail::NoisePoint;
using cudaq::ptsbe::detail::computeTotalTrajectories;

static cudaq::kraus_channel makeIYChannel(double pI, double pY) {
  const double sI = std::sqrt(pI);
  const double sY = std::sqrt(pY);
  const cudaq::complex i(0, 1);
  std::vector<cudaq::kraus_op> ops;
  ops.push_back(cudaq::kraus_op({sI, 0.0, 0.0, sI}));
  ops.push_back(cudaq::kraus_op({0.0, -i * sY, i * sY, 0.0}));
  return cudaq::kraus_channel(std::move(ops));
}

static cudaq::kraus_channel makeIXYChannel(double pI, double pX, double pY) {
  const double sI = std::sqrt(pI);
  const double sX = std::sqrt(pX);
  const double sY = std::sqrt(pY);
  const cudaq::complex i(0, 1);
  std::vector<cudaq::kraus_op> ops;
  ops.push_back(cudaq::kraus_op({sI, 0.0, 0.0, sI}));
  ops.push_back(cudaq::kraus_op({0.0, sX, sX, 0.0}));
  ops.push_back(cudaq::kraus_op({0.0, -i * sY, i * sY, 0.0}));
  return cudaq::kraus_channel(std::move(ops));
}

std::vector<NoisePoint> createSimpleNoisePoints() {
  std::vector<NoisePoint> noise_points;

  NoisePoint np1;
  np1.circuit_location = 0;
  np1.qubits = {0};
  np1.op_name = "h";
  np1.channel = cudaq::bit_flip_channel(0.1);
  noise_points.push_back(np1);

  NoisePoint np2;
  np2.circuit_location = 1;
  np2.qubits = {0};
  np2.op_name = "x";
  np2.channel = makeIYChannel(0.8, 0.2);
  noise_points.push_back(np2);

  return noise_points;
}

std::vector<NoisePoint> createThreeOperatorNoisePoints() {
  std::vector<NoisePoint> noise_points;

  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = makeIXYChannel(0.7, 0.2, 0.1);
  noise_points.push_back(np);

  return noise_points;
}

TEST(ProbabilisticSamplingStrategyTest, BasicGeneration) {
  auto noise_points = createSimpleNoisePoints();
  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 10);

  EXPECT_LE(trajectories.size(), 10);
  EXPECT_GT(trajectories.size(), 0);

  for (const auto &traj : trajectories) {
    EXPECT_EQ(traj.kraus_selections.size(), 2);
    EXPECT_GE(traj.probability, 0.0);
    EXPECT_LE(traj.probability, 1.0);
    EXPECT_EQ(traj.num_shots, 0);
  }
}

TEST(ProbabilisticSamplingStrategyTest, Uniqueness) {
  auto noise_points = createSimpleNoisePoints();
  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 4);

  for (std::size_t i = 0; i < trajectories.size(); ++i) {
    for (std::size_t j = i + 1; j < trajectories.size(); ++j) {
      bool same = true;
      for (std::size_t k = 0; k < trajectories[i].kraus_selections.size();
           ++k) {
        if (trajectories[i].kraus_selections[k].kraus_operator_index !=
            trajectories[j].kraus_selections[k].kraus_operator_index) {
          same = false;
          break;
        }
      }
      EXPECT_FALSE(same) << "Found duplicate trajectories at indices " << i
                         << " and " << j;
    }
  }
}

TEST(ProbabilisticSamplingStrategyTest, Reproducibility) {
  auto noise_points = createSimpleNoisePoints();

  ProbabilisticSamplingStrategy strategy1(123);
  ProbabilisticSamplingStrategy strategy2(123);

  auto trajectories1 = strategy1.generateTrajectories(noise_points, 5);
  auto trajectories2 = strategy2.generateTrajectories(noise_points, 5);

  EXPECT_EQ(trajectories1.size(), trajectories2.size());

  for (std::size_t i = 0; i < trajectories1.size(); ++i) {
    EXPECT_EQ(trajectories1[i].kraus_selections.size(),
              trajectories2[i].kraus_selections.size());
    for (std::size_t j = 0; j < trajectories1[i].kraus_selections.size(); ++j) {
      EXPECT_EQ(trajectories1[i].kraus_selections[j].kraus_operator_index,
                trajectories2[i].kraus_selections[j].kraus_operator_index);
    }
  }
}

// Same seed must give the same draws as a plain loop over
// `channel.probabilities`, which is what the strategy did before residuals.
TEST(ProbabilisticSamplingStrategyTest, UnitaryMixtureDrawsUnchanged) {
  auto noise_points = createSimpleNoisePoints();
  const std::size_t draws = 200;

  std::mt19937_64 rng(123);
  std::vector<std::discrete_distribution<std::size_t>> distributions;
  for (const auto &np : noise_points)
    distributions.emplace_back(np.channel.probabilities.begin(),
                               np.channel.probabilities.end());
  std::vector<std::vector<std::size_t>> expected_patterns;
  std::vector<std::size_t> expected_multiplicities;
  for (std::size_t sample = 0; sample < draws; ++sample) {
    std::vector<std::size_t> pattern;
    for (auto &dist : distributions)
      pattern.push_back(dist(rng));
    auto it = std::ranges::find(expected_patterns, pattern);
    if (it == expected_patterns.end()) {
      expected_patterns.push_back(pattern);
      expected_multiplicities.push_back(1);
    } else {
      expected_multiplicities[it - expected_patterns.begin()]++;
    }
  }

  ProbabilisticSamplingStrategy strategy(123, draws);
  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  ASSERT_EQ(trajectories.size(), expected_patterns.size());
  for (std::size_t t = 0; t < trajectories.size(); ++t) {
    EXPECT_EQ(trajectories[t].multiplicity, expected_multiplicities[t]);
    ASSERT_EQ(trajectories[t].kraus_selections.size(), noise_points.size());
    for (std::size_t i = 0; i < noise_points.size(); ++i) {
      const auto &sel = trajectories[t].kraus_selections[i];
      EXPECT_EQ(sel.kraus_operator_index, expected_patterns[t][i]);
      EXPECT_FALSE(sel.is_residual);
    }
  }
}

// One bit-flip location and one amplitude-damping location with a residual.
static std::vector<NoisePoint> createResidualNoisePoints(double gamma) {
  NoisePoint np_flip;
  np_flip.circuit_location = 0;
  np_flip.qubits = {0};
  np_flip.op_name = "h";
  np_flip.channel = cudaq::bit_flip_channel(0.1);

  NoisePoint np_damp;
  np_damp.circuit_location = 1;
  np_damp.qubits = {0};
  np_damp.op_name = "x";
  np_damp.channel = cudaq::amplitude_damping_channel(gamma);
  np_damp.lower_bound_probabilities = {1.0 - gamma, 0.0};
  np_damp.residual_probability = gamma;

  return {np_flip, np_damp};
}

TEST(ProbabilisticSamplingStrategyTest, DrawsResidualTokens) {
  const double gamma = 0.2;
  const std::size_t draws = 20000;
  auto noise_points = createResidualNoisePoints(gamma);

  ProbabilisticSamplingStrategy strategy(42, draws);
  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  // Bit-flip has 2 tokens; damping has operator 0 and the residual
  // (operator 1 has lower bound 0 and is never drawn).
  EXPECT_EQ(trajectories.size(), 4);

  std::size_t total = 0;
  std::size_t residual_draws = 0;
  for (const auto &traj : trajectories) {
    ASSERT_EQ(traj.kraus_selections.size(), 2);
    const auto &flip = traj.kraus_selections[0];
    const auto &damp = traj.kraus_selections[1];
    EXPECT_FALSE(flip.is_residual);

    double expected =
        noise_points[0].channel.probabilities.at(flip.kraus_operator_index);
    if (damp.is_residual) {
      EXPECT_EQ(damp.kraus_operator_index, 0);
      EXPECT_TRUE(damp.is_error);
      EXPECT_EQ(damp.circuit_location, 1);
      EXPECT_EQ(damp.op_name, "x");
      expected *= gamma;
      residual_draws += traj.multiplicity;
    } else {
      EXPECT_EQ(damp.kraus_operator_index, 0);
      expected *= 1.0 - gamma;
    }
    EXPECT_NEAR(traj.probability, expected, 1e-12);
    EXPECT_EQ(traj.weight, static_cast<double>(traj.multiplicity));
    total += traj.multiplicity;
  }

  EXPECT_EQ(total, draws);
  // Standard deviation of the frequency is about 0.003.
  EXPECT_NEAR(static_cast<double>(residual_draws) / draws, gamma, 0.015);
}

TEST(ProbabilisticSamplingStrategyTest, RejectsMissingLowerBounds) {
  auto noise_points = createResidualNoisePoints(0.2);
  noise_points[1].lower_bound_probabilities.clear();
  noise_points[1].residual_probability = 0.0;
  ProbabilisticSamplingStrategy strategy(42);
  EXPECT_THROW((void)strategy.generateTrajectories(noise_points, 10),
               std::invalid_argument);
}

TEST(ProbabilisticSamplingStrategyTest, NoResidualTokenWhenResidualIsZero) {
  auto noise_points = createResidualNoisePoints(0.2);
  noise_points[1].lower_bound_probabilities = {0.7, 0.3};
  noise_points[1].residual_probability = 0.0;
  ProbabilisticSamplingStrategy strategy(42, 2000);
  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  EXPECT_EQ(trajectories.size(), 4);
  for (const auto &traj : trajectories)
    for (const auto &sel : traj.kraus_selections)
      EXPECT_FALSE(sel.is_residual);
}

TEST(ProbabilisticSamplingStrategyTest, ResidualAndBaseTrajectoriesDiffer) {
  auto noise_points = createResidualNoisePoints(0.2);
  ProbabilisticSamplingStrategy strategy(7, 5000);
  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  // No two trajectories share the same selections.
  for (std::size_t a = 0; a < trajectories.size(); ++a)
    for (std::size_t b = a + 1; b < trajectories.size(); ++b)
      EXPECT_FALSE(trajectories[a].kraus_selections ==
                   trajectories[b].kraus_selections);
}

// The other three strategies reject a channel that is not a unitary mixture,
// with or without the residual fields set.
template <typename Strategy>
static void expectResidualRejected(const Strategy &strategy) {
  auto noise_points = createResidualNoisePoints(0.2);
  auto unset = noise_points;
  unset[1].lower_bound_probabilities.clear();
  unset[1].residual_probability = 0.0;
  EXPECT_THROW((void)strategy.generateTrajectories(unset, 10),
               std::invalid_argument);
  try {
    (void)strategy.generateTrajectories(noise_points, 10);
    FAIL() << "expected std::invalid_argument";
  } catch (const std::invalid_argument &e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find(strategy.name()), std::string::npos) << msg;
    EXPECT_NE(msg.find("circuit location 1"), std::string::npos) << msg;
    EXPECT_NE(msg.find("'x'"), std::string::npos) << msg;
  }
}

TEST(ExhaustiveSamplingStrategyTest, RejectsResidual) {
  expectResidualRejected(ExhaustiveSamplingStrategy());
}

TEST(OrderedSamplingStrategyTest, RejectsResidual) {
  expectResidualRejected(OrderedSamplingStrategy());
}

TEST(ConditionalSamplingStrategyTest, RejectsResidual) {
  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };
  expectResidualRejected(ConditionalSamplingStrategy(predicate, /*seed=*/42));
}

TEST(ProbabilisticSamplingStrategyTest, EmptyNoisePoints) {
  std::vector<NoisePoint> empty_noise_points;
  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(empty_noise_points, 10);

  EXPECT_EQ(trajectories.size(), 0);
}

TEST(ProbabilisticSamplingStrategyTest, ProbabilityCalculation) {
  auto noise_points = createSimpleNoisePoints();
  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 4);

  for (const auto &traj : trajectories) {
    double expected_prob = 1.0;
    for (std::size_t i = 0; i < traj.kraus_selections.size(); ++i) {
      auto idx = static_cast<std::size_t>(
          traj.kraus_selections[i].kraus_operator_index);
      expected_prob *= noise_points[i].channel.probabilities[idx];
    }
    EXPECT_NEAR(traj.probability, expected_prob, 1e-9);
  }
}

TEST(ProbabilisticSamplingStrategyTest, StrategyName) {
  ProbabilisticSamplingStrategy strategy;
  EXPECT_STREQ(strategy.name(), "Probabilistic");
}

TEST(ProbabilisticSamplingStrategyTest, Clone) {
  ProbabilisticSamplingStrategy strategy(42);
  auto cloned = strategy.clone();

  EXPECT_NE(cloned.get(), nullptr);
  EXPECT_STREQ(cloned->name(), "Probabilistic");

  // Test that cloned strategy works
  auto noise_points = createSimpleNoisePoints();
  auto trajectories = cloned->generateTrajectories(noise_points, 5);
  EXPECT_GT(trajectories.size(), 0);
}

TEST(ProbabilisticSamplingStrategyTest, RequestMoreThanPossible) {
  std::vector<NoisePoint> noise_points;

  for (int i = 0; i < 2; ++i) {
    NoisePoint np;
    np.circuit_location = i;
    np.qubits = {0};
    np.op_name = "h";
    np.channel = cudaq::bit_flip_channel(0.5);
    noise_points.push_back(np);
  }

  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  EXPECT_EQ(trajectories.size(), 4);

  std::set<std::string> patterns;
  for (const auto &traj : trajectories) {
    std::string pattern;
    for (const auto &sel : traj.kraus_selections) {
      pattern +=
          std::to_string(static_cast<std::size_t>(sel.kraus_operator_index));
    }
    patterns.insert(pattern);
  }
  EXPECT_EQ(patterns.size(), 4);
}

TEST(ProbabilisticSamplingStrategyTest, FewPossibleTrajectoriesDiscoversAll) {
  std::vector<NoisePoint> noise_points;
  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "x";
  np.channel = cudaq::depolarization_channel(0.001);
  noise_points.push_back(np);

  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 1000000);

  EXPECT_EQ(trajectories.size(), 4);

  std::set<std::size_t> operator_indices;
  for (const auto &traj : trajectories) {
    ASSERT_EQ(traj.kraus_selections.size(), 1);
    operator_indices.insert(static_cast<std::size_t>(
        traj.kraus_selections[0].kraus_operator_index));
  }
  EXPECT_EQ(operator_indices.size(), 4);
}

TEST(ProbabilisticSamplingStrategyTest,
     AccumulatesMultiplicityForAllTrajectories) {
  std::vector<NoisePoint> noise_points;

  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = makeIXYChannel(0.34, 0.33, 0.33);
  noise_points.push_back(np);

  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 1000);

  EXPECT_EQ(trajectories.size(), 3);

  std::set<std::size_t> operator_indices;
  std::size_t total_multiplicity = 0;
  for (const auto &traj : trajectories) {
    EXPECT_EQ(traj.kraus_selections.size(), 1);
    operator_indices.insert(static_cast<std::size_t>(
        traj.kraus_selections[0].kraus_operator_index));
    total_multiplicity += traj.multiplicity;
    EXPECT_DOUBLE_EQ(traj.weight, static_cast<double>(traj.multiplicity));
  }
  EXPECT_EQ(operator_indices.size(), 3);
}

TEST(ProbabilisticSamplingStrategyTest,
     TrajectorySamplesParameterControlsTotalSamples) {
  std::vector<NoisePoint> noise_points;

  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = makeIXYChannel(0.34, 0.33, 0.33);
  noise_points.push_back(np);

  // When max_trajectory_samples is set, the budget equals that value directly.
  const std::size_t explicit_samples = 200;
  ProbabilisticSamplingStrategy strategy_explicit(42, explicit_samples);

  auto trajectories = strategy_explicit.generateTrajectories(noise_points, 100);

  EXPECT_EQ(trajectories.size(), 3);

  std::size_t total_multiplicity = 0;
  for (const auto &traj : trajectories)
    total_multiplicity += traj.multiplicity;

  // budget = max_trajectory_samples = 200
  EXPECT_EQ(total_multiplicity, explicit_samples);

  // Without the parameter, auto-budget is max(max_trajectories,
  // min(target * ATTEMPT_MULTIPLIER, MAX_SAMPLES_CAP)). For this small
  // space (total_possible=3), target=3 so auto=max(100, 30)=100.
  ProbabilisticSamplingStrategy strategy_auto(42);
  auto trajectories_auto =
      strategy_auto.generateTrajectories(noise_points, 100);

  std::size_t total_multiplicity_auto = 0;
  for (const auto &traj : trajectories_auto)
    total_multiplicity_auto += traj.multiplicity;

  EXPECT_GE(total_multiplicity_auto, 100u);
}

TEST(ProbabilisticSamplingStrategyTest,
     TrajectorySamplesLessThanMaxTrajectoriesIsHonored) {
  std::vector<NoisePoint> noise_points;

  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = makeIXYChannel(0.34, 0.33, 0.33);
  noise_points.push_back(np);

  // max_trajectory_samples=30 < max_trajectories=100: budget should be 30.
  const std::size_t explicit_samples = 30;
  ProbabilisticSamplingStrategy strategy(42, explicit_samples);

  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  std::size_t total_multiplicity = 0;
  for (const auto &traj : trajectories)
    total_multiplicity += traj.multiplicity;

  EXPECT_EQ(total_multiplicity, explicit_samples);
}

TEST(ProbabilisticSamplingStrategyTest, EarlyStoppingReducesTotalDraws) {
  // In a large trajectory space, early stopping should terminate well before
  // the budget is exhausted once max_trajectories unique patterns are found.
  auto channel = cudaq::depolarization_channel(0.75);
  std::vector<NoisePoint> noise_points;
  for (int i = 0; i < 10; ++i) {
    NoisePoint np;
    np.circuit_location = i;
    np.qubits = {0};
    np.op_name = "h";
    np.channel = channel;
    noise_points.push_back(np);
  }

  const std::size_t large_budget = 100000;
  const std::size_t small_max_traj = 20;
  ProbabilisticSamplingStrategy strategy(42, large_budget);

  auto trajectories =
      strategy.generateTrajectories(noise_points, small_max_traj);

  EXPECT_EQ(trajectories.size(), small_max_traj);

  std::size_t total_multiplicity = 0;
  for (const auto &traj : trajectories)
    total_multiplicity += traj.multiplicity;

  // Early stopping: total draws should be much less than large_budget.
  // 20 unique patterns found in a 4^10 space requires ~20 draws on average,
  // so total_multiplicity should be far below 100000.
  EXPECT_LT(total_multiplicity, large_budget);
  EXPECT_GE(total_multiplicity, small_max_traj);
}

TEST(ProbabilisticSamplingStrategyTest, LargeTrajectorySpace) {
  std::vector<NoisePoint> noise_points;

  auto channel = cudaq::depolarization_channel(0.75);
  for (int i = 0; i < 10; ++i) {
    NoisePoint np;
    np.circuit_location = i;
    np.qubits = {0};
    np.op_name = "h";
    np.channel = channel;
    noise_points.push_back(np);
  }

  ProbabilisticSamplingStrategy strategy(42);

  auto trajectories = strategy.generateTrajectories(noise_points, 50);

  EXPECT_EQ(trajectories.size(), 50);

  std::set<std::vector<std::size_t>> patterns;
  for (const auto &traj : trajectories) {
    std::vector<std::size_t> pattern;
    for (const auto &sel : traj.kraus_selections) {
      pattern.push_back(static_cast<std::size_t>(sel.kraus_operator_index));
    }
    patterns.insert(pattern);
  }
  EXPECT_EQ(patterns.size(), 50);
}

TEST(ExhaustiveSamplingStrategyTest, GeneratesAllTrajectories) {
  auto noise_points = createSimpleNoisePoints();
  ExhaustiveSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  EXPECT_EQ(trajectories.size(), 4);

  for (const auto &traj : trajectories) {
    EXPECT_DOUBLE_EQ(traj.weight, traj.probability);
    EXPECT_EQ(traj.multiplicity, 1u);
  }
}

TEST(ExhaustiveSamplingStrategyTest, LexicographicOrder) {
  auto noise_points = createSimpleNoisePoints();
  ExhaustiveSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  ASSERT_EQ(trajectories.size(), 4);

  EXPECT_EQ(trajectories[0].kraus_selections[0].kraus_operator_index, 0u);
  EXPECT_EQ(trajectories[0].kraus_selections[1].kraus_operator_index, 0u);

  EXPECT_EQ(trajectories[1].kraus_selections[0].kraus_operator_index, 1u);
  EXPECT_EQ(trajectories[1].kraus_selections[1].kraus_operator_index, 0u);

  EXPECT_EQ(trajectories[2].kraus_selections[0].kraus_operator_index, 0u);
  EXPECT_EQ(trajectories[2].kraus_selections[1].kraus_operator_index, 1u);

  EXPECT_EQ(trajectories[3].kraus_selections[0].kraus_operator_index, 1u);
  EXPECT_EQ(trajectories[3].kraus_selections[1].kraus_operator_index, 1u);
}

TEST(ExhaustiveSamplingStrategyTest, CapsAtMaxTrajectories) {
  auto noise_points = createSimpleNoisePoints();
  ExhaustiveSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 2);

  EXPECT_EQ(trajectories.size(), 2);
}

// A bit flip with probability 1 leaves only the X operator.
static std::vector<NoisePoint> createCertainFlipNoisePoints() {
  std::vector<NoisePoint> noise_points;
  for (std::size_t q = 0; q < 2; ++q) {
    NoisePoint np;
    np.circuit_location = q;
    np.qubits = {q};
    np.op_name = "x";
    np.channel = cudaq::bit_flip_channel(1.0);
    noise_points.push_back(np);
  }
  return noise_points;
}

TEST(ExhaustiveSamplingStrategyTest, SkipsZeroProbabilityOperators) {
  auto noise_points = createCertainFlipNoisePoints();
  ExhaustiveSamplingStrategy strategy;

  for (std::size_t cap : {1, 100}) {
    auto trajectories = strategy.generateTrajectories(noise_points, cap);
    ASSERT_EQ(trajectories.size(), 1);
    EXPECT_DOUBLE_EQ(trajectories[0].probability, 1.0);
    for (const auto &selection : trajectories[0].kraus_selections)
      EXPECT_EQ(selection.kraus_operator_index, 1);
  }
}

TEST(OrderedSamplingStrategyTest, SkipsZeroProbabilityOperators) {
  auto noise_points = createCertainFlipNoisePoints();
  OrderedSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 100);
  ASSERT_EQ(trajectories.size(), 1);
  EXPECT_DOUBLE_EQ(trajectories[0].probability, 1.0);
}

TEST(ExhaustiveSamplingStrategyTest, ThreeOperators) {
  auto noise_points = createThreeOperatorNoisePoints();
  ExhaustiveSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 100);

  EXPECT_EQ(trajectories.size(), 3);

  EXPECT_EQ(trajectories[0].kraus_selections[0].kraus_operator_index, 0u);
  EXPECT_EQ(trajectories[1].kraus_selections[0].kraus_operator_index, 1u);
  EXPECT_EQ(trajectories[2].kraus_selections[0].kraus_operator_index, 2u);
}

TEST(ExhaustiveSamplingStrategyTest, EmptyNoisePoints) {
  std::vector<NoisePoint> empty_noise_points;
  ExhaustiveSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(empty_noise_points, 10);

  EXPECT_EQ(trajectories.size(), 0);
}

TEST(ExhaustiveSamplingStrategyTest, StrategyName) {
  ExhaustiveSamplingStrategy strategy;
  EXPECT_STREQ(strategy.name(), "Exhaustive");
}

TEST(ExhaustiveSamplingStrategyTest, Clone) {
  ExhaustiveSamplingStrategy strategy;
  auto cloned = strategy.clone();

  EXPECT_NE(cloned.get(), nullptr);
  EXPECT_STREQ(cloned->name(), "Exhaustive");
}

TEST(OrderedSamplingStrategyTest, SortsByProbability) {
  auto noise_points = createSimpleNoisePoints();
  OrderedSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 4);

  EXPECT_EQ(trajectories.size(), 4);

  for (std::size_t i = 0; i < trajectories.size() - 1; ++i) {
    EXPECT_GE(trajectories[i].probability, trajectories[i + 1].probability)
        << "Probabilities not in descending order at index " << i;
  }

  for (const auto &traj : trajectories) {
    EXPECT_DOUBLE_EQ(traj.weight, traj.probability);
    EXPECT_EQ(traj.multiplicity, 1u);
  }
}

TEST(OrderedSamplingStrategyTest, HighestProbabilityFirst) {
  auto noise_points = createSimpleNoisePoints();
  OrderedSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 1);

  ASSERT_EQ(trajectories.size(), 1);

  EXPECT_EQ(trajectories[0].kraus_selections[0].kraus_operator_index, 0u);
  EXPECT_EQ(trajectories[0].kraus_selections[1].kraus_operator_index, 0u);
  EXPECT_NEAR(trajectories[0].probability, 0.72, 1e-9);
}

TEST(OrderedSamplingStrategyTest, TopKSelection) {
  auto noise_points = createSimpleNoisePoints();
  OrderedSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 2);

  EXPECT_EQ(trajectories.size(), 2);

  EXPECT_NEAR(trajectories[0].probability, 0.72, 1e-9);
  EXPECT_NEAR(trajectories[1].probability, 0.18, 1e-9);
}

TEST(OrderedSamplingStrategyTest, TrajectoryIDReassignment) {
  auto noise_points = createSimpleNoisePoints();
  OrderedSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(noise_points, 4);

  for (std::size_t i = 0; i < trajectories.size(); ++i) {
    EXPECT_EQ(trajectories[i].trajectory_id, i);
  }
}

TEST(OrderedSamplingStrategyTest, EmptyNoisePoints) {
  std::vector<NoisePoint> empty_noise_points;
  OrderedSamplingStrategy strategy;

  auto trajectories = strategy.generateTrajectories(empty_noise_points, 10);

  EXPECT_EQ(trajectories.size(), 0);
}

TEST(OrderedSamplingStrategyTest, StrategyName) {
  OrderedSamplingStrategy strategy;
  EXPECT_STREQ(strategy.name(), "Ordered");
}

TEST(OrderedSamplingStrategyTest, Clone) {
  OrderedSamplingStrategy strategy;
  auto cloned = strategy.clone();

  EXPECT_NE(cloned.get(), nullptr);
  EXPECT_STREQ(cloned->name(), "Ordered");
}

// Identity operator is at index 1 (not 0). The all-identity trajectory
// must still appear in the top-k result set.
TEST(OrderedSamplingStrategyTest, TopKWithNonZeroIdentityIndex) {
  const double sX = std::sqrt(0.05);
  const double sI = std::sqrt(0.95);
  std::vector<cudaq::kraus_op> ops;
  ops.push_back(cudaq::kraus_op({0.0, sX, sX, 0.0})); // X at index 0 (p=0.05)
  ops.push_back(cudaq::kraus_op({sI, 0.0, 0.0, sI})); // I at index 1 (p=0.95)
  cudaq::kraus_channel ch(std::move(ops));

  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "x";
  np.channel = ch;
  std::vector<NoisePoint> noise_points = {np};

  OrderedSamplingStrategy strategy;
  auto trajectories = strategy.generateTrajectories(noise_points, 1);

  ASSERT_EQ(trajectories.size(), 1u);
  EXPECT_EQ(trajectories[0].kraus_selections[0].kraus_operator_index, 1u);
  EXPECT_NEAR(trajectories[0].probability, 0.95, 1e-9);
}

TEST(ConditionalSamplingStrategyTest, FilterByErrorCount) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &traj) {
    return traj.countErrors() == 1;
  };

  ConditionalSamplingStrategy strategy(predicate, /*seed=*/42);
  auto trajectories = strategy.generateTrajectories(noise_points, 10);

  EXPECT_EQ(trajectories.size(), 2);

  for (const auto &traj : trajectories) {
    EXPECT_EQ(traj.countErrors(), 1);
    EXPECT_DOUBLE_EQ(traj.weight, static_cast<double>(traj.multiplicity));
    EXPECT_GE(traj.multiplicity, 1u);
  }
}

TEST(ConditionalSamplingStrategyTest, FilterByNoErrors) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &traj) {
    return traj.countErrors() == 0;
  };

  ConditionalSamplingStrategy strategy(predicate, /*seed=*/42);
  auto trajectories = strategy.generateTrajectories(noise_points, 10);

  EXPECT_EQ(trajectories.size(), 1);
  EXPECT_EQ(trajectories[0].countErrors(), 0);
  EXPECT_NEAR(trajectories[0].probability, 0.72, 1e-9);
}

TEST(ConditionalSamplingStrategyTest, FilterByProbabilityThreshold) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &traj) {
    return traj.probability > 0.1;
  };

  ConditionalSamplingStrategy strategy(predicate, /*seed=*/42);
  auto trajectories = strategy.generateTrajectories(noise_points, 10);

  EXPECT_EQ(trajectories.size(), 2);

  for (const auto &traj : trajectories) {
    EXPECT_GT(traj.probability, 0.1);
  }
}

TEST(ConditionalSamplingStrategyTest, FilterNonePass) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &traj) {
    return traj.probability > 1.0;
  };

  ConditionalSamplingStrategy strategy(predicate, /*seed=*/42);
  auto trajectories = strategy.generateTrajectories(noise_points, 10);

  EXPECT_EQ(trajectories.size(), 0);
}

TEST(ConditionalSamplingStrategyTest, FilterAllPass) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };

  ConditionalSamplingStrategy strategy(predicate, /*seed=*/42);
  auto trajectories = strategy.generateTrajectories(noise_points, 10);

  EXPECT_EQ(trajectories.size(), 4);
}

TEST(ConditionalSamplingStrategyTest, EarlyExit) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };

  ConditionalSamplingStrategy strategy(predicate, /*seed=*/42);
  auto trajectories = strategy.generateTrajectories(noise_points, 2);

  EXPECT_EQ(trajectories.size(), 2);
}

TEST(ConditionalSamplingStrategyTest, EmptyNoisePoints) {
  std::vector<NoisePoint> empty_noise_points;

  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };
  ConditionalSamplingStrategy strategy(predicate);

  auto trajectories = strategy.generateTrajectories(empty_noise_points, 10);

  EXPECT_EQ(trajectories.size(), 0);
}

TEST(ConditionalSamplingStrategyTest, ReproducibilityWithSeed) {
  auto noise_points = createSimpleNoisePoints();

  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };

  ConditionalSamplingStrategy strategy1(predicate, 12345);
  ConditionalSamplingStrategy strategy2(predicate, 12345);
  ConditionalSamplingStrategy strategy3(predicate, 54321);

  auto trajectories1 = strategy1.generateTrajectories(noise_points, 4);
  auto trajectories2 = strategy2.generateTrajectories(noise_points, 4);
  auto trajectories3 = strategy3.generateTrajectories(noise_points, 4);

  EXPECT_EQ(trajectories1.size(), trajectories2.size());
  for (std::size_t i = 0; i < trajectories1.size(); ++i) {
    EXPECT_EQ(trajectories1[i].trajectory_id, trajectories2[i].trajectory_id);
    EXPECT_NEAR(trajectories1[i].probability, trajectories2[i].probability,
                cudaq::PROBABILITY_EPSILON);
  }

  EXPECT_EQ(trajectories3.size(), 4u);
  for (const auto &traj : trajectories3) {
    EXPECT_EQ(traj.kraus_selections.size(), 2u);
    EXPECT_GE(traj.probability, 0.0);
    EXPECT_LE(traj.probability, 1.0);
  }
}

TEST(ConditionalSamplingStrategyTest, StrategyName) {
  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };
  ConditionalSamplingStrategy strategy(predicate);

  EXPECT_STREQ(strategy.name(), "Conditional");
}

TEST(ConditionalSamplingStrategyTest, Clone) {
  auto predicate = [](const cudaq::KrausTrajectory &traj) {
    return traj.countErrors() == 1;
  };
  ConditionalSamplingStrategy strategy(predicate);
  auto cloned = strategy.clone();

  EXPECT_NE(cloned.get(), nullptr);
  EXPECT_STREQ(cloned->name(), "Conditional");

  auto noise_points = createSimpleNoisePoints();
  auto trajectories = cloned->generateTrajectories(noise_points, 10);
  EXPECT_GT(trajectories.size(), 0);
}

TEST(ConditionalSamplingStrategyTest, UsesCUDAQGlobalRandomSeed) {
  auto predicate = [](const cudaq::KrausTrajectory &) { return true; };
  auto noise_points = createSimpleNoisePoints();

  cudaq::set_random_seed(12345);

  ConditionalSamplingStrategy strategy1(predicate);
  auto trajectories1 = strategy1.generateTrajectories(noise_points, 5);

  cudaq::set_random_seed(12345);

  ConditionalSamplingStrategy strategy2(predicate);
  auto trajectories2 = strategy2.generateTrajectories(noise_points, 5);

  ASSERT_EQ(trajectories1.size(), trajectories2.size());
  for (std::size_t i = 0; i < trajectories1.size(); ++i) {
    EXPECT_EQ(trajectories1[i].trajectory_id, trajectories2[i].trajectory_id);
  }

  cudaq::set_random_seed(0);
}

TEST(ProbabilisticSamplingStrategyTest, UsesCUDAQGlobalRandomSeed) {
  auto noise_points = createSimpleNoisePoints();

  cudaq::set_random_seed(54321);

  ProbabilisticSamplingStrategy strategy1;
  auto trajectories1 = strategy1.generateTrajectories(noise_points, 5);

  cudaq::set_random_seed(54321);

  ProbabilisticSamplingStrategy strategy2;
  auto trajectories2 = strategy2.generateTrajectories(noise_points, 5);

  ASSERT_EQ(trajectories1.size(), trajectories2.size());
  for (std::size_t i = 0; i < trajectories1.size(); ++i) {
    EXPECT_EQ(trajectories1[i].trajectory_id, trajectories2[i].trajectory_id);
  }

  cudaq::set_random_seed(0);
}

TEST(PTSSamplingStrategyTest, PolymorphicUsage) {
  auto noise_points = createSimpleNoisePoints();

  std::vector<std::unique_ptr<PTSSamplingStrategy>> strategies;
  strategies.push_back(std::make_unique<ProbabilisticSamplingStrategy>(42));
  strategies.push_back(std::make_unique<ExhaustiveSamplingStrategy>());
  strategies.push_back(std::make_unique<OrderedSamplingStrategy>());
  strategies.push_back(std::make_unique<ConditionalSamplingStrategy>(
      [](const cudaq::KrausTrajectory &) { return true; }, /*seed=*/42));

  for (auto &strategy : strategies) {
    auto trajectories = strategy->generateTrajectories(noise_points, 5);
    EXPECT_GT(trajectories.size(), 0);
    EXPECT_NE(strategy->name(), nullptr);
  }
}

TEST(PTSSamplingStrategyTest, ClonePolymorphism) {
  auto noise_points = createSimpleNoisePoints();

  ProbabilisticSamplingStrategy concrete_strategy(42);
  PTSSamplingStrategy *base_ptr = &concrete_strategy;

  auto cloned = base_ptr->clone();

  EXPECT_NE(cloned.get(), nullptr);
  EXPECT_STREQ(cloned->name(), "Probabilistic");

  auto trajectories = cloned->generateTrajectories(noise_points, 5);
  EXPECT_GT(trajectories.size(), 0);
}

TEST(PTSSamplingStrategyTest, ComputeTotalTrajectoriesSkipsEmptyChannel) {
  NoisePoint np_empty;
  np_empty.circuit_location = 0;
  np_empty.qubits = {0};
  np_empty.op_name = "h";
  // Default-constructed channel has size 0

  NoisePoint np_real;
  np_real.circuit_location = 1;
  np_real.qubits = {0};
  np_real.op_name = "x";
  np_real.channel = cudaq::bit_flip_channel(0.1);

  std::vector<NoisePoint> noise_points = {np_empty, np_real};
  EXPECT_EQ(computeTotalTrajectories(noise_points), 2u);
}

TEST(NoisePointTest, TokenProbabilitiesUnitaryMixture) {
  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = cudaq::bit_flip_channel(0.1);

  EXPECT_FALSE(np.hasResidual());
  EXPECT_EQ(np.residual_probability, 0.0);
  ASSERT_EQ(np.tokenProbabilities().size(), 2);
  EXPECT_EQ(&np.tokenProbabilities(), &np.channel.probabilities);
  EXPECT_NEAR(np.tokenProbabilities()[0], 0.9, 1e-12);
  EXPECT_NEAR(np.tokenProbabilities()[1], 0.1, 1e-12);
}

TEST(NoisePointTest, TokenProbabilitiesWithResidual) {
  const double gamma = 0.2;
  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = cudaq::amplitude_damping_channel(gamma);
  ASSERT_FALSE(np.channel.is_unitary_mixture());

  // Without the new fields there is nothing to draw from.
  EXPECT_FALSE(np.hasResidual());
  EXPECT_TRUE(np.tokenProbabilities().empty());

  np.lower_bound_probabilities = {1.0 - gamma, 0.0};
  np.residual_probability = gamma;
  EXPECT_TRUE(np.hasResidual());
  ASSERT_EQ(np.tokenProbabilities().size(), 2);
  EXPECT_EQ(np.tokenProbabilities()[0], 1.0 - gamma);
  EXPECT_EQ(np.tokenProbabilities()[1], 0.0);
}

TEST(PTSSamplingStrategyTest, ComputeTotalTrajectoriesCountsResidual) {
  NoisePoint np_flip;
  np_flip.circuit_location = 0;
  np_flip.qubits = {0};
  np_flip.op_name = "h";
  np_flip.channel = cudaq::bit_flip_channel(0.1);

  NoisePoint np_damp;
  np_damp.circuit_location = 1;
  np_damp.qubits = {0};
  np_damp.op_name = "x";
  np_damp.channel = cudaq::amplitude_damping_channel(0.2);
  np_damp.lower_bound_probabilities = {0.8, 0.0};
  np_damp.residual_probability = 0.2;

  // 2 operators, then 2 operators plus the residual token.
  std::vector<NoisePoint> noise_points = {np_flip, np_damp};
  EXPECT_EQ(computeTotalTrajectories(noise_points), 6);
}

TEST(NoisePointTest, IsUnitaryMixture) {
  NoisePoint np;
  np.channel = makeIXYChannel(0.7, 0.2, 0.1);
  EXPECT_TRUE(np.channel.is_unitary_mixture());
}

TEST(NoisePointTest, IsNotUnitaryMixture) {
  NoisePoint np;
  np.channel = cudaq::amplitude_damping_channel(0.3);
  np.channel.generateUnitaryParameters();
  EXPECT_FALSE(np.channel.is_unitary_mixture());
}

TEST(NoisePointTest, IsUnitaryMixtureWithTolerance) {
  NoisePoint np;
  np.channel = cudaq::depolarization_channel(0.001);
  EXPECT_TRUE(np.channel.is_unitary_mixture());
}

TEST(NoisePointTest, FullUnitaryMixtureValidation) {
  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = cudaq::depolarization_channel(0.3);
  EXPECT_TRUE(np.channel.is_unitary_mixture());
}

TEST(NoisePointTest, NonUnitaryKrausOperators) {
  NoisePoint np;
  np.circuit_location = 0;
  np.qubits = {0};
  np.op_name = "h";
  np.channel = cudaq::amplitude_damping_channel(0.3);
  np.channel.generateUnitaryParameters();
  EXPECT_FALSE(np.channel.is_unitary_mixture());
}

TEST(IdentityDetectionTest, CustomChannelDetectsIdentityFromMatrix) {
  auto ch = makeIYChannel(0.9, 0.1);
  EXPECT_TRUE(ch.is_identity_op(0));
  EXPECT_FALSE(ch.is_identity_op(1));
}

TEST(IdentityDetectionTest, CustomThreeOpChannelDetectsIdentityFromMatrix) {
  auto ch = makeIXYChannel(0.7, 0.2, 0.1);
  EXPECT_TRUE(ch.is_identity_op(0));
  EXPECT_FALSE(ch.is_identity_op(1));
  EXPECT_FALSE(ch.is_identity_op(2));
}

TEST(IdentityDetectionTest, StandardChannelIdentityFlags) {
  auto ch = cudaq::depolarization_channel(0.3);
  EXPECT_TRUE(ch.is_identity_op(0));
  EXPECT_FALSE(ch.is_identity_op(1));
  EXPECT_FALSE(ch.is_identity_op(2));
  EXPECT_FALSE(ch.is_identity_op(3));
}

TEST(IdentityDetectionTest, BitFlipChannelIdentityFlags) {
  auto ch = cudaq::bit_flip_channel(0.1);
  EXPECT_TRUE(ch.is_identity_op(0));
  EXPECT_FALSE(ch.is_identity_op(1));
}

TEST(IdentityDetectionTest, OutOfBoundsReturnsFalse) {
  auto ch = cudaq::bit_flip_channel(0.1);
  EXPECT_FALSE(ch.is_identity_op(99));
}

TEST(IdentityDetectionTest, NonUnitaryChannelReturnsFalse) {
  auto ch = cudaq::amplitude_damping_channel(0.3);
  EXPECT_FALSE(ch.is_identity_op(0));
  EXPECT_FALSE(ch.is_identity_op(1));
}

TEST(IdentityDetectionTest, CopyPreservesFlags) {
  auto ch = makeIYChannel(0.9, 0.1);
  auto copy = ch;
  EXPECT_TRUE(copy.is_identity_op(0));
  EXPECT_FALSE(copy.is_identity_op(1));
}
