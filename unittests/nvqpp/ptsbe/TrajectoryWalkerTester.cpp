/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// End-to-end tests of the generalized PTSBE trajectory walker across all
// simulators implementing `WalkerSimulator` (`qpp`, `custatevec-fp32`,
// `custatevec-fp64`, fused and direct).
#if !defined(CUDAQ_BACKEND_DM) && !defined(CUDAQ_BACKEND_STIM) &&              \
    !defined(CUDAQ_BACKEND_TENSORNET)

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include "cudaq/ptsbe/ShotAllocationStrategy.h"
#include "cudaq/ptsbe/strategies/ExhaustiveSamplingStrategy.h"
#include "cudaq/ptsbe/strategies/OrderedSamplingStrategy.h"
#include "cudaq/ptsbe/strategies/ProbabilisticSamplingStrategy.h"
#include <cmath>
#include <complex>
#include <cstdlib>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cudaq::ptsbe;

/// RAII helper to temporarily set or unset an environment variable in tests.
class ScopedEnvVar {
public:
  ScopedEnvVar(const char *name, const char *value) : name_(name) {
    if (const char *old = std::getenv(name))
      previous_ = std::string(old);
    if (value)
      setenv(name_.c_str(), value, 1);
    else
      unsetenv(name_.c_str());
  }
  ~ScopedEnvVar() {
    if (previous_)
      setenv(name_.c_str(), previous_->c_str(), 1);
    else
      unsetenv(name_.c_str());
  }

private:
  std::string name_;
  std::optional<std::string> previous_;
};

/// Build a rotated amplitude-damping channel `U K_i U^dagger` with genuine
/// complex off-diagonal entries in its Kraus operators and residual POVM.
cudaq::kraus_channel makeComplexRotatedAmplitudeDamping(double gamma) {
  using C = std::complex<double>;
  const double th = std::numbers::pi / 3.0;
  const double phi = std::numbers::pi / 4.0;
  const double c = std::cos(th / 2.0);
  const double s = std::sin(th / 2.0);
  const C ep = std::exp(C(0.0, phi / 2.0));
  const C em = std::exp(C(0.0, -phi / 2.0));

  // U = Rz(phi) * Ry(th)
  const C u[2][2] = {{em * c, -em * s}, {ep * s, ep * c}};
  const C ud[2][2] = {{std::conj(u[0][0]), std::conj(u[1][0])},
                      {std::conj(u[0][1]), std::conj(u[1][1])}};

  const auto conjugate = [&](const C m[2][2]) {
    C tmp[2][2]{};
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k)
          tmp[i][j] += m[i][k] * ud[k][j];
    std::vector<C> out(4, C(0.0, 0.0));
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k)
          out[i * 2 + j] += u[i][k] * tmp[k][j];
    return out;
  };

  const C k0[2][2] = {{1.0, 0.0}, {0.0, std::sqrt(1.0 - gamma)}};
  const C k1[2][2] = {{0.0, std::sqrt(gamma)}, {0.0, 0.0}};
  return cudaq::kraus_channel(std::vector<cudaq::kraus_op>{
      cudaq::kraus_op(conjugate(k0)), cudaq::kraus_op(conjugate(k1))});
}

} // namespace

/// Amplitude damping matches analytic population decay and off-diagonal
/// coherence decay on |1> and |+>.
CUDAQ_TEST(TrajectoryWalkerTest, AmplitudeDampingMatchesAnalytic) {
  cudaq::set_random_seed(2026);
  const double gamma = 0.3;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::amplitude_damping_channel(gamma));

  auto decayKernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  };
  const std::size_t shots = 4000;
  sample_options opts{.shots = shots, .noise = noise};
  opts.ptsbe.return_execution_data = true;
  const auto res = sample(opts, decayKernel);
  EXPECT_EQ(res.get_total_shots(), shots);
  const double p0 = static_cast<double>(res.count("0")) / shots;
  EXPECT_NEAR(p0, gamma, 0.03);

  // Every resolved trajectory must have no remaining unresolved residual token.
  ASSERT_TRUE(res.has_execution_data());
  for (const auto &traj : res.execution_data().trajectories)
    for (const auto &sel : traj.kraus_selections)
      EXPECT_FALSE(sel.is_residual);

  // Coherence check: |+> -> AD(gamma_coh) -> H gives
  // P(0) = (1 + sqrt(1 - gamma_coh)) / 2. Using gamma_coh = 0.8 cleanly
  // separates the exact value (0.7236) from dropping K0 back-action (0.90).
  const double gammaCoh = 0.8;
  const std::size_t cohShots = 8000;
  auto coherenceKernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    r1(0.0, q);
    h(q);
    mz(q);
  };
  cudaq::noise_model cohNoise;
  cohNoise.add_all_qubit_channel("r1",
                                 cudaq::amplitude_damping_channel(gammaCoh));
  const auto cohRes = sample(cohNoise, cohShots, coherenceKernel);
  const double expectedP0 = 0.5 * (1.0 + std::sqrt(1.0 - gammaCoh));
  const double measuredP0 = static_cast<double>(cohRes.count("0")) / cohShots;
  EXPECT_NEAR(measuredP0, expectedP0, 0.025);
}

/// Phase damping merges trajectories arriving via BASE_0 and RESIDUAL->0 and
/// matches analytic dephasing coherence.
CUDAQ_TEST(TrajectoryWalkerTest, PhaseDampingMergesAcrossTapes) {
  cudaq::set_random_seed(77);
  const double lambda = 0.4;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("r1", cudaq::phase_damping(lambda));

  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    r1(0.0, q);
    h(q);
    mz(q);
  };

  const std::size_t shots = 4000;
  sample_options opts{.shots = shots, .noise = noise};
  opts.ptsbe.return_execution_data = true;
  const auto res = sample(opts, kernel);
  EXPECT_EQ(res.get_total_shots(), shots);

  // Phase damping has only 2 Kraus operators, so after merging BASE_0 and
  // RESIDUAL->0 there can be at most 2 unique trajectories.
  ASSERT_TRUE(res.has_execution_data());
  EXPECT_LE(res.execution_data().trajectories.size(), 2);
  double probSum = 0.0;
  for (const auto &traj : res.execution_data().trajectories) {
    probSum += traj.estimated_probability;
    for (const auto &sel : traj.kraus_selections)
      EXPECT_FALSE(sel.is_residual);
  }
  EXPECT_NEAR(probSum, 1.0, 1e-12);

  const double expectedP0 = 0.5 * (1.0 + std::sqrt(1.0 - lambda));
  EXPECT_NEAR(static_cast<double>(res.count("0")) / shots, expectedP0, 0.03);
}

/// Custom non-unitary channel with complex off-diagonal residual POVM elements.
CUDAQ_TEST(TrajectoryWalkerTest, ComplexOffDiagonalResidualChannel) {
  cudaq::set_random_seed(99);
  const double gamma = 0.35;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("r1", makeComplexRotatedAmplitudeDamping(gamma));

  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    s(q);
    r1(0.0, q);
    mz(q);
  };

  // Analytic exact P(1) for rho = U AD(gamma)(U^dag |+i><+i| U) U^dag.
  using C = std::complex<double>;
  const auto ch = makeComplexRotatedAmplitudeDamping(gamma);
  const auto ops = ch.get_ops();
  const C psi[2] = {1.0 / std::sqrt(2.0), C(0.0, 1.0 / std::sqrt(2.0))};
  double expectedP1 = 0.0;
  for (const auto &op : ops) {
    const C v1 = op.data[2] * psi[0] + op.data[3] * psi[1];
    expectedP1 += std::norm(v1);
  }

  const std::size_t shots = 5000;
  const auto res = sample(noise, shots, kernel);
  EXPECT_EQ(res.get_total_shots(), shots);
  EXPECT_NEAR(static_cast<double>(res.count("1")) / shots, expectedP1, 0.03);
}

/// Mid-circuit measurement collapses the state so subsequent entangled gates
/// and measurements stay perfectly correlated.
CUDAQ_TEST(TrajectoryWalkerTest, MidCircuitMeasurementCollapsesState) {
  cudaq::set_random_seed(31415);
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q[0]);
    mz(q[1]);
  };

  const std::size_t shots = 2000;
  sample_options opts{.shots = shots};
  opts.ptsbe.explicit_measurements = true;
  opts.ptsbe.return_execution_data = true;
  const auto res = sample(opts, kernel);

  EXPECT_EQ(res.get_total_shots(), shots);
  EXPECT_EQ(res.count("000") + res.count("111"), shots);
  EXPECT_EQ(res.count("011"), 0);
  EXPECT_EQ(res.count("100"), 0);
  EXPECT_NEAR(static_cast<double>(res.count("000")) / shots, 0.5, 0.04);
  EXPECT_EQ(res.sequential_data().size(), shots);

  ASSERT_TRUE(res.has_execution_data());
  const auto &trajs = res.execution_data().trajectories;
  EXPECT_EQ(trajs.size(), 2);
  for (const auto &t : trajs) {
    ASSERT_EQ(t.measurement_outcomes.size(), 1);
    ASSERT_EQ(t.branch_probabilities.size(), 1);
    EXPECT_NEAR(t.branch_probabilities[0], 0.5, 1e-6);
  }
}

/// Resetting half of an entangled Bell pair without measuring it splits into
/// two distinct pure states (|00> and |01>) that must not falsely merge in
/// either immediate or replay readout mode.
CUDAQ_TEST(TrajectoryWalkerTest, UnmeasuredResetOnEntangledBellPair) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    reset(q[0]);
    mz(q);
  };

  for (const char *mode : {"immediate", "replay"}) {
    ScopedEnvVar env("CUDAQ_PTSBE_READOUT", mode);
    cudaq::set_random_seed(2718);
    const std::size_t shots = 2000;
    sample_options opts{.shots = shots};
    opts.ptsbe.return_execution_data = true;
    const auto res = sample(opts, kernel);

    EXPECT_EQ(res.get_total_shots(), shots) << "mode=" << mode;
    EXPECT_EQ(res.count("00") + res.count("01"), shots) << "mode=" << mode;
    EXPECT_EQ(res.count("10"), 0) << "mode=" << mode;
    EXPECT_EQ(res.count("11"), 0) << "mode=" << mode;
    EXPECT_NEAR(static_cast<double>(res.count("00")) / shots, 0.5, 0.04)
        << "mode=" << mode;
    ASSERT_TRUE(res.has_execution_data());
    EXPECT_EQ(res.execution_data().trajectories.size(), 2) << "mode=" << mode;
    for (const auto &t : res.execution_data().trajectories)
      EXPECT_TRUE(t.measurement_outcomes.empty());
  }
}

/// A kernel whose only measurement is followed by `reset` has no terminal
/// measurements and must still emit every mid-circuit bit.
CUDAQ_TEST(TrajectoryWalkerTest, MidCircuitMeasurementWithNoTerminalMeasure) {
  cudaq::set_random_seed(111);
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    mz(q);
    reset(q);
  };

  const std::size_t shots = 1000;
  sample_options opts{.shots = shots};
  opts.ptsbe.explicit_measurements = true;
  const auto res = sample(opts, kernel);
  EXPECT_EQ(res.get_total_shots(), shots);
  EXPECT_EQ(res.count("0") + res.count("1"), shots);
  EXPECT_NEAR(static_cast<double>(res.count("0")) / shots, 0.5, 0.05);
  EXPECT_EQ(res.sequential_data().size(), shots);
}

/// `apply_noise` after the last measurement does not change the recorded bit.
CUDAQ_TEST(TrajectoryWalkerTest, AppliedNoiseAfterLastMeasurementKeepsBit) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
    cudaq::apply_noise<cudaq::amplitude_damping_channel>(1.0, q);
  };

  const std::size_t shots = 200;
  sample_options opts{.shots = shots};
  opts.ptsbe.explicit_measurements = true;
  const auto res = sample(opts, kernel);
  EXPECT_EQ(res.get_total_shots(), shots);
  EXPECT_EQ(res.count("1"), shots);

  // Mid-circuit, so it needs `explicit_measurements`.
  EXPECT_ANY_THROW(sample(sample_options{.shots = shots}, kernel));
}

/// Snapshot cache hit, tight-budget FIFO eviction, oversized-state fallback,
/// and zero-budget prefix replay produce consistent seeded results on a noisy
/// multi-split tree with MCM and reset.
CUDAQ_TEST(TrajectoryWalkerTest, SnapshotCacheEvictionAndFallback) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(3);
    h(q[0]);
    mz(q[0]);
    h(q[1]);
    x<cudaq::ctrl>(q[1], q[2]);
    reset(q[1]);
    mz(q[1]);
    x<cudaq::ctrl>(q[0], q[2]);
    mz(q[2]);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::amplitude_damping_channel(0.2));

  const auto runWithBudget = [&](const char *budget) {
    ScopedEnvVar env("CUDAQ_PTSBE_CACHE_BYTES", budget);
    cudaq::set_random_seed(555);
    sample_options opts{.shots = 600, .noise = noise};
    opts.ptsbe.explicit_measurements = true;
    opts.ptsbe.return_execution_data = true;
    return sample(opts, kernel);
  };

  // 3 qubits = 8 amplitudes = 64 B (fp32) or 128 B (fp64).
  // "100" holds 1 fp32 snapshot (FIFO eviction) and tests oversized fallback
  // on fp64; "32" is oversized on both; "0" disables snapshots.
  const auto fullCache = runWithBudget(nullptr);
  const auto tightCache = runWithBudget("100");
  const auto tinyCache = runWithBudget("32");
  const auto noCache = runWithBudget("0");

  for (const auto &res : {fullCache, tightCache, tinyCache, noCache}) {
    EXPECT_EQ(res.get_total_shots(), 600);
    for (const auto &[bits, count] : res.to_map()) {
      ASSERT_EQ(bits.size(), 3);
      EXPECT_EQ(bits[1], '0') << "reset qubit measured 1: " << bits;
    }
    EXPECT_EQ(res.to_map(), fullCache.to_map());
    ASSERT_EQ(res.execution_data().trajectories.size(),
              fullCache.execution_data().trajectories.size());
    for (std::size_t i = 0; i < res.execution_data().trajectories.size(); ++i) {
      const auto &got =
          res.execution_data().trajectories[i].branch_probabilities;
      const auto &ref =
          fullCache.execution_data().trajectories[i].branch_probabilities;
      ASSERT_EQ(got.size(), ref.size());
      for (std::size_t j = 0; j < got.size(); ++j)
        EXPECT_NEAR(got[j], ref[j], 1e-6);
    }
  }
}

/// Immediate and replay readout produce identical resolved trajectories under
/// proportional shot allocation.
CUDAQ_TEST(TrajectoryWalkerTest, ImmediateMatchesReplayReadout) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    x(q[0]);
    h(q[1]);
    mz(q[1]);
    x<cudaq::ctrl>(q[1], q[0]);
    mz(q[0]);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::amplitude_damping_channel(0.25));

  const auto runProportional = [&](const char *mode) {
    ScopedEnvVar env("CUDAQ_PTSBE_READOUT", mode);
    cudaq::set_random_seed(808);
    sample_options opts{.shots = 600, .noise = noise};
    opts.ptsbe.explicit_measurements = true;
    opts.ptsbe.return_execution_data = true;
    return sample(opts, kernel);
  };

  const auto imm = runProportional("immediate");
  const auto rep = runProportional("replay");
  EXPECT_EQ(imm.get_total_shots(), 600);
  EXPECT_EQ(rep.get_total_shots(), 600);
  ASSERT_EQ(imm.execution_data().trajectories.size(),
            rep.execution_data().trajectories.size());
  for (std::size_t i = 0; i < imm.execution_data().trajectories.size(); ++i) {
    const auto &a = imm.execution_data().trajectories[i];
    const auto &b = rep.execution_data().trajectories[i];
    EXPECT_EQ(a.kraus_selections, b.kraus_selections);
    EXPECT_EQ(a.measurement_outcomes, b.measurement_outcomes);
    EXPECT_EQ(a.num_shots, b.num_shots);
  }
}

/// A mid-circuit measurement and a reset with unequal outcome probabilities
/// match the analytic distribution in both readout modes.
CUDAQ_TEST(TrajectoryWalkerTest, UnequalMeasurementAndResetMatchAnalytic) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(3);
    y(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q[0]);
    ry(2.0, q[2]);
    x<cudaq::ctrl>(q[2], q[1]);
    reset(q[2]);
    h(q[0]);
    mz(q[0]);
    mz(q[1]);
    mz(q[2]);
  };
  const double gamma = 0.3;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("y", cudaq::amplitude_damping_channel(gamma));

  // Bits: mid-circuit q0, final q0 (uniform), q1 (XOR of the mid-circuit
  // bit and q2 before its reset), q2 (always 0).
  const double pOne = 1.0 - gamma;
  const double pFlip = std::sin(1.0) * std::sin(1.0);
  std::vector<std::pair<std::string, double>> expected;
  for (const char *finalQ0 : {"0", "1"}) {
    const auto bits = [&](const char *mid, const char *q1) {
      return std::string(mid) + finalQ0 + q1 + "0";
    };
    expected.emplace_back(bits("1", "1"), 0.5 * pOne * (1.0 - pFlip));
    expected.emplace_back(bits("1", "0"), 0.5 * pOne * pFlip);
    expected.emplace_back(bits("0", "1"), 0.5 * (1.0 - pOne) * pFlip);
    expected.emplace_back(bits("0", "0"), 0.5 * (1.0 - pOne) * (1.0 - pFlip));
  }

  const std::size_t shots = 4000;
  for (const char *mode : {"immediate", "replay"}) {
    for (const char *budget : {static_cast<const char *>(nullptr), "0"}) {
      ScopedEnvVar readoutEnv("CUDAQ_PTSBE_READOUT", mode);
      ScopedEnvVar cacheEnv("CUDAQ_PTSBE_CACHE_BYTES", budget);
      cudaq::set_random_seed(31415);
      sample_options opts{.shots = shots, .noise = noise};
      opts.ptsbe.explicit_measurements = true;
      const auto res = sample(opts, kernel);

      const std::string label = std::string("mode=") + mode +
                                " budget=" + (budget ? budget : "default");
      EXPECT_EQ(res.get_total_shots(), shots) << label;
      std::size_t seen = 0;
      for (const auto &[bits, probability] : expected) {
        seen += res.count(bits);
        EXPECT_NEAR(static_cast<double>(res.count(bits)) / shots, probability,
                    0.03)
            << label << " bits=" << bits;
      }
      EXPECT_EQ(seen, shots) << label;
    }
  }
}

/// Deep non-unitary circuits remain numerically stable in both live and
/// single-pass replay modes (no fp32 underflow or NaN after many raw jumps).
CUDAQ_TEST(TrajectoryWalkerTest, DeepNonUnitaryCircuitNormStability) {
  cudaq::set_random_seed(404);
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    for (int i = 0; i < 80; ++i)
      r1(0.0, q);
    mz(q);
  };
  const double gamma = 0.2;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("r1", cudaq::amplitude_damping_channel(gamma));

  const auto res = sample(noise, 500, kernel);
  EXPECT_EQ(res.get_total_shots(), 500);
  // (1 - 0.2)^80 ~ 1.76e-8, so virtually every shot decays to |0>.
  EXPECT_EQ(res.count("0"), 500);

  // Hand-built replay test with 45 sequential raw amplitude-damping jumps
  // (gamma = 0.02 -> each raw K1 scales amplitudes by sqrt(0.02) ~ 0.1414;
  // 45 raw jumps without inline normalization would underflow fp32 to 0/NaN).
  ScopedEnvVar replayEnv("CUDAQ_PTSBE_READOUT", "replay");
  const auto adSmall = cudaq::amplitude_damping_channel(0.02);
  PTSBatch batch;
  std::vector<cudaq::KrausSelection> sels;
  for (int i = 0; i < 45; ++i) {
    batch.trace.push_back({TraceInstructionType::Gate, "x", {0}, {}, {}});
    const std::size_t noiseLoc = batch.trace.size();
    batch.trace.push_back({TraceInstructionType::Noise,
                           "amplitude_damping",
                           {0},
                           {},
                           {0.02},
                           adSmall});
    sels.push_back(cudaq::KrausSelection{noiseLoc,
                                         {0},
                                         "amplitude_damping",
                                         /*op_idx=*/1,
                                         /*is_error=*/true});
  }
  batch.trace.push_back({TraceInstructionType::Measurement, "mz", {0}, {}, {}});
  batch.measureQubits = {0};
  batch.trajectories.push_back(
      cudaq::KrausTrajectory(0, std::move(sels), 1.0, 200));

  const auto perTraj = detail::samplePTSBEWithLifecycle(batch);
  ASSERT_EQ(perTraj.size(), 1);
  EXPECT_EQ(perTraj[0].size(), 1);
  // Every X maps |0> -> |1> and raw K1 maps |1> -> |0>, ending in |0>.
  EXPECT_EQ(perTraj[0].count("0"), 200);
}

/// High-gamma scaled Kraus ops (`gamma = 0.999` -> gain ~31.6 per op; 30 ops
/// would exceed FLT_MAX without log-gain inline normalization) remain finite
/// and accurate on fp32.
CUDAQ_TEST(TrajectoryWalkerTest, HighGammaScaledKrausDoesNotOverflowFp32) {
  cudaq::set_random_seed(909);
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    for (int i = 0; i < 30; ++i)
      r1(0.0, q);
    mz(q);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("r1", cudaq::amplitude_damping_channel(0.999));

  const auto res = sample(noise, 400, kernel);
  EXPECT_EQ(res.get_total_shots(), 400);
  EXPECT_EQ(res.count("0"), 400);
}

/// A fixed seed yields identical counts, sequential data, and trajectories.
CUDAQ_TEST(TrajectoryWalkerTest, DeterministicSeeding) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q[1]);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::amplitude_damping_channel(0.2));

  const auto runOnce = [&] {
    cudaq::set_random_seed(12345);
    sample_options opts{.shots = 300, .noise = noise};
    opts.ptsbe.explicit_measurements = true;
    opts.ptsbe.return_execution_data = true;
    return sample(opts, kernel);
  };

  const auto first = runOnce();
  const auto second = runOnce();
  EXPECT_EQ(first.to_map(), second.to_map());
  EXPECT_EQ(first.sequential_data(), second.sequential_data());
  ASSERT_EQ(first.execution_data().trajectories.size(),
            second.execution_data().trajectories.size());
  for (std::size_t i = 0; i < first.execution_data().trajectories.size(); ++i)
    EXPECT_EQ(first.execution_data().trajectories[i],
              second.execution_data().trajectories[i]);
}

/// Exhaustive and Ordered strategies work with mid-circuit measurements.
CUDAQ_TEST(TrajectoryWalkerTest, ExhaustiveAndOrderedStrategiesWithMCM) {
  auto mcmKernel = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q[1]);
  };
  cudaq::noise_model unitaryNoise;
  unitaryNoise.add_all_qubit_channel("h", cudaq::bit_flip_channel(0.2));

  std::vector<std::shared_ptr<PTSSamplingStrategy>> strategies{
      std::make_shared<ExhaustiveSamplingStrategy>(),
      std::make_shared<OrderedSamplingStrategy>()};
  for (const auto &strategy : strategies) {
    cudaq::set_random_seed(99);
    sample_options opts{.shots = 1000, .noise = unitaryNoise};
    opts.ptsbe.explicit_measurements = true;
    opts.ptsbe.return_execution_data = true;
    opts.ptsbe.strategy = strategy;
    const auto res = sample(opts, mcmKernel);
    EXPECT_EQ(res.get_total_shots(), 1000);
    EXPECT_EQ(res.count("01"), 0);
    EXPECT_EQ(res.count("10"), 0);
    double sumEst = 0.0;
    for (const auto &t : res.execution_data().trajectories)
      sumEst += t.estimated_probability;
    EXPECT_NEAR(sumEst, 1.0, 1e-9);
  }
}

/// A trajectory with zero probability is not walked, for every allocation.
CUDAQ_TEST(TrajectoryWalkerTest, ZeroProbabilityTrajectoryIsSkipped) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    reset(q);
    mz(q);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::bit_flip_channel(0.0));

  using Type = ShotAllocationStrategy::Type;
  for (auto type : {Type::PROPORTIONAL, Type::UNIFORM, Type::HIGH_WEIGHT_BIAS,
                    Type::LOW_WEIGHT_BIAS}) {
    sample_options opts{.shots = 100, .noise = noise};
    opts.ptsbe.return_execution_data = true;
    opts.ptsbe.strategy = std::make_shared<ExhaustiveSamplingStrategy>();
    opts.ptsbe.shot_allocation = ShotAllocationStrategy(type);
    const auto res = sample(opts, kernel);
    EXPECT_EQ(res.count("0"), 100);
    const auto &trajectories = res.execution_data().trajectories;
    ASSERT_EQ(trajectories.size(), 1);
    EXPECT_DOUBLE_EQ(trajectories[0].estimated_probability, 1.0);
  }
}

/// `max_trajectories` does not hide a mid-circuit measurement outcome.
CUDAQ_TEST(TrajectoryWalkerTest, MaxTrajectoriesKeepsMeasurementOutcomes) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    mz(q);
    reset(q);
    mz(q);
  };

  using Type = ShotAllocationStrategy::Type;
  for (auto type : {Type::PROPORTIONAL, Type::UNIFORM, Type::HIGH_WEIGHT_BIAS,
                    Type::LOW_WEIGHT_BIAS}) {
    cudaq::set_random_seed(42);
    sample_options opts{.shots = 1000, .noise = cudaq::noise_model{}};
    opts.ptsbe.max_trajectories = 1;
    opts.ptsbe.explicit_measurements = true;
    opts.ptsbe.return_execution_data = true;
    opts.ptsbe.shot_allocation = ShotAllocationStrategy(type);
    const auto res = sample(opts, kernel);
    EXPECT_GT(res.count("00"), 300);
    EXPECT_GT(res.count("10"), 300);
    EXPECT_EQ(res.count("00") + res.count("10"), 1000);
    EXPECT_EQ(res.execution_data().trajectories.size(), 2);
  }
}

/// UNIFORM allocation keeps both outcomes when there are more trajectories
/// than shots.
CUDAQ_TEST(TrajectoryWalkerTest, UniformAllocationKeepsBothOutcomes) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    for (int i = 0; i < 12; ++i) {
      h(q);
      mz(q);
      reset(q);
    }
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("h", cudaq::bit_flip_channel(0.0));

  cudaq::set_random_seed(42);
  sample_options opts{.shots = 500, .noise = noise};
  opts.ptsbe.explicit_measurements = true;
  opts.ptsbe.shot_allocation =
      ShotAllocationStrategy(ShotAllocationStrategy::Type::UNIFORM);
  const auto res = sample(opts, kernel);

  // About 250 of the 500 records are expected to start with 1.
  std::size_t firstBitOne = 0;
  for (const auto &[bits, count] : res.to_map())
    if (bits[0] == '1')
      firstBitOne += count;
  EXPECT_GT(firstBitOne, 180);
  EXPECT_LT(firstBitOne, 320);
}

/// A rare measurement outcome is kept on fp32.
CUDAQ_TEST(TrajectoryWalkerTest, RareMeasurementOutcomeIsKept) {
  // P(1) = sin^2(0.00065), about 4.2e-7, in each of the 64 rounds.
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    for (int i = 0; i < 64; ++i) {
      ry(0.0013, q);
      mz(q);
      reset(q);
    }
  };

  cudaq::set_random_seed(42);
  sample_options opts{.shots = 1000000, .noise = cudaq::noise_model{}};
  opts.ptsbe.explicit_measurements = true;
  const auto res = sample(opts, kernel);

  // About 27 ones are expected.
  std::size_t ones = 0;
  for (const auto &[bits, count] : res.to_map())
    ones += count * std::ranges::count(bits, '1');
  EXPECT_GT(ones, 5);
  EXPECT_LT(ones, 80);
}

/// A rare outcome is kept on fp32 when it is chosen by general noise.
CUDAQ_TEST(TrajectoryWalkerTest, RareOutcomeIsKeptWithFullDephasing) {
  // P(1) = sin^2(0.00065), about 4.2e-7, in each of the 64 rounds.
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    for (int i = 0; i < 64; ++i) {
      ry(0.0013, q);
      mz(q);
      reset(q);
    }
  };
  // Full dephasing keeps the measurement probabilities.
  cudaq::noise_model dephasing;
  dephasing.add_all_qubit_channel("ry", cudaq::phase_damping(1.0));

  const auto countOnes = [&](const cudaq::noise_model &noise) {
    cudaq::set_random_seed(42);
    sample_options opts{.shots = 1000000, .noise = noise};
    opts.ptsbe.explicit_measurements = true;
    std::size_t ones = 0;
    for (const auto &[bits, count] : sample(opts, kernel).to_map())
      ones += count * std::ranges::count(bits, '1');
    return ones;
  };

  // About 27 ones are expected.
  for (const auto ones :
       {countOnes(cudaq::noise_model{}), countOnes(dephasing)}) {
    EXPECT_GT(ones, 5);
    EXPECT_LT(ones, 80);
  }
}

/// A rare outcome is kept on fp32 when the residual operators are not
/// diagonal.
CUDAQ_TEST(TrajectoryWalkerTest, RareOutcomeIsKeptWithXDephasing) {
  // P(1) = sin^2(0.00065), about 4.2e-7, in each of the 64 rounds.
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    for (int i = 0; i < 64; ++i) {
      h(q);
      rz(0.0013, q);
      h(q);
      mz(q);
      reset(q);
    }
  };
  // Dephasing in the X basis: projectors on |+> and |->. It keeps the
  // probabilities of the X measurement that follows.
  cudaq::noise_model dephasing;
  dephasing.add_all_qubit_channel(
      "rz", cudaq::kraus_channel(std::vector<cudaq::kraus_op>{
                cudaq::kraus_op({0.5, 0.5, 0.5, 0.5}),
                cudaq::kraus_op({0.5, -0.5, -0.5, 0.5})}));

  const auto countOnes = [&](const cudaq::noise_model &noise) {
    cudaq::set_random_seed(42);
    sample_options opts{.shots = 1000000, .noise = noise};
    opts.ptsbe.explicit_measurements = true;
    std::size_t ones = 0;
    for (const auto &[bits, count] : sample(opts, kernel).to_map())
      ones += count * std::ranges::count(bits, '1');
    return ones;
  };

  // About 27 ones are expected.
  for (const auto ones :
       {countOnes(cudaq::noise_model{}), countOnes(dephasing)}) {
    EXPECT_GT(ones, 5);
    EXPECT_LT(ones, 80);
  }
}

/// `kraus_remixing` and `max_trajectories` match unremixed statistics.
CUDAQ_TEST(TrajectoryWalkerTest, KrausRemixingAndMaxTrajectories) {
  auto adKernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    r1(0.0, q);
    mz(q);
  };
  cudaq::noise_model generalNoise;
  generalNoise.add_all_qubit_channel("r1",
                                     makeComplexRotatedAmplitudeDamping(0.35));

  cudaq::set_random_seed(2026);
  sample_options remixOpts{.shots = 2000, .noise = generalNoise};
  remixOpts.ptsbe.max_trajectories = 8;
  remixOpts.ptsbe.kraus_remixing = KrausRemixingOptions{};
  const auto remixRes = sample(remixOpts, adKernel);
  EXPECT_EQ(remixRes.get_total_shots(), 2000);

  cudaq::set_random_seed(2026);
  sample_options plainOpts{.shots = 2000, .noise = generalNoise};
  const auto plainRes = sample(plainOpts, adKernel);
  EXPECT_NEAR(static_cast<double>(remixRes.count("0")) / 2000.0,
              static_cast<double>(plainRes.count("0")) / 2000.0, 0.04);
}

/// Non-proportional shot allocation (UNIFORM, LOW_WEIGHT_BIAS,
/// HIGH_WEIGHT_BIAS) recovers the analytic distribution when reweighted by
/// `estimated_probability`.
CUDAQ_TEST(TrajectoryWalkerTest,
           NonProportionalShotAllocationRecoversAnalytic) {
  const double gamma = 0.35;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::amplitude_damping_channel(gamma));
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  };

  for (auto allocType : {ShotAllocationStrategy::Type::UNIFORM,
                         ShotAllocationStrategy::Type::LOW_WEIGHT_BIAS,
                         ShotAllocationStrategy::Type::HIGH_WEIGHT_BIAS}) {
    cudaq::set_random_seed(314);
    sample_options opts{.shots = 3000, .noise = noise};
    opts.ptsbe.return_execution_data = true;
    opts.ptsbe.shot_allocation = ShotAllocationStrategy(allocType);
    const auto res = sample(opts, kernel);
    EXPECT_EQ(res.get_total_shots(), 3000);

    double reweightedP0 = 0.0;
    double sumEst = 0.0;
    for (const auto &t : res.execution_data().trajectories) {
      sumEst += t.estimated_probability;
      if (t.num_shots == 0)
        continue;
      auto it = t.measurement_counts.find("0");
      const double trajP0 = it == t.measurement_counts.end()
                                ? 0.0
                                : static_cast<double>(it->second) / t.num_shots;
      reweightedP0 += t.estimated_probability * trajP0;
    }
    EXPECT_NEAR(sumEst, 1.0, 1e-9);
    EXPECT_NEAR(reweightedP0, gamma, 0.03);
  }
}

/// Cross-tape merging under `CUDAQ_PTSBE_READOUT=replay` merges BASE_0 and
/// RESIDUAL->0 into two leaves and matches analytic phase damping coherence.
CUDAQ_TEST(TrajectoryWalkerTest, ReplayModeCrossTapeMerging) {
  ScopedEnvVar replayEnv("CUDAQ_PTSBE_READOUT", "replay");
  const double lambda = 0.4;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("r1", cudaq::phase_damping(lambda));
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    r1(0.0, q);
    h(q);
    mz(q);
  };

  cudaq::set_random_seed(77);
  sample_options opts{.shots = 3000, .noise = noise};
  opts.ptsbe.return_execution_data = true;
  const auto res = sample(opts, kernel);
  EXPECT_EQ(res.get_total_shots(), 3000);
  ASSERT_TRUE(res.has_execution_data());
  EXPECT_EQ(res.execution_data().trajectories.size(), 2);
  const double expectedP0 = 0.5 * (1.0 + std::sqrt(1.0 - lambda));
  EXPECT_NEAR(static_cast<double>(res.count("0")) / 3000.0, expectedP0, 0.03);
}

/// Multi-tape `samplePTSBE` preserves 1-to-1 per-tape results in both readout
/// modes.
CUDAQ_TEST(TrajectoryWalkerTest, MultiTapeSamplePTSBEBothReadoutModes) {
  const auto ad = cudaq::amplitude_damping_channel(0.4);
  PTSBatch batch;
  batch.trace.push_back({TraceInstructionType::Gate, "x", {0}, {}, {}});
  batch.trace.push_back(
      {TraceInstructionType::Noise, "amplitude_damping", {0}, {}, {0.4}, ad});
  batch.trace.push_back({TraceInstructionType::Measurement, "mz", {0}, {}, {}});
  batch.measureQubits = {0};

  cudaq::KrausSelection baseSel{1, {0}, "amplitude_damping", 0, true};
  cudaq::KrausSelection resSel{1, {0}, "amplitude_damping", 0, true};
  resSel.is_residual = true;
  batch.trajectories.push_back(cudaq::KrausTrajectory(0, {baseSel}, 0.6, 150));
  batch.trajectories.push_back(cudaq::KrausTrajectory(1, {resSel}, 0.4, 250));

  for (const char *mode : {"immediate", "replay"}) {
    ScopedEnvVar env("CUDAQ_PTSBE_READOUT", mode);
    cudaq::set_random_seed(42);
    const auto perTraj = detail::samplePTSBEWithLifecycle(batch);
    ASSERT_EQ(perTraj.size(), 2);
    EXPECT_EQ(perTraj[0].count("1"), 150);
    EXPECT_EQ(perTraj[1].count("0"), 250);
  }
}

/// Invalid walker environment variables fail fast with `std::invalid_argument`.
CUDAQ_TEST(TrajectoryWalkerTest, InvalidEnvironmentVariablesThrow) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    reset(q);
    mz(q);
  };

  {
    ScopedEnvVar badReadout("CUDAQ_PTSBE_READOUT", "invalid_mode");
    EXPECT_THROW(sample(sample_options{.shots = 10}, kernel),
                 std::invalid_argument);
  }
  {
    ScopedEnvVar badCacheNeg("CUDAQ_PTSBE_CACHE_BYTES", "-5");
    EXPECT_THROW(sample(sample_options{.shots = 10}, kernel),
                 std::invalid_argument);
  }
  {
    ScopedEnvVar badCacheText("CUDAQ_PTSBE_CACHE_BYTES", "abc");
    EXPECT_THROW(sample(sample_options{.shots = 10}, kernel),
                 std::invalid_argument);
  }
}

/// Out-of-range, duplicate, or missing non-unitary tape selections throw
/// `std::runtime_error`.
CUDAQ_TEST(TrajectoryWalkerTest, MalformedTapeSelectionsThrow) {
  const auto ad = cudaq::amplitude_damping_channel(0.2);
  auto makeBaseBatch = [&]() {
    PTSBatch b;
    b.trace.push_back({TraceInstructionType::Gate, "x", {0}, {}, {}});
    b.trace.push_back(
        {TraceInstructionType::Noise, "amplitude_damping", {0}, {}, {0.2}, ad});
    b.trace.push_back({TraceInstructionType::Measurement, "mz", {0}, {}, {}});
    b.measureQubits = {0};
    return b;
  };

  {
    auto b = makeBaseBatch();
    b.trajectories.push_back(cudaq::KrausTrajectory(
        0, {cudaq::KrausSelection{1, {0}, "amplitude_damping", 99, true}}, 1.0,
        10));
    EXPECT_THROW(detail::samplePTSBEWithLifecycle(b), std::runtime_error);
  }
  {
    auto b = makeBaseBatch();
    b.trajectories.push_back(cudaq::KrausTrajectory(
        0,
        {cudaq::KrausSelection{1, {0}, "amplitude_damping", 0, true},
         cudaq::KrausSelection{1, {0}, "amplitude_damping", 1, true}},
        1.0, 10));
    EXPECT_THROW(detail::samplePTSBEWithLifecycle(b), std::runtime_error);
  }
  {
    auto b = makeBaseBatch();
    b.trajectories.push_back(cudaq::KrausTrajectory(0, {}, 1.0, 10));
    EXPECT_THROW(detail::samplePTSBEWithLifecycle(b), std::runtime_error);
  }
}

#endif
