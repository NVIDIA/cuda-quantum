/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Tests of the `ptsbe::WalkerSimulator` implementations, run on each simulator
// that has one.
#if !defined(CUDAQ_BACKEND_DM) && !defined(CUDAQ_BACKEND_STIM) &&              \
    !defined(CUDAQ_BACKEND_TENSORNET)

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include "cudaq/qis/state.h"
#include "cudaq/simulators.h"
#include <cmath>
#include <complex>

namespace {

#ifdef CUDAQ_SIMULATION_SCALAR_FP32
constexpr double tolerance = 1e-6;
#else
constexpr double tolerance = 1e-12;
#endif

using Matrix = std::vector<std::complex<double>>;

/// The walker interface of the current simulator, after the queued gates.
cudaq::ptsbe::WalkerSimulator &walker() {
  cudaq::getExecutionManager()->synchronize();
  return cudaq::ptsbe::detail::getWalkerSimulator(*cudaq::get_simulator());
}

/// The (row, column) element of the density matrix of `state`. Bit q of an
/// index is qubit q.
std::complex<double> element(cudaq::state &state, std::size_t row,
                             std::size_t column) {
  // `operator[]` does not use this bit order on every simulator, but
  // `amplitude` takes the value of each qubit.
  const auto amplitude = [&](std::size_t index) {
    std::vector<int> bits;
    for (std::size_t q = 0; q < state.get_num_qubits(); ++q)
      bits.push_back((index >> q) & 1);
    return state.amplitude(bits);
  };
  return amplitude(row) * std::conj(amplitude(column));
}

/// Shrinks the |1> amplitude of a qubit by half, leaving the state
/// unnormalized.
const Matrix shrinkOne{1., 0., 0., 0.5};

const double theta = 1.1;
const double cosine = std::cos(theta / 2);
const double sine = std::sin(theta / 2);
/// Squared norm after `ry(theta)` and `shrinkOne` on |0>.
const double squaredNorm = cosine * cosine + 0.25 * sine * sine;
/// Probability of |1> after `ry(theta)` and `shrinkOne` on |0>.
const double probabilityOne = 0.25 * sine * sine / squaredNorm;

} // namespace

/// For two targets, targets[0] is the most significant bit of the matrix
/// index.
CUDAQ_TEST(WalkerSimulatorTest, ApplyOperatorTargetOrder) {
  // Maps matrix index 0 (both targets 0) to index 2 (targets[0] is 1).
  Matrix toTwo(16, 0.);
  toTwo[2 * 4 + 0] = 1.;
  for (const auto &[targets, index] :
       std::vector<std::pair<std::vector<std::size_t>, std::size_t>>{
           {{1, 0}, 2}, {{0, 1}, 1}}) {
    auto kernel = [&]() __qpu__ {
      cudaq::qvector q(2);
      // A gate makes the simulator allocate the qubits.
      x(q);
      x(q);
      walker().applyOperator(toTwo, targets);
    };
    auto state = cudaq::get_state(kernel);
    EXPECT_NEAR(std::abs(element(state, index, index) - 1.), 0., tolerance);
  }
}

/// Expectations are divided by the squared norm of the state.
CUDAQ_TEST(WalkerSimulatorTest, ExpectationsOfUnnormalizedState) {
  std::vector<double> single, ordered, reversed;
  auto kernel = [&]() __qpu__ {
    cudaq::qvector q(2);
    ry(theta, q[0]);
    x(q[1]);
    walker().applyOperator(shrinkOne, {0});
    // Z and the projector onto |1> on qubit 0.
    single = walker().expectations({{1., 0., 0., -1.}, {0., 0., 0., 1.}}, {0});
    // ZZ, and the projector onto |1> of targets[0].
    const Matrix zz{1., 0., 0.,  0., 0., -1., 0., 0.,
                    0., 0., -1., 0., 0., 0.,  0., 1.};
    const Matrix firstIsOne{0., 0., 0., 0., 0., 0., 0., 0.,
                            0., 0., 1., 0., 0., 0., 0., 1.};
    ordered = walker().expectations({zz, firstIsOne}, {1, 0});
    reversed = walker().expectations({firstIsOne}, {0, 1});
  };
  cudaq::get_state(kernel);

  ASSERT_EQ(single.size(), 2);
  EXPECT_NEAR(single[0], 1. - 2. * probabilityOne, tolerance);
  EXPECT_NEAR(single[1], probabilityOne, tolerance);
  ASSERT_EQ(ordered.size(), 2);
  EXPECT_NEAR(ordered[0], -(1. - 2. * probabilityOne), tolerance);
  EXPECT_NEAR(ordered[1], 1., tolerance);
  ASSERT_EQ(reversed.size(), 1);
  EXPECT_NEAR(reversed[0], probabilityOne, tolerance);
}

/// `project` returns the probability of the outcome and leaves a normalized
/// state.
CUDAQ_TEST(WalkerSimulatorTest, ProjectReturnsProbabilityAndNormalizes) {
  double probability = 0.;
  auto kernel = [&]() __qpu__ {
    cudaq::qubit q;
    ry(theta, q);
    walker().applyOperator(shrinkOne, {0});
    probability = walker().project(0, true);
  };
  auto state = cudaq::get_state(kernel);
  EXPECT_NEAR(probability, probabilityOne, tolerance);
  EXPECT_NEAR(std::abs(element(state, 0, 0)), 0., tolerance);
  EXPECT_NEAR(std::abs(element(state, 1, 1) - 1.), 0., tolerance);
}

/// Projecting one qubit of a Bell pair collapses the other.
CUDAQ_TEST(WalkerSimulatorTest, ProjectCollapsesEntangledQubit) {
  double probability = 0.;
  auto kernel = [&]() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    probability = walker().project(1, true);
  };
  auto state = cudaq::get_state(kernel);
  EXPECT_NEAR(probability, 0.5, tolerance);
  EXPECT_NEAR(std::abs(element(state, 3, 3) - 1.), 0., tolerance);
  EXPECT_NEAR(std::abs(element(state, 0, 0)), 0., tolerance);
}

/// An outcome of probability 0 cannot be projected onto.
CUDAQ_TEST(WalkerSimulatorTest, ProjectRejectsZeroProbability) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    walker().project(0, true);
  };
  EXPECT_ANY_THROW(cudaq::get_state(kernel));
}

/// A probability that rounding could leave on an impossible outcome is
/// rejected too.
CUDAQ_TEST(WalkerSimulatorTest, ProjectRejectsTinyProbability) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    // The probability of |1> is about 2.5e-19.
    ry(1e-9, q);
    walker().project(0, true);
  };
  try {
    cudaq::get_state(kernel);
    FAIL() << "Expected an exception";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("probability near 0"),
              std::string::npos)
        << e.what();
  }
}

/// `normalize` scales the state to norm 1 and keeps its direction.
CUDAQ_TEST(WalkerSimulatorTest, NormalizeScalesToNormOne) {
  auto kernel = [&]() __qpu__ {
    cudaq::qubit q;
    ry(theta, q);
    walker().applyOperator(shrinkOne, {0});
    walker().normalize();
  };
  auto state = cudaq::get_state(kernel);
  EXPECT_NEAR(element(state, 0, 0).real(), 1. - probabilityOne, tolerance);
  EXPECT_NEAR(element(state, 1, 1).real(), probabilityOne, tolerance);
  EXPECT_NEAR(element(state, 0, 1).real(), 0.5 * cosine * sine / squaredNorm,
              tolerance);
}

#endif
