/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// The PTSBE walker applies projectors and Kraus operators with `applyGate`.
// Check that the simulators it targets apply a matrix that is not unitary as
// given, without normalizing the state.
#if !defined(CUDAQ_BACKEND_STIM) && !defined(CUDAQ_BACKEND_TENSORNET)

#include "CUDAQTestUtils.h"
#include "nvqir/CircuitSimulator.h"
#include "cudaq/qis/state.h"
#include "cudaq/simulators.h"
#include <cmath>
#include <complex>

namespace {

#ifdef CUDAQ_SIMULATION_SCALAR_FP32
using Scalar = float;
constexpr double tolerance = 1e-6;
#else
using Scalar = double;
constexpr double tolerance = 1e-12;
#endif

using Simulator = nvqir::CircuitSimulatorBase<Scalar>;
using Task = Simulator::GateApplicationTask;

/// State of a one-qubit kernel that prepares |+> and then applies `matrix`
/// directly on the simulator.
cudaq::state applyToPlus(const std::vector<std::complex<Scalar>> &matrix) {
  auto kernel = [&]() __qpu__ {
    cudaq::qubit q;
    h(q);
    // Apply the queued `h` before applying the matrix on the simulator.
    cudaq::getExecutionManager()->synchronize();
    auto *sim = dynamic_cast<Simulator *>(cudaq::get_simulator());
    if (!sim)
      throw std::runtime_error("unexpected simulator scalar type");
    // The queue first allocates the qubit on the simulator.
    sim->enqueueTask(Task("op", matrix, {}, {q.id()}, {}));
    sim->flushGateQueue();
  };
  return cudaq::get_state(kernel);
}

/// The (row, column) element of a one-qubit state as a density matrix.
std::complex<double> element(cudaq::state &state, std::size_t row,
                             std::size_t column) {
#ifdef CUDAQ_BACKEND_DM
  return state(row, column);
#else
  return state[row] * std::conj(state[column]);
#endif
}

} // namespace

/// The projector |1><1| on |+> leaves |1>/sqrt(2): the state is not
/// normalized.
CUDAQ_TEST(NonUnitaryGateTest, ProjectorIsAppliedAsGiven) {
  auto state = applyToPlus({0., 0., 0., 1.});
  EXPECT_NEAR(std::abs(element(state, 0, 0)), 0., tolerance);
  EXPECT_NEAR(std::abs(element(state, 0, 1)), 0., tolerance);
  EXPECT_NEAR(std::abs(element(state, 1, 1) - 0.5), 0., tolerance);
}

/// The amplitude-damping Kraus operator [[1, 0], [0, sqrt(1 - g)]] on |+>
/// gives (|0> + sqrt(1 - g)|1>)/sqrt(2), not normalized.
CUDAQ_TEST(NonUnitaryGateTest, KrausOperatorIsAppliedAsGiven) {
  const double gamma = 0.36;
  const double damping = std::sqrt(1. - gamma);
  auto state = applyToPlus({1., 0., 0., static_cast<Scalar>(damping)});
  EXPECT_NEAR(std::abs(element(state, 0, 0) - 0.5), 0., tolerance);
  EXPECT_NEAR(std::abs(element(state, 0, 1) - 0.5 * damping), 0., tolerance);
  EXPECT_NEAR(std::abs(element(state, 1, 1) - 0.5 * (1. - gamma)), 0.,
              tolerance);
}

#endif
