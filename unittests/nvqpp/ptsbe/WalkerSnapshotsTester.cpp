/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Tests of `ptsbe::WalkerSnapshots`, which only `nvidia` implements.

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include "cudaq/qis/state.h"
#include "cudaq/simulators.h"
#include <cmath>
#include <memory>

#if defined(CUDAQ_BACKEND_CUSTATEVEC_FP32) ||                                  \
    defined(CUDAQ_BACKEND_CUSTATEVEC_FP64)

namespace {

#ifdef CUDAQ_SIMULATION_SCALAR_FP32
constexpr double tolerance = 1e-6;
#else
constexpr double tolerance = 1e-12;
#endif

const double theta = 1.1;

/// The snapshot interface of the current simulator, after the queued gates.
cudaq::ptsbe::WalkerSnapshots &snapshots() {
  cudaq::getExecutionManager()->synchronize();
  auto *result =
      cudaq::ptsbe::detail::getWalkerSnapshots(*cudaq::get_simulator());
  if (!result)
    throw std::runtime_error("no WalkerSnapshots implementation");
  return *result;
}

cudaq::ptsbe::WalkerSimulator &walker() {
  cudaq::getExecutionManager()->synchronize();
  return cudaq::ptsbe::detail::getWalkerSimulator(*cudaq::get_simulator());
}

} // namespace

/// Restoring returns to the saved state, and a snapshot can be restored
/// more than once.
CUDAQ_TEST(WalkerSnapshotsTest, RestoreReturnsToSavedState) {
  auto kernel = []() __qpu__ {
    cudaq::qvector q(2);
    ry(theta, q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    auto snapshot = snapshots().saveState();
    walker().project(0, true);
    x(q[1]);
    snapshots().restoreState(*snapshot);
    h(q[0]);
    snapshots().restoreState(*snapshot);
  };
  auto state = cudaq::get_state(kernel);
  EXPECT_NEAR(std::abs(state.amplitude({0, 0}) - std::cos(theta / 2)), 0.,
              tolerance);
  EXPECT_NEAR(std::abs(state.amplitude({1, 1}) - std::sin(theta / 2)), 0.,
              tolerance);
  EXPECT_NEAR(std::abs(state.amplitude({1, 0})), 0., tolerance);
  EXPECT_NEAR(std::abs(state.amplitude({0, 1})), 0., tolerance);
}

/// A snapshot cannot be restored onto another number of qubits.
CUDAQ_TEST(WalkerSnapshotsTest, RestoreRejectsOtherQubitCount) {
  std::unique_ptr<cudaq::ptsbe::WalkerSnapshots::Snapshot> snapshot;
  auto save = [&]() __qpu__ {
    cudaq::qubit q;
    x(q);
    snapshot = snapshots().saveState();
  };
  cudaq::get_state(save);

  auto restore = [&]() __qpu__ {
    cudaq::qvector q(2);
    x(q);
    snapshots().restoreState(*snapshot);
  };
  try {
    cudaq::get_state(restore);
    FAIL() << "Expected an exception";
  } catch (const std::invalid_argument &e) {
    EXPECT_EQ(std::string(e.what()),
              "[custatevec] the snapshot has 1 qubits, the state has 2.");
  }
}

#else

/// The other simulators run the circuit again instead.
CUDAQ_TEST(WalkerSnapshotsTest, NotImplemented) {
  EXPECT_EQ(cudaq::ptsbe::detail::getWalkerSnapshots(*cudaq::get_simulator()),
            nullptr);
}

#endif
