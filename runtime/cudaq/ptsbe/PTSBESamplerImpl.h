/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file PTSBESamplerImpl.h
/// @brief Internal header for PTSBE simulator integration.
///
/// This header exposes template functions and types that depend on
/// `nvqir::CircuitSimulator` internals. It is intended for simulator
/// implementations and tests, not for the public API. The public header
/// PTSBESampler.h provides the stable API (PTSBatch and dispatch entry points)
/// without leaking `nvqir` internals.

#pragma once

#include "KrausTrajectory.h"
#include "PTSBEExecutionData.h"
#include "PTSBESampler.h"
#include "common/Trace.h"
#include "nvqir/CircuitSimulator.h"
#include "nvqir/Gates.h"
#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudaq::ptsbe {

// Abstract interface for batch simulator
// Simulators can optionally implement this interface to provide a custom
// implementation of sampleWithPTSBE.
struct BatchSimulator {
  virtual ~BatchSimulator() = default;
  virtual std::vector<cudaq::sample_result>
  sampleWithPTSBE(const PTSBatch &batch) = 0;
  /// Whether `proportional = false` is supported.
  virtual bool supportsNonProportionalPTSBE() const { return false; }
};

/// @brief Operations the PTSBE walker needs from a simulator
///
/// Simulators implement this interface to support mid-circuit measurement,
/// reset and general noise in PTSBE. Between calls the state need not be
/// normalized.
///
/// Matrices are row-major. For several targets, `targets[0]` is the most
/// significant bit of the matrix index, as for custom operations.
struct WalkerSimulator {
  virtual ~WalkerSimulator() = default;

  /// @brief Apply `matrix` to `targets` as given. The matrix need not be
  /// unitary, and the state is not normalized afterwards.
  virtual void applyOperator(const std::vector<std::complex<double>> &matrix,
                             const std::vector<std::size_t> &targets) = 0;

  /// @brief Return <psi|A|psi> / <psi|psi> for each matrix A, all acting on
  /// `targets`.
  virtual std::vector<double>
  expectations(const std::vector<std::vector<std::complex<double>>> &matrices,
               const std::vector<std::size_t> &targets) = 0;

  /// @brief Project `qubit` onto `outcome`, normalize the state, and return
  /// the probability of `outcome` before the projection.
  /// @throws std::runtime_error if that probability is at most the machine
  /// epsilon of the simulator's precision
  virtual double project(std::size_t qubit, bool outcome) = 0;

  /// @brief Scale the state to norm 1.
  virtual void normalize() = 0;
};

/// @brief Copies of the walker state, so a branch can resume from a split
/// without running the circuit again. Optional: without it the walker runs the
/// circuit again from the start.
struct WalkerSnapshots {
  /// @brief A saved state. Destroying it frees its memory.
  struct Snapshot {
    virtual ~Snapshot() = default;
  };

  virtual ~WalkerSnapshots() = default;

  /// @brief Return a copy of the current state.
  virtual std::unique_ptr<Snapshot> saveState() = 0;

  /// @brief Replace the current state with a copy of `snapshot`, which stays
  /// valid.
  /// @throws std::invalid_argument if `snapshot` is from another simulator or
  /// has another number of qubits
  virtual void restoreState(const Snapshot &snapshot) = 0;
};

/// @brief Alias for CircuitSimulator gate task type
template <typename ScalarType>
using GateTask =
    typename nvqir::CircuitSimulatorBase<ScalarType>::GateApplicationTask;

/// @brief Walk the PTSBE trace and build the merged task list for one
/// trajectory. Gate entries become gate tasks, Noise entries are resolved
/// via the trajectory selections (channel looked up from the trace), and
/// Measurement entries are skipped (terminal measurements are handled
/// separately by the simulator).
///
/// @param includeIdentity When true, identity Kraus operators are
///   included as gate tasks. Useful if you require all trajectories to have
///   identical gate structure.
template <typename ScalarType>
std::vector<GateTask<ScalarType>>
mergeTasksWithTrajectory(std::span<const TraceInstruction> ptsbeTrace,
                         const cudaq::KrausTrajectory &trajectory,
                         bool includeIdentity = false);

} // namespace cudaq::ptsbe

namespace cudaq::ptsbe::detail {

/// @brief Return the simulator's WalkerSimulator implementation.
/// @throws std::runtime_error if the simulator does not implement it
WalkerSimulator &getWalkerSimulator(nvqir::CircuitSimulator &simulator);

/// @brief Return the simulator's WalkerSnapshots implementation, or nullptr if
/// it has none.
WalkerSnapshots *getWalkerSnapshots(nvqir::CircuitSimulator &simulator);

/// @brief Walk the PTSBE trace and the Kraus selections of a trajectory in
/// circuit order. Calls `onGate(instruction)` for each Gate entry and
/// `onSelection(selection, instruction)` for each selection, with the trace
/// entry at its `circuit_location`. Measurement and Reset entries are skipped.
/// @throws std::runtime_error if a selection has an invalid
/// `circuit_location`.
template <typename GateFn, typename SelectionFn>
void forEachTrajectoryOp(std::span<const TraceInstruction> ptsbeTrace,
                         const cudaq::KrausTrajectory &trajectory,
                         GateFn &&onGate, SelectionFn &&onSelection) {
  const auto &selections = trajectory.kraus_selections;
  std::size_t noiseIdx = 0;
  for (std::size_t i = 0; i < ptsbeTrace.size(); ++i) {
    const auto &inst = ptsbeTrace[i];
    if (inst.type == TraceInstructionType::Gate)
      onGate(inst);
    for (; noiseIdx < selections.size() &&
           selections[noiseIdx].circuit_location == i;
         ++noiseIdx)
      onSelection(selections[noiseIdx], inst);
  }
  if (noiseIdx < selections.size())
    throw std::runtime_error(
        "Invalid circuit_location: " +
        std::to_string(selections[noiseIdx].circuit_location) +
        " >= " + std::to_string(ptsbeTrace.size()));
}

/// @brief Convert a PTSBE TraceInstruction (Gate type) to a simulator task.
/// Looks up the gate matrix from the registry and maps plain qubit IDs.
template <typename ScalarType>
GateTask<ScalarType> convertToSimulatorTask(const TraceInstruction &inst);

/// @brief Convert a PTSBE trace to a simulator task list, keeping only Gate
/// entries (Noise, Measurement and Reset entries are skipped).
template <typename ScalarType>
std::vector<GateTask<ScalarType>>
convertTrace(std::span<const TraceInstruction> ptsbeTrace);

/// @brief Convert a KrausSelection to a GateApplicationTask using the
/// noise channel's unitary operators from the trace instruction.
template <typename ScalarType>
GateTask<ScalarType> krausSelectionToTask(const cudaq::KrausSelection &sel,
                                          const TraceInstruction &noiseInst);

/// @brief Generic PTSBE execution implementation
///
/// For each trajectory:
/// - Resets simulator to computational zero state
/// - Merges PTSBE trace with trajectory noise selections
/// - Applies merged gate tasks
/// - Samples measurement qubits
///
/// Returns per-trajectory results for flexibility. Use aggregateResults()
/// to combine into a single sample_result if needed.
///
/// This is the fallback implementation used when a simulator does not
/// provide a custom sampleWithPTSBE() method.
///
/// Caller must set up ExecutionContext and allocate qubits before
/// calling this function. Caller is also responsible for de-allocating qubits
/// and resetting the ExecutionContext after this function returns.
///
/// @tparam ScalarType Simulator scalar type
/// @param simulator Circuit simulator instance (must have ExecutionContext set)
/// @param batch PTSBE specification
/// @return Per-trajectory sample results
/// @throws std::runtime_error if ExecutionContext not set or gate conversion
/// fails
template <typename ScalarType>
std::vector<cudaq::sample_result>
samplePTSBEGeneric(nvqir::CircuitSimulatorBase<ScalarType> &simulator,
                   const PTSBatch &batch);

} // namespace cudaq::ptsbe::detail
