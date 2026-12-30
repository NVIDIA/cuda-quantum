/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "KrausTrajectory.h"
#include "common/NoiseModel.h"
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudaq::ptsbe {

/// @brief Discriminator for instruction types within the PTSBE execution data.
///
/// `ptsbe::sample` executes Gate, Noise, Reset and Measurement entries
/// (requiring `explicit_measurements` for mid-circuit measurements; Reset,
/// mid-circuit Measurement and noise that is not a unitary mixture need the
/// `nvidia` or `qpp-cpu` target).
///
// NOTE: For mid-circuit measurement (MCM) and dynamic circuit support,
// execution internally branches at each MCM point. The user-facing
// output here should flatten all branches: each trajectory represents a
// complete path through every MCM outcome, so this container always
// holds a flat instruction list and flat trajectory list. For
// ptsbe::observe, KrausTrajectory will also need an expectation_value
// field since exact observe computes <psi|H|psi> from the state vector
// without producing measurement counts.
enum class TraceInstructionType {
  /// Quantum gate operation (H, X, CNOT, RX, etc.)
  Gate,
  /// Noise channel location (depolarizing, amplitude_damping, etc.)
  Noise,
  /// Measurement operation
  Measurement,
  /// Reset of one qubit to |0>
  Reset
};

/// @brief Single operation in the PTSBE execution trace.
///
/// Stores gate, noise channel, measurement, or reset info with plain qubit
/// indices.
/// This is the user-facing trace type exposed to Python via nanobind.
///
struct TraceInstruction {
  /// @brief Instruction category (Gate, Noise, Measurement, or Reset)
  TraceInstructionType type;

  /// @brief Operation name (e.g., `h`, `depolarizing`, `mz`)
  std::string name;

  /// @brief Target qubit indices
  std::vector<std::size_t> targets;

  /// @brief Control qubit indices (empty for non-controlled operations). The
  /// noise of a controlled gate lists the gate's controls here and also at the
  /// end of `targets`.
  std::vector<std::size_t> controls;

  /// @brief Parameters (gate angles or noise channel parameters)
  std::vector<double> params;

  /// @brief Noise channel (populated only for Noise instructions)
  std::optional<cudaq::kraus_channel> channel;

  /// @brief True for noise added with `apply_noise` in the kernel
  bool from_apply_noise = false;

  /// @brief Default constructor
  TraceInstruction() = default;

  /// @brief Constructor with all fields
  TraceInstruction(TraceInstructionType type, std::string name,
                   std::vector<std::size_t> targets,
                   std::vector<std::size_t> controls,
                   std::vector<double> params,
                   std::optional<cudaq::kraus_channel> channel = std::nullopt,
                   bool from_apply_noise = false)
      : type(type), name(std::move(name)), targets(std::move(targets)),
        controls(std::move(controls)), params(std::move(params)),
        channel(std::move(channel)), from_apply_noise(from_apply_noise) {}
};

/// @brief Alias for the PTSBE instruction sequence.
using PTSBETrace = std::vector<TraceInstruction>;

/// @brief Number of qubits referenced in a trace (max qubit ID + 1).
/// Returns 0 for an empty trace.
std::size_t numQubits(std::span<const TraceInstruction> trace);

/// @brief Count instructions matching the given type and optional name.
std::size_t countInstructions(std::span<const TraceInstruction> trace,
                              TraceInstructionType type,
                              std::optional<std::string> name = std::nullopt);

/// @brief Container for PTSBE execution data including circuit structure,
/// trajectory specifications, and per-trajectory measurement outcomes.
///
/// The instructions represent the circuit structure (what operations were
/// applied and where noise channels exist), while trajectories represent
/// noise realizations (which Kraus operators were selected) along with
/// the measurement outcomes from executing each realization.
///
/// One execution data container may have many trajectories which reference
/// the noise locations within the instructions.
struct PTSBEExecutionData {
  /// @brief Ordered circuit operations (gates, noise channels, measurements)
  PTSBETrace instructions;

  /// @brief The sampled trajectories
  std::vector<cudaq::KrausTrajectory> trajectories;

  /// @brief Count instructions matching the given type and optional name
  std::size_t
  count_instructions(TraceInstructionType type,
                     std::optional<std::string> name = std::nullopt) const;

  /// @brief Look up a trajectory by its ID
  /// @return Reference to the trajectory if found, std::nullopt otherwise
  std::optional<std::reference_wrapper<const cudaq::KrausTrajectory>>
  get_trajectory(std::size_t trajectoryId) const;
};

} // namespace cudaq::ptsbe
