/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/QuditInfo.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cudaq {

/// @brief Instruction kind in the trace. Default is Gate for backwards
/// compatibility.
enum class TraceInstructionType {
  Gate,
  Noise,
  Measurement,
  Reset,
};

/// @brief A trace is a circuit representation of the executed computation, as
/// seen by the execution manager. (Here, a circuit is represented as a list
/// of instructions on qudits). Since the execution manager cannot "see" control
/// flow, the trace of a kernel with control flow represents a single execution
/// path, and thus two calls to the same kernel might produce traces.
///
/// Instructions are typed (Gate, Noise, Measurement or Reset). Noise
/// instructions represent apply_noise; the channel is resolved via
/// noise_model::get_channel(noise_channel_key, `params`).
class Trace {
public:
  struct Instruction {
    TraceInstructionType type = TraceInstructionType::Gate;
    std::string name;
    std::vector<double> params;
    std::vector<QuditInfo> controls;
    std::vector<QuditInfo> targets;
    /// Required states in control order: 0 selects |0> and 1 selects |1>.
    /// Empty means the gate acts only when every control qubit is |1>.
    std::vector<std::int32_t> controlValues;
    std::optional<std::intptr_t> noise_channel_key;
    std::optional<std::string> register_name;

    Instruction(std::string_view name, std::vector<double> params,
                std::vector<QuditInfo> controls, std::vector<QuditInfo> targets,
                std::optional<std::intptr_t> noise_key = std::nullopt,
                TraceInstructionType type = TraceInstructionType::Gate,
                std::optional<std::string> register_name = std::nullopt,
                const std::vector<std::int32_t> &control_values = {})
        : type(type), name(name), params(params), controls(controls),
          targets(targets), controlValues(control_values),
          noise_channel_key(noise_key),
          register_name(std::move(register_name)) {}
  };

  void appendInstruction(std::string_view name, std::vector<double> params,
                         std::vector<QuditInfo> controls,
                         std::vector<QuditInfo> targets,
                         const std::vector<std::int32_t> &controlValues = {});

  /// @brief Append a noise instruction (for PTSBE trace capture).
  /// @param channel_name The noise channel type name (e.g.
  ///        "depolarization_channel"). Stored as the instruction name.
  void appendNoiseInstruction(std::intptr_t noise_channel_key,
                              std::string_view channel_name,
                              std::vector<double> params,
                              std::vector<QuditInfo> controls,
                              std::vector<QuditInfo> targets);

  /// @brief Append a measurement instruction to the trace.
  void
  appendMeasurement(std::string_view name, std::vector<QuditInfo> targets,
                    std::optional<std::string> register_name = std::nullopt);

  /// @brief Append a reset of one qudit to the trace.
  void appendReset(const QuditInfo &target);

  auto getNumQudits() const { return numQudits; }

  /// @brief Record an allocated qudit, which no instruction may use.
  void recordAllocation(std::size_t id) {
    numAllocatedQudits = std::max(numAllocatedQudits, id + 1);
  }

  /// @brief Record that qudits were allocated from an initial state.
  void recordInitialState() { initialState = true; }

  /// @brief Whether any qudit was allocated from an initial state.
  bool hasInitialState() const { return initialState; }

  /// @brief Number of qudits, counting allocated ones no instruction uses.
  auto getNumAllocatedQudits() const {
    return std::max(numQudits, numAllocatedQudits);
  }

  auto getNumInstructions() const { return instructions.size(); }

  auto begin() const { return instructions.begin(); }

  auto end() const { return instructions.end(); }

private:
  std::size_t numQudits = 0;
  std::size_t numAllocatedQudits = 0;
  bool initialState = false;
  std::vector<Instruction> instructions;
};

} // namespace cudaq
