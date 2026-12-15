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
#include <cassert>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudaq::ptsbe::detail {

/// @brief Noise point information extracted from circuit analysis
///
/// Represents a single location in the circuit where noise can be applied.
/// Stores the validated kraus_channel along with its sampling probabilities
/// and any residual measurement operators.
struct NoisePoint {
  /// @brief Index into a noise location in the PTSBE instruction sequence.
  /// Valid for both gate and measurement noise.
  std::size_t circuit_location;

  /// @brief Qubits affected by this noise
  std::vector<std::size_t> qubits;

  /// @brief Gate operation name ("h", `"cx"`)
  std::string op_name;

  /// @brief Validated noise channel containing the selected Kraus operators
  cudaq::kraus_channel channel;

  /// @brief Lower-bound probability of each Kraus operator. Used only when the
  /// channel is not a unitary mixture.
  /// Each entry is the squared smallest singular value of its Kraus operator,
  /// renormalized if a negligible residual was dropped.
  std::vector<double> lower_bound_probabilities;

  /// @brief Probability of the residual token (0 for a unitary mixture).
  double residual_probability = 0.0;

  /// @brief Residual measurement operators in Kraus operator order
  /// On the residual branch, the expectation value of operator i gives the
  /// probability of outcome i. Null when residual_probability is zero.
  std::shared_ptr<const std::vector<cudaq::kraus_op>> residual_operators;

  /// @brief Probabilities the strategies draw from, one per Kraus operator.
  const std::vector<double> &tokenProbabilities() const {
    return channel.is_unitary_mixture() ? channel.probabilities
                                        : lower_bound_probabilities;
  }

  /// @brief Whether this location also has a residual token.
  bool hasResidual() const {
    assert(!channel.is_unitary_mixture() || residual_probability == 0.0);
    return !channel.is_unitary_mixture() && residual_probability > 0.0;
  }
};

/// @brief Compute total trajectory space with overflow protection
///
/// Calculates the `combinatoric` product of operator counts across all noise
/// points. For N noise points with k_i operators each: total = k_1 × k_2 × ...
/// × k_N. A residual token counts as one more operator.
///
/// @param noise_points Noise information from circuit analysis
/// @return Total number of unique trajectories, capped at 2^40 (~1 trillion
/// cap) to prevent overflow
inline std::size_t
computeTotalTrajectories(std::span<const NoisePoint> noise_points) {
  constexpr std::size_t MAX_SAFE = std::size_t(1) << 40;
  std::size_t total = 1;

  for (const auto &np : noise_points) {
    std::size_t count = np.channel.size() + (np.hasResidual() ? 1 : 0);
    if (count == 0)
      continue;
    if (total > MAX_SAFE / count)
      return MAX_SAFE;
    total *= count;
  }

  return total;
}

/// @brief Throw if any noise point is not a unitary mixture. For strategies
/// that only support unitary mixture channels.
inline void requireUnitaryMixture(std::span<const NoisePoint> noise_points,
                                  const char *strategy_name) {
  for (const auto &np : noise_points)
    if (!np.channel.empty() && !np.channel.is_unitary_mixture())
      throw std::invalid_argument(
          std::string(strategy_name) +
          " sampling strategy does not support the noise channel after '" +
          np.op_name + "' at circuit location " +
          std::to_string(np.circuit_location) +
          ": it is not a unitary mixture. Use the Probabilistic strategy.");
}

} // namespace cudaq::ptsbe::detail

namespace cudaq::ptsbe {

/// @brief Base class for trajectory sampling strategies
/// The sampling strategy receives processed noise information from the engine
/// and returns a list of unique trajectories to execute.
class PTSSamplingStrategy {
public:
  /// @brief Virtual destructor for polymorphic behavior
  virtual ~PTSSamplingStrategy() = default;

  /// @brief Generate unique trajectories from the noise space
  /// @param noise_points Processed noise information from circuit analysis
  /// @param max_trajectories Maximum number of unique trajectories to generate
  /// @return Vector of unique generated trajectories
  [[nodiscard]] virtual std::vector<cudaq::KrausTrajectory>
  generateTrajectories(std::span<const detail::NoisePoint> noise_points,
                       std::size_t max_trajectories) const = 0;

  /// @brief Get a name for this strategy
  /// @return Strategy name (e.g., "Probabilistic", "Exhaustive")
  [[nodiscard]] virtual const char *name() const = 0;

  /// @brief Clone this strategy
  /// @return Unique pointer to a copy of this strategy
  [[nodiscard]] virtual std::unique_ptr<PTSSamplingStrategy> clone() const = 0;

protected:
  /// @brief Protected default constructor
  PTSSamplingStrategy() = default;

  /// @brief Protected copy constructor
  PTSSamplingStrategy(const PTSSamplingStrategy &) = default;

  /// @brief Protected move constructor
  PTSSamplingStrategy(PTSSamplingStrategy &&) = default;

  /// @brief Protected copy assignment
  PTSSamplingStrategy &operator=(const PTSSamplingStrategy &) = default;

  /// @brief Protected move assignment
  PTSSamplingStrategy &operator=(PTSSamplingStrategy &&) = default;
};

} // namespace cudaq::ptsbe
