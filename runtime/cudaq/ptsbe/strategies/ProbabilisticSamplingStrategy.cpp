/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "ProbabilisticSamplingStrategy.h"
#include <map>
#include <stdexcept>
#include <string>

static constexpr std::size_t ATTEMPT_MULTIPLIER = 10;

cudaq::ptsbe::ProbabilisticSamplingStrategy::~ProbabilisticSamplingStrategy() =
    default;

std::vector<cudaq::KrausTrajectory>
cudaq::ptsbe::ProbabilisticSamplingStrategy::generateTrajectories(
    std::span<const cudaq::ptsbe::detail::NoisePoint> noise_points,
    std::size_t max_trajectories) const {

  std::vector<cudaq::KrausTrajectory> results;

  if (noise_points.empty() || max_trajectories == 0)
    return results;

  std::size_t total_possible = detail::computeTotalTrajectories(noise_points);
  results.reserve(std::min(max_trajectories, total_possible));

  std::map<std::vector<std::size_t>, std::size_t> pattern_to_index;
  std::size_t trajectory_id = 0;

  std::vector<std::discrete_distribution<std::size_t>> distributions;
  distributions.reserve(noise_points.size());
  for (const auto &np : noise_points) {
    // The residual token, when present, is the last entry.
    std::vector<double> weights = np.tokenProbabilities();
    if (weights.size() != np.channel.size())
      throw std::invalid_argument(
          "Probabilistic sampling strategy: the noise channel after '" +
          np.op_name + "' at circuit location " +
          std::to_string(np.circuit_location) +
          " is not a unitary mixture and has no lower-bound probabilities.");
    if (np.hasResidual())
      weights.push_back(np.residual_probability);
    distributions.emplace_back(weights.begin(), weights.end());
  }

  // MC draw budget. Either user-specified or auto-calculated.
  // The loop stops once max_trajectories unique patterns are found,
  // so this is a ceiling on draws.
  constexpr std::size_t MAX_BUDGET_CAP = 500000;
  std::size_t budget;
  if (max_trajectory_samples_.has_value()) {
    budget = max_trajectory_samples_.value();
  } else {
    std::size_t target = std::min(max_trajectories, total_possible);
    budget = std::min(target * ATTEMPT_MULTIPLIER, MAX_BUDGET_CAP);
    budget = std::max(max_trajectories, budget);
  }

  std::vector<std::size_t> pattern(noise_points.size());

  for (std::size_t sample = 0; sample < budget; ++sample) {
    double probability = 1.0;
    for (std::size_t i = 0; i < noise_points.size(); ++i) {
      std::size_t idx = distributions[i](rng_);
      pattern[i] = idx;
      const auto &tokens = noise_points[i].tokenProbabilities();
      const bool residual =
          noise_points[i].hasResidual() && idx == tokens.size();
      probability *=
          residual ? noise_points[i].residual_probability : tokens[idx];
    }

    auto it = pattern_to_index.find(pattern);
    if (it != pattern_to_index.end()) {
      results[it->second].multiplicity++;
    } else {
      std::vector<KrausSelection> selections;
      selections.reserve(noise_points.size());
      for (std::size_t i = 0; i < noise_points.size(); ++i) {
        const auto &np = noise_points[i];
        if (np.hasResidual() && pattern[i] == np.tokenProbabilities().size()) {
          KrausSelection residual{np.circuit_location, np.qubits, np.op_name, 0,
                                  true};
          residual.is_residual = true;
          selections.push_back(std::move(residual));
          continue;
        }
        bool error = !np.channel.is_identity_op(pattern[i]);
        selections.push_back(KrausSelection{np.circuit_location, np.qubits,
                                            np.op_name, pattern[i], error});
      }

      pattern_to_index.emplace(pattern, results.size());
      results.push_back(KrausTrajectory::builder()
                            .setId(trajectory_id++)
                            .setSelections(std::move(selections))
                            .setProbability(probability)
                            .build());
      if (results.size() >= max_trajectories)
        break;
    }
  }

  for (auto &traj : results)
    traj.weight = static_cast<double>(traj.multiplicity);

  return results;
}
