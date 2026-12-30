/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "ExhaustiveSamplingStrategy.h"
#include <algorithm>

std::vector<cudaq::KrausTrajectory>
cudaq::ptsbe::detail::enumerateLexicographic(
    std::span<const cudaq::ptsbe::detail::NoisePoint> noise_points,
    std::size_t limit,
    std::span<const std::vector<std::size_t>> index_mapping) {
  std::vector<cudaq::KrausTrajectory> results;
  if (noise_points.empty())
    return results;

  const bool has_mapping = !index_mapping.empty();

  // An operator with zero probability cannot occur, so it is left out.
  std::vector<std::vector<std::size_t>> allowed(noise_points.size());
  std::size_t total = 1;
  for (std::size_t i = 0; i < noise_points.size(); ++i) {
    const auto &channel = noise_points[i].channel;
    for (std::size_t pos = 0; pos < channel.size(); ++pos) {
      const std::size_t op_idx = has_mapping ? index_mapping[i][pos] : pos;
      if (channel.probabilities[op_idx] > 0.0)
        allowed[i].push_back(op_idx);
    }
    if (allowed[i].empty())
      return results;
    // Number of trajectories left, capped at the limit.
    total =
        total > limit / allowed[i].size() ? limit : total * allowed[i].size();
  }
  limit = std::min(limit, total);

  results.reserve(limit);
  std::vector<std::size_t> indices(noise_points.size(), 0);

  for (std::size_t trajectory_id = 0; trajectory_id < limit; ++trajectory_id) {
    std::vector<KrausSelection> selections;
    selections.reserve(noise_points.size());
    double probability = 1.0;

    for (std::size_t i = 0; i < noise_points.size(); ++i) {
      const auto &np = noise_points[i];
      std::size_t op_idx = allowed[i][indices[i]];

      bool error = !np.channel.is_identity_op(op_idx);
      selections.push_back(KrausSelection{np.circuit_location, np.qubits,
                                          np.op_name, op_idx, error});
      probability *= np.channel.probabilities[op_idx];
    }

    results.push_back(KrausTrajectory::builder()
                          .setId(trajectory_id)
                          .setSelections(std::move(selections))
                          .setProbability(probability)
                          .build());

    for (std::size_t i = 0; i < indices.size(); ++i) {
      indices[i]++;
      if (indices[i] < allowed[i].size())
        break;
      indices[i] = 0;
    }
  }

  return results;
}

cudaq::ptsbe::ExhaustiveSamplingStrategy::~ExhaustiveSamplingStrategy() =
    default;

std::vector<cudaq::KrausTrajectory>
cudaq::ptsbe::ExhaustiveSamplingStrategy::generateTrajectories(
    std::span<const cudaq::ptsbe::detail::NoisePoint> noise_points,
    std::size_t max_trajectories) const {
  detail::requireUnitaryMixture(noise_points, name());
  std::size_t total = detail::computeTotalTrajectories(noise_points);
  return detail::enumerateLexicographic(noise_points,
                                        std::min(total, max_trajectories), {});
}
