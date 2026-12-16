/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.  *
 ******************************************************************************/

#include "TrajectoryDeduplication.h"
#include "KrausSelection.h"
#include "cudaq/Support/Hash.h"
#include <cstddef>
#include <functional>
#include <unordered_map>
#include <vector>

namespace cudaq::ptsbe {

namespace {

std::size_t hashKrausSelection(const cudaq::KrausSelection &sel) {
  std::size_t h = std::hash<std::size_t>{}(sel.circuit_location);
  for (std::size_t q : sel.qubits)
    detail::hashCombine(h, std::hash<std::size_t>{}(q));
  detail::hashCombine(h, std::hash<std::string>{}(sel.op_name));
  detail::hashCombine(h, sel.kraus_operator_index);
  detail::hashCombine(h, std::hash<bool>{}(sel.is_error));
  detail::hashCombine(h, std::hash<bool>{}(sel.is_residual));
  return h;
}

struct ContentHash {
  std::size_t operator()(const cudaq::KrausTrajectory &t) const {
    std::size_t h = 0;
    for (const auto &sel : t.kraus_selections)
      detail::hashCombine(h, hashKrausSelection(sel));
    detail::hashCombine(h,
                        std::hash<std::vector<bool>>{}(t.measurement_outcomes));
    return h;
  }
};

struct ContentEqual {
  bool operator()(const cudaq::KrausTrajectory &a,
                  const cudaq::KrausTrajectory &b) const {
    return a.kraus_selections == b.kraus_selections &&
           a.measurement_outcomes == b.measurement_outcomes;
  }
};

} // namespace

std::size_t hashTrajectoryContent(const cudaq::KrausTrajectory &trajectory) {
  return ContentHash{}(trajectory);
}

std::vector<cudaq::KrausTrajectory>
deduplicateTrajectories(std::span<const cudaq::KrausTrajectory> trajectories) {
  if (trajectories.empty())
    return {};

  std::unordered_map<cudaq::KrausTrajectory, std::size_t, ContentHash,
                     ContentEqual>
      content_to_index;
  std::vector<cudaq::KrausTrajectory> result;
  result.reserve(trajectories.size());

  for (const auto &trajectory : trajectories) {
    auto it = content_to_index.find(trajectory);
    if (it != content_to_index.end()) {
      result[it->second].multiplicity += trajectory.multiplicity;
      result[it->second].weight += trajectory.weight;
      result[it->second].estimated_probability +=
          trajectory.estimated_probability;
      result[it->second].num_shots += trajectory.num_shots;
    } else {
      cudaq::KrausTrajectory rep = trajectory;
      rep.multiplicity = trajectory.multiplicity;
      rep.weight = trajectory.weight;
      content_to_index[rep] = result.size();
      result.push_back(std::move(rep));
    }
  }

  return result;
}

} // namespace cudaq::ptsbe
