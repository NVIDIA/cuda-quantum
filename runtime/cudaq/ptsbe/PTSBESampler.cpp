/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PTSBESample.h"
#include "PTSBESamplerImpl.h"
#include "TrajectoryWalker.h"
#include "common/Environment.h"
#include "common/ExecutionContext.h"
#include "cudaq/ptsbe/policy.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/simulators.h"
#include <algorithm>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>

namespace cudaq::ptsbe {

template <typename ScalarType>
std::vector<GateTask<ScalarType>>
mergeTasksWithTrajectory(std::span<const TraceInstruction> ptsbeTrace,
                         const cudaq::KrausTrajectory &trajectory,
                         bool includeIdentity) {
  std::vector<GateTask<ScalarType>> merged;
  merged.reserve(ptsbeTrace.size());
  detail::forEachTrajectoryOp(
      ptsbeTrace, trajectory,
      [&](const TraceInstruction &inst) {
        merged.push_back(detail::convertToSimulatorTask<ScalarType>(inst));
      },
      [&](const cudaq::KrausSelection &selection,
          const TraceInstruction &inst) {
        if (includeIdentity || selection.is_error)
          merged.push_back(
              detail::krausSelectionToTask<ScalarType>(selection, inst));
      });
  return merged;
}

template std::vector<GateTask<float>>
mergeTasksWithTrajectory<float>(std::span<const TraceInstruction>,
                                const cudaq::KrausTrajectory &, bool);
template std::vector<GateTask<double>>
mergeTasksWithTrajectory<double>(std::span<const TraceInstruction>,
                                 const cudaq::KrausTrajectory &, bool);

std::size_t PTSBatch::totalShots() const {
  std::size_t total = 0;
  for (const auto &traj : trajectories)
    total += traj.num_shots;
  return total;
}

} // namespace cudaq::ptsbe

namespace cudaq::ptsbe::detail {

namespace {
/// The `Interface` of `simulator`, or nullptr if it has none.
template <typename Interface>
Interface *findInterface(nvqir::CircuitSimulator &simulator) {
  return dynamic_cast<Interface *>(&simulator);
}
} // namespace

WalkerSimulator &getWalkerSimulator(nvqir::CircuitSimulator &simulator) {
  if (auto *walker = findInterface<WalkerSimulator>(simulator))
    return *walker;
  throw std::runtime_error(
      "PTSBE does not support mid-circuit measurement, reset or general noise "
      "on the '" +
      simulator.name() + "' simulator.");
}

WalkerSnapshots *getWalkerSnapshots(nvqir::CircuitSimulator &simulator) {
  return findInterface<WalkerSnapshots>(simulator);
}

std::vector<std::size_t>
splitQubitBatches(std::size_t numQubits,
                  const std::vector<std::size_t> &batchSizes,
                  std::optional<std::size_t> lastBatchSize) {
  if (batchSizes.empty() ||
      std::ranges::find(batchSizes, 0u) != batchSizes.end() ||
      lastBatchSize == 0u)
    throw std::invalid_argument(
        "Invalid qubit batch size, must be a positive integer.");
  const std::size_t last =
      lastBatchSize ? std::min(*lastBatchSize, numQubits) : 0;
  std::vector<std::size_t> sizes;
  for (std::size_t remaining = numQubits - last; remaining > 0;) {
    const std::size_t size = std::min(
        batchSizes[std::min(sizes.size(), batchSizes.size() - 1)], remaining);
    sizes.push_back(size);
    remaining -= size;
  }
  if (last > 0)
    sizes.push_back(last);
  return sizes;
}

template <typename ScalarType>
GateTask<ScalarType> convertToSimulatorTask(const TraceInstruction &inst) {
  std::vector<ScalarType> typedParams;
  typedParams.reserve(inst.params.size());
  for (auto p : inst.params)
    typedParams.push_back(static_cast<ScalarType>(p));

  auto gateName = nvqir::getGateNameFromString(inst.name);
  auto matrix = nvqir::getGateByName<ScalarType>(gateName, typedParams);

  return GateTask<ScalarType>(inst.name, matrix, inst.controls, inst.targets,
                              typedParams);
}

template <typename ScalarType>
std::vector<GateTask<ScalarType>>
convertTrace(std::span<const TraceInstruction> ptsbeTrace) {
  std::vector<GateTask<ScalarType>> tasks;
  tasks.reserve(ptsbeTrace.size());
  for (const auto &inst : ptsbeTrace) {
    if (inst.type != TraceInstructionType::Gate)
      continue;
    tasks.push_back(convertToSimulatorTask<ScalarType>(inst));
  }
  return tasks;
}

template <typename ScalarType>
GateTask<ScalarType> krausSelectionToTask(const cudaq::KrausSelection &sel,
                                          const TraceInstruction &noiseInst) {
  if (noiseInst.type != TraceInstructionType::Noise || !noiseInst.channel)
    throw std::runtime_error(
        "krausSelectionToTask: expected Noise instruction with a channel at "
        "circuit_location " +
        std::to_string(sel.circuit_location));
  const auto &channel = noiseInst.channel.value();
  auto k = sel.kraus_operator_index;
  const auto &unitaryDouble = channel.unitary_ops.at(k);
  std::vector<std::complex<ScalarType>> matrix;
  matrix.reserve(unitaryDouble.size());
  for (const auto &elem : unitaryDouble)
    matrix.emplace_back(static_cast<ScalarType>(elem.real()),
                        static_cast<ScalarType>(elem.imag()));
  std::string opName;
  if (k < channel.op_names.size())
    opName = channel.op_names[k];
  else
    opName = channel.get_type_name() + "[" + std::to_string(k) + "]";
  return GateTask<ScalarType>(opName, matrix, {}, sel.qubits, {});
}

template GateTask<float>
convertToSimulatorTask<float>(const TraceInstruction &);
template GateTask<double>
convertToSimulatorTask<double>(const TraceInstruction &);

template std::vector<GateTask<float>>
    convertTrace<float>(std::span<const TraceInstruction>);
template std::vector<GateTask<double>>
    convertTrace<double>(std::span<const TraceInstruction>);

template GateTask<float>
krausSelectionToTask<float>(const cudaq::KrausSelection &,
                            const TraceInstruction &);
template GateTask<double>
krausSelectionToTask<double>(const cudaq::KrausSelection &,
                             const TraceInstruction &);

cudaq::sample_result
aggregateResults(const std::vector<cudaq::sample_result> &results) {
  if (results.empty())
    return cudaq::sample_result{};

  cudaq::CountsDictionary aggregatedCounts;
  std::vector<std::string> aggregatedSeqData;
  for (const auto &res : results) {
    if (res.get_total_shots() == 0)
      continue;

    for (const auto &[bitstring, count] : res.to_map())
      aggregatedCounts[bitstring] += count;

    auto seq = res.sequential_data();
    if (!seq.empty())
      aggregatedSeqData.insert(aggregatedSeqData.end(),
                               std::make_move_iterator(seq.begin()),
                               std::make_move_iterator(seq.end()));
  }
  cudaq::ExecutionResult er{aggregatedCounts};
  er.sequentialData = std::move(aggregatedSeqData);
  return cudaq::sample_result{std::move(er)};
}

template <typename ScalarType>
std::vector<cudaq::sample_result>
samplePTSBEGeneric(nvqir::CircuitSimulatorBase<ScalarType> &simulator,
                   const PTSBatch &batch) {
  ScopedTraceWithContext("ptsbe::samplePTSBEGeneric",
                         batch.trajectories.size());
  if (!cudaq::getExecutionContext())
    throw std::runtime_error(
        "samplePTSBEGeneric requires ExecutionContext to be set. "
        "Use cudaq::detail::setExecutionContext() before invoking.");

  if (batch.trajectories.empty())
    return {};

  std::size_t totalShots = batch.totalShots();
  if (totalShots == 0)
    return {};

  if (batch.measureQubits.empty())
    return {};

  std::vector<cudaq::sample_result> results;
  results.reserve(batch.trajectories.size());

  const std::size_t numTrajectories = batch.trajectories.size();
  // Log progress at ~10% intervals (at least every 100 trajectories)
  const std::size_t progressInterval = std::max<std::size_t>(
      1, std::min<std::size_t>(numTrajectories / 10, 100));

  for (std::size_t ti = 0; ti < numTrajectories; ++ti) {
    const auto &traj = batch.trajectories[ti];
    if (traj.num_shots == 0) {
      results.push_back(cudaq::sample_result{
          cudaq::ExecutionResult{cudaq::CountsDictionary{}}});
      continue;
    }

    simulator.setToZeroState();

    auto mergedTasks =
        cudaq::ptsbe::mergeTasksWithTrajectory<ScalarType>(batch.trace, traj);

    for (const auto &task : mergedTasks)
      simulator.applyGate(task);
    simulator.flushGateQueue();

    auto execResult =
        simulator.sample(batch.measureQubits, static_cast<int>(traj.num_shots),
                         batch.includeSequentialData);

    cudaq::ExecutionResult er{execResult.counts};
    if (batch.includeSequentialData)
      er.sequentialData = std::move(execResult.sequentialData);
    results.push_back(cudaq::sample_result{std::move(er)});

    if ((ti + 1) % progressInterval == 0)
      cudaq::info("[ptsbe] Trajectory progress: {}/{} ({} shots)", ti + 1,
                  numTrajectories, traj.num_shots);
  }

  return results;
}

// Explicit instantiations for samplePTSBEGeneric
template std::vector<cudaq::sample_result>
samplePTSBEGeneric(nvqir::CircuitSimulatorBase<float> &, const PTSBatch &);
template std::vector<cudaq::sample_result>
samplePTSBEGeneric(nvqir::CircuitSimulatorBase<double> &, const PTSBatch &);

namespace {

/// @brief Helper template for simulator dispatch
template <typename SimulatorType>
std::vector<cudaq::sample_result> dispatchPTSBE(SimulatorType &sim,
                                                const PTSBatch &batch) {

  // Check env var to force the generic (per-trajectory sampler) path,
  // bypassing the batched batchMeasure path which has a per-shot GPU loop.
  const bool forceGeneric =
      cudaq::getEnvBool("CUDAQ_PTSBE_FORCE_GENERIC", false);

  auto *batchSim = dynamic_cast<BatchSimulator *>(&sim);
  if (!batch.qubitBatchOptions.proportional &&
      (forceGeneric || !batchSim || !batchSim->supportsNonProportionalPTSBE()))
    throw std::runtime_error(
        "Non-proportional PTSBE sampling is not supported on this target.");

  if (!forceGeneric) {
    if (batchSim) {
      cudaq::info(
          "[ptsbe] Dispatching to BatchSimulator custom implementation");
      return batchSim->sampleWithPTSBE(batch);
    }
  } else {
    cudaq::info("[ptsbe] BatchSimulator dispatch overridden by "
                "CUDAQ_PTSBE_FORCE_GENERIC=1");
  }

  cudaq::info("[ptsbe] Dispatching to generic per-trajectory sampler");
  return samplePTSBEGeneric(sim, batch);
}

} // namespace

bool needsTrajectoryWalker(std::span<const TraceInstruction> trace) {
  for (const auto &inst : trace) {
    if (inst.type == TraceInstructionType::Reset)
      return true;
    if (inst.type == TraceInstructionType::Noise && inst.channel &&
        !inst.channel->empty() && !inst.channel->is_unitary_mixture())
      return true;
  }
  return !findMidCircuitMeasurements(trace).empty();
}

std::vector<cudaq::sample_result> samplePTSBE(const PTSBatch &batch) {
  if (needsTrajectoryWalker(batch.trace))
    return samplePTSBEWithWalker(batch);

  auto *baseSim = nvqir::getCircuitSimulatorInternal();

  baseSim->allocateQubits(numQubits(batch.trace));

  if (baseSim->isSinglePrecision()) {
    auto *sim = dynamic_cast<nvqir::CircuitSimulatorBase<float> *>(baseSim);
    if (!sim)
      throw std::runtime_error(
          "Failed to cast simulator to CircuitSimulatorBase<float>");
    return dispatchPTSBE(*sim, batch);
  } else {
    auto *sim = dynamic_cast<nvqir::CircuitSimulatorBase<double> *>(baseSim);
    if (!sim)
      throw std::runtime_error(
          "Failed to cast simulator to CircuitSimulatorBase<double>");
    return dispatchPTSBE(*sim, batch);
  }
}

ptsbe::sample_result finalizePTSBE(const cudaq::ptsbe::sample_policy &policy) {
  auto *ctx = cudaq::getExecutionContext();
  if (!ctx ||
      (ctx->name != "tracer" && ctx->name != cudaq::ptsbe::sample_policy::name))
    throw std::runtime_error(
        "PTSBE finalize invoked without an active PTSBE or tracer execution "
        "context. PTSBE cannot be finalized by name-only dispatch.");
  return ptsbe::sample_result{};
}

} // namespace cudaq::ptsbe::detail
