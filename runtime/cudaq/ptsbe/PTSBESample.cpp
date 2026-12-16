/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PTSBESample.h"
#include "NoiseExtractor.h"
#include "ShotAllocationStrategy.h"
#include "strategies/ProbabilisticSamplingStrategy.h"
#include "cudaq/algorithms/sample.h"
#include "cudaq/runtime/logger/logger.h"
#include "cudaq/simulators.h"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace cudaq::ptsbe::detail {

/// Kernel name without the Python id suffix.
static std::string displayName(const std::string &kernelName) {
  return kernelName.substr(0, kernelName.find(".."));
}

void validatePTSBEKernel(const std::string &kernelName,
                         const ExecutionContext &ctx) {
  if (cudaq::detail::hasConditionalFeedback(kernelName, &ctx)) {
    throw std::runtime_error(
        "PTSBE does not support operations that depend on a measurement "
        "result. Kernel '" +
        displayName(kernelName) +
        "' contains conditional logic based on measurement outcomes. "
        "The gate sequence must be deterministic for pre-trajectory sampling.");
  }
}

void validatePTSBETrace(const std::string &kernelName,
                        std::span<const TraceInstruction> trace,
                        bool explicitMeasurements) {
  // TODO remove once the walker supports reset and mid-circuit measurement.
  for (const auto &inst : trace)
    if (inst.type == TraceInstructionType::Reset)
      throw std::runtime_error("PTSBE does not support `reset` yet. Kernel '" +
                               displayName(kernelName) + "' resets qubit " +
                               std::to_string(inst.targets.front()) + ".");

  const auto midCircuit = findMidCircuitMeasurements(trace);
  if (midCircuit.empty())
    return;
  const auto qubit = std::to_string(trace[midCircuit.front()].targets.front());
  if (!explicitMeasurements)
    throw std::runtime_error(
        "PTSBE needs the `explicit_measurements` option for a kernel with "
        "mid-circuit measurements. Kernel '" +
        displayName(kernelName) + "' measures qubit " + qubit +
        " and then uses it again.");
  throw std::runtime_error(
      "PTSBE does not support mid-circuit measurements yet. Kernel '" +
      displayName(kernelName) + "' measures qubit " + qubit +
      " and then uses it again. Use `cudaq::run` (`cudaq.run` in Python) "
      "for this kernel.");
}

void validatePTSBEExplicitMeasurements(const Trace &kernelTrace) {
  for (const auto &inst : kernelTrace)
    if (inst.type == cudaq::TraceInstructionType::Measurement)
      return;
  throw std::runtime_error(
      "The sampling option `explicit_measurements` is not supported on a "
      "kernel without any measurement operation.");
}

// TODO remove both once `sample_async` supports these.
void validatePTSBEAsyncTrace(const std::string &kernelName,
                             std::span<const TraceInstruction> trace) {
  for (const auto &inst : trace)
    if (inst.type == TraceInstructionType::Reset)
      throw std::runtime_error(
          "PTSBE `sample_async` does not support `reset`. Kernel '" +
          displayName(kernelName) + "' resets qubit " +
          std::to_string(inst.targets.front()) + ".");

  const auto midCircuit = findMidCircuitMeasurements(trace);
  if (!midCircuit.empty())
    throw std::runtime_error(
        "PTSBE `sample_async` does not support mid-circuit measurements. "
        "Kernel '" +
        displayName(kernelName) + "' measures qubit " +
        std::to_string(trace[midCircuit.front()].targets.front()) +
        " and then uses it again.");
}

void validatePTSBEAsyncNoise(const std::string &kernelName,
                             std::span<const TraceInstruction> trace) {
  for (std::size_t i = 0; i < trace.size(); ++i)
    if (trace[i].type == TraceInstructionType::Noise && trace[i].channel &&
        !trace[i].channel->is_unitary_mixture())
      throw std::runtime_error(
          "PTSBE `sample_async` does not support noise channels that are not "
          "unitary mixtures. Kernel '" +
          displayName(kernelName) + "' has channel '" + trace[i].name +
          "' at trace index " + std::to_string(i) + ".");
}

void validateNamedRegisters(const std::string &kernelName,
                            const ExecutionContext &ctx) {
  for (const auto &inst : ctx.kernelTrace)
    if (inst.type == cudaq::TraceInstructionType::Measurement &&
        inst.register_name && *inst.register_name != "__global__")
      throw std::runtime_error(
          "PTSBE does not support named measurement results. Kernel '" +
          displayName(kernelName) + "' stores a measurement in '" +
          *inst.register_name +
          "'. PTSBE returns a single global register. Use `cudaq::run` "
          "(`cudaq.run` in Python) to get individual measurement results.");
}

void validatePTSBEPreconditions(quantum_platform &platform,
                                std::optional<std::size_t> qpu_id) {
  if (qpu_id && platform.is_remote(*qpu_id))
    throw std::runtime_error(
        "PTSBE does not support remote execution. Use a local simulator.");

  if (!platform.is_simulator())
    throw std::runtime_error("PTSBE is only supported on simulators.");

  // noise_model is optional: noise can come from the model (gate-based) and/or
  // from cudaq.apply_noise() in the kernel.
}

std::vector<std::size_t>
extractMeasureQubits(std::span<const TraceInstruction> trace,
                     bool explicitMeasurements) {
  std::vector<std::size_t> qubits;
  for (const auto &inst : trace) {
    if (inst.type != TraceInstructionType::Measurement)
      continue;
    for (auto id : inst.targets) {
      if (explicitMeasurements ||
          std::find(qubits.begin(), qubits.end(), id) == qubits.end())
        qubits.push_back(id);
    }
  }
  // As in `cudaq::sample`: by qubit index unless the measurements are explicit.
  if (!explicitMeasurements)
    std::ranges::sort(qubits);
  return qubits;
}

std::vector<std::size_t>
findMidCircuitMeasurements(std::span<const TraceInstruction> trace) {
  // Walk backwards, tracking qubits used later.
  std::unordered_set<std::size_t> usedLater;
  std::vector<std::size_t> midCircuit;
  for (std::size_t i = trace.size(); i-- > 0;) {
    const auto &inst = trace[i];
    switch (inst.type) {
    case TraceInstructionType::Noise:
      break;
    case TraceInstructionType::Measurement:
      if (std::ranges::any_of(inst.targets,
                              [&](auto q) { return usedLater.contains(q); }))
        midCircuit.push_back(i);
      usedLater.insert(inst.targets.begin(), inst.targets.end());
      break;
    case TraceInstructionType::Gate:
    case TraceInstructionType::Reset:
      usedLater.insert(inst.targets.begin(), inst.targets.end());
      usedLater.insert(inst.controls.begin(), inst.controls.end());
      break;
    }
  }
  std::ranges::reverse(midCircuit);
  return midCircuit;
}

void cleanupTracerQubits(const Trace &kernelTrace) {
  auto numQubits = kernelTrace.getNumQudits();
  if (numQubits == 0)
    return;
  std::vector<std::size_t> qubitIds(numQubits);
  std::iota(qubitIds.begin(), qubitIds.end(), 0);
  cudaq::get_simulator()->deallocateQubits(qubitIds);
}

static std::vector<std::size_t>
extractQubitIds(const std::vector<cudaq::QuditInfo> &qudits) {
  std::vector<std::size_t> ids;
  ids.reserve(qudits.size());
  for (const auto &q : qudits)
    ids.push_back(q.id);
  return ids;
}

static void convertTraceInstruction(const cudaq::Trace::Instruction &inst,
                                    const cudaq::noise_model &noise_model,
                                    std::vector<TraceInstruction> &result) {
  auto targets = extractQubitIds(inst.targets);
  auto controls = extractQubitIds(inst.controls);

  if (inst.type == cudaq::TraceInstructionType::Noise) {
    std::intptr_t key = inst.noise_channel_key.value();
    cudaq::kraus_channel channel = noise_model.get_channel(key, inst.params);
    if (!channel.empty()) {
      if (!channel.is_unitary_mixture())
        channel.generateUnitaryParameters();
      result.push_back({TraceInstructionType::Noise, inst.name, targets,
                        controls, inst.params, std::move(channel)});
    }
    return;
  }

  if (inst.type == cudaq::TraceInstructionType::Gate) {
    // Note: PTSBE instructions have no required control values, so expand open
    // controls here. Synthetic X gates have no modeled noise.
    for (std::size_t i = 0; i < inst.controlValues.size(); ++i)
      if (inst.controlValues[i] == 0)
        result.push_back(
            {TraceInstructionType::Gate, "x", {controls[i]}, {}, {}});

    auto channels =
        noise_model.get_channels(inst.name, targets, controls, inst.params);
    result.push_back({TraceInstructionType::Gate, inst.name, targets, controls,
                      inst.params});

    // Restore controls before adding the logical gate's noise, which may act on
    // control qubits as well as targets.
    for (std::size_t i = inst.controlValues.size(); i > 0; --i)
      if (inst.controlValues[i - 1] == 0)
        result.push_back(
            {TraceInstructionType::Gate, "x", {controls[i - 1]}, {}, {}});

    std::vector<std::size_t> noiseQubits = targets;
    noiseQubits.insert(noiseQubits.end(), controls.begin(), controls.end());
    for (auto &channel : channels) {
      if (channel.empty())
        continue;
      if (!channel.is_unitary_mixture())
        channel.generateUnitaryParameters();
      auto parameters = channel.parameters;
      result.push_back({TraceInstructionType::Noise,
                        channel.get_type_name(),
                        noiseQubits,
                        {},
                        std::move(parameters),
                        std::move(channel)});
    }
    return;
  }

  if (inst.type == cudaq::TraceInstructionType::Measurement) {
    auto channels = noise_model.get_channels("mz", targets, {}, {});
    result.push_back({TraceInstructionType::Measurement,
                      inst.name,
                      targets,
                      {},
                      inst.params});

    for (auto &channel : channels) {
      if (channel.empty())
        continue;
      if (!channel.is_unitary_mixture())
        channel.generateUnitaryParameters();
      auto parameters = channel.parameters;
      result.push_back({TraceInstructionType::Noise,
                        channel.get_type_name(),
                        targets,
                        {},
                        std::move(parameters),
                        std::move(channel)});
    }
    return;
  }

  if (inst.type == cudaq::TraceInstructionType::Reset) {
    // No simulator applies a noise channel on reset, so none is looked up.
    result.push_back({TraceInstructionType::Reset, inst.name, targets, {}, {}});
    return;
  }
}

PTSBETrace buildPTSBETrace(const cudaq::Trace &trace,
                           const cudaq::noise_model &noise_model) {
  PTSBETrace result;
  bool hasMeasurement = false;
  // Number of `mz` noise entries after each Measurement entry, by index.
  std::unordered_map<std::size_t, std::size_t> mzNoiseCount;
  for (const auto &inst : trace) {
    const auto start = result.size();
    convertTraceInstruction(inst, noise_model, result);
    if (inst.type == cudaq::TraceInstructionType::Measurement) {
      hasMeasurement = true;
      mzNoiseCount[start] = result.size() - start - 1;
    }
  }

  // Move the `mz` noise of a mid-circuit measurement before it.
  for (auto i : findMidCircuitMeasurements(result)) {
    auto first = result.begin() + i;
    std::rotate(first, first + 1, first + 1 + mzNoiseCount[i]);
  }

  // Match standard cudaq::sample() behavior: when the kernel omits explicit
  // mz() calls, measure all allocated qubits. Generate one Measurement + Noise
  // pair per qubit so that per-qubit noise channels (registered via
  // add_channel("mz", {q}, ...)) are matched correctly.
  auto n = trace.getNumQudits();
  if (!hasMeasurement && n > 0) {
    for (std::size_t q = 0; q < n; ++q) {
      result.push_back({TraceInstructionType::Measurement, "mz", {q}, {}, {}});

      auto channels = noise_model.get_channels("mz", {q}, {}, {});
      for (auto &channel : channels) {
        if (channel.empty())
          continue;
        if (!channel.is_unitary_mixture())
          channel.generateUnitaryParameters();
        result.push_back({TraceInstructionType::Noise,
                          channel.get_type_name(),
                          {q},
                          {},
                          {},
                          std::move(channel)});
      }
    }
  }

  return result;
}

void populateExecutionDataTrajectories(
    PTSBEExecutionData &executionData,
    std::vector<cudaq::KrausTrajectory> trajectories,
    std::vector<cudaq::sample_result> perTrajectoryResults,
    std::vector<std::unordered_map<std::string, double>> probabilities) {
  // Populate measurement_counts from parallel-indexed perTrajectoryResults,
  // keeping only trajectories that received at least one shot. Zero-shot
  // trajectories were discovered by MC sampling but never simulated.
  for (std::size_t i = 0;
       i < trajectories.size() && i < perTrajectoryResults.size(); ++i) {
    if (trajectories[i].num_shots == 0)
      continue;
    if (perTrajectoryResults[i].get_total_shots() > 0)
      trajectories[i].measurement_counts = perTrajectoryResults[i].to_map();
    if (i < probabilities.size())
      trajectories[i].measurement_probabilities = std::move(probabilities[i]);
    executionData.trajectories.push_back(std::move(trajectories[i]));
  }
}

void validatePTSBEOptions(const PTSBEOptions &options) {
  if (options.last_qubit_batch_size && options.qubit_batch_sizes.empty())
    throw std::invalid_argument(
        "`last_qubit_batch_size` needs `qubit_batch_sizes`.");
  // A single 0 turns the batches off.
  const bool noBatches = options.qubit_batch_sizes.size() == 1 &&
                         options.qubit_batch_sizes.front() == 0;
  if (noBatches && options.last_qubit_batch_size)
    throw std::invalid_argument("`last_qubit_batch_size` cannot be set when "
                                "`qubit_batch_sizes` is 0.");
  if ((!noBatches && std::ranges::find(options.qubit_batch_sizes, 0u) !=
                         options.qubit_batch_sizes.end()) ||
      options.last_qubit_batch_size == 0u)
    throw std::invalid_argument(
        "Invalid qubit batch size, must be a positive integer.");
  const auto tooLarge = [](std::size_t size) {
    return size > maxQubitBatchSize;
  };
  if (std::ranges::any_of(options.qubit_batch_sizes, tooLarge) ||
      (options.last_qubit_batch_size &&
       tooLarge(*options.last_qubit_batch_size)))
    throw std::invalid_argument("Invalid qubit batch size, must be at most " +
                                std::to_string(maxQubitBatchSize) + ".");
  if (options.proportional && options.shots_per_qubit_batch)
    throw std::invalid_argument(
        "`shots_per_qubit_batch` needs `proportional` set to false.");
  if (options.shots_per_qubit_batch == 0u)
    throw std::invalid_argument(
        "Invalid `shots_per_qubit_batch`, must be a positive integer.");
  if (options.proportional && options.last_qubit_batch_threshold)
    throw std::invalid_argument(
        "`last_qubit_batch_threshold` needs `proportional` set to false.");
  if (options.last_qubit_batch_threshold &&
      !(*options.last_qubit_batch_threshold >= 0.0 &&
        *options.last_qubit_batch_threshold < 1.0))
    throw std::invalid_argument(
        "Invalid `last_qubit_batch_threshold`, must be in [0, 1).");
  if (!options.proportional && noBatches)
    throw std::invalid_argument("Non-proportional sampling needs batches of "
                                "qubits, `qubit_batch_sizes` cannot be 0.");
}

void setEstimatedProbabilities(std::span<cudaq::KrausTrajectory> trajectories) {
  double total = 0.0;
  for (const auto &trajectory : trajectories)
    total += trajectory.weight;
  if (total <= 0.0)
    return;
  for (auto &trajectory : trajectories)
    trajectory.estimated_probability = trajectory.weight / total;
}

PTSBatch buildPTSBatchFromTrace(PTSBETrace &&trace, const PTSBEOptions &options,
                                std::size_t shots) {
  PTSBatch batch;
  batch.qubitBatchOptions = {
      .qubit_batch_sizes = options.qubit_batch_sizes,
      .last_qubit_batch_size = options.last_qubit_batch_size,
      .proportional = options.proportional,
      .shots_per_qubit_batch = options.shots_per_qubit_batch,
      .last_qubit_batch_threshold = options.last_qubit_batch_threshold};

  batch.trace = std::move(trace);
  batch.measureQubits =
      extractMeasureQubits(batch.trace, options.explicit_measurements);
  auto noiseResult = extractNoiseSites(batch.trace, options.kraus_remixing);
  for (const auto &site : noiseResult.noise_sites) {
    // TODO: Remove this check once sampling and execution support general
    // channels. Even a rounded zero residual can leave unitary_ops empty.
    if (!site.channel.is_unitary_mixture())
      throw std::invalid_argument(
          "Noise channel '" + site.op_name + "' at trace index " +
          std::to_string(site.circuit_location) +
          " is not a valid unitary mixture. PTSBE requires all channels to "
          "be unitary mixtures.");

    // Replay looks up the sampled Kraus index in the trace. If remixing
    // produced a unitary mixture, use the same representation there.
    auto &channel = *batch.trace[site.circuit_location].channel;
    if (!channel.is_unitary_mixture())
      channel = site.channel;
  }
  cudaq::info("[ptsbe] Extracted {} noise sites from {} total instructions",
              noiseResult.noise_sites.size(), noiseResult.total_instructions);

  if (noiseResult.noise_sites.empty()) {
    // No noise: one trajectory with no selections gives the noise-free result.
    cudaq::info("[ptsbe] No noise sites, using a single noise-free trajectory");
    batch.trajectories.push_back(KrausTrajectory(0, {}, 1.0));
  } else {
    auto strategy = options.strategy
                        ? options.strategy
                        : std::make_shared<ProbabilisticSamplingStrategy>();
    std::size_t maxTrajs = options.max_trajectories.value_or(shots);
    cudaq::info("[ptsbe] Generating trajectories via {} strategy (max {})",
                strategy->name(), maxTrajs);
    batch.trajectories =
        strategy->generateTrajectories(noiseResult.noise_sites, maxTrajs);
  }

  setEstimatedProbabilities(batch.trajectories);
  if (!batch.trajectories.empty() && shots > 0)
    allocateShots(batch.trajectories, shots, options.shot_allocation);

  return batch;
}

} // namespace cudaq::ptsbe::detail
