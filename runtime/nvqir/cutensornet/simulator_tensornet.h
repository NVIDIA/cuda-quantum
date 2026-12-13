/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once
#include "simulator_cutensornet.h"
#include "tensornet_marginal_sampler.h"
#include "tn_simulation_state.h"
#include "cudaq/cudaq_mpi.h"
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include "cudaq/runtime/logger/cudaq_fmt.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>

// Forward declaration
#ifdef TENSORNET_FP32
extern "C" nvqir::CircuitSimulator *getCircuitSimulator_tensornet_fp32();
#else
extern "C" nvqir::CircuitSimulator *getCircuitSimulator_tensornet();
#endif

namespace nvqir {
template <typename ScalarType = double>
class SimulatorTensorNet : public SimulatorTensorNetBase<ScalarType>,
                           public nvqir::MpiCircuitSimulator,
                           public cudaq::ptsbe::BatchSimulator {
  using SimulatorTensorNetBase<ScalarType>::m_cutnHandle;
  using SimulatorTensorNetBase<
      ScalarType>::m_maxControlledRankForFullTensorExpansion;
  using SimulatorTensorNetBase<ScalarType>::m_state;
  using SimulatorTensorNetBase<ScalarType>::scratchPad;
  using SimulatorTensorNetBase<ScalarType>::m_randomEngine;

public:
  SimulatorTensorNet() : SimulatorTensorNetBase<ScalarType>() {
    // tensornet backend supports distributed tensor network contraction,
    // i.e., distributing tensor network contraction across multiple
    // GPUs/processes.
    //
    // Note: this requires CUTENSORNET_COMM_LIB as described in
    // the Getting Started section of the cuTensorNet library documentation
    // (Installation and Compilation).
    if (cudaq::mpi::is_initialized()) {
      initCuTensornetComm(m_cutnHandle, mpiCommPtr, mpiCommSizeBytes);
      m_cutnMpiInitialized = true;
    }

    // Retrieve user-defined controlled rank setting if provided.
    if (auto *maxControlledRankEnvVar =
            std::getenv("CUDAQ_TENSORNET_CONTROLLED_RANK")) {
      auto maxControlledRank = std::atoi(maxControlledRankEnvVar);
      if (maxControlledRank <= 0)
        throw std::runtime_error(cudaq_fmt::format(
            "Invalid CUDAQ_TENSORNET_CONTROLLED_RANK environment "
            "variable setting. Expecting a "
            "positive integer value, got '{}'.",
            maxControlledRank));

      CUDAQ_INFO("Setting max controlled rank for full tensor expansion from "
                 "{} to {}.",
                 m_maxControlledRankForFullTensorExpansion, maxControlledRank);
      m_maxControlledRankForFullTensorExpansion = maxControlledRank;
    }
  }

  bool setMpiCommunicator(void *comm, int commSizeBytes) override {
    mpiCommPtr = comm;
    mpiCommSizeBytes = commSizeBytes;
    initCuTensornetComm(m_cutnHandle, mpiCommPtr, mpiCommSizeBytes);
    m_cutnMpiInitialized = true;
    return true;
  }

  // Nothing to do for state preparation
  virtual void prepareQubitTensorState() override {}
#ifdef TENSORNET_FP32
  virtual std::string name() const override { return "tensornet-fp32"; }
#else
  virtual std::string name() const override { return "tensornet"; }
#endif
  CircuitSimulator *clone() override {
    thread_local static auto simulator = std::make_unique<SimulatorTensorNet>();
    return simulator.get();
  }
  // Add a hook to reset the cutensornet MPI Comm before MPI finalization
  // to make sure we have a clean shutdown.
  virtual void tearDownBeforeMPIFinalize() override {
    if (cudaq::mpi::is_initialized()) {
      resetCuTensornetComm(m_cutnHandle);
      m_cutnMpiInitialized = false;
    }
  }

  std::unique_ptr<cudaq::SimulationState> getSimulationState() override {
    LOG_API_TIME();
    this->flushPendingQubits();
    return std::make_unique<TensorNetSimulationState<ScalarType>>(
        std::move(m_state), scratchPad, m_cutnHandle, m_randomEngine);
  }

  std::unique_ptr<cudaq::SimulationState>
  createStateFromData(const cudaq::state_data &data) override {
    return std::make_unique<TensorNetSimulationState<ScalarType>>(
               nullptr, scratchPad, m_cutnHandle, m_randomEngine)
        ->createFromData(data);
  }

  void addQubitsToState(std::size_t numQubits, const void *ptr) override {
    LOG_API_TIME();
    if (!m_state) {
      if (!ptr) {
        m_state = std::make_unique<TensorNetState<ScalarType>>(
            numQubits, scratchPad, m_cutnHandle, m_randomEngine);
      } else {
        auto *casted = reinterpret_cast<std::complex<ScalarType> *>(
            const_cast<void *>(ptr));
        std::span<std::complex<ScalarType>> stateVec(casted, 1ULL << numQubits);
        m_state = TensorNetState<ScalarType>::createFromStateVector(
            stateVec, scratchPad, m_cutnHandle, m_randomEngine);
      }
    } else {
      if (!ptr) {
        m_state->addQubits(numQubits);
      } else {
        auto *casted = reinterpret_cast<std::complex<ScalarType> *>(
            const_cast<void *>(ptr));
        std::span<std::complex<ScalarType>> stateVec(casted, 1ULL << numQubits);
        m_state->addQubits(stateVec);
      }
    }
  }

  virtual void
  addQubitsToState(const cudaq::SimulationState &in_state) override {
    LOG_API_TIME();
    const TensorNetSimulationState<ScalarType> *const casted =
        dynamic_cast<const TensorNetSimulationState<ScalarType> *>(&in_state);
    if (!casted)
      throw std::invalid_argument(
          "[Tensornet simulator] Incompatible state input");
    if (!m_state) {
      m_state = TensorNetState<ScalarType>::createFromOpTensors(
          in_state.getNumQubits(), casted->getAppliedTensors(), scratchPad,
          m_cutnHandle, m_randomEngine);
      // Need to extend lifetime of all the device pointers stored in the input
      // state.
      m_state->m_tempDevicePtrs = casted->m_state->m_tempDevicePtrs;
    } else {
      // Expand an existing state:
      //  (1) Create a blank tensor network with combined number of qubits
      //  (2) Add back the gate tensors of the original tensor network (first
      // half of the register)
      //  (3) Add gate tensors of the incoming init state
      // after remapping the leg indices, i.e., shifting the leg id by the
      // original size.
      const auto currentSize = m_state->getNumQubits();
      // Add qubits in zero state
      m_state->addQubits(in_state.getNumQubits());
      auto mapQubitIdxs = [currentSize](const std::vector<std::int32_t> &idxs) {
        std::vector<std::int32_t> mapped(idxs);
        for (auto &x : mapped)
          x += currentSize;
        return mapped;
      };
      for (auto &op : casted->getAppliedTensors()) {
        // Check for noise channel first (noise channel ops have deviceData ==
        // nullptr and noiseChannel.has_value() == true)
        if (op.noiseChannel.has_value()) {
          const bool isGeneralChannel = op.noiseChannel->tensorData.size() !=
                                        op.noiseChannel->probabilities.size();
          if (isGeneralChannel) {
            m_state->applyGeneralChannel(mapQubitIdxs(op.targetQubitIds),
                                         op.noiseChannel->tensorData);
          } else {
            m_state->applyUnitaryChannel(mapQubitIdxs(op.targetQubitIds),
                                         op.noiseChannel->tensorData,
                                         op.noiseChannel->probabilities);
          }
        } else if (op.isUnitary) {
          m_state->applyGate(mapQubitIdxs(op.controlQubitIds),
                             mapQubitIdxs(op.targetQubitIds), op.deviceData,
                             op.isAdjoint);
        } else {
          m_state->applyQubitProjector(op.deviceData,
                                       mapQubitIdxs(op.targetQubitIds));
        }
      }
      // Append the temp. pointer
      m_state->m_tempDevicePtrs.insert(
          m_state->m_tempDevicePtrs.end(),
          casted->m_state->m_tempDevicePtrs.begin(),
          casted->m_state->m_tempDevicePtrs.end());
    }
  }
  /// Sample the PTSBE trajectories with one shared sampler, so the contraction
  /// path is found once. Trajectories with many shots get their own sampler.
  /// With the shared sampler, errors are merged into gates.
  std::vector<cudaq::sample_result>
  sampleWithPTSBE(const cudaq::ptsbe::PTSBatch &batch) override {
    LOG_API_TIME();
    const auto &batchOptions = batch.qubitBatchOptions;
    const bool proportional = batchOptions.proportional;
    if (!proportional && cudaq::mpi::is_initialized())
      throw std::runtime_error(
          "Non-proportional PTSBE sampling is not supported with MPI.");
    if (cudaq::mpi::is_initialized() || batch.measureQubits.empty() ||
        batch.totalShots() == 0)
      return cudaq::ptsbe::detail::samplePTSBEGeneric<ScalarType>(*this, batch);

    const std::vector<std::int32_t> measuredBitIds(batch.measureQubits.begin(),
                                                   batch.measureQubits.end());
    std::unique_ptr<TensorNetState<ScalarType>> samplerState;
    cutensornetStateSampler_t sampler = nullptr;
    cutensornetWorkspaceDescriptor_t workDesc = nullptr;
    // The cache workspace is kept for the lifetime of the sampler.
    void *cacheWorkspace = nullptr;
    // Samples the qubits in batches, instead of the cuTensorNet sampler.
    std::unique_ptr<MarginalSampler<ScalarType>> marginalSampler;
    // If batch sizes are set, every trajectory is sampled in batches (none
    // if set to 0). By default, only the trajectories sharing a sampler, on
    // larger circuits. Non-proportional sampling always shares the sampler.
    const auto &batchSizes = batchOptions.qubit_batch_sizes;
    const bool isDefault = batchSizes.empty();
    const bool batchAll = !isDefault && batchSizes.front() != 0;
    const bool batchShared =
        !proportional || batchAll ||
        (isDefault && measuredBitIds.size() >= minQubitsForDefaultBatches);
    const std::vector<std::size_t> defaultSizes{defaultQubitBatchSize};
    const auto &windowSizes = batchAll ? batchSizes : defaultSizes;
    const auto &lastWindowSize = batchOptions.last_qubit_batch_size;
    const std::size_t minShotsForOwn = getPtsbeMinShotsForOwnSampler(
        batchShared ? minShotsForOwnWindowSampler : minShotsForOwnSampler);
    const auto releaseSampler = [&]() {
      marginalSampler.reset();
      if (cacheWorkspace)
        HANDLE_CUDA_ERROR(cudaFree(cacheWorkspace));
      cacheWorkspace = nullptr;
      if (workDesc)
        HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
      if (sampler)
        HANDLE_CUTN_ERROR(cutensornetDestroySampler(sampler));
      workDesc = nullptr;
      sampler = nullptr;
      samplerState.reset();
    };

    // Merged gate tensors, reused across trajectories.
    MergedGateCache mergedGates;
    std::vector<cudaq::sample_result> results;
    results.reserve(batch.trajectories.size());
    const bool storeProbabilities = !proportional && batch.outcomeProbabilities;
    if (storeProbabilities)
      batch.outcomeProbabilities->assign(batch.trajectories.size(), {});
    try {
      for (const auto &traj : batch.trajectories) {
        if (traj.num_shots == 0) {
          results.push_back(cudaq::sample_result{
              cudaq::ExecutionResult{cudaq::CountsDictionary{}}});
          continue;
        }
        const bool shareSampler =
            !proportional || traj.num_shots < minShotsForOwn;
        this->setToZeroState();
        // Tensors whose data changes between trajectories.
        std::vector<bool> isUpdatable;
        if (shareSampler) {
          isUpdatable = applyMergedTrajectory(batch.trace, traj, mergedGates);
        } else {
          for (const auto &task :
               cudaq::ptsbe::mergeTasksWithTrajectory<ScalarType>(batch.trace,
                                                                  traj))
            this->applyGate(task);
        }
        this->flushGateQueue();

        if (!shareSampler) {
          cudaq::ExecutionResult result(
              batchAll
                  ? MarginalSampler<ScalarType>(*m_state, measuredBitIds,
                                                windowSizes, lastWindowSize,
                                                scratchPad, m_randomEngine)
                        .sample(traj.num_shots)
                  : m_state->sample(measuredBitIds,
                                    static_cast<std::int32_t>(traj.num_shots),
                                    requireCacheWorkspace()));
          if (batch.includeSequentialData)
            fillSequentialData(result);
          results.push_back(cudaq::sample_result{std::move(result)});
          continue;
        }

        if (samplerState && samplerState->canUpdateFrom(*m_state)) {
          samplerState->updateOpData(*m_state);
        } else {
          releaseSampler();
          const bool validMask =
              isUpdatable.size() == m_state->m_tensorOps.size();
          CUDAQ_INFO("PTSBE shared sampler: {} tensors, {} updatable.",
                     m_state->m_tensorOps.size(),
                     validMask ? std::ranges::count(isUpdatable, true)
                               : m_state->m_tensorOps.size());
          samplerState = TensorNetState<ScalarType>::createUpdatable(
              *m_state, validMask ? &isUpdatable : nullptr);
          if (batchShared) {
            marginalSampler = std::make_unique<MarginalSampler<ScalarType>>(
                *samplerState, measuredBitIds, windowSizes, lastWindowSize,
                scratchPad, m_randomEngine);
          } else {
            std::tie(sampler, workDesc) =
                samplerState->prepareSample(measuredBitIds);
            cacheWorkspace = samplerState->attachCacheWorkspace(workDesc);
          }
        }

        const std::size_t draws =
            proportional ? traj.num_shots
                         : batchOptions.shots_per_qubit_batch.value_or(1);
        auto *probabilities =
            storeProbabilities ? &(*batch.outcomeProbabilities)[results.size()]
                               : nullptr;
        cudaq::ExecutionResult result(
            marginalSampler ? marginalSampler->sample(
                                  draws, proportional, probabilities,
                                  batchOptions.last_qubit_batch_threshold)
                            : samplerState->executeSample(
                                  sampler, workDesc, measuredBitIds,
                                  static_cast<std::int32_t>(traj.num_shots),
                                  /*enableCacheWorkspace*/ false));
        if (batch.includeSequentialData)
          fillSequentialData(result);
        results.push_back(cudaq::sample_result{std::move(result)});
      }
    } catch (...) {
      releaseSampler();
      throw;
    }
    releaseSampler();
    return results;
  }

  bool supportsNonProportionalPTSBE() const override { return true; }
  bool requireCacheWorkspace() const override { return true; }
  bool supportsObservePlanCache() const override { return true; }
  bool canSimplifyWithLightCone() const override { return true; }
  bool canHandleGeneralNoiseChannel() const override {
    // Full tensornet simulator doesn't support general noise channels (only
    // unitary mixture channels)
    return false;
  }

private:
  /// Merged gate tensors on the device. Key: index of the gate tensor, then
  /// the circuit location and Kraus index of each merged error.
  using MergedGateCache =
      std::map<std::vector<std::size_t>, std::shared_ptr<void>>;

  /// Apply a PTSBE trajectory to the state. An error is merged into the last
  /// operation on its qubits if that is one gate acting on all of them.
  /// Otherwise it is a separate tensor. All trajectories get the same tensors.
  ///
  /// Returns which tensors have data that changes between trajectories.
  std::vector<bool>
  applyMergedTrajectory(std::span<const cudaq::ptsbe::TraceInstruction> trace,
                        const cudaq::KrausTrajectory &trajectory,
                        MergedGateCache &mergedGates) {
    struct TensorOp {
      cudaq::ptsbe::GateTask<ScalarType> task;
      /// Whether errors can be merged into it.
      bool isMergeable = false;
      bool isUpdatable = false;
      /// Errors merged into it.
      std::vector<const cudaq::KrausSelection *> errors;
    };
    std::vector<TensorOp> ops;
    ops.reserve(trace.size());
    // Last tensor on each qubit.
    std::unordered_map<std::size_t, std::size_t> lastOp;
    const auto addOp = [&](cudaq::ptsbe::GateTask<ScalarType> &&task,
                           bool isMergeable, bool isUpdatable) {
      for (const auto qubit : task.controls)
        lastOp[qubit] = ops.size();
      for (const auto qubit : task.targets)
        lastOp[qubit] = ops.size();
      ops.push_back({std::move(task), isMergeable, isUpdatable, {}});
    };
    // The gate to merge an error on these qubits into, if any.
    const auto findGate = [&](const std::vector<std::size_t> &qubits)
        -> std::optional<std::size_t> {
      std::optional<std::size_t> gate;
      for (const auto qubit : qubits) {
        const auto iter = lastOp.find(qubit);
        if (iter == lastOp.end() || (gate && *gate != iter->second) ||
            !ops[iter->second].isMergeable)
          return std::nullopt;
        gate = iter->second;
      }
      return gate;
    };

    const auto &selections = trajectory.kraus_selections;
    std::size_t noiseIdx = 0;
    for (std::size_t i = 0; i < trace.size(); ++i) {
      const auto &inst = trace[i];
      if (inst.type == cudaq::ptsbe::TraceInstructionType::Gate) {
        auto task =
            cudaq::ptsbe::detail::convertToSimulatorTask<ScalarType>(inst);
        // Gates with more controls are not applied as one tensor.
        const bool isMergeable =
            task.controls.size() <= m_maxControlledRankForFullTensorExpansion;
        addOp(std::move(task), isMergeable, /*isUpdatable*/ false);
      }
      for (; noiseIdx < selections.size() &&
             selections[noiseIdx].circuit_location == i;
           ++noiseIdx) {
        const auto &selection = selections[noiseIdx];
        if (const auto gate = findGate(selection.qubits)) {
          ops[*gate].isUpdatable = true;
          if (selection.is_error)
            ops[*gate].errors.push_back(&selection);
        } else {
          addOp(cudaq::ptsbe::detail::krausSelectionToTask<ScalarType>(
                    selection, inst),
                /*isMergeable*/ false, /*isUpdatable*/ true);
        }
      }
    }
    if (noiseIdx < selections.size())
      throw std::runtime_error(
          "Invalid circuit_location: " +
          std::to_string(selections[noiseIdx].circuit_location) +
          " >= " + std::to_string(trace.size()));

    std::vector<bool> isUpdatable;
    isUpdatable.reserve(ops.size());
    for (std::size_t opIdx = 0; opIdx < ops.size(); ++opIdx) {
      const auto &op = ops[opIdx];
      isUpdatable.push_back(op.isUpdatable);
      if (op.errors.empty()) {
        this->applyGate(op.task);
        continue;
      }
      // Controls, then targets.
      std::vector<std::size_t> qubits(op.task.controls);
      qubits.insert(qubits.end(), op.task.targets.begin(),
                    op.task.targets.end());
      std::vector<std::size_t> key{opIdx};
      for (const auto *error : op.errors) {
        key.push_back(error->circuit_location);
        key.push_back(error->kraus_operator_index);
      }
      auto &deviceData = mergedGates[key];
      if (!deviceData) {
        auto matrix =
            generateFullGateTensor(op.task.controls.size(), op.task.matrix);
        for (const auto *error : op.errors) {
          const auto noise =
              cudaq::ptsbe::detail::krausSelectionToTask<ScalarType>(
                  *error, trace[error->circuit_location]);
          matrix = applyAfter(noise.matrix, noise.targets, matrix, qubits);
        }
        deviceData = std::shared_ptr<void>(
            allocateGateMatrix(matrix),
            typename TensorNetState<ScalarType>::TempDevicePtrDeleter{});
      }
      m_state->applyGate(
          /*controlQubits=*/{},
          std::vector<std::int32_t>(qubits.begin(), qubits.end()),
          deviceData.get());
      // Keep the data alive with the state.
      m_state->m_tempDevicePtrs.push_back(deviceData);
    }
    return isUpdatable;
  }

  /// Matrix of `gate` followed by `op`. `opQubits` must be in `gateQubits`.
  /// The first qubit is the most significant bit of the matrix index.
  static std::vector<std::complex<ScalarType>>
  applyAfter(const std::vector<std::complex<ScalarType>> &op,
             const std::vector<std::size_t> &opQubits,
             const std::vector<std::complex<ScalarType>> &gate,
             const std::vector<std::size_t> &gateQubits) {
    const std::size_t dim = 1ull << gateQubits.size();
    const std::size_t opDim = 1ull << opQubits.size();
    assert(gate.size() == dim * dim && op.size() == opDim * opDim);
    // Bit of each `op` qubit in the gate matrix index.
    std::vector<std::size_t> bits;
    bits.reserve(opQubits.size());
    std::size_t opMask = 0;
    for (const auto qubit : opQubits) {
      const auto iter = std::ranges::find(gateQubits, qubit);
      assert(iter != gateQubits.end());
      bits.push_back(gateQubits.size() - 1 - (iter - gateQubits.begin()));
      opMask |= 1ull << bits.back();
    }
    const auto opIndex = [&](std::size_t index) {
      std::size_t result = 0;
      for (const auto bit : bits)
        result = (result << 1) | ((index >> bit) & 1ull);
      return result;
    };
    std::vector<std::complex<ScalarType>> product(dim * dim);
    for (std::size_t row = 0; row < dim; ++row)
      for (std::size_t mid = 0; mid < dim; ++mid) {
        // `op` is the identity on the other qubits.
        if ((row & ~opMask) != (mid & ~opMask))
          continue;
        const auto factor = op[opIndex(row) * opDim + opIndex(mid)];
        if (factor == std::complex<ScalarType>{})
          continue;
        for (std::size_t col = 0; col < dim; ++col)
          product[row * dim + col] += factor * gate[mid * dim + col];
      }
    return product;
  }

  /// From this many shots, a trajectory gets its own sampler by default. The
  /// shared sampler's mutable tensors stop cuTensorNet from caching between
  /// shots.
  static constexpr std::size_t minShotsForOwnSampler = 16;
  /// Same for the window sampler. This value was measured with every error
  /// as a separate tensor, i.e., before errors were merged into gates.
  static constexpr std::size_t minShotsForOwnWindowSampler = 24;
  /// Default batches of qubits for the trajectories sharing a sampler. This
  /// many qubits per batch, on circuits measuring at least
  /// `minQubitsForDefaultBatches` qubits. Smaller circuits are slower in
  /// batches.
  static constexpr std::size_t defaultQubitBatchSize = 12;
  static constexpr std::size_t minQubitsForDefaultBatches = 22;

  static void fillSequentialData(cudaq::ExecutionResult &result) {
    // Not the number of shots: non-proportional counts do not add up to it.
    std::size_t total = 0;
    for (const auto &[bits, count] : result.counts)
      total += count;
    result.sequentialData.reserve(total);
    for (const auto &[bits, count] : result.counts)
      result.sequentialData.insert(result.sequentialData.end(), count, bits);
  }

  /// Number of shots from which a PTSBE trajectory gets its own sampler.
  static std::size_t getPtsbeMinShotsForOwnSampler(std::size_t defaultVal) {
    const char *envVal =
        std::getenv("CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS");
    if (!envVal)
      return defaultVal;
    try {
      const long long minShots = std::stoll(envVal);
      if (minShots < 1)
        throw std::invalid_argument("must be positive");
      return minShots;
    } catch (...) {
      throw std::runtime_error(
          "Invalid CUDAQ_TENSORNET_PTSBE_OWN_SAMPLER_MIN_SHOTS environment "
          "variable, must be a positive integer.");
    }
  }

#ifdef TENSORNET_FP32
  friend nvqir::CircuitSimulator * ::getCircuitSimulator_tensornet_fp32();
#else
  friend nvqir::CircuitSimulator * ::getCircuitSimulator_tensornet();
#endif
  /// @brief Has cuTensorNet MPI been initialized?
  bool m_cutnMpiInitialized = false;
  static inline void *mpiCommPtr = nullptr;
  static inline int mpiCommSizeBytes = 0;
};
} // namespace nvqir
