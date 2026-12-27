/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/EigenDense.h"
#include "common/Environment.h"
#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <map>
#include <numeric>
#include <set>

namespace nvqir {
template <typename ScalarType>
std::int32_t TensorNetState<ScalarType>::numHyperSamples = []() {
  // Path optimization hyper samples are multithreaded.
  // Default to 8 samples, reasonable for most systems (trade-off between
  // prepare/path optimization time and contraction time). On systems with more
  // CPU cores and/or larger circuits, users may consider increasing this number
  // to improve the path quality.
  constexpr std::int32_t defaultNumHyperSamples = 8;
  if (auto envVal = std::getenv("CUDAQ_TENSORNET_NUM_HYPER_SAMPLES")) {
    std::int32_t specifiedNumHyperSamples = 0;
    try {
      specifiedNumHyperSamples = std::stoi(envVal);
      if (specifiedNumHyperSamples <= 0) {
        // for the 'catch' below to handle.
        throw std::invalid_argument("must be a positive number");
      }
      CUDAQ_INFO("Update number of hyper samples from {} to {}.",
                 defaultNumHyperSamples, specifiedNumHyperSamples);
      return specifiedNumHyperSamples;
    } catch (...) {
      throw std::runtime_error(
          "Invalid CUDAQ_TENSORNET_NUM_HYPER_SAMPLES environment "
          "variable, must be a positive integer.");
    }
  }
  return defaultNumHyperSamples;
}();

template <typename ScalarType>
bool TensorNetState<ScalarType>::m_deterministic = []() {
  return cudaq::getEnvBool("CUDAQ_TENSORNET_FIND_DETERMINISTIC", false);
}();

template <typename ScalarType>
TensorNetState<ScalarType>::TensorNetState(std::size_t numQubits,
                                           ScratchDeviceMem &inScratchPad,
                                           cutensornetHandle_t handle,
                                           std::mt19937 &randomEngine)
    : m_numQubits(numQubits), m_cutnHandle(handle), scratchPad(inScratchPad),
      m_randomEngine(randomEngine) {
  const std::vector<std::int64_t> qubitDims(m_numQubits, 2);
  HANDLE_CUTN_ERROR(cutensornetCreateState(
      m_cutnHandle, CUTENSORNET_STATE_PURITY_PURE, m_numQubits,
      qubitDims.data(), cudaDataType, &m_quantumState));
}

template <typename ScalarType>
TensorNetState<ScalarType>::TensorNetState(const std::vector<int> &basisState,
                                           ScratchDeviceMem &inScratchPad,
                                           cutensornetHandle_t handle,
                                           std::mt19937 &randomEngine)
    : TensorNetState(basisState.size(), inScratchPad, handle, randomEngine) {
  constexpr std::complex<ScalarType> h_xGate[4] = {0.0, 1.0, 1.0, 0.0};
  constexpr auto sizeBytes = 4 * sizeof(std::complex<ScalarType>);
  void *d_gate{nullptr};
  HANDLE_CUDA_ERROR(cudaMalloc(&d_gate, sizeBytes));
  HANDLE_CUDA_ERROR(
      cudaMemcpy(d_gate, h_xGate, sizeBytes, cudaMemcpyHostToDevice));
  m_tempDevicePtrs.emplace_back(d_gate, TempDevicePtrDeleter{});
  for (std::int32_t qId = 0; const auto &bit : basisState) {
    if (bit == 1) {
      applyGate({}, {qId}, d_gate);
    }
    ++qId;
  }
}

template <typename ScalarType>
std::unique_ptr<TensorNetState<ScalarType>>
TensorNetState<ScalarType>::clone() const {
  return createFromOpTensors(m_numQubits, m_tensorOps, scratchPad, m_cutnHandle,
                             m_randomEngine);
}

template <typename ScalarType>
void TensorNetState<ScalarType>::applyGate(
    const std::vector<std::int32_t> &controlQubits,
    const std::vector<std::int32_t> &targetQubits, void *gateDeviceMem,
    bool adjoint) {
  ScopedTraceWithContext("TensorNetState<ScalarType>::applyGate",
                         controlQubits.size(), targetQubits.size());
  if (controlQubits.empty()) {
    HANDLE_CUTN_ERROR(cutensornetStateApplyTensorOperator(
        m_cutnHandle, m_quantumState, targetQubits.size(), targetQubits.data(),
        gateDeviceMem, nullptr,
        /*immutable*/ (m_updatable && m_applyMutable) ? 0 : 1,
        /*adjoint*/ static_cast<std::int32_t>(adjoint), /*unitary*/ 1,
        &m_tensorId));
  } else {
    HANDLE_CUTN_ERROR(cutensornetStateApplyControlledTensorOperator(
        m_cutnHandle, m_quantumState, /*numControlModes=*/controlQubits.size(),
        /*stateControlModes=*/controlQubits.data(),
        /*stateControlValues=*/nullptr,
        /*numTargetModes*/ targetQubits.size(),
        /*stateTargetModes*/ targetQubits.data(), gateDeviceMem, nullptr,
        /*immutable*/ (m_updatable && m_applyMutable) ? 0 : 1,
        /*adjoint*/ static_cast<std::int32_t>(adjoint), /*unitary*/ 1,
        &m_tensorId));
  }
  if (m_updatable) {
    m_tensorOpIds.emplace_back(m_tensorId);
    m_tensorOpMutable.emplace_back(m_applyMutable);
  }
  m_tensorOps.emplace_back(AppliedTensorOp{gateDeviceMem, targetQubits,
                                           controlQubits, adjoint, true});
}

template <typename ScalarType>
void TensorNetState<ScalarType>::applyUnitaryChannel(
    const std::vector<std::int32_t> &qubits, const std::vector<void *> &krausOps,
    const std::vector<double> &probabilities) {
  LOG_API_TIME();
  HANDLE_CUTN_ERROR(cutensornetStateApplyUnitaryChannel(
      m_cutnHandle, m_quantumState, /*numStateModes=*/qubits.size(),
      /*stateModes=*/qubits.data(),
      /*numTensors=*/krausOps.size(),
      /*tensorData=*/const_cast<void **>(krausOps.data()),
      /*tensorModeStrides=*/nullptr,
      /*probabilities=*/probabilities.data(), &m_tensorId));
  m_tensorOps.emplace_back(AppliedTensorOp{qubits, krausOps, probabilities});
  m_hasNoiseChannel = true;
}

template <typename ScalarType>
void TensorNetState<ScalarType>::applyGeneralChannel(
    const std::vector<std::int32_t> &qubits, const std::vector<void *> &krausOps) {
  LOG_API_TIME();
  HANDLE_CUTN_ERROR(cutensornetStateApplyGeneralChannel(
      m_cutnHandle, m_quantumState, /*numStateModes=*/qubits.size(),
      /*stateModes=*/qubits.data(),
      /*numTensors=*/krausOps.size(),
      /*tensorData=*/const_cast<void **>(krausOps.data()),
      /*tensorModeStrides=*/nullptr, &m_tensorId));
  m_tensorOps.emplace_back(AppliedTensorOp{qubits, krausOps, {}});
  m_hasNoiseChannel = true;
}

template <typename ScalarType>
void TensorNetState<ScalarType>::applyQubitProjector(
    void *proj_d, const std::vector<std::int32_t> &qubitIdx) {
  LOG_API_TIME();
  HANDLE_CUTN_ERROR(cutensornetStateApplyTensorOperator(
      m_cutnHandle, m_quantumState, qubitIdx.size(), qubitIdx.data(), proj_d,
      nullptr,
      /*immutable*/ (m_updatable && m_applyMutable) ? 0 : 1,
      /*adjoint*/ 0, /*unitary*/ 0, &m_tensorId));
  if (m_updatable) {
    m_tensorOpIds.emplace_back(m_tensorId);
    m_tensorOpMutable.emplace_back(m_applyMutable);
  }
  m_tensorOps.emplace_back(AppliedTensorOp{proj_d, qubitIdx, {}, false, false});
}

template <typename ScalarType>
void TensorNetState<ScalarType>::addQubits(std::size_t numQubits) {
  LOG_API_TIME();
  // Destroy the current quantum circuit state
  HANDLE_CUTN_ERROR(cutensornetDestroyState(m_quantumState));
  m_numQubits += numQubits;
  const std::vector<std::int64_t> qubitDims(m_numQubits, 2);
  HANDLE_CUTN_ERROR(cutensornetCreateState(
      m_cutnHandle, CUTENSORNET_STATE_PURITY_PURE, m_numQubits,
      qubitDims.data(), cudaDataType, &m_quantumState));
  // Append any previously-applied gate tensors.
  // These tensors will only be appending to those existing qubit wires, i.e.,
  // the new wires are all empty (zero state).
  std::int64_t tensorId = 0;
  for (auto &op : m_tensorOps)
    if (op.deviceData) {
      if (op.controlQubitIds.empty()) {
        HANDLE_CUTN_ERROR(cutensornetStateApplyTensorOperator(
            m_cutnHandle, m_quantumState, op.targetQubitIds.size(),
            op.targetQubitIds.data(), op.deviceData, nullptr, /*immutable*/ 1,
            /*adjoint*/ static_cast<std::int32_t>(op.isAdjoint),
            /*unitary*/ static_cast<std::int32_t>(op.isUnitary), &tensorId));
      } else {
        HANDLE_CUTN_ERROR(cutensornetStateApplyControlledTensorOperator(
            m_cutnHandle, m_quantumState,
            /*numControlModes=*/op.controlQubitIds.size(),
            /*stateControlModes=*/op.controlQubitIds.data(),
            /*stateControlValues=*/nullptr,
            /*numTargetModes*/ op.targetQubitIds.size(),
            /*stateTargetModes*/ op.targetQubitIds.data(), op.deviceData,
            nullptr,
            /*immutable*/ 1,
            /*adjoint*/ static_cast<std::int32_t>(op.isAdjoint),
            /*unitary*/ static_cast<std::int32_t>(op.isUnitary), &m_tensorId));
      }
    } else if (op.noiseChannel.has_value()) {
      const bool isGeneralChannel = op.noiseChannel->tensorData.size() !=
                                    op.noiseChannel->probabilities.size();
      if (isGeneralChannel) {
        HANDLE_CUTN_ERROR(cutensornetStateApplyGeneralChannel(
            m_cutnHandle, m_quantumState,
            /*numStateModes=*/op.targetQubitIds.size(),
            /*stateModes=*/op.targetQubitIds.data(),
            /*numTensors=*/op.noiseChannel->tensorData.size(),
            /*tensorData=*/op.noiseChannel->tensorData.data(),
            /*tensorModeStrides=*/nullptr, &m_tensorId));
      } else {
        HANDLE_CUTN_ERROR(cutensornetStateApplyUnitaryChannel(
            m_cutnHandle, m_quantumState,
            /*numStateModes=*/op.targetQubitIds.size(),
            /*stateModes=*/op.targetQubitIds.data(),
            /*numTensors=*/op.noiseChannel->tensorData.size(),
            /*tensorData=*/op.noiseChannel->tensorData.data(),
            /*tensorModeStrides=*/nullptr,
            /*probabilities=*/op.noiseChannel->probabilities.data(),
            &m_tensorId));
      }
    } else {
      throw std::runtime_error("Invalid AppliedTensorOp encountered.");
    }
}

template <typename ScalarType>
void TensorNetState<ScalarType>::addQubits(
    std::span<std::complex<ScalarType>> stateVec) {
  LOG_API_TIME();
  const std::size_t numQubits = std::log2(stateVec.size());
  auto ket =
      Eigen::Map<const Eigen::Vector<std::complex<ScalarType>, Eigen::Dynamic>>(
          stateVec.data(), stateVec.size());
  Eigen::Vector<std::complex<ScalarType>, Eigen::Dynamic> initState =
      Eigen::Vector<std::complex<ScalarType>, Eigen::Dynamic>::Zero(
          stateVec.size());
  initState(0) = std::complex<ScalarType>{1.0, 0.0};
  Eigen::Matrix<std::complex<ScalarType>, Eigen::Dynamic, Eigen::Dynamic>
      stateVecProj = ket * initState.transpose();
  assert(static_cast<std::size_t>(stateVecProj.size()) ==
         stateVec.size() * stateVec.size());
  stateVecProj.transposeInPlace();
  void *d_proj{nullptr};
  HANDLE_CUDA_ERROR(cudaMalloc(&d_proj, stateVecProj.size() *
                                            sizeof(std::complex<ScalarType>)));
  HANDLE_CUDA_ERROR(
      cudaMemcpy(d_proj, stateVecProj.data(),
                 stateVecProj.size() * sizeof(std::complex<ScalarType>),
                 cudaMemcpyHostToDevice));

  std::vector<std::int32_t> qubitIdx(numQubits);
  std::iota(qubitIdx.begin(), qubitIdx.end(), m_numQubits);
  // Add qubits in zero state
  addQubits(numQubits);

  // Project the state of those new qubits to the input state.
  applyQubitProjector(d_proj, qubitIdx);
  m_tempDevicePtrs.emplace_back(d_proj, TempDevicePtrDeleter{});
}

template <typename ScalarType>
std::pair<cutensornetStateSampler_t, cutensornetWorkspaceDescriptor_t>
TensorNetState<ScalarType>::prepareSample(
    const std::vector<std::int32_t> &measuredBitIds) {
  LOG_API_TIME();
  // Create the quantum circuit sampler
  cutensornetStateSampler_t sampler;
  {
    ScopedTraceWithContext("cutensornetCreateSampler");
    HANDLE_CUTN_ERROR(cutensornetCreateSampler(
        m_cutnHandle, m_quantumState, measuredBitIds.size(),
        measuredBitIds.data(), &sampler));
  }

  {
    ScopedTraceWithContext("cutensornetSamplerConfigure");
    HANDLE_CUTN_ERROR(cutensornetSamplerConfigure(
        m_cutnHandle, sampler, CUTENSORNET_SAMPLER_CONFIG_NUM_HYPER_SAMPLES,
        &numHyperSamples, sizeof(numHyperSamples)));
  }
  // Generate a random seed from the backend simulator's random engine to
  // configure cutn for deterministic path-finding. Here the configure is
  // before the prepare call so setting the deterministic attribute will
  // limit # of pathfinding threads to 1 and can therefore cause significant
  // performance impact
  if (m_deterministic) {
    const std::int32_t rndSeed =
        1 + (m_randomEngine() % std::numeric_limits<std::int32_t>::max());
    HANDLE_CUTN_ERROR(cutensornetSamplerConfigure(
        m_cutnHandle, sampler, CUTENSORNET_SAMPLER_CONFIG_DETERMINISTIC,
        &rndSeed, sizeof(rndSeed)));
  }

  // Prepare the quantum circuit sampler. Sets the workspace size it needs,
  // and returns whether it fits in `sizeLimit`.
  cutensornetWorkspaceDescriptor_t workDesc = nullptr;
  cutensornetStatus_t status = CUTENSORNET_STATUS_SUCCESS;
  std::int64_t worksize{0};
  const auto prepare = [&](std::size_t sizeLimit) {
    if (workDesc)
      HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
    workDesc = nullptr;
    HANDLE_CUTN_ERROR(
        cutensornetCreateWorkspaceDescriptor(m_cutnHandle, &workDesc));
    {
      ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                             "cutensornetSamplerPrepare");
      status = cutensornetSamplerPrepare(m_cutnHandle, sampler, sizeLimit,
                                         workDesc, /*cudaStream*/ 0);
    }
    worksize = 0;
    if (status != CUTENSORNET_STATUS_SUCCESS)
      return false;
    HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
        m_cutnHandle, workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
        CUTENSORNET_MEMSPACE_DEVICE, CUTENSORNET_WORKSPACE_SCRATCH, &worksize));
    // This should not happen (cutensornetWorkspaceGetMemorySize would have
    // returned an error code).
    if (worksize <= 0)
      throw std::runtime_error(
          "INTERNAL ERROR: Invalid workspace size encountered.");
    return static_cast<std::size_t>(worksize) <= sizeLimit;
  };

  // Attach the workspace buffer
  void *d_workspace = scratchPad.d_scratch;
  bool fits = prepare(scratchPad.scratchSize);
  if (!fits) {
    // The scratch pad is too small: this sampler gets its own workspace.
    // cuTensorNet has no specific status for this case (it returns
    // INTERNAL_ERROR or INVALID_VALUE), so any failure is tried again.
    const std::size_t sizeLimit = usableFreeDeviceMemory();
    void *d_own = nullptr;
    if (sizeLimit > scratchPad.scratchSize)
      fits = prepare(sizeLimit);
    if (!fits || cudaMalloc(&d_own, worksize) != cudaSuccess) {
      // A failed prepare is reported with its status: the cause may not be
      // the memory.
      const std::string reason =
          status != CUTENSORNET_STATUS_SUCCESS
              ? cudaq_fmt::format("Failed to prepare the cuTensorNet sampler "
                                  "for {} qubits ({}), possibly for lack of "
                                  "GPU memory.",
                                  measuredBitIds.size(),
                                  cutensornetGetErrorString(status))
              : cudaq_fmt::format("Insufficient GPU memory to sample {} "
                                  "qubits ({} bytes needed).",
                                  measuredBitIds.size(), worksize);
      HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
      HANDLE_CUTN_ERROR(cutensornetDestroySampler(sampler));
      throw std::runtime_error(cudaq_fmt::format(
          "{} The scratch memory of the simulator is {} bytes, and {} bytes "
          "can be allocated on the device.",
          reason, scratchPad.scratchSize, sizeLimit));
    }
    CUDAQ_INFO("Sampler workspace of {} bytes allocated: the scratch memory "
               "({} bytes) is too small.",
               worksize, scratchPad.scratchSize);
    d_workspace = d_own;
    m_samplerWorkspaces[workDesc] =
        std::shared_ptr<void>(d_own, TempDevicePtrDeleter{});
  }
  HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
      m_cutnHandle, workDesc, CUTENSORNET_MEMSPACE_DEVICE,
      CUTENSORNET_WORKSPACE_SCRATCH, d_workspace, worksize));

  return std::make_pair(sampler, workDesc);
}

template <typename ScalarType>
void *TensorNetState<ScalarType>::attachCacheWorkspace(
    cutensornetWorkspaceDescriptor_t &workDesc) {
  std::int64_t reqCacheSize{0};
  void *d_cache{nullptr};
  ScopedTraceWithContext("Allocate Cache Workspace");
  HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
      m_cutnHandle, workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
      CUTENSORNET_MEMSPACE_DEVICE, CUTENSORNET_WORKSPACE_CACHE, &reqCacheSize));

  // Compute the minimum of [required size, or 90% of the free memory (to
  // avoid oversubscribing)] (see cutensornet examples)
  const std::size_t cacheSizeAvailable =
      std::min(static_cast<size_t>(reqCacheSize), usableFreeDeviceMemory());
  CUDAQ_INFO("Cache size = {} bytes", cacheSizeAvailable);
  const auto errCode = cudaMalloc(&d_cache, cacheSizeAvailable);
  if (errCode == cudaSuccess) {
    HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
        m_cutnHandle, workDesc, CUTENSORNET_MEMSPACE_DEVICE,
        CUTENSORNET_WORKSPACE_CACHE, d_cache, cacheSizeAvailable));
  } else {
    CUDAQ_INFO("Failed to allocate cache workspace memory.");
    d_cache = nullptr;
  }
  return d_cache;
}

template <typename ScalarType>
std::unordered_map<std::string, size_t>
TensorNetState<ScalarType>::executeSample(
    cutensornetStateSampler_t &sampler,
    cutensornetWorkspaceDescriptor_t &workDesc,
    const std::vector<std::int32_t> &measuredBitIds, std::int32_t shots,
    bool enableCacheWorkspace) {
  void *d_cache =
      enableCacheWorkspace ? attachCacheWorkspace(workDesc) : nullptr;
  // Sample the quantum circuit state
  std::unordered_map<std::string, size_t> counts;
  // If this is a trajectory simulation, each shot needs an independent
  // trajectory sampling.
  const std::int64_t MAX_SHOTS_PER_RUNS = m_hasNoiseChannel ? 1 : shots;
  std::int64_t shotsToRun = shots;
  while (shotsToRun > 0) {
    const std::int64_t numShots = std::min(shotsToRun, MAX_SHOTS_PER_RUNS);
    std::vector<std::int64_t> samples(measuredBitIds.size() * numShots);
    {
      // Generate a random seed from the backend simulator's random engine.
      // Note: Even after a random seed setting at the user's level,
      // consecutive `cudaq::sample` calls will still return different results
      // (yet deterministic), i.e., the seed that we send to cutensornet should
      // not be the user's seed. Here the configure is after the prepare call so
      // setting the deterministic attribute won't impact # of pathfinding
      // threads. If m_deterministic is not set, there is some possibility of a
      // small deviation in sampling results from finite precision on a
      // different contraction path
      const std::int32_t rndSeed =
          1 + (m_randomEngine() % std::numeric_limits<std::int32_t>::max());
      HANDLE_CUTN_ERROR(cutensornetSamplerConfigure(
          m_cutnHandle, sampler, CUTENSORNET_SAMPLER_CONFIG_DETERMINISTIC,
          &rndSeed, sizeof(rndSeed)));
    }

    {
      ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                             "cutensornetSamplerSample");
      HANDLE_CUTN_ERROR(cutensornetSamplerSample(
          m_cutnHandle, sampler, numShots, workDesc, samples.data(),
          /*cudaStream*/ 0));
    }

    const auto numMeasuredQubits = measuredBitIds.size();
    std::string bitstring(numMeasuredQubits, '0');
    for (std::int64_t i = 0; i < numShots; ++i) {
      constexpr char digits[2] = {'0', '1'};
      for (std::size_t j = 0; j < numMeasuredQubits; ++j)
        bitstring[j] = digits[samples[i * numMeasuredQubits + j]];
      counts[bitstring] += 1;
    }
    shotsToRun -= numShots;
  }

  if (d_cache) {
    HANDLE_CUDA_ERROR(cudaFree(d_cache));
  }
  return counts;
}

template <typename ScalarType>
std::unordered_map<std::string, size_t>
TensorNetState<ScalarType>::sample(const std::vector<std::int32_t> &measuredBitIds,
                                   std::int32_t shots, bool enableCacheWorkspace) {
  LOG_API_TIME();
  auto [sampler, workDesc] = prepareSample(measuredBitIds);
  std::unordered_map<std::string, size_t> counts = executeSample(
      sampler, workDesc, measuredBitIds, shots, enableCacheWorkspace);
  releaseSample(sampler, workDesc);
  return counts;
}

template <typename ScalarType>
void TensorNetState<ScalarType>::releaseSample(
    cutensornetStateSampler_t sampler,
    cutensornetWorkspaceDescriptor_t workDesc) {
  // Destroy the workspace descriptor
  HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
  // Destroy the quantum circuit sampler
  HANDLE_CUTN_ERROR(cutensornetDestroySampler(sampler));
  m_samplerWorkspaces.erase(workDesc);
}

template <typename ScalarType>
std::pair<void *, std::size_t>
TensorNetState<ScalarType>::contractStateVectorInternal(
    const std::vector<std::int32_t> &projectedModes,
    const std::vector<std::int64_t> &in_projectedModeValues) {
  // Make sure that we don't overflow the memory size calculation.
  // Note: the actual limitation will depend on the system memory.
  if ((m_numQubits - projectedModes.size()) > 64 ||
      (1ull << (m_numQubits - projectedModes.size())) >
          std::numeric_limits<std::uint64_t>::max() /
              sizeof(std::complex<ScalarType>))
    throw std::runtime_error(
        "Too many qubits are requested for full state vector contraction.");
  if (!in_projectedModeValues.empty() &&
      in_projectedModeValues.size() != projectedModes.size())
    throw std::invalid_argument(cudaq_fmt::format(
        "The number of projected modes ({}) must equal the number of "
        "projected values ({}).",
        projectedModes.size(), in_projectedModeValues.size()));
  LOG_API_TIME();
  void *d_sv{nullptr};
  const std::uint64_t svDim = 1ull << (m_numQubits - projectedModes.size());
  {
    ScopedTraceWithContext(
        "TensorNetState<ScalarType>::contractStateVectorInternal "
        "State vector allocation");
    HANDLE_CUDA_ERROR(
        cudaMalloc(&d_sv, svDim * sizeof(std::complex<ScalarType>)));
  }
  // Create the quantum state amplitudes accessor
  cutensornetStateAccessor_t accessor;
  {
    ScopedTraceWithContext("cutensornetCreateAccessor");
    HANDLE_CUTN_ERROR(cutensornetCreateAccessor(
        m_cutnHandle, m_quantumState, projectedModes.size(),
        projectedModes.data(), nullptr, &accessor));
  }

  {
    ScopedTraceWithContext("cutensornetAccessorConfigure");
    HANDLE_CUTN_ERROR(cutensornetAccessorConfigure(
        m_cutnHandle, accessor, CUTENSORNET_ACCESSOR_CONFIG_NUM_HYPER_SAMPLES,
        &numHyperSamples, sizeof(numHyperSamples)));
  }
  // Prepare the quantum state amplitudes accessor
  cutensornetWorkspaceDescriptor_t workDesc;
  HANDLE_CUTN_ERROR(
      cutensornetCreateWorkspaceDescriptor(m_cutnHandle, &workDesc));
  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                           "cutensornetAccessorPrepare");
    HANDLE_CUTN_ERROR(cutensornetAccessorPrepare(
        m_cutnHandle, accessor, scratchPad.scratchSize, workDesc, 0));
  }
  // Attach the workspace buffer
  std::int64_t worksize = 0;
  HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
      m_cutnHandle, workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
      CUTENSORNET_MEMSPACE_DEVICE, CUTENSORNET_WORKSPACE_SCRATCH, &worksize));
  if (worksize <= static_cast<std::int64_t>(scratchPad.scratchSize)) {
    HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
        m_cutnHandle, workDesc, CUTENSORNET_MEMSPACE_DEVICE,
        CUTENSORNET_WORKSPACE_SCRATCH, scratchPad.d_scratch, worksize));
  } else {
    HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
    HANDLE_CUTN_ERROR(cutensornetDestroyAccessor(accessor));
    HANDLE_CUDA_ERROR(cudaFree(d_sv));
    throw std::runtime_error("ERROR: Insufficient workspace size on Device!");
  }

  // Compute the quantum state amplitudes
  std::complex<ScalarType> stateNorm{0.0, 0.0};
  // All projected modes are assumed to be projected to 0 if none provided.
  std::vector<std::int64_t> projectedModeValues =
      in_projectedModeValues.empty()
          ? std::vector<std::int64_t>(projectedModes.size(), 0)
          : in_projectedModeValues;
  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                           "cutensornetAccessorCompute");
    HANDLE_CUTN_ERROR(cutensornetAccessorCompute(
        m_cutnHandle, accessor, projectedModeValues.data(), workDesc, d_sv,
        static_cast<void *>(&stateNorm), 0));
  }
  // Free resources
  HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
  HANDLE_CUTN_ERROR(cutensornetDestroyAccessor(accessor));

  return std::make_pair(d_sv, svDim);
}

template <typename ScalarType>
std::vector<MPSTensor> TensorNetState<ScalarType>::setupMPSFactorize(
    std::int64_t maxExtent, double absCutoff, double relCutoff,
    cutensornetTensorSVDAlgo_t algo,
    const std::optional<cutensornetStateMPSGaugeOption_t> &gauge) {
  LOG_API_TIME();
  if (m_numQubits == 0)
    return {};
  if (m_numQubits == 1) {
    // Single tensor
    MPSTensor tensor;
    tensor.extents = {2};
    HANDLE_CUDA_ERROR(
        cudaMalloc(&tensor.deviceData, 2 * sizeof(std::complex<ScalarType>)));

    return {tensor};
  }

  std::vector<MPSTensor> mpsTensors(m_numQubits);
  std::vector<std::int64_t *> extentsPtr(m_numQubits);
  for (std::size_t i = 0; i < m_numQubits; ++i) {
    if (i == 0) {
      mpsTensors[i].extents = {2, maxExtent};
      HANDLE_CUDA_ERROR(
          cudaMalloc(&mpsTensors[i].deviceData,
                     2 * maxExtent * sizeof(std::complex<ScalarType>)));
    } else if (i == m_numQubits - 1) {
      mpsTensors[i].extents = {maxExtent, 2};
      HANDLE_CUDA_ERROR(
          cudaMalloc(&mpsTensors[i].deviceData,
                     2 * maxExtent * sizeof(std::complex<ScalarType>)));
    } else {
      mpsTensors[i].extents = {maxExtent, 2, maxExtent};
      HANDLE_CUDA_ERROR(cudaMalloc(&mpsTensors[i].deviceData,
                                   2 * maxExtent * maxExtent *
                                       sizeof(std::complex<ScalarType>)));
    }
    extentsPtr[i] = mpsTensors[i].extents.data();
  }
  {
    ScopedTraceWithContext("cutensornetStateFinalizeMPS");
    // Specify the final target MPS representation (use default fortran strides)
    HANDLE_CUTN_ERROR(cutensornetStateFinalizeMPS(
        m_cutnHandle, m_quantumState, CUTENSORNET_BOUNDARY_CONDITION_OPEN,
        extentsPtr.data(), /*strides=*/nullptr));
  }
  // Set up the SVD method for truncation.
  HANDLE_CUTN_ERROR(cutensornetStateConfigure(
      m_cutnHandle, m_quantumState, CUTENSORNET_STATE_CONFIG_MPS_SVD_ALGO,
      &algo, sizeof(algo)));
  HANDLE_CUTN_ERROR(cutensornetStateConfigure(
      m_cutnHandle, m_quantumState, CUTENSORNET_STATE_CONFIG_MPS_SVD_ABS_CUTOFF,
      &absCutoff, sizeof(absCutoff)));
  HANDLE_CUTN_ERROR(cutensornetStateConfigure(
      m_cutnHandle, m_quantumState, CUTENSORNET_STATE_CONFIG_MPS_SVD_REL_CUTOFF,
      &relCutoff, sizeof(relCutoff)));
  if (gauge.has_value()) {
    cutensornetStateMPSGaugeOption_t gaugeOption = gauge.value();
    HANDLE_CUTN_ERROR(cutensornetStateConfigure(
        m_cutnHandle, m_quantumState, CUTENSORNET_STATE_CONFIG_MPS_GAUGE_OPTION,
        &gaugeOption, sizeof(gaugeOption)));
  }
  return mpsTensors;
}

template <typename ScalarType>
void TensorNetState<ScalarType>::computeMPSFactorize(
    std::vector<MPSTensor> &mpsTensors) {
  LOG_API_TIME();
  if (mpsTensors.empty())
    return;
  if (mpsTensors.size() == 1) {
    MPSTensor &tensor = mpsTensors[0];
    // Just contract all the gates to the tensor.
    // Note: if none gates, don't call `getStateVector`, which performs a
    // contraction (`Flop count is zero` error).
    const std::vector<std::complex<ScalarType>> stateVec =
        isDirty() ? getStateVector()
                  : std::vector<std::complex<ScalarType>>{1.0, 0.0};
    assert(stateVec.size() == 2);
    HANDLE_CUDA_ERROR(cudaMemcpy(tensor.deviceData, stateVec.data(),
                                 2 * sizeof(std::complex<ScalarType>),
                                 cudaMemcpyHostToDevice));
    return;
  }

  std::vector<std::int64_t *> extentsPtr(mpsTensors.size());
  std::vector<void *> allData(mpsTensors.size());
  for (std::size_t i = 0; auto &tensor : mpsTensors) {
    allData[i] = tensor.deviceData;
    extentsPtr[i] = tensor.extents.data();
    ++i;
  }

  // Prepare the MPS computation and attach workspace
  cutensornetWorkspaceDescriptor_t workDesc;

  HANDLE_CUTN_ERROR(
      cutensornetCreateWorkspaceDescriptor(m_cutnHandle, &workDesc));
  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET, "cutensornetStatePrepare");
    HANDLE_CUTN_ERROR(cutensornetStatePrepare(
        m_cutnHandle, m_quantumState, scratchPad.scratchSize, workDesc, 0));
  }
  std::int64_t worksize{0};
  HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
      m_cutnHandle, workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
      CUTENSORNET_MEMSPACE_DEVICE, CUTENSORNET_WORKSPACE_SCRATCH, &worksize));
  if (worksize <= static_cast<std::int64_t>(scratchPad.scratchSize)) {
    HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
        m_cutnHandle, workDesc, CUTENSORNET_MEMSPACE_DEVICE,
        CUTENSORNET_WORKSPACE_SCRATCH, scratchPad.d_scratch, worksize));
  } else {
    HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
    throw std::runtime_error("ERROR: Insufficient workspace size on Device!");
  }
  std::int64_t hostWorkspaceSize;
  HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
      m_cutnHandle, workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
      CUTENSORNET_MEMSPACE_HOST, CUTENSORNET_WORKSPACE_SCRATCH,
      &hostWorkspaceSize));

  void *hostWork = nullptr;
  if (hostWorkspaceSize > 0) {
    hostWork = malloc(hostWorkspaceSize);
    if (!hostWork) {
      HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
      throw std::runtime_error("Unable to allocate " +
                               std::to_string(hostWorkspaceSize) +
                               " bytes for cuTensorNet host workspace.");
    }
  }

  HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
      m_cutnHandle, workDesc, CUTENSORNET_MEMSPACE_HOST,
      CUTENSORNET_WORKSPACE_SCRATCH, hostWork, hostWorkspaceSize));

  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET, "cutensornetStateCompute");
    // Execute MPS computation
    HANDLE_CUTN_ERROR(cutensornetStateCompute(
        m_cutnHandle, m_quantumState, workDesc, extentsPtr.data(),
        /*strides=*/nullptr, allData.data(), 0));
  }

  if (hostWork)
    free(hostWork);
  HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
}

template <typename ScalarType>
std::vector<std::complex<ScalarType>>
TensorNetState<ScalarType>::getStateVector(
    const std::vector<std::int32_t> &projectedModes,
    const std::vector<std::int64_t> &projectedModeValues) {
  auto [d_sv, svDim] =
      contractStateVectorInternal(projectedModes, projectedModeValues);
  std::vector<std::complex<ScalarType>> h_sv(svDim);
  HANDLE_CUDA_ERROR(cudaMemcpy(h_sv.data(), d_sv,
                               svDim * sizeof(std::complex<ScalarType>),
                               cudaMemcpyDeviceToHost));
  // Free resources
  HANDLE_CUDA_ERROR(cudaFree(d_sv));

  return h_sv;
}

template <typename ScalarType>
std::vector<std::complex<ScalarType>>
TensorNetState<ScalarType>::computeRDM(const std::vector<std::int32_t> &qubits) {
  // Make sure that we don't overflow the memory size calculation.
  // Note: the actual limitation will depend on the system memory.
  if (qubits.size() >= 32 ||
      (1ull << (2 * qubits.size())) > std::numeric_limits<std::uint64_t>::max() /
                                          sizeof(std::complex<ScalarType>))
    throw std::runtime_error("Too many qubits are requested for reduced "
                             "density matrix contraction.");
  LOG_API_TIME();
  void *d_rdm{nullptr};
  const std::uint64_t rdmSize = 1ull << (2 * qubits.size());
  const std::uint64_t rdmSizeBytes = rdmSize * sizeof(std::complex<ScalarType>);
  HANDLE_CUDA_ERROR(cudaMalloc(&d_rdm, rdmSizeBytes));

  cutensornetStateMarginal_t marginal;
  {
    ScopedTraceWithContext("cutensornetCreateMarginal");
    HANDLE_CUTN_ERROR(cutensornetCreateMarginal(
        m_cutnHandle, m_quantumState, qubits.size(), qubits.data(),
        /*numProjectedModes*/ 0, /*projectedModes*/ nullptr,
        /*marginalTensorStrides*/ nullptr, &marginal));
  }

  {
    ScopedTraceWithContext("cutensornetMarginalConfigure");
    HANDLE_CUTN_ERROR(cutensornetMarginalConfigure(
        m_cutnHandle, marginal, CUTENSORNET_MARGINAL_CONFIG_NUM_HYPER_SAMPLES,
        &numHyperSamples, sizeof(numHyperSamples)));
  }

  // Prepare the specified quantum circuit reduced density matrix (marginal)
  cutensornetWorkspaceDescriptor_t workDesc;
  HANDLE_CUTN_ERROR(
      cutensornetCreateWorkspaceDescriptor(m_cutnHandle, &workDesc));
  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                           "cutensornetMarginalPrepare");
    HANDLE_CUTN_ERROR(cutensornetMarginalPrepare(
        m_cutnHandle, marginal, scratchPad.scratchSize, workDesc, 0));
  }
  // Attach the workspace buffer
  std::int64_t worksize{0};
  HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
      m_cutnHandle, workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
      CUTENSORNET_MEMSPACE_DEVICE, CUTENSORNET_WORKSPACE_SCRATCH, &worksize));
  if (worksize <= static_cast<std::int64_t>(scratchPad.scratchSize)) {
    HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
        m_cutnHandle, workDesc, CUTENSORNET_MEMSPACE_DEVICE,
        CUTENSORNET_WORKSPACE_SCRATCH, scratchPad.d_scratch, worksize));
  } else {
    HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
    HANDLE_CUTN_ERROR(cutensornetDestroyMarginal(marginal));
    HANDLE_CUDA_ERROR(cudaFree(d_rdm));
    throw std::runtime_error("ERROR: Insufficient workspace size on Device!");
  }
  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                           "cutensornetMarginalCompute");
    // Compute the specified quantum circuit reduced density matrix (marginal)
    HANDLE_CUTN_ERROR(cutensornetMarginalCompute(m_cutnHandle, marginal,
                                                 nullptr, workDesc, d_rdm, 0));
  }
  std::vector<std::complex<ScalarType>> h_rdm(rdmSize);
  HANDLE_CUDA_ERROR(
      cudaMemcpy(h_rdm.data(), d_rdm, rdmSizeBytes, cudaMemcpyDeviceToHost));

  // Clean up
  HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(workDesc));
  HANDLE_CUTN_ERROR(cutensornetDestroyMarginal(marginal));
  HANDLE_CUDA_ERROR(cudaFree(d_rdm));

  return h_rdm;
}

// Returns MPS tensors (device mems)
// Note: user needs to clean up these tensors
template <typename ScalarType>
std::vector<MPSTensor> TensorNetState<ScalarType>::factorizeMPS(
    std::int64_t maxExtent, double absCutoff, double relCutoff,
    cutensornetTensorSVDAlgo_t algo,
    const std::optional<cutensornetStateMPSGaugeOption_t> &gauge) {
  LOG_API_TIME();
  auto mpsTensors =
      setupMPSFactorize(maxExtent, absCutoff, relCutoff, algo, gauge);
  computeMPSFactorize(mpsTensors);
  return mpsTensors;
}

template <typename ScalarType>
std::vector<std::complex<ScalarType>>
TensorNetState<ScalarType>::computeExpVals(
    const std::vector<cudaq::spin_op_term> &product_terms,
    const std::optional<std::size_t> &numberTrajectories,
    bool groupByLightCone) {
  LOG_API_TIME();
  if (product_terms.empty())
    return {};

  constexpr std::complex<ScalarType> PauliI_h[4] = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};

  constexpr std::complex<ScalarType> PauliX_h[4]{
      {0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}};

  constexpr std::complex<ScalarType> PauliY_h[4]{
      {0.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}, {0.0, 0.0}};

  constexpr std::complex<ScalarType> PauliZ_h[4]{
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}};

  const auto pauliMatrix = [&](cudaq::pauli p) {
    switch (p) {
    case cudaq::pauli::X:
      return PauliX_h;
    case cudaq::pauli::Y:
      return PauliY_h;
    case cudaq::pauli::Z:
      return PauliZ_h;
    default:
      return PauliI_h;
    }
  };

  // The path is found once for a placeholder operator on a fixed set of
  // qubits, then reused for all the terms in the group by replacing the
  // operator data. Terms whose lightcones (the gates that can affect them)
  // span the same qubits share a group, so the lightcone simplification is
  // kept. Otherwise, there is one group on all the qubits.
  using QubitIds = std::vector<std::int32_t>;
  struct TermGroup {
    // Union of the qubits that the terms act on.
    std::set<std::int32_t> qubits;
    std::vector<std::size_t> termIds;
  };
  // Qubits in the lightcone (a flag for each qubit) -> group
  std::map<std::vector<bool>, TermGroup> termGroups;
  std::map<QubitIds, std::vector<bool>> lightConeQubitsOfSupport;
  const auto lightConeQubits = [&](const QubitIds &support) {
    std::vector<bool> qubitInCone(getNumQubits(), false);
    for (const auto q : support)
      qubitInCone[q] = true;
    const auto touchesCone = [&](const QubitIds &qubits) {
      return std::any_of(qubits.begin(), qubits.end(),
                         [&](auto q) { return qubitInCone[q]; });
    };
    for (std::size_t i = m_tensorOps.size(); i-- > 0;) {
      const auto &op = m_tensorOps[i];
      if (!touchesCone(op.targetQubitIds) && !touchesCone(op.controlQubitIds))
        continue;
      for (const auto q : op.targetQubitIds)
        qubitInCone[q] = true;
      for (const auto q : op.controlQubitIds)
        qubitInCone[q] = true;
    }
    return qubitInCone;
  };

  std::vector<std::complex<ScalarType>> allExpVals(product_terms.size());
  for (std::size_t i = 0; i < product_terms.size(); ++i) {
    const auto &prod = product_terms[i];
    assert(prod.is_canonicalized());
    QubitIds support;
    for (const auto &p : prod)
      if (p.as_pauli() != cudaq::pauli::I)
        support.emplace_back(static_cast<std::int32_t>(p.target()));
    if (support.empty()) {
      // Identity term
      const std::complex<double> coeff = prod.evaluate_coefficient();
      allExpVals[i] = std::complex<ScalarType>(coeff.real(), coeff.imag());
      continue;
    }
    std::vector<bool> groupKey;
    if (groupByLightCone) {
      auto iter = lightConeQubitsOfSupport.find(support);
      if (iter == lightConeQubitsOfSupport.end())
        iter =
            lightConeQubitsOfSupport.emplace(support, lightConeQubits(support))
                .first;
      groupKey = iter->second;
    }
    auto &group = termGroups[groupKey];
    group.termIds.emplace_back(i);
    group.qubits.insert(support.begin(), support.end());
  }
  if (termGroups.empty())
    return allExpVals;
  if (!groupByLightCone) {
    auto &qubits = termGroups.begin()->second.qubits;
    for (std::size_t q = 0; q < getNumQubits(); ++q)
      qubits.insert(q);
  }

  std::size_t maxNumQubits = 0;
  for (const auto &[key, group] : termGroups)
    maxNumQubits = std::max(maxNumQubits, group.qubits.size());

  // Placeholder for the Pauli matrices (one slot per qubit), shared by all the
  // groups.
  constexpr int ALIGNMENT_BYTES = 256;
  constexpr int PAULI_ARRAY_SIZE_BYTES = 4 * sizeof(std::complex<ScalarType>);
  const std::size_t placeHolderArraySize = ALIGNMENT_BYTES * maxNumQubits;
  std::vector<char> pauliMats_h(placeHolderArraySize);
  void *pauliMats_d{nullptr};
  HANDLE_CUDA_ERROR(cudaMalloc(&pauliMats_d, placeHolderArraySize));

  const std::vector<std::int64_t> qubitDims(getNumQubits(), 2);
  for (const auto &[key, group] : termGroups) {
    const QubitIds qubits(group.qubits.begin(), group.qubits.end());
    std::vector<const void *> pauliTensorData;
    std::vector<const std::int32_t *> dataStateModes;
    pauliTensorData.reserve(qubits.size());
    dataStateModes.reserve(qubits.size());
    for (std::size_t i = 0; i < qubits.size(); ++i) {
      pauliTensorData.emplace_back(static_cast<char *>(pauliMats_d) +
                                   ALIGNMENT_BYTES * i);
      dataStateModes.emplace_back(&qubits[i]);
    }
    const std::vector<std::int32_t> numModes(qubits.size(), 1);

    cutensornetNetworkOperator_t cutnNetworkOperator;
    HANDLE_CUTN_ERROR(cutensornetCreateNetworkOperator(
        m_cutnHandle, getNumQubits(), qubitDims.data(), cudaDataType,
        &cutnNetworkOperator));
    std::int64_t id;
    const cuDoubleComplex termCoeff{1.0, 0.0};
    HANDLE_CUTN_ERROR(cutensornetNetworkOperatorAppendProduct(
        m_cutnHandle, cutnNetworkOperator, termCoeff, pauliTensorData.size(),
        numModes.data(), dataStateModes.data(),
        /*tensorModeStrides*/ nullptr, pauliTensorData.data(), &id));

    // A path that is reused is worth a search without a time limit.
    auto plan = prepareExpVal(cutnNetworkOperator,
                              /*thoroughPathFinding*/ group.termIds.size() > 1);

    for (const auto termId : group.termIds) {
      const auto &prod = product_terms[termId];
      // Load the Pauli matrices of this term (identity where it doesn't act).
      auto opIter = prod.begin();
      for (std::size_t i = 0; i < qubits.size(); ++i) {
        while (opIter != prod.end() &&
               static_cast<std::int32_t>((*opIter).target()) < qubits[i])
          ++opIter;
        const bool actsOnQubit =
            opIter != prod.end() &&
            static_cast<std::int32_t>((*opIter).target()) == qubits[i];
        std::memcpy(
            pauliMats_h.data() + i * ALIGNMENT_BYTES,
            pauliMatrix(actsOnQubit ? (*opIter).as_pauli() : cudaq::pauli::I),
            PAULI_ARRAY_SIZE_BYTES);
      }
      HANDLE_CUDA_ERROR(cudaMemcpy(pauliMats_d, pauliMats_h.data(),
                                   ALIGNMENT_BYTES * qubits.size(),
                                   cudaMemcpyHostToDevice));
      const std::complex<double> coeff = prod.evaluate_coefficient();
      allExpVals[termId] = computeExpVal(plan, numberTrajectories) *
                           std::complex<ScalarType>(coeff.real(), coeff.imag());
    }

    destroyExpVal(plan);
    HANDLE_CUTN_ERROR(cutensornetDestroyNetworkOperator(cutnNetworkOperator));
  }

  HANDLE_CUDA_ERROR(cudaFree(pauliMats_d));
  return allExpVals;
}

template <typename ScalarType>
typename TensorNetState<ScalarType>::ExpectationPlan
TensorNetState<ScalarType>::prepareExpVal(
    cutensornetNetworkOperator_t tensorNetworkOperator,
    bool thoroughPathFinding) {
  LOG_API_TIME();
  ExpectationPlan plan;
  // Step 1: create
  {
    ScopedTraceWithContext("cutensornetCreateExpectation");
    HANDLE_CUTN_ERROR(cutensornetCreateExpectation(m_cutnHandle, m_quantumState,
                                                   tensorNetworkOperator,
                                                   &plan.expectation));
  }
  // Step 2: configure
  {
    ScopedTraceWithContext("cutensornetExpectationConfigure");
    HANDLE_CUTN_ERROR(cutensornetExpectationConfigure(
        m_cutnHandle, plan.expectation,
        CUTENSORNET_EXPECTATION_CONFIG_NUM_HYPER_SAMPLES, &numHyperSamples,
        sizeof(numHyperSamples)));
  }

  // Step 3: Prepare
  HANDLE_CUTN_ERROR(
      cutensornetCreateWorkspaceDescriptor(m_cutnHandle, &plan.workDesc));
  {
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                           "cutensornetExpectationPrepare");
    // The path-finding time limit can only be lifted via this environment
    // variable.
    constexpr const char *smartOptionEnv =
        "CUTENSORNET_CONTRACTION_OPTIMIZER_CONFIG_SMART_OPTION";
    std::optional<std::string> prevSmartOption;
    if (thoroughPathFinding) {
      if (const char *prev = std::getenv(smartOptionEnv))
        prevSmartOption = prev;
      setenv(smartOptionEnv, "0", 1);
    }
    const auto status = cutensornetExpectationPrepare(
        m_cutnHandle, plan.expectation, scratchPad.scratchSize, plan.workDesc,
        /*cudaStream*/ 0);
    if (thoroughPathFinding) {
      if (prevSmartOption)
        setenv(smartOptionEnv, prevSmartOption->c_str(), 1);
      else
        unsetenv(smartOptionEnv);
    }
    HANDLE_CUTN_ERROR(status);
  }

  HANDLE_CUTN_ERROR(cutensornetExpectationGetInfo(
      m_cutnHandle, plan.expectation, CUTENSORNET_EXPECTATION_INFO_FLOPS,
      &plan.flops, sizeof(plan.flops)));
  CUDAQ_INFO("Total flop count = {} GFlop.", (plan.flops / 1e9));

  // Attach the workspace buffer
  std::int64_t worksize{0};
  HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
      m_cutnHandle, plan.workDesc, CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
      CUTENSORNET_MEMSPACE_DEVICE, CUTENSORNET_WORKSPACE_SCRATCH, &worksize));
  if (worksize <= static_cast<std::int64_t>(scratchPad.scratchSize)) {
    HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
        m_cutnHandle, plan.workDesc, CUTENSORNET_MEMSPACE_DEVICE,
        CUTENSORNET_WORKSPACE_SCRATCH, scratchPad.d_scratch, worksize));
  } else {
    destroyExpVal(plan);
    throw std::runtime_error("ERROR: Insufficient workspace size on Device!");
  }
  return plan;
}

template <typename ScalarType>
std::complex<ScalarType> TensorNetState<ScalarType>::computeExpVal(
    const ExpectationPlan &plan,
    const std::optional<std::size_t> &numberTrajectories) {
  const std::size_t numObserveTrajectories = [&]() -> std::size_t {
    if (!m_hasNoiseChannel)
      return 1;
    if (numberTrajectories.has_value())
      return numberTrajectories.value();
    return g_numberTrajectoriesForObserve;
  }();

  std::complex<ScalarType> expVal = 0.0;
  for (std::size_t trajId = 0; trajId < numObserveTrajectories; ++trajId) {
    std::complex<ScalarType> result;
    ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                           "cutensornetExpectationCompute");
    HANDLE_CUTN_ERROR(cutensornetExpectationCompute(
        m_cutnHandle, plan.expectation, plan.workDesc, &result,
        /*stateNorm*/ nullptr,
        /*cudaStream*/ 0));
    expVal += (result / static_cast<ScalarType>(numObserveTrajectories));
  }
  return expVal;
}

template <typename ScalarType>
void TensorNetState<ScalarType>::destroyExpVal(ExpectationPlan &plan) {
  if (plan.expectation)
    HANDLE_CUTN_ERROR(cutensornetDestroyExpectation(plan.expectation));
  if (plan.workDesc)
    HANDLE_CUTN_ERROR(cutensornetDestroyWorkspaceDescriptor(plan.workDesc));
  plan = ExpectationPlan{};
}

template <typename ScalarType>
std::complex<ScalarType> TensorNetState<ScalarType>::computeExpVal(
    cutensornetNetworkOperator_t tensorNetworkOperator,
    const std::optional<std::size_t> &numberTrajectories) {
  auto plan = prepareExpVal(tensorNetworkOperator);
  const auto expVal = computeExpVal(plan, numberTrajectories);
  destroyExpVal(plan);
  return expVal;
}

template <typename ScalarType>
std::unique_ptr<TensorNetState<ScalarType>>
TensorNetState<ScalarType>::createUpdatable(
    const TensorNetState &other, const std::vector<bool> *mutableOps) {
  LOG_API_TIME();
  if (other.m_hasNoiseChannel)
    throw std::invalid_argument(
        "Cannot create an updatable state from a state with noise channels.");
  assert(!mutableOps || mutableOps->size() == other.m_tensorOps.size());
  auto state = std::make_unique<TensorNetState>(
      other.m_numQubits, other.scratchPad, other.m_cutnHandle,
      other.m_randomEngine);
  state->m_updatable = true;
  state->m_tensorOps.reserve(other.m_tensorOps.size());
  state->m_tensorOpIds.reserve(other.m_tensorOps.size());
  state->m_tensorOpMutable.reserve(other.m_tensorOps.size());
  for (std::size_t i = 0; i < other.m_tensorOps.size(); ++i) {
    const auto &op = other.m_tensorOps[i];
    state->m_applyMutable = !mutableOps || (*mutableOps)[i];
    if (op.isUnitary)
      state->applyGate(op.controlQubitIds, op.targetQubitIds, op.deviceData,
                       op.isAdjoint);
    else
      state->applyQubitProjector(op.deviceData, op.targetQubitIds);
  }
  // Keep the tensor data alive.
  state->m_tempDevicePtrs = other.m_tempDevicePtrs;
  return state;
}

template <typename ScalarType>
bool TensorNetState<ScalarType>::canUpdateFrom(
    const TensorNetState &other) const {
  if (!m_updatable || !hasSameStructure(other))
    return false;
  for (std::size_t i = 0; i < m_tensorOps.size(); ++i)
    if (!m_tensorOpMutable[i] &&
        m_tensorOps[i].deviceData != other.m_tensorOps[i].deviceData)
      return false;
  return true;
}

template <typename ScalarType>
bool TensorNetState<ScalarType>::hasSameStructure(
    const TensorNetState &other) const {
  if (m_numQubits != other.m_numQubits ||
      m_hasNoiseChannel != other.m_hasNoiseChannel ||
      m_tensorOps.size() != other.m_tensorOps.size())
    return false;
  return std::equal(
      m_tensorOps.begin(), m_tensorOps.end(), other.m_tensorOps.begin(),
      [](const AppliedTensorOp &a, const AppliedTensorOp &b) {
        return a.isUnitary == b.isUnitary && a.isAdjoint == b.isAdjoint &&
               a.noiseChannel.has_value() == b.noiseChannel.has_value() &&
               a.targetQubitIds == b.targetQubitIds &&
               a.controlQubitIds == b.controlQubitIds;
      });
}

template <typename ScalarType>
void TensorNetState<ScalarType>::updateOpData(const TensorNetState &other) {
  assert(canUpdateFrom(other));
  // Tensor data is never modified while referenced, so an identical pointer
  // means identical data.
  for (std::size_t i = 0; i < m_tensorOps.size(); ++i) {
    auto &op = m_tensorOps[i];
    void *newData = other.m_tensorOps[i].deviceData;
    if (op.deviceData == newData)
      continue;
    HANDLE_CUTN_ERROR(cutensornetStateUpdateTensorOperator(
        m_cutnHandle, m_quantumState, m_tensorOpIds[i], newData,
        static_cast<std::int32_t>(op.isUnitary)));
    op.deviceData = newData;
  }
  // Release the previous data.
  m_tempDevicePtrs = other.m_tempDevicePtrs;
}

template <typename ScalarType>
std::unique_ptr<TensorNetState<ScalarType>>
TensorNetState<ScalarType>::createFromMpsTensors(
    const std::vector<MPSTensor> &in_mpsTensors, ScratchDeviceMem &inScratchPad,
    cutensornetHandle_t handle, std::mt19937 &randomEngine) {
  LOG_API_TIME();
  if (in_mpsTensors.empty())
    throw std::invalid_argument("Empty MPS tensor list");
  auto state = std::make_unique<TensorNetState>(
      in_mpsTensors.size(), inScratchPad, handle, randomEngine);
  std::vector<const std::int64_t *> extents;
  std::vector<void *> tensorData;
  for (const auto &tensor : in_mpsTensors) {
    extents.emplace_back(tensor.extents.data());
    tensorData.emplace_back(tensor.deviceData);
  }
  HANDLE_CUTN_ERROR(cutensornetStateInitializeMPS(
      handle, state->m_quantumState, CUTENSORNET_BOUNDARY_CONDITION_OPEN,
      extents.data(), nullptr, tensorData.data()));
  return state;
}

/// Reconstruct/initialize a tensor network state from a list of tensor
/// operators.
template <typename ScalarType>
std::unique_ptr<TensorNetState<ScalarType>>
TensorNetState<ScalarType>::createFromOpTensors(
    std::size_t numQubits, const std::vector<AppliedTensorOp> &opTensors,
    ScratchDeviceMem &inScratchPad, cutensornetHandle_t handle,
    std::mt19937 &randomEngine) {
  LOG_API_TIME();
  auto state = std::make_unique<TensorNetState>(numQubits, inScratchPad, handle,
                                                randomEngine);
  for (const auto &op : opTensors) {
    // Check for noise channel first (noise channel ops have deviceData ==
    // nullptr and noiseChannel.has_value() == true)
    if (op.noiseChannel.has_value()) {
      const bool isGeneralChannel = op.noiseChannel->tensorData.size() !=
                                    op.noiseChannel->probabilities.size();
      if (isGeneralChannel) {
        state->applyGeneralChannel(op.targetQubitIds,
                                   op.noiseChannel->tensorData);
      } else {
        state->applyUnitaryChannel(op.targetQubitIds,
                                   op.noiseChannel->tensorData,
                                   op.noiseChannel->probabilities);
      }
    } else if (op.isUnitary) {
      state->applyGate(op.controlQubitIds, op.targetQubitIds, op.deviceData,
                       op.isAdjoint);
    } else {
      state->applyQubitProjector(op.deviceData, op.targetQubitIds);
    }
  }

  return state;
}

template <typename ScalarType>
std::vector<std::complex<ScalarType>>
TensorNetState<ScalarType>::reverseQubitOrder(
    std::span<std::complex<ScalarType>> stateVec) {
  std::vector<std::complex<ScalarType>> ket(stateVec.size());
  const std::size_t numQubits = std::log2(stateVec.size());
  for (std::size_t i = 0; i < stateVec.size(); ++i) {
    std::bitset<64> bs(i);
    std::string bitStr = bs.to_string();
    std::reverse(bitStr.begin(), bitStr.end());
    bitStr = bitStr.substr(0, numQubits);
    ket[std::stoull(bitStr, nullptr, 2)] = stateVec[i];
  }
  return ket;
}

template <typename ScalarType>
bool TensorNetState<ScalarType>::hasGeneralChannelApplied() const {
  for (const auto &op : m_tensorOps)
    if (op.noiseChannel.has_value() && op.noiseChannel->probabilities.empty())
      return true;

  return false;
}

template <typename ScalarType>
void TensorNetState<ScalarType>::applyCachedOps() {
  std::int64_t tensorId = 0;
  for (auto &op : m_tensorOps)
    if (op.deviceData) {
      if (op.controlQubitIds.empty()) {
        HANDLE_CUTN_ERROR(cutensornetStateApplyTensorOperator(
            m_cutnHandle, m_quantumState, op.targetQubitIds.size(),
            op.targetQubitIds.data(), op.deviceData, nullptr, /*immutable*/ 1,
            /*adjoint*/ static_cast<std::int32_t>(op.isAdjoint),
            /*unitary*/ static_cast<std::int32_t>(op.isUnitary), &tensorId));
      } else {
        HANDLE_CUTN_ERROR(cutensornetStateApplyControlledTensorOperator(
            m_cutnHandle, m_quantumState,
            /*numControlModes=*/op.controlQubitIds.size(),
            /*stateControlModes=*/op.controlQubitIds.data(),
            /*stateControlValues=*/nullptr,
            /*numTargetModes*/ op.targetQubitIds.size(),
            /*stateTargetModes*/ op.targetQubitIds.data(), op.deviceData,
            nullptr,
            /*immutable*/ 1,
            /*adjoint*/ static_cast<std::int32_t>(op.isAdjoint),
            /*unitary*/ static_cast<std::int32_t>(op.isUnitary), &m_tensorId));
      }
    } else if (op.noiseChannel.has_value()) {
      const bool isGeneralChannel = op.noiseChannel->tensorData.size() !=
                                    op.noiseChannel->probabilities.size();
      if (isGeneralChannel) {
        HANDLE_CUTN_ERROR(cutensornetStateApplyGeneralChannel(
            m_cutnHandle, m_quantumState,
            /*numStateModes=*/op.targetQubitIds.size(),
            /*stateModes=*/op.targetQubitIds.data(),
            /*numTensors=*/op.noiseChannel->tensorData.size(),
            /*tensorData=*/op.noiseChannel->tensorData.data(),
            /*tensorModeStrides=*/nullptr, &m_tensorId));
      } else {
        HANDLE_CUTN_ERROR(cutensornetStateApplyUnitaryChannel(
            m_cutnHandle, m_quantumState,
            /*numStateModes=*/op.targetQubitIds.size(),
            /*stateModes=*/op.targetQubitIds.data(),
            /*numTensors=*/op.noiseChannel->tensorData.size(),
            /*tensorData=*/op.noiseChannel->tensorData.data(),
            /*tensorModeStrides=*/nullptr,
            /*probabilities=*/op.noiseChannel->probabilities.data(),
            &m_tensorId));
      }
    } else {
      throw std::runtime_error("Invalid AppliedTensorOp encountered.");
    }
}

template <typename ScalarType>
void TensorNetState<ScalarType>::setZeroState() {
  LOG_API_TIME();
  // Destroy the current quantum circuit state
  HANDLE_CUTN_ERROR(cutensornetDestroyState(m_quantumState));
  const std::vector<std::int64_t> qubitDims(m_numQubits, 2);
  // Re-create the state
  HANDLE_CUTN_ERROR(cutensornetCreateState(
      m_cutnHandle, CUTENSORNET_STATE_PURITY_PURE, m_numQubits,
      qubitDims.data(), cudaDataType, &m_quantumState));
}

template <typename ScalarType>
std::unique_ptr<TensorNetState<ScalarType>>
TensorNetState<ScalarType>::createFromStateVector(
    std::span<std::complex<ScalarType>> stateVec,
    ScratchDeviceMem &inScratchPad, cutensornetHandle_t handle,
    std::mt19937 &randomEngine) {
  LOG_API_TIME();
  const std::size_t numQubits = std::log2(stateVec.size());
  auto state = std::make_unique<TensorNetState>(numQubits, inScratchPad, handle,
                                                randomEngine);

  // Support initializing the tensor network in a specific state vector state.
  // Note: this is not intended for large state vector but for relatively small
  // number of qubits. The purpose is to support sub-state (e.g., a portion of
  // the qubit register) initialization. For full state re-initialization, the
  // previous state should be in the tensor network form. Construct the state
  // projector matrix
  // FIXME: use CUDA toolkit, e.g., cuBlas, to construct this projector matrix.
  // Reverse the qubit order to match cutensornet convention
  auto newStateVec = reverseQubitOrder(stateVec);
  auto ket =
      Eigen::Map<Eigen::Vector<std::complex<ScalarType>, Eigen::Dynamic>>(
          newStateVec.data(), newStateVec.size());
  Eigen::Vector<std::complex<ScalarType>, Eigen::Dynamic> initState =
      Eigen::Vector<std::complex<ScalarType>, Eigen::Dynamic>::Zero(
          stateVec.size());
  initState(0) = std::complex<ScalarType>{1.0, 0.0};
  Eigen::Matrix<std::complex<ScalarType>, Eigen::Dynamic, Eigen::Dynamic>
      stateVecProj = ket * initState.transpose();
  assert(static_cast<std::size_t>(stateVecProj.size()) ==
         stateVec.size() * stateVec.size());
  stateVecProj.transposeInPlace();
  void *d_proj{nullptr};
  HANDLE_CUDA_ERROR(cudaMalloc(&d_proj, stateVecProj.size() *
                                            sizeof(std::complex<ScalarType>)));
  HANDLE_CUDA_ERROR(
      cudaMemcpy(d_proj, stateVecProj.data(),
                 stateVecProj.size() * sizeof(std::complex<ScalarType>),
                 cudaMemcpyHostToDevice));

  std::vector<std::int32_t> qubitIdx(numQubits);
  std::iota(qubitIdx.begin(), qubitIdx.end(), 0);
  // Project the state to the input state.
  state->applyQubitProjector(d_proj, qubitIdx);
  state->m_tempDevicePtrs.emplace_back(d_proj, TempDevicePtrDeleter{});
  return state;
}

template <typename ScalarType>
TensorNetState<ScalarType>::~TensorNetState() {
  // Destroy the quantum circuit state
  HANDLE_CUTN_ERROR(cutensornetDestroyState(m_quantumState));
  m_tempDevicePtrs.clear();
}

} // namespace nvqir
