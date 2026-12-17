/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once
#include "tensornet_state.h"
#include "cudaq/ptsbe/PTSBESampler.h"
#include <algorithm>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace nvqir {

/// @brief Sampler that draws the measured qubits window by window.
///
/// The probabilities of each window of qubits are computed with the qubits of
/// the previous windows projected to the values already drawn. The window size
/// trades the size of each probability tensor (2^size) against the number of
/// contractions (one for each distinct prefix in each window).
///
/// The contraction paths are found once. They remain valid when the gate
/// tensor data of the state is updated.
template <typename ScalarType = double>
class MarginalSampler {
  using DataType = std::complex<ScalarType>;

  struct Window {
    std::vector<std::int32_t> qubits;
    cutensornetStateMarginal_t marginal = nullptr;
    cutensornetWorkspaceDescriptor_t workDesc = nullptr;
  };

  cutensornetHandle_t m_cutnHandle;
  std::mt19937 &m_randomEngine;
  std::vector<Window> m_windows;
  // Probabilities of one window.
  void *m_probs_d = nullptr;
  std::vector<DataType> m_probs_h;

  void release() {
    for (auto &window : m_windows) {
      if (window.workDesc)
        cutensornetDestroyWorkspaceDescriptor(window.workDesc);
      if (window.marginal)
        cutensornetDestroyMarginal(window.marginal);
    }
    m_windows.clear();
    if (m_probs_d)
      cudaFree(m_probs_d);
    m_probs_d = nullptr;
  }

public:
  static constexpr std::size_t maxWindowSize =
      cudaq::ptsbe::detail::maxQubitBatchSize;

  /// @brief The window sizes are given as in `splitQubitBatches`.
  MarginalSampler(TensorNetState<ScalarType> &state,
                  const std::vector<std::int32_t> &measuredQubits,
                  const std::vector<std::size_t> &windowSizes,
                  std::optional<std::size_t> lastWindowSize,
                  ScratchDeviceMem &scratchPad, std::mt19937 &randomEngine)
      : m_cutnHandle(state.getInternalContext()), m_randomEngine(randomEngine) {
    LOG_API_TIME();
    const auto tooLarge = [](std::size_t size) { return size > maxWindowSize; };
    if (std::ranges::any_of(windowSizes, tooLarge) ||
        (lastWindowSize && tooLarge(*lastWindowSize)))
      throw std::invalid_argument("Invalid qubit batch size, must be at most " +
                                  std::to_string(maxWindowSize) + ".");
    const auto sizes = cudaq::ptsbe::detail::splitQubitBatches(
        measuredQubits.size(), windowSizes, lastWindowSize);
    if (sizes.empty())
      throw std::invalid_argument("No qubits to sample.");
    m_probs_h.resize(1ull << *std::ranges::max_element(sizes));
    HANDLE_CUDA_ERROR(
        cudaMalloc(&m_probs_d, m_probs_h.size() * sizeof(DataType)));
    try {
      std::vector<std::int32_t> projectedQubits;
      std::size_t begin = 0;
      for (const std::size_t size : sizes) {
        const std::size_t end = begin + size;
        auto &window = m_windows.emplace_back();
        window.qubits.assign(measuredQubits.begin() + begin,
                             measuredQubits.begin() + end);
        HANDLE_CUTN_ERROR(cutensornetCreateMarginalDiagonal(
            m_cutnHandle, state.getInternalState(), window.qubits.size(),
            window.qubits.data(), projectedQubits.size(),
            projectedQubits.data(), /*strides*/ nullptr, &window.marginal));
        HANDLE_CUTN_ERROR(cutensornetMarginalConfigure(
            m_cutnHandle, window.marginal,
            CUTENSORNET_MARGINAL_CONFIG_NUM_HYPER_SAMPLES,
            &TensorNetState<ScalarType>::numHyperSamples,
            sizeof(TensorNetState<ScalarType>::numHyperSamples)));
        HANDLE_CUTN_ERROR(cutensornetCreateWorkspaceDescriptor(
            m_cutnHandle, &window.workDesc));
        {
          ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                                 "cutensornetMarginalPrepare");
          const auto status = cutensornetMarginalPrepare(
              m_cutnHandle, window.marginal, scratchPad.scratchSize,
              window.workDesc, /*cudaStream*/ 0);
          // Fails if the scratch memory is too small. cuTensorNet then
          // returns INTERNAL_ERROR or INVALID_VALUE so any failure is
          // reported with its status.
          if (status != CUTENSORNET_STATUS_SUCCESS)
            throw std::runtime_error(
                "Failed to prepare the sampling of a batch of " +
                std::to_string(window.qubits.size()) + " qubits (" +
                cutensornetGetErrorString(status) +
                "). The scratch memory of the simulator (" +
                std::to_string(scratchPad.scratchSize) +
                " bytes) may be too small.");
        }
        std::int64_t worksize{0};
        HANDLE_CUTN_ERROR(cutensornetWorkspaceGetMemorySize(
            m_cutnHandle, window.workDesc,
            CUTENSORNET_WORKSIZE_PREF_RECOMMENDED, CUTENSORNET_MEMSPACE_DEVICE,
            CUTENSORNET_WORKSPACE_SCRATCH, &worksize));
        if (worksize > static_cast<std::int64_t>(scratchPad.scratchSize))
          throw std::runtime_error(
              "ERROR: Insufficient workspace size on Device!");
        HANDLE_CUTN_ERROR(cutensornetWorkspaceSetMemory(
            m_cutnHandle, window.workDesc, CUTENSORNET_MEMSPACE_DEVICE,
            CUTENSORNET_WORKSPACE_SCRATCH, scratchPad.d_scratch, worksize));
        projectedQubits.insert(projectedQubits.end(), window.qubits.begin(),
                               window.qubits.end());
        begin = end;
      }
    } catch (...) {
      release();
      throw;
    }
  }

  MarginalSampler(const MarginalSampler &) = delete;
  MarginalSampler &operator=(const MarginalSampler &) = delete;
  ~MarginalSampler() { release(); }

  /// @brief Draw `shots` samples of the measured qubits (in the order given at
  /// construction). If not `proportional`, every distinct prefix gets `shots`
  /// draws in each window. If given, `probabilities` gets the probability of
  /// each bit string drawn. With `lastThreshold`, the last window gives every
  /// outcome whose probability within the window is above it.
  std::unordered_map<std::string, std::size_t>
  sample(std::size_t shots, bool proportional = true,
         std::unordered_map<std::string, double> *probabilities = nullptr,
         std::optional<double> lastThreshold = std::nullopt) {
    // Bit strings drawn so far, with their number of shots.
    std::unordered_map<std::string, std::size_t> prefixes{
        {"", proportional ? shots : 1}};
    std::unordered_map<std::string, double> prefixProbs{{"", 1.0}};
    std::vector<std::int64_t> projectedValues;
    std::vector<double> weights;
    for (auto &window : m_windows) {
      const bool allOutcomes = lastThreshold && &window == &m_windows.back();
      const std::size_t numOutcomes = 1ull << window.qubits.size();
      std::unordered_map<std::string, std::size_t> extended;
      std::unordered_map<std::string, double> extendedProbs;
      for (const auto &[prefix, count] : prefixes) {
        projectedValues.assign(prefix.size(), 0);
        for (std::size_t i = 0; i < prefix.size(); ++i)
          projectedValues[i] = prefix[i] - '0';
        {
          ScopedTraceWithContext(cudaq::TIMING_TENSORNET,
                                 "cutensornetMarginalCompute");
          HANDLE_CUTN_ERROR(cutensornetMarginalCompute(
              m_cutnHandle, window.marginal,
              projectedValues.empty() ? nullptr : projectedValues.data(),
              window.workDesc, m_probs_d, /*cudaStream*/ 0));
        }
        HANDLE_CUDA_ERROR(cudaMemcpy(m_probs_h.data(), m_probs_d,
                                     numOutcomes * sizeof(DataType),
                                     cudaMemcpyDeviceToHost));
        const auto weight = [&](std::size_t i) {
          return std::max(0.0, static_cast<double>(m_probs_h[i].real()));
        };
        double total = 0.0;
        for (std::size_t i = 0; i < numOutcomes; ++i)
          total += weight(i);
        if (total <= 0.0)
          throw std::runtime_error(
              "Zero probability encountered while sampling.");
        std::string bits = prefix + std::string(window.qubits.size(), '0');
        const auto addOutcome = [&](std::size_t outcome) {
          // The first qubit of the window is the least-significant bit.
          for (std::size_t i = 0; i < window.qubits.size(); ++i)
            bits[prefix.size() + i] = ((outcome >> i) & 1) ? '1' : '0';
          extended[bits] += 1;
          if (probabilities)
            extendedProbs[bits] =
                prefixProbs.at(prefix) * weight(outcome) / total;
        };
        if (allOutcomes) {
          // Below the precision, a probability cannot be told from zero.
          const double threshold = std::max<double>(
              *lastThreshold, std::numeric_limits<ScalarType>::epsilon());
          for (std::size_t i = 0; i < numOutcomes; ++i)
            if (weight(i) / total > threshold)
              addOutcome(i);
          continue;
        }
        weights.resize(numOutcomes);
        for (std::size_t i = 0; i < numOutcomes; ++i)
          weights[i] = weight(i);
        std::discrete_distribution<std::size_t> distribution(weights.begin(),
                                                             weights.end());
        const std::size_t draws = proportional ? count : shots;
        for (std::size_t shot = 0; shot < draws; ++shot)
          addOutcome(distribution(m_randomEngine));
      }
      prefixes = std::move(extended);
      prefixProbs = std::move(extendedProbs);
    }
    if (probabilities)
      *probabilities = std::move(prefixProbs);
    return prefixes;
  }
};
} // namespace nvqir
