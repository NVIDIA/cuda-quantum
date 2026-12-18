/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once
#include "CuDensityMatOpConverter.h"
#include <complex>
#include <cstdint>
#include <cudensitymat.h>
#include <memory>
#include <utility>
#include <vector>
namespace cudaq {

class CuDensityMatExpectation {
  cudensitymatHandle_t m_handle{nullptr};
  std::unique_ptr<dynamics::CuDensityMatOperator> m_hamOp;
  cudensitymatExpectation_t m_expectation{nullptr};
  cudensitymatWorkspaceDescriptor_t m_workspace{nullptr};

public:
  /// @brief Take ownership of the observable operator.
  CuDensityMatExpectation(cudensitymatHandle_t handle,
                          std::unique_ptr<dynamics::CuDensityMatOperator> op);
  /// @brief Deleted copy constructor
  CuDensityMatExpectation(const CuDensityMatExpectation &) = delete;
  /// @brief Deleted copy assignment
  CuDensityMatExpectation &operator=(const CuDensityMatExpectation &) = delete;
  CuDensityMatExpectation(CuDensityMatExpectation &&src) {
    std::swap(m_handle, src.m_handle);
    std::swap(m_hamOp, src.m_hamOp);
    std::swap(m_expectation, src.m_expectation);
    std::swap(m_workspace, src.m_workspace);
  }
  ~CuDensityMatExpectation();
  /// @brief Prepare the expectation operator for computation
  /// @param state The state to compute the expectation value
  void prepare(cudensitymatState_t state);

  /// @brief Compute the expectation value
  /// @param state The state to compute the expectation value (could be a
  /// batched state)
  /// @param time The time at which the expectation value is computed
  /// @param batchSize The batched size of the input state
  /// @return The expectation value(s)
  std::vector<std::complex<double>>
  compute(cudensitymatState_t state, double time, std::int64_t batchSize);
};

} // namespace cudaq
