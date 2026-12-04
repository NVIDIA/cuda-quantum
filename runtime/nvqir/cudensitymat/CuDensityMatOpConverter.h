/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/operators.h"
#include "cudaq/operators/matrix.h"
#include <cstdint>
#include <cudensitymat.h>
#include <deque>
#include <memory>
#include <optional>
#include <type_traits>
#include <unordered_set>

namespace cudaq::dynamics {

/// @brief Context for the scalar callbacks wrapped by
/// `CuDensityMatOpConverter`.
struct ScalarCallBackContext {
  std::vector<scalar_operator> scalarOps;
  std::vector<std::string> paramNames;
  ScalarCallBackContext(const std::vector<scalar_operator> &scalar_ops,
                        const std::vector<std::string> &paramNames)
      : scalarOps(scalar_ops), paramNames(paramNames) {};
};

/// @brief Context for the tensor callbacks wrapped by
/// `CuDensityMatOpConverter`.
struct TensorCallBackContext {
  std::vector<matrix_handler> tensorOps;
  std::vector<std::string> paramNames;
  cudaq::dimension_map dimensions;

  TensorCallBackContext(const std::vector<matrix_handler> &tensor_ops,
                        const std::vector<std::string> &param_names,
                        const cudaq::dimension_map &dims)
      : tensorOps(tensor_ops), paramNames(param_names), dimensions(dims) {};
};

/// @brief Everything `CuDensityMatOpConverter` creates while building one
/// operator: operator terms, elementary operators, device buffers holding
/// their data, and the callback contexts passed to cuDensityMat.
///
/// The operator references these, so they must stay alive as long as the
/// operator itself. `CuDensityMatOperator` owns both and releases them in the
/// required order.
struct OperatorResources {
  std::unordered_set<void *> deviceBuffers;
  std::unordered_set<cudensitymatElementaryOperator_t> elementaryOperators;
  std::unordered_set<cudensitymatOperatorTerm_t> operatorTerms;
  std::deque<ScalarCallBackContext> scalarCallbacks;
  std::deque<TensorCallBackContext> tensorCallbacks;
};

/// @brief A cuDensityMat operator together with the resources it references.
///
/// Each operator has a single owner. Destroying this object releases the
/// operator first and then the resources it references, which is the order
/// cuDensityMat requires.
class CuDensityMatOperator {
public:
  /// @brief Take ownership of `op` and of the resources it references.
  CuDensityMatOperator(cudensitymatOperator_t op, OperatorResources resources);
  CuDensityMatOperator(const CuDensityMatOperator &) = delete;
  CuDensityMatOperator &operator=(const CuDensityMatOperator &) = delete;
  ~CuDensityMatOperator();

  /// @brief The cuDensityMat operator, for calls into the library.
  cudensitymatOperator_t get() const { return m_op; }
  /// @brief The resources this operator references.
  const OperatorResources &resources() const { return m_resources; }

private:
  cudensitymatOperator_t m_op;
  OperatorResources m_resources;
};

class CuDensityMatOpConverter {
public:
  CuDensityMatOpConverter(cudensitymatHandle_t handle);

  /// @brief Convert a matrix operator to a `cudensitymat` matrix operator.
  /// @param parameters The parameters of the operator.
  /// @param ops The matrix operator to convert.
  /// @param modeExtents The extents of the modes.
  /// @return The converted operator, owned by the caller.
  std::unique_ptr<CuDensityMatOperator> convertToCudensitymatOperator(
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<sum_op<cudaq::matrix_handler>> &ops,
      const std::vector<std::int64_t> &modeExtents);
  std::unique_ptr<CuDensityMatOperator> convertToCudensitymatOperator(
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const sum_op<cudaq::matrix_handler> &op,
      const std::vector<std::int64_t> &modeExtents) {
    return convertToCudensitymatOperator(
        parameters, std::vector<sum_op<cudaq::matrix_handler>>{op},
        modeExtents);
  }

  /// @brief Construct a Liouvillian operator.
  /// @param hamOperators The Hamiltonian operator.
  /// @param collapseOperators The collapse operators.
  /// @param modeExtents The extents of the modes.
  /// @param parameters The parameters of the operators.
  /// @param isMasterEquation Whether the Liouvillian is a master equation.
  /// @return The constructed Liouvillian operator, owned by the caller.
  std::unique_ptr<CuDensityMatOperator> constructLiouvillian(
      const std::vector<sum_op<cudaq::matrix_handler>> &hamOperators,
      const std::vector<std::vector<sum_op<cudaq::matrix_handler>>>
          &collapseOperators,
      const std::vector<std::int64_t> &modeExtents,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      bool isMasterEquation);
  /// @brief  Construct a Liouvillian operator from a super operator.
  /// @param superOps The super operators.
  /// @param modeExtents The extents of the modes.
  /// @param parameters The parameters of the operators.
  /// @return The constructed Liouvillian operator, owned by the caller.
  std::unique_ptr<CuDensityMatOperator> constructLiouvillian(
      const std::vector<super_op> &superOps,
      const std::vector<std::int64_t> &modeExtents,
      const std::unordered_map<std::string, std::complex<double>> &parameters);

  /// @brief Clear the current callback context
  // Callback context may contain Python objects, hence needs to be clear before
  // shutdown to prevent race condition.
  void clearCallbackContext();

  ~CuDensityMatOpConverter();

private:
  /// @brief Move the resources created for the operator being built out of the
  /// converter, so that the operator that is returned is their only owner.
  OperatorResources takePendingResources();

  /// @brief Destroys the resources collected for the operator being built.
  void discardPendingResources();

  /// @brief Discards the resources of a build that did not complete. A build
  /// declares one before its `OperatorHandle`, so that when it throws the
  /// operator is destroyed first and then the resources. After a successful
  /// build nothing is left to discard, because the resources have been moved
  /// into the returned operator.
  class FailedBuildGuard {
  public:
    explicit FailedBuildGuard(CuDensityMatOpConverter &converter)
        : m_converter(converter) {}
    FailedBuildGuard(const FailedBuildGuard &) = delete;
    FailedBuildGuard &operator=(const FailedBuildGuard &) = delete;
    ~FailedBuildGuard() { m_converter.discardPendingResources(); }

  private:
    CuDensityMatOpConverter &m_converter;
  };

  /// @brief Destroys a cuDensityMat operator that no `CuDensityMatOperator`
  /// owns yet.
  struct OperatorDeleter {
    void operator()(cudensitymatOperator_t op) const {
      if (op)
        cudensitymatDestroyOperator(op);
    }
  };

  /// @brief Owns an operator while it is being built, so that an exception
  /// thrown midway destroys it. Released into a `CuDensityMatOperator` once
  /// the operator is complete.
  using OperatorHandle =
      std::unique_ptr<std::remove_pointer_t<cudensitymatOperator_t>,
                      OperatorDeleter>;

  /// @brief Create an empty cuDensityMat operator over the given mode extents.
  OperatorHandle createOperator(const std::vector<std::int64_t> &modeExtents);

  /// @brief A dense matrix acting on a set of degrees, stored in the CUDA-Q
  /// canonical order (ascending degrees, first degree varying fastest).
  struct FusedTerm {
    std::vector<std::size_t> degrees;
    cudaq::complex_matrix matrix;
  };

  /// @brief A term `left * rho * right` acting on a set of degrees, where a
  /// missing matrix is the identity. Matrices use the `FusedTerm` order.
  struct FusedSuperoperatorTerm {
    std::vector<std::size_t> degrees;
    std::optional<cudaq::complex_matrix> left;
    std::optional<cudaq::complex_matrix> right;
  };

  /// @brief Whether an elementary operator needs a tensor callback, i.e., its
  /// matrix cannot be computed once at conversion time.
  bool requiresTensorCallback(const cudaq::matrix_handler &elemOp,
                              cudaq::dimension_map &dimensions) const;

  /// @brief Whether the operators acting on `degrees` can be summed into a
  /// single dense matrix. With `bothSides`, the matrix acts on the ket and the
  /// bra modes of `degrees`, so its dimension is squared.
  bool isFusableSubspace(const std::vector<std::size_t> &degrees,
                         const std::vector<std::int64_t> &modeExtents,
                         bool bothSides = false) const;

  /// @brief The matrix of `prodOp` on its degrees, if it is known at
  /// conversion time, its factors act on distinct degrees, and it acts on a
  /// fusible subspace.
  std::optional<FusedTerm> computeFusableProductTerm(
      const product_op<cudaq::matrix_handler> &prodOp,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents, bool bothSides = false);

  /// @brief Sum the fusible product terms of `op` (and `extraTerms`) acting on
  /// the same degrees into dense matrices. Terms acting on a subset of another
  /// group's degrees are folded into that group. Product terms that cannot be
  /// fused, or that would not benefit from fusion, are returned in
  /// `remaining`.
  std::vector<FusedTerm> fuseProductTerms(
      const sum_op<cudaq::matrix_handler> &op,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents,
      const std::vector<FusedTerm> &extraTerms,
      std::vector<product_op<cudaq::matrix_handler>> &remaining);

  /// @brief The matrix of `collapseOp` on its degrees, if it is known at
  /// conversion time and acts on a fusible subspace.
  std::optional<FusedTerm> computeFusableCollapseOperator(
      const sum_op<cudaq::matrix_handler> &collapseOp,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents, bool bothSides = false);

  /// @brief Group `terms` into windows of overlapping degrees and append each
  /// window as a single dense elementary operator acting on the ket and the
  /// bra modes of its degrees. Every term must act on a subspace that is
  /// fusible from both sides.
  void appendFusedSuperoperatorTerms(
      cudensitymatOperator_t cudmOperator,
      const std::vector<FusedSuperoperatorTerm> &terms,
      const std::vector<std::int64_t> &modeExtents);

  cudensitymatElementaryOperator_t createDenseElementaryOperator(
      const cudaq::complex_matrix &matrix,
      const std::vector<std::int64_t> &subspaceExtents);

  /// @brief The product of `factors`, in order, as a single multi-diagonal
  /// elementary operator. cuDensityMat expands the intermediate between
  /// consecutive factors on the same mode to the full mode extent, which is
  /// costly on modes distributed across ranks. Returns null unless every
  /// factor acts on the same degrees, is known at conversion time, and the
  /// product qualifies for multi-diagonal storage.
  cudensitymatElementaryOperator_t createFusedMultidiagonalOperator(
      const std::vector<cudaq::matrix_handler> &factors,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents);

  void appendFusedTerm(cudensitymatOperator_t cudmOperator,
                       const FusedTerm &fusedTerm,
                       const std::vector<std::int64_t> &modeExtents,
                       std::int32_t duality);

  cudensitymatOperatorTerm_t createBatchedProductTerm(
      const std::vector<product_op<cudaq::matrix_handler>> &prodTerms,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents);

  std::vector<std::pair<cudaq::scalar_operator, cudensitymatOperatorTerm_t>>
  convertToCudensitymat(
      const sum_op<cudaq::matrix_handler> &op,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents);
  cudensitymatElementaryOperator_t createElementaryOperator(
      const std::vector<cudaq::matrix_handler> &elemOps,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<std::int64_t> &modeExtents);
  cudensitymatOperatorTerm_t createProductOperatorTerm(
      const std::vector<cudensitymatElementaryOperator_t> &elemOps,
      const std::vector<std::int64_t> &modeExtents,
      const std::vector<std::vector<std::size_t>> &degrees,
      const std::vector<std::vector<int>> &dualModalities);

  std::vector<std::pair<std::vector<cudaq::scalar_operator>,
                        cudensitymatOperatorTerm_t>>
  computeLindbladTerms(
      const std::vector<sum_op<cudaq::matrix_handler>> &batchedCollapseOps,
      const std::vector<std::int64_t> &modeExtents,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      bool includeAntiCommutator = true);

  cudensitymatWrappedScalarCallback_t
  wrapScalarCallback(const std::vector<scalar_operator> &scalarOps,
                     const std::vector<std::string> &paramNames);
  cudensitymatWrappedTensorCallback_t
  wrapTensorCallback(const std::vector<matrix_handler> &matrixOps,
                     const std::vector<std::string> &paramNames,
                     const cudaq::dimension_map &dims);
  void appendToCudensitymatOperator(
      cudensitymatOperator_t cudmOperator,
      const std::unordered_map<std::string, std::complex<double>> &parameters,
      const std::vector<sum_op<cudaq::matrix_handler>> &ops,
      const std::vector<std::int64_t> &modeExtents, std::int32_t duality,
      const std::vector<FusedTerm> &extraFusableTerms = {});

  static std::vector<std::complex<double>>
  flattenMatrixColumnMajor(const cudaq::complex_matrix &matrix);

  static std::vector<std::vector<product_op<cudaq::matrix_handler>>>
  splitToBatch(const std::vector<sum_op<cudaq::matrix_handler>> &ops);

  void appendBatchedTermToOperator(cudensitymatOperator_t op,
                                   cudensitymatOperatorTerm_t term,
                                   const std::vector<scalar_operator> coeffs,
                                   const std::vector<std::string> &paramNames);

private:
  cudensitymatHandle_t m_handle;
  // Things that we create that need to be cleaned up.
  // Use a set so that it's safe to push pointer multiple times.
  std::unordered_set<void *> m_deviceBuffers;
  std::unordered_set<cudensitymatElementaryOperator_t> m_elementaryOperators;
  std::unordered_set<cudensitymatOperatorTerm_t> m_operatorTerms;
  std::deque<ScalarCallBackContext> m_scalarCallbacks;
  std::deque<TensorCallBackContext> m_tensorCallbacks;
  int m_minDimensionDiag = 4;
  int m_maxDiagonalsDiag = 1;
  // Largest dimension of a fused dense operator. An operator acting on both
  // sides of a density matrix has the squared dimension of its subspace.
  // Zero disables fusion.
  std::int64_t m_maxFusedDimension = 64;
};
} // namespace cudaq::dynamics
