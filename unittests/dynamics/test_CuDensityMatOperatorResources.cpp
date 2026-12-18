/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Regression tests for the host-RAM leak in the dynamics target. The converter
// used to keep every operator term, elementary operator and callback context
// it created until it was destroyed, so operators built and discarded in a
// loop accumulated on the heap. Each operator is now owned by a single
// `CuDensityMatOperator`, which releases its resources when it is destroyed.
// The stepper or expectation that uses the operator takes that ownership.

#include "CuDensityMatContext.h"
#include "CuDensityMatExpectation.h"
#include "CuDensityMatOpConverter.h"
#include "CuDensityMatTimeStepper.h"
#include "test_Mocks.h"
#include <CuDensityMatErrorHandling.h>
#include <complex>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__GLIBC__)
#include <features.h>
#if __GLIBC_PREREQ(2, 33)
#include <malloc.h>
#define CUDAQ_TEST_HAS_MALLINFO2 1
#endif
#endif

using namespace cudaq;

namespace {

using Parameters = std::unordered_map<std::string, std::complex<double>>;

// A time-dependent operator, so that the converter wraps a scalar callback
// and records its context.
sum_op<matrix_handler> timeDependentOp() {
  auto function = [](const Parameters &parameters) {
    auto entry = parameters.find("alpha");
    if (entry == parameters.end())
      throw std::runtime_error("Cannot find value of parameter alpha");
    return entry->second;
  };
  product_op<matrix_handler> term =
      scalar_operator(function) * boson_op::create(0);
  return sum_op<matrix_handler>(term);
}

#ifdef CUDAQ_TEST_HAS_MALLINFO2
// Bytes currently allocated from the C heap (in use, not merely reserved).
std::int64_t heapInUseBytes() {
  return static_cast<std::int64_t>(mallinfo2().uordblks);
}
#endif

} // namespace

class CuDensityMatOperatorResourcesTest : public ::testing::Test {
protected:
  cudensitymatHandle_t handle_{nullptr};

  void SetUp() override { HANDLE_CUDM_ERROR(cudensitymatCreate(&handle_)); }

  void TearDown() override { HANDLE_CUDM_ERROR(cudensitymatDestroy(handle_)); }
};

// Each operator owns exactly what was built for it. Nothing from an earlier
// operator is carried over into a later one.
TEST_F(CuDensityMatOperatorResourcesTest, OperatorOwnsOnlyItsOwnResources) {
  const std::vector<std::int64_t> dims = {4};
  const Parameters params{{"alpha", {2.0, 3.0}}};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();

  auto timeDependent =
      converter.convertToCudensitymatOperator(params, timeDependentOp(), dims);
  EXPECT_FALSE(timeDependent->resources().operatorTerms.empty());
  EXPECT_FALSE(timeDependent->resources().elementaryOperators.empty());
  EXPECT_FALSE(timeDependent->resources().scalarCallbacks.empty());

  // A constant operator needs no callback contexts. If the converter had kept
  // the previous operator's contexts, this operator would still hold them.
  auto number = matrix_op::number(0);
  auto constant = converter.convertToCudensitymatOperator({}, number, dims);
  EXPECT_TRUE(constant->resources().scalarCallbacks.empty());
  EXPECT_TRUE(constant->resources().tensorCallbacks.empty());
}

// Regression test for the leak itself. Each stepper built from the same
// converter used to keep its operator, terms, elementary operators and
// callback contexts on the heap. Building and destroying many steppers must
// not grow the heap. A single leaked iteration keeps several hundred bytes,
// so the allowance below is far smaller than what a leak would produce.
TEST_F(CuDensityMatOperatorResourcesTest, TimeStepperLoopDoesNotLeakHeap) {
#ifndef CUDAQ_TEST_HAS_MALLINFO2
  GTEST_SKIP() << "heap accounting needs glibc >= 2.33 (mallinfo2)";
#else
  constexpr int kWarmup = 50;
  constexpr int kIterations = 1000;
  constexpr std::int64_t kAllowedGrowthBytes = 64 * 1024;

  const std::vector<std::int64_t> dims = {4};
  const Parameters params{{"alpha", {2.0, 3.0}}};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();

  auto build = [&]() {
    auto cudmOp = converter.convertToCudensitymatOperator(
        params, timeDependentOp(), dims);
    CuDensityMatTimeStepper stepper(handle_, std::move(cudmOp));
  };

  // Warm up first so that lazily initialised library state is not counted.
  for (int i = 0; i < kWarmup; ++i)
    build();

  const std::int64_t before = heapInUseBytes();
  for (int i = 0; i < kIterations; ++i)
    build();
  const std::int64_t growth = heapInUseBytes() - before;

  EXPECT_LE(growth, kAllowedGrowthBytes)
      << "heap grew by " << growth << " bytes over " << kIterations
      << " time steppers";
#endif
}

// Same check for expectations, which own their operator in the same way.
TEST_F(CuDensityMatOperatorResourcesTest, ExpectationLoopDoesNotLeakHeap) {
#ifndef CUDAQ_TEST_HAS_MALLINFO2
  GTEST_SKIP() << "heap accounting needs glibc >= 2.33 (mallinfo2)";
#else
  constexpr int kWarmup = 50;
  constexpr int kIterations = 1000;
  constexpr std::int64_t kAllowedGrowthBytes = 64 * 1024;

  const std::vector<std::int64_t> dims = {10};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();
  auto obs = matrix_op::number(0);

  auto build = [&]() {
    auto cudmOp = converter.convertToCudensitymatOperator({}, obs, dims);
    CuDensityMatExpectation expectation(handle_, std::move(cudmOp));
  };

  for (int i = 0; i < kWarmup; ++i)
    build();

  const std::int64_t before = heapInUseBytes();
  for (int i = 0; i < kIterations; ++i)
    build();
  const std::int64_t growth = heapInUseBytes() - before;

  EXPECT_LE(growth, kAllowedGrowthBytes)
      << "heap grew by " << growth << " bytes over " << kIterations
      << " expectations";
#endif
}

// The expectation's move constructor must transfer its operator exactly once.
// Growing a vector moves its elements, so this forces several reallocations.
// A resource released twice, or never, shows up as a crash or as a sanitizer
// error when the vector is destroyed.
TEST_F(CuDensityMatOperatorResourcesTest, ExpectationMovesKeepOwnership) {
  const std::vector<std::int64_t> dims = {10};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();
  auto obs = matrix_op::number(0);

  std::vector<CuDensityMatExpectation> expectations;
  for (int i = 0; i < 32; ++i) {
    expectations.emplace_back(
        handle_, converter.convertToCudensitymatOperator({}, obs, dims));
  }
  EXPECT_EQ(expectations.size(), 32u);
}

// A Liouvillian that fails after its Hamiltonian terms were built must release
// them, not only its operator. The batched collapse operators below have
// product terms on different degrees, which is only detected after the
// Hamiltonian has been appended.
TEST_F(CuDensityMatOperatorResourcesTest,
       FailedLiouvillianReleasesBuiltTermsHeap) {
#ifndef CUDAQ_TEST_HAS_MALLINFO2
  GTEST_SKIP() << "heap accounting needs glibc >= 2.33 (mallinfo2)";
#else
  constexpr int kWarmup = 50;
  constexpr int kIterations = 1000;
  constexpr std::int64_t kAllowedGrowthBytes = 64 * 1024;

  const std::vector<std::int64_t> dims = {2, 2};
  auto &converter = dynamics::Context::getCurrentContext()->getOpConverter();
  sum_op<matrix_handler> ham(0.5 * spin_op::z(0));
  sum_op<matrix_handler> collapseOp(boson_op::annihilate(0) +
                                    boson_op::annihilate(1));

  auto build = [&]() {
    EXPECT_THROW(converter.constructLiouvillian(
                     {ham, ham}, {{collapseOp}, {collapseOp}}, dims, {}, true),
                 std::invalid_argument);
  };

  for (int i = 0; i < kWarmup; ++i)
    build();

  const std::int64_t before = heapInUseBytes();
  for (int i = 0; i < kIterations; ++i)
    build();
  const std::int64_t growth = heapInUseBytes() - before;

  EXPECT_LE(growth, kAllowedGrowthBytes)
      << "heap grew by " << growth << " bytes over " << kIterations
      << " failed Liouvillians";
#endif
}
