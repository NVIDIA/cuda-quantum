/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include <cmath>

// Repeated `cudaq::observe` calls on circuits of the same structure reuse the
// contraction plan.

#ifdef CUDAQ_SIMULATION_SCALAR_FP32
static constexpr double tol = 1e-4;
#else
static constexpr double tol = 1e-8;
#endif

CUDAQ_TEST(TensorNetObservePlanTester, checkNewAngles) {
  auto kernel = [](double theta) __qpu__ {
    cudaq::qvector q(2);
    ry(theta, q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
  };
  // Includes an identity term.
  const auto ham = cudaq::spin_op::z(0) +
                   0.5 * cudaq::spin_op::x(0) * cudaq::spin_op::x(1) +
                   2.0 * cudaq::spin_op::z(0) * cudaq::spin_op::z(1) +
                   0.25 * cudaq::spin_op::i(0);
  for (const double theta : {0.0, 0.3, -1.2, 2.5, 0.3, M_PI}) {
    const double expected = std::cos(theta) + 0.5 * std::sin(theta) + 2.25;
    EXPECT_NEAR(cudaq::observe(kernel, ham, theta).expectation(), expected,
                tol);
  }
}

CUDAQ_TEST(TensorNetObservePlanTester, checkNewAnglesMultiControl) {
  // Applied as a controlled tensor operator.
  auto kernel = [](double theta) __qpu__ {
    cudaq::qvector q(3);
    x(q[0]);
    x(q[1]);
    ry<cudaq::ctrl>(theta, q[0], q[1], q[2]);
  };
  const auto ham = cudaq::spin_op::z(2);
  for (const double theta : {0.2, 1.1, -0.7, 3.0})
    EXPECT_NEAR(cudaq::observe(kernel, ham, theta).expectation(),
                std::cos(theta), tol);
}

CUDAQ_TEST(TensorNetObservePlanTester, checkInterleavedCircuitsAndObservables) {
  // More (circuit, observable) pairs than the number of plans kept.
  auto ansatz1 = [](double theta) __qpu__ {
    cudaq::qvector q(2);
    ry(theta, q[0]);
  };
  auto ansatz2 = [](double theta) __qpu__ {
    cudaq::qvector q(2);
    ry(theta, q[1]);
  };
  auto ansatz3 = [](double theta) __qpu__ {
    cudaq::qvector q(3);
    ry(theta, q[0]);
    x<cudaq::ctrl>(q[0], q[2]);
  };
  const auto z0 = cudaq::spin_op::z(0);
  const auto x0 = cudaq::spin_op::x(0);
  const auto z1 = cudaq::spin_op::z(1);
  const auto twoZ0 = 2.0 * cudaq::spin_op::z(0);
  for (int round = 0; round < 3; ++round) {
    const double theta = 0.4 + 0.5 * round;
    EXPECT_NEAR(cudaq::observe(ansatz1, z0, theta).expectation(),
                std::cos(theta), tol);
    EXPECT_NEAR(cudaq::observe(ansatz1, x0, theta).expectation(),
                std::sin(theta), tol);
    // Same terms as z0, different coefficient.
    EXPECT_NEAR(cudaq::observe(ansatz1, twoZ0, theta).expectation(),
                2.0 * std::cos(theta), tol);
    EXPECT_NEAR(cudaq::observe(ansatz2, z0, theta).expectation(), 1.0, tol);
    EXPECT_NEAR(cudaq::observe(ansatz2, z1, theta).expectation(),
                std::cos(theta), tol);
    EXPECT_NEAR(cudaq::observe(ansatz3, z0, theta).expectation(),
                std::cos(theta), tol);
  }
}

CUDAQ_TEST(TensorNetObservePlanTester, checkNewInitialState) {
  auto kernel = [](const std::vector<cudaq::complex> &init) __qpu__ {
    cudaq::qvector q(init);
    h(q[0]);
  };
  const auto ham = cudaq::spin_op::x(0);
  for (const double theta : {0.1, 0.9, -0.4, 2.2}) {
    // Qubit 0 in cos(theta/2)|0> + sin(theta/2)|1>.
    const std::vector<cudaq::complex> init{
        cudaq::complex(std::cos(theta / 2.0)),
        cudaq::complex(std::sin(theta / 2.0)), 0.0, 0.0};
    EXPECT_NEAR(cudaq::observe(kernel, ham, init).expectation(),
                std::cos(theta), tol);
  }
}
