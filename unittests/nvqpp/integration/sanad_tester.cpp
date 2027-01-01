/*******************************************************************************
 * Copyright (c) 2026-2027 SANAD Technologies.                                   *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include <cudaq.h>
#include <cudaq/optimizers.h>

CUDAQ_TEST(SanadTester, objectiveBudgetAndMeasuredResult) {
  for (int budget : {1, 2, 3, 4, 5, 10, 600}) {
    cudaq::optimizers::sanad solver;
    solver.max_eval = budget;
    solver.initial_parameters = std::vector<double>{0.3, -0.7};
    cudaq::optimizer &base = solver;
    EXPECT_FALSE(base.requiresGradients());
    std::vector<cudaq::optimization_result> observations;
    auto [value, params] = base.optimize(2, [&](const std::vector<double> &x) {
      double f = std::cos(x[0]) + 2.0 * std::sin(x[1]);
      observations.emplace_back(f, x);
      return f;
    });
    ASSERT_FALSE(observations.empty());
    EXPECT_LE(observations.size(), static_cast<std::size_t>(budget));
    EXPECT_NE(std::find(observations.begin(), observations.end(),
                        cudaq::optimization_result{value, params}),
              observations.end());
    for (const auto &[f, p] : observations)
      EXPECT_LE(value, f);
    if (budget == 600)
      EXPECT_NEAR(value, -3.0, 1e-12);
  }
}

CUDAQ_TEST(SanadTester, validatesInputsAndAssumption) {
  cudaq::optimizers::sanad solver;
  int calls = 0;
  auto objective = [&](const std::vector<double> &x) {
    ++calls;
    return std::cos(x[0]);
  };
  solver.max_eval = 0;
  EXPECT_THROW(solver.optimize(1, objective), std::invalid_argument);
  solver.max_eval.reset();
  EXPECT_THROW(solver.optimize(0, objective), std::invalid_argument);
  solver.lower_bounds = std::vector<double>{-1.0};
  EXPECT_THROW(solver.optimize(1, objective), std::invalid_argument);
  solver.lower_bounds.reset();
  solver.initial_parameters = std::vector<double>{0.3, 0.4};
  EXPECT_THROW(solver.optimize(1, objective), std::invalid_argument);
  EXPECT_EQ(calls, 0);
  solver.initial_parameters = std::vector<double>{0.3};
  EXPECT_THROW(solver.optimize(1, [](const std::vector<double> &x) {
                 return std::cos(2.0 * x[0]);
               }),
               std::invalid_argument);
  EXPECT_THROW(solver.optimize(1, [](const std::vector<double> &) {
                 return std::numeric_limits<double>::quiet_NaN();
               }),
               std::invalid_argument);
  auto [value, params] = solver.optimize(1, objective);
  EXPECT_NEAR(value, -1.0, 1e-12);
  EXPECT_EQ(calls, 4);
}

// Rotation gates are not supported on stabilizer backends. The exact model
// check requires double-precision expectations.
#if defined(CUDAQ_SIMULATION_SCALAR_FP64) && !defined(CUDAQ_BACKEND_STIM) &&     !defined(CUDAQ_BACKEND_DM) && !defined(CUDAQ_BACKEND_TENSORNET)
struct sanad_ry_ansatz {
  void operator()(double theta) __qpu__ {
    cudaq::qubit q;
    ry(theta, q);
  }
};

CUDAQ_TEST(SanadTester, exactObserveCallback) {
  cudaq::optimizers::sanad solver;
  solver.initial_parameters = std::vector<double>{0.3};
  int calls = 0;
  auto [value, params] =
      solver.optimize(1, [&](const std::vector<double> &x) {
        ++calls;
        return cudaq::observe(sanad_ry_ansatz{}, cudaq::spin_op::z(0), x[0])
            .expectation();
      });
  EXPECT_NEAR(value, -1.0, 1e-12);
  EXPECT_EQ(calls, 4);
}
#endif
