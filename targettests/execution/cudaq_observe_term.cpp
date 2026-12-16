/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates and Contributors. *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: if %infleqtion_avail; then nvq++ --target infleqtion --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %ionq_avail; then nvq++ --target ionq       --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %iqm_avail; then nvq++ --target iqm --emulate %s -o %t && IQM_QPU_QA=%iqm_tests_dir/Crystal_5.txt %t 2>&1 | FileCheck %s --check-prefix=IDLE; fi
// RUN: if %oqc_avail; then nvq++ --target oqc --emulate %s -o %t && %t 2>&1 | FileCheck %s --check-prefix=IDLE; fi
// RUN: if %quantinuum_avail; then nvq++ --target quantinuum --emulate %s -o %t && %t | FileCheck %s; fi
// RUN: if %braket_avail; then nvq++ --target braket --emulate %s -o %t && %t | FileCheck %s; fi
// clang-format on

// The `dqe` pass is part of the iqm and oqc pipelines. It removes a qubit that
// the kernel never touches, and then `ObserveAnsatz` has no qubit to measure.
// Those two targets are expected to report that error until it is fixed. The
// line fails if the error goes away, so remove the IDLE lines then.
// IDLE: ObserveAnsatz could not find the qubit to measure: 0

#include <cudaq.h>
#include <cudaq/algorithm.h>
#include <math.h>

bool isClose(double a, double b, double tol = 1e-1) {
  return std::abs(a - b) <= tol;
}

// The example here shows a simple use case for the `cudaq::observe`
// function in computing expected values of provided spin_ops.

// The test validate that the expectation results for each pauli
// term in {X,Y,Z} are correct for simulators and quantum devices.

struct ansatz_x {
  auto operator()() __qpu__ { cudaq::qvector q(1); }
};

struct ansatz_y : cudaq::EntryPoint<std::vector<bool>> {
  auto operator()() __qpu__ {
    cudaq::qvector q(4);
    x(q[0]);
    log_output(cudaq::to_bools(mz(q)));
  }
};

struct ansatz_z : cudaq::EntryPoint<std::vector<bool>> {
  auto operator()() __qpu__ {
    cudaq::qvector q(2);
    x(q);
    log_output(cudaq::to_bools(mz(q)));
  }
};

int main() {

  {
    auto h = cudaq::spin_op::x(0);
    cudaq::set_random_seed(13);

    // Observe the kernel and make sure we get the expected energy
    // This tests implementation of observing X op.
    double energy = cudaq::observe(10000, ansatz_x{}, h);
    if (isClose(energy, 0.0))
      printf("Energy is %d.\n", (int)(energy + 0.5));
    else
      printf("Observe of X failed. Energy is %.16lf\n", energy);
  }

  {
    auto h = cudaq::spin_op::y(3);
    cudaq::set_random_seed(13);

    // Observe the kernel and make sure we get the expected energy
    // This tests implementation of observing Y op.
    double energy = cudaq::observe(10000, ansatz_y{}, h);
    if (isClose(energy, 0.0))
      printf("Energy is %d.\n", (int)(energy + 0.5));
    else
      printf("Observe of Y failed. Energy is %.16lf\n", energy);
  }

  {
    auto h = cudaq::spin_op::z(0) * cudaq::spin_op::z(1);
    cudaq::set_random_seed(13);

    // Observe the kernel and make sure we get the expected energy.
    // This tests implementation of observing Z op,
    // which should be the same as sample expectation.
    double energy = cudaq::observe(10000, ansatz_z{}, h);
    double expectation = cudaq::sample(10000, ansatz_z{}).expectation();

    if (isClose(energy, expectation)) {
      printf("Energy is %d.\n", (int)(energy + 0.5));
      printf("Expectation is %d.\n", (int)(expectation + 0.5));
    } else
      printf("Observe of Z failed. "
             " Energy is %.16lf, expectation is %.16lf\n",
             energy, expectation);
  }

  return 0;
}

// CHECK: Energy is 0.
// CHECK: Energy is 0.
// CHECK: Energy is 1.
// CHECK: Expectation is 1.
