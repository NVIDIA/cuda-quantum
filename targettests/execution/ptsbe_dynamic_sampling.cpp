/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// clang-format off
// RUN: nvq++ %s -o %t && %t | FileCheck %s
// clang-format on

// PTSBE sampling of nvq++-compiled kernels with mid-circuit measurement, reset
// and general (non-unitary-mixture) noise, and the errors for the kernels
// PTSBE does not support.

#include <cudaq.h>
#include <cudaq/ptsbe/PTSBEExecutionData.h>
#include <cudaq/ptsbe/PTSBESample.h>
#include <cudaq/ptsbe/PTSBESampleResult.h>

#include <cmath>
#include <cstdio>
#include <string>

// A mid-circuit measurement of `q[0]`, then a gate controlled by it.
struct MeasureThenGateKernel {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    mz(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q);
  }
};

// A reset of one half of a Bell pair.
struct ResetKernel {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    reset(q[0]);
    mz(q);
  }
};

// Two rounds of a parity check with measurement and reset of the ancilla.
struct SyndromeLoopKernel {
  void operator()() __qpu__ {
    cudaq::qvector data(2);
    cudaq::qubit ancilla;
    x(data[0]);
    for (int round = 0; round < 2; ++round) {
      x<cudaq::ctrl>(data[0], ancilla);
      x<cudaq::ctrl>(data[1], ancilla);
      mz(ancilla);
      reset(ancilla);
    }
    mz(data);
  }
};

// A gate that depends on a measurement result.
struct FeedbackKernel {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    if (mz(q[0]))
      x(q[1]);
    mz(q);
  }
};

// A noise model that matches no gate of the kernels above.
static cudaq::noise_model noMatchingNoise() {
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("z", cudaq::bit_flip_channel(0.5));
  return noise;
}

static cudaq::ptsbe::sample_options makeOptions(std::size_t shots,
                                                const cudaq::noise_model &noise,
                                                bool explicitMeasurements) {
  cudaq::ptsbe::sample_options options;
  options.shots = shots;
  options.noise = noise;
  options.ptsbe.explicit_measurements = explicitMeasurements;
  options.ptsbe.return_execution_data = true;
  return options;
}

// The mid-circuit measurement collapses the state, so the three bits (in
// measurement order) agree in every shot.
bool testMidCircuitMeasurement() {
  cudaq::set_random_seed(11);
  const std::size_t shots = 1000;
  auto result = cudaq::ptsbe::sample(
      makeOptions(shots, noMatchingNoise(), true), MeasureThenGateKernel{});

  if (result.get_total_shots() != shots) {
    printf("MCM FAIL: expected %zu shots, got %zu\n", shots,
           result.get_total_shots());
    return false;
  }
  const auto zeros = result.count("000");
  const auto ones = result.count("111");
  if (zeros + ones != shots) {
    printf("MCM FAIL: %zu shots are neither 000 nor 111\n",
           shots - zeros - ones);
    return false;
  }
  if (zeros < 400 || ones < 400) {
    printf("MCM FAIL: expected about half each, got %zu and %zu\n", zeros,
           ones);
    return false;
  }
  return true;
}

// The reset leaves `q[0]` in |0> and `q[1]` in an equal mixture.
bool testReset() {
  cudaq::set_random_seed(12);
  const std::size_t shots = 1000;
  auto result = cudaq::ptsbe::sample(
      makeOptions(shots, noMatchingNoise(), false), ResetKernel{});

  const auto zeros = result.count("00");
  const auto ones = result.count("01");
  if (zeros + ones != shots) {
    printf("RESET FAIL: %zu shots have q[0] = 1\n", shots - zeros - ones);
    return false;
  }
  if (zeros < 400 || ones < 400) {
    printf("RESET FAIL: expected about half each, got %zu and %zu\n", zeros,
           ones);
    return false;
  }
  return true;
}

// Amplitude damping after `x(data[0])` leaves data[0] in |1> with probability
// `1 - gamma`. Both ancilla measurements then read the value of data[0], so
// the result is "1110" with probability `1 - gamma` and "0000" otherwise.
bool testSyndromeLoopWithGeneralNoise() {
  cudaq::set_random_seed(13);
  const std::size_t shots = 2000;
  const double gamma = 0.2;
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::amplitude_damping_channel(gamma));

  auto result = cudaq::ptsbe::sample(makeOptions(shots, noise, true),
                                     SyndromeLoopKernel{});

  const auto kept = result.count("1110");
  const auto decayed = result.count("0000");
  if (kept + decayed != shots) {
    printf("LOOP FAIL: %zu shots are neither 1110 nor 0000\n",
           shots - kept - decayed);
    return false;
  }
  const double fraction = static_cast<double>(decayed) / shots;
  if (std::abs(fraction - gamma) > 0.05) {
    printf("LOOP FAIL: expected a decayed fraction of %.2f, got %.3f\n", gamma,
           fraction);
    return false;
  }

  if (!result.has_execution_data()) {
    printf("LOOP FAIL: no execution data\n");
    return false;
  }
  for (const auto &trajectory : result.execution_data().trajectories) {
    if (trajectory.measurement_outcomes.size() != 2 ||
        trajectory.branch_probabilities.size() != 2) {
      printf("LOOP FAIL: expected 2 mid-circuit outcomes per trajectory, got "
             "%zu outcomes and %zu probabilities\n",
             trajectory.measurement_outcomes.size(),
             trajectory.branch_probabilities.size());
      return false;
    }
  }
  return true;
}

// Run `sample` and print the first line of the error it gives.
template <typename Kernel>
void printError(const char *label, bool explicitMeasurements, Kernel &&kernel) {
  try {
    cudaq::ptsbe::sample(
        makeOptions(100, noMatchingNoise(), explicitMeasurements), kernel);
    printf("%s: no error\n", label);
  } catch (const std::exception &e) {
    const std::string message = e.what();
    printf("%s: %s\n", label, message.substr(0, message.find('\n')).c_str());
  }
}

int main() {
  if (testMidCircuitMeasurement())
    printf("MCM_PASS\n");
  if (testReset())
    printf("RESET_PASS\n");
  if (testSyndromeLoopWithGeneralNoise())
    printf("LOOP_PASS\n");

  printError("NEEDS_OPTION", false, MeasureThenGateKernel{});
  printError("FEEDBACK", true, FeedbackKernel{});
  return 0;
}

// clang-format off
// CHECK: MCM_PASS
// CHECK: RESET_PASS
// CHECK: LOOP_PASS
// CHECK: NEEDS_OPTION: {{.*}}explicit_measurements
// CHECK: FEEDBACK: PTSBE does not support operations that depend on a measurement result. Kernel 'FeedbackKernel'
// clang-format on
