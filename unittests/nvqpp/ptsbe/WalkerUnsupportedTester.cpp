/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Simulators without a `ptsbe::WalkerSimulator` implementation give a clear
// error.
#if defined(CUDAQ_BACKEND_DM) || defined(CUDAQ_BACKEND_STIM) ||                \
    defined(CUDAQ_BACKEND_TENSORNET)

#include "CUDAQTestUtils.h"
#include "cudaq/ptsbe/PTSBESample.h"
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include "cudaq/simulators.h"

namespace {

template <typename Call>
void expectWalkerUnsupported(Call &&call) {
  auto &simulator = *cudaq::get_simulator();
  try {
    call();
    FAIL() << "Expected an exception";
  } catch (const std::runtime_error &e) {
    EXPECT_EQ(std::string(e.what()),
              "PTSBE does not support mid-circuit measurement, reset or "
              "general noise on the '" +
                  simulator.name() + "' simulator.");
  }
}

} // namespace

CUDAQ_TEST(WalkerUnsupportedTest, GetWalkerSimulatorThrows) {
  auto &simulator = *cudaq::get_simulator();
  expectWalkerUnsupported(
      [&] { (void)cudaq::ptsbe::detail::getWalkerSimulator(simulator); });
}

CUDAQ_TEST(WalkerUnsupportedTest, SampleRejectsReset) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    reset(q);
    mz(q);
  };
  expectWalkerUnsupported([&] {
    cudaq::ptsbe::sample(cudaq::ptsbe::sample_options{.shots = 10}, kernel);
  });
}

CUDAQ_TEST(WalkerUnsupportedTest, SampleRejectsMidCircuitMeasurement) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    h(q);
    mz(q);
    h(q);
    mz(q);
  };
  cudaq::ptsbe::sample_options options{.shots = 10};
  options.ptsbe.explicit_measurements = true;
  expectWalkerUnsupported([&] { cudaq::ptsbe::sample(options, kernel); });
}

CUDAQ_TEST(WalkerUnsupportedTest, SampleRejectsGeneralNoise) {
  auto kernel = []() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  };
  cudaq::noise_model noise;
  noise.add_all_qubit_channel("x", cudaq::amplitude_damping_channel(0.1));
  expectWalkerUnsupported([&] { cudaq::ptsbe::sample(noise, 10, kernel); });
}

#endif
