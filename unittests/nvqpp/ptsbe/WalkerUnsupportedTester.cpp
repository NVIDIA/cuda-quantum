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
#include "cudaq/ptsbe/PTSBESamplerImpl.h"
#include "cudaq/simulators.h"

CUDAQ_TEST(WalkerUnsupportedTest, GetWalkerSimulatorThrows) {
  auto &simulator = *cudaq::get_simulator();
  try {
    (void)cudaq::ptsbe::detail::getWalkerSimulator(simulator);
    FAIL() << "Expected an exception";
  } catch (const std::runtime_error &e) {
    EXPECT_EQ(std::string(e.what()),
              "PTSBE does not support mid-circuit measurement, reset or "
              "general noise on the '" +
                  simulator.name() + "' simulator.");
  }
}

#endif
