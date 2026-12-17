/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <cassert>
#include <cudaq.h>
#include <stdexcept>
#include <string>

__qpu__ void recordFromHelper() { cudaq::record(1, "h"); }
__qpu__ int records_and_returns() {
  cudaq::qubit q;
  x(q);
  recordFromHelper();
  return 3;
}
__qpu__ int batches_and_returns() {
  cudaq::batch(recordFromHelper, 2);
  return 3;
}
// `record` only has a meaning under `launch`; the other APIs reject a kernel
// that records, also through a helper.
template <typename Callable>
bool rejectsRecord(Callable call) {
  try {
    call();
  } catch (const std::runtime_error &e) {
    return std::string(e.what()).find("cudaq::launch") != std::string::npos;
  }
  return false;
}

inline void testRunRejectsRecord() {
  assert(rejectsRecord([] { (void)cudaq::run(2, records_and_returns); }));
  // So does `batch`, which publishes the shots it runs.
  assert(rejectsRecord([] { (void)cudaq::run(2, batches_and_returns); }));
}

// `launch` runs only on local simulators so far.
inline void testLaunchNeedsLocalSimulator() {
  bool rejected = false;
  try {
    (void)cudaq::launch(recordFromHelper);
  } catch (const std::runtime_error &e) {
    rejected = std::string(e.what()) ==
               "cudaq::launch is only supported on local simulators.";
  }
  assert(rejected);
}
