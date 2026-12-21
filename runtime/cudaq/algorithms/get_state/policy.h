/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CompileOptions.h"
#include "common/SimulationState.h"
#include <memory>
#include <string>

namespace cudaq {

class noise_model;

/// @brief Tag and options for extracting the simulation state that a kernel
/// leaves behind.
struct extract_state_policy {
  static constexpr char name[] = "extract-state";

  /// The simulation state at the end of the kernel. Empty if the kernel did not
  /// allocate any qubits.
  using result_type = std::unique_ptr<SimulationState>;

  std::string kernelName;

  /// Noise model to apply while simulating the kernel, if any.
  const noise_model *noiseModel = nullptr;

  friend CompileOptions get_compile_options_impl(const extract_state_policy &);
};

} // namespace cudaq
