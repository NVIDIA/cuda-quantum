/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// Stand-in for the JIT compiler, for nvq++ binaries built with
// `--disable-mlir-links`. Defines a dummy compilation function
// to be linked in in place of `libcudaq-mlir-runtime`.

#include "common/CompileOptions.h"
#include "common/CompiledModule.h"
#include "common/KernelArgs.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/runtime/logger/logger.h"

namespace cudaq_internal::compiler {

/// Skip compilation: wrap \p src as is. QPUs that need a JIT-compiled module
/// fail at launch.
cudaq::CompiledModule compileModule(cudaq::CompileTarget target,
                                    cudaq::CompileOptions options,
                                    const cudaq::SourceModule &src,
                                    cudaq::KernelArgs args, bool isEntryPoint) {
  CUDAQ_INFO("JIT compilation is disabled. Compilation is a no-op.");
  return cudaq::CompiledModule{src};
}

} // namespace cudaq_internal::compiler
