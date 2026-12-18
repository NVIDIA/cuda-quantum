/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

namespace cudaq_internal::compiler {
/// Install the hooks that make MLIR pass-manager runs Python-aware.
void installPythonMLIRHooks();
} // namespace cudaq_internal::compiler
