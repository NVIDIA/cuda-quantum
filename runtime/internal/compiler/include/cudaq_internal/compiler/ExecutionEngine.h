/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/
#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"

namespace mlir {
class ModuleOp;
}

namespace cudaq_internal::compiler {

/// Create an ExecutionEngine that resolves CUDA-Q runtime symbols without
/// process-wide lookup.
llvm::Expected<std::unique_ptr<mlir::ExecutionEngine>>
createExecutionEngine(mlir::ModuleOp module,
                      mlir::ExecutionEngineOptions options);

/// Take the engine out of \p engine. If creating it failed, throw a
/// `std::runtime_error` that carries LLVM's explanation.
///
/// An `llvm::Expected` that holds an error must have the error consumed before
/// it is destroyed. Testing it for failure does not count, and a build without
/// assertions would use the missing engine anyway. Either way the process dies
/// instead of reporting the problem.
std::unique_ptr<mlir::ExecutionEngine> takeEngineOrThrow(
    llvm::Expected<std::unique_ptr<mlir::ExecutionEngine>> engine);

/// Look up the symbol \p name in \p engine. If it cannot be resolved, throw a
/// `std::runtime_error`. Looking up a symbol links the whole module, so this is
/// where a call to a function that has no definition anywhere shows up.
///
/// LLVM's own explanation lists the symbols of the module that failed to link,
/// which does not say which function is missing. Pass the functions that the
/// module declares but does not define as \p declaredExternals, and the ones
/// that cannot be resolved are named in the exception.
void *lookupOrThrow(const mlir::ExecutionEngine &engine, llvm::StringRef name,
                    llvm::ArrayRef<std::string> declaredExternals = {});

} // namespace cudaq_internal::compiler
