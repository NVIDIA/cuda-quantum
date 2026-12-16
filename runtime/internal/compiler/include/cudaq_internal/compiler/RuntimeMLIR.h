/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Optimizer/CodeGen/CodegenMode.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace llvm {
class Module;
}

namespace cudaq {
struct CodeGenConfig;
}

namespace mlir {
class Dialect;
class MLIRContext;
class ModuleOp;
class Operation;
} // namespace mlir

namespace cudaq_internal::compiler {

/// @brief Function to lower MLIR to target
/// @param op MLIR operation
/// @param output Output stream
/// @param additionalPasses Additional passes to run at the end
/// @param printIR Print IR to `stderr`
/// @param printIntermediateMLIR Print IR in between each pass
/// @param printStats Print pass statistics
using TranslateFromMLIRFunction = std::function<mlir::LogicalResult(
    mlir::Operation *, llvm::raw_string_ostream &, const std::string &, bool,
    bool, bool)>;
using TranslateFromMLIRFunctionExtended = std::function<mlir::LogicalResult(
    mlir::Operation *, const std::string &, llvm::raw_string_ostream &,
    const std::string &, bool, bool, bool, cudaq::opt::CodegenMode)>;

/// @brief Initialize MLIR with CUDA-Q dialects and create an internal MLIR
/// context
void initializeMLIR();

/// @brief Retrieve the context created by initializeMLIR()
mlir::MLIRContext *getMLIRContext();

/// @brief Create a new context and transfer the ownership. To be used to avoid
/// overcrowding the current MLIR context with temporary modules.
std::unique_ptr<mlir::MLIRContext>
getOwningMLIRContext(llvm::ArrayRef<mlir::Dialect *> dialectsToLoad = {});

class Translation {
public:
  Translation() = default;
  Translation(TranslateFromMLIRFunction function, llvm::StringRef description)
      : function(std::move(function)), description(description) {}
  Translation(TranslateFromMLIRFunctionExtended f, llvm::StringRef description)
      : ext_function(std::move(f)), description(description) {}

  /// Return the description of this translation.
  llvm::StringRef getDescription() const { return description; }

  /// Invoke the translation function with the given input and output streams.
  mlir::LogicalResult operator()(mlir::Operation *op,
                                 llvm::raw_string_ostream &output,
                                 const std::string &additionalPasses,
                                 bool printIR, bool printIntermediateMLIR,
                                 bool printStats) const {
    if (function.has_value())
      return (*function)(op, output, additionalPasses, printIR,
                         printIntermediateMLIR, printStats);
    return mlir::failure();
  }

  /// Translation into QIR \e requires the use of the transport triple to
  /// specify: the profile, the version, and any profile options.
  mlir::LogicalResult operator()(mlir::Operation *op,
                                 const std::string &transport,
                                 llvm::raw_string_ostream &output,
                                 const std::string &additionalPasses,
                                 bool printIR, bool printIntermediateMLIR,
                                 bool printStats,
                                 cudaq::opt::CodegenMode codegenMode) const {
    if (ext_function.has_value())
      return (*ext_function)(op, transport, output, additionalPasses, printIR,
                             printIntermediateMLIR, printStats, codegenMode);
    return mlir::failure();
  }

private:
  /// The underlying translation function.
  std::optional<TranslateFromMLIRFunction> function;
  std::optional<TranslateFromMLIRFunctionExtended> ext_function;

  /// The description of the translation.
  llvm::StringRef description;
};

Translation &getTranslation(llvm::StringRef name);

struct TranslateFromMLIRRegistration {
  TranslateFromMLIRRegistration(llvm::StringRef name,
                                llvm::StringRef description,
                                const TranslateFromMLIRFunction &function);
  TranslateFromMLIRRegistration(
      llvm::StringRef name, llvm::StringRef description,
      const TranslateFromMLIRFunctionExtended &function);
};

/// This is misnamed. This function returns the name of the .thunk unmarshalling
/// function.
std::optional<std::string>
getEntryPointName(mlir::OwningOpRef<mlir::ModuleOp> &module);

void initializeLangMLIR();

/// Run pm on op. Python extension uses setRunPassManagerHook to override hook
/// (for required interpreter-lock / signal handling).
mlir::LogicalResult runPassManager(mlir::PassManager &pm, mlir::Operation *op);

using RunPassManagerHook = mlir::LogicalResult (*)(mlir::PassManager &,
                                                   mlir::Operation *);
void setRunPassManagerHook(RunPassManagerHook hook);

/// Configure the pass manager according to environment variables
void configurePassManagerFromEnv(mlir::PassManager &pm);

/// Filter out the code patterns of \p llvmModule that the QIR consumer must not
/// see, as \p config selects: stack bounding calls, result recording calls.
/// Throws `std::runtime_error` if a call has no known callee, since it cannot
/// be classified.
mlir::LogicalResult filterSpecificCodePatterns(llvm::Module *llvmModule,
                                               cudaq::CodeGenConfig &config);

} // namespace cudaq_internal::compiler
