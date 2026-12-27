/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Optimizer/Builder/Factory.h"

namespace cudaq {
namespace cc {
class GlobalOp;
}

/// This is the name of a dummy builtin to identify a std::move() call. These
/// calls will be erased before code gen.
static constexpr const char stdMoveBuiltin[] = ".std::move";

static constexpr const char llvmMemCopyIntrinsic[] = "llvm.memcpy.p0.p0.i64";
static constexpr const char llvmMemSetIntrinsic[] = "llvm.memset.p0.i64";

// cudaq::range(count);
static constexpr const char setCudaqRangeVector[] = "__nvqpp_CudaqRangeInit";
// cudaq::range(start, stop, step);
static constexpr const char setCudaqRangeVectorTriple[] =
    "__nvqpp_CudaqRangeInitTriple";
// Computes the number of iterations as from a semi-open interval as given by a
// cudaq::range() triple.
static constexpr const char getCudaqSizeFromTriple[] =
    "__nvqpp_CudaqSizeFromTriple";

// Marshaling helpers for the realtime `device_call` payload ABI. Boolean
// vectors are marshaled as LSB-first bit-packed bytes (eight logical elements
// share one payload byte). These helpers pack a vector of `i1` (or of
// measurement handles, discriminating as i1) into packed payload bytes and
// unpack packed response bytes back into a vector of `i1`.
static constexpr const char realtimePackBits[] = "__nvqpp_RealtimePackBits";
static constexpr const char realtimePackMeasurements[] =
    "__nvqpp_RealtimePackMeasurements";
static constexpr const char realtimeUnpackBits[] = "__nvqpp_RealtimeUnpackBits";

// Convert a sequence of booleans (as bytes) into a std::vector<bool> (which is
// typically specialized to be bit packed).
static constexpr const char sequenceBoolCtorFromInitList[] =
    "__cudaq_initializerListToVectorBool";

// Convert a (likely packed) std::vector<bool> into a sequence of bytes, each
// holding a boolean value.
static constexpr const char sequenceBoolUnpackToInitList[] =
    "__cudaq_vectorBoolToInitializerList";

// Free any temporary buffers used to hold std::vector<bool> data.
static constexpr const char sequenceBoolFreeTemporaryLists[] =
    "__cudaq_vectorBoolFreeTemporaryInitLists";

// Destroy a host std::vector<bool> in place, releasing its storage. The layout
// of the host's std::vector<bool> specialization is not known to the compiler,
// so this must be done by the library that was built with that specialization.
static constexpr const char sequenceBoolDestroy[] = "__cudaq_vectorBoolDestroy";

// The internal data of the cudaq::state object must be `2**n` in length. This
// function returns the value `n`.
static constexpr const char getNumQubitsFromCudaqState[] =
    "__cudaq_stateNumberOfQubits";

// Create a new state from data.
static constexpr const char createCudaqStateFromDataComplexF64[] =
    "__cudaq_stateCreateFromDataComplexF64";
static constexpr const char createCudaqStateFromDataComplexF32[] =
    "__cudaq_stateCreateFromDataComplexF32";
static constexpr const char createCudaqStateFromDataF64[] =
    "__cudaq_stateCreateFromDataF64";
static constexpr const char createCudaqStateFromDataF32[] =
    "__cudaq_stateCreateFromDataF32";

// Delete a state created by the runtime functions above.
static constexpr const char deleteCudaqState[] = "__cudaq_stateDelete";

// LLVM intrinsics to save and restore the stack pointer.
static constexpr const char llvmStackSave[] = "llvm.stacksave.p0";
static constexpr const char llvmStackRestore[] = "llvm.stackrestore.p0";

static constexpr const char cudaqConvertToInteger[] =
    "__nvqpp_cudaqConvertToInteger";
/// Builder for lowering the clang AST to an IR for CUDA-Q. Lowering includes
/// the transformation of both quantum and classical computation. Different
/// features of the CUDA-Q programming model are lowered into different dialects
/// of MLIR. This builder makes heavy use of the Quake (QUAntum Kernel
/// Execution) and CC (Classical Computation) dialects.
///
/// This builder also allows for the inclusion of predefined intrinsics into
/// the `ModuleOp` on demand. Intrinsics exist in a map accessed by a symbol
/// name.
class IRBuilder : public mlir::OpBuilder {
public:
  using OpBuilder::OpBuilder;

  /// Create IRBuilder such that it has the same insertion point as \p builder.
  IRBuilder(const mlir::OpBuilder &builder);

  mlir::LLVM::ConstantOp genLlvmI32Constant(mlir::Location loc,
                                            std::int32_t val) {
    return opt::factory::genLlvmI32Constant(loc, *this, val);
  }

  /// Create a global for a C-style string. (A pointer to a NUL terminated
  /// sequence of bytes.) `cstring` must have the NUL character appended \b
  /// prior to calling this builder function.
  cc::GlobalOp genCStringLiteral(mlir::Location loc, mlir::ModuleOp module,
                                 llvm::StringRef cstring);

  /// Create a constant global named \p name, at the current insertion point,
  /// that holds the bytes of \p contents as a `!cc.array<i8 x N>`. A public
  /// global has external linkage once lowered to LLVM; otherwise it is private.
  cc::GlobalOp genStringGlobal(mlir::Location loc, llvm::StringRef name,
                               llvm::StringRef contents, bool isPublic);

  /// Helper function to create a C-style string from a string that is not
  /// already NUL terminated. No checks are made, so if the string already is
  /// NUL terminated, a second NUL is appended.
  cc::GlobalOp genCStringLiteralAppendNul(mlir::Location loc,
                                          mlir::ModuleOp module,
                                          llvm::StringRef cstring) {
    auto buffer = cstring.str();
    buffer += '\0';
    return genCStringLiteral(loc, module, buffer);
  }

  /// Like `genCStringLiteralAppendNul`, but for code that is itself being
  /// converted to the LLVM dialect, where a `cc.global` created now would not
  /// be converted. Creates an `llvm.mlir.global` (unless a global of that name
  /// exists already) and returns its symbol name.
  mlir::StringAttr genLLVMCStringLiteralAppendNul(mlir::Location loc,
                                                  mlir::ModuleOp module,
                                                  llvm::StringRef cstring);

  cc::GlobalOp genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                                    llvm::StringRef name,
                                    mlir::DenseElementsAttr values,
                                    mlir::Type elementType);
  cc::GlobalOp genVectorOfConstants(
      mlir::Location loc, mlir::ModuleOp module, llvm::StringRef name,
      const llvm::SmallVectorImpl<std::complex<double>> &values);
  cc::GlobalOp genVectorOfConstants(
      mlir::Location loc, mlir::ModuleOp module, llvm::StringRef name,
      const llvm::SmallVectorImpl<std::complex<float>> &values);

  cc::GlobalOp
  genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                       llvm::StringRef name,
                       const llvm::SmallVectorImpl<double> &values);
  cc::GlobalOp genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                                    llvm::StringRef name,
                                    const llvm::SmallVectorImpl<float> &values);

  cc::GlobalOp
  genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                       llvm::StringRef name,
                       const llvm::SmallVectorImpl<std::int64_t> &values);

  cc::GlobalOp
  genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                       llvm::StringRef name,
                       const llvm::SmallVectorImpl<std::int32_t> &values);

  cc::GlobalOp
  genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                       llvm::StringRef name,
                       const llvm::SmallVectorImpl<std::int16_t> &values);

  cc::GlobalOp
  genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                       llvm::StringRef name,
                       const llvm::SmallVectorImpl<std::int8_t> &values);

  cc::GlobalOp genVectorOfConstants(mlir::Location loc, mlir::ModuleOp module,
                                    llvm::StringRef name,
                                    const llvm::SmallVectorImpl<bool> &values);

  /// Load an intrinsic into \p module. The intrinsic to load has name \p name.
  /// This will automatically load any intrinsics that \p name depends upon.
  /// Return `failure()` when \p name is not in the table of known intrinsics.
  mlir::LogicalResult loadIntrinsic(mlir::ModuleOp module,
                                    llvm::StringRef name);

  llvm::StringRef getIntrinsicText(llvm::StringRef name);
  mlir::LogicalResult loadIntrinsicWithAliases(mlir::ModuleOp module,
                                               llvm::StringRef name,
                                               llvm::StringRef prefix);

  std::string hashStringByContent(llvm::StringRef sref);

  /// Generates code that yields the size of any type that can be reified in
  /// memory. Otherwise returns a `nullptr` Value.
  mlir::Value getByteSizeOfType(mlir::Location loc, mlir::Type ty);

  static IRBuilder atBlockEnd(mlir::Block *block) {
    return IRBuilder(block, block->end(), nullptr);
  }

  static IRBuilder atBlockTerminator(mlir::Block *block) {
    auto *terminator = block->getTerminator();
    assert(terminator && "block has no terminator");
    return IRBuilder(block, mlir::Block::iterator(terminator), nullptr);
  }
};

namespace opt::builder {
void registerCUDAQBuilderCLOptions();
}

} // namespace cudaq
