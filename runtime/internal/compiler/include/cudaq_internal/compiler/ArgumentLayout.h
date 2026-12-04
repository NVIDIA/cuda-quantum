/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/DataLayout.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Types.h"
#include <memory>

namespace cudaq::cc {
class StructType;
}

namespace cudaq_internal::compiler {

/// The type that is laid out like the object argument conversion reads for a
/// kernel argument of type \p ty. Every vector is three pointers, as a
/// `std::vector<char>`, and a vector of `bools` holds one byte per bool. A
/// string is the C++ string object. A struct holds its members inline, so a
/// member after a vector or string sits at another offset than in \p ty.
///
/// Whoever hands arguments to `ArgumentConverter` must build them this way.
mlir::Type getArgumentLayoutType(mlir::Type ty, mlir::ModuleOp mod);

/// Sizes and struct member offsets of argument data. Asking for a layout means
/// translating the type to LLVM, which is costly, so each type is translated
/// once and nothing is set up until the first request.
class ArgumentLayouts {
public:
  using LayoutTypeFn = mlir::Type (*)(mlir::Type, mlir::ModuleOp);

  /// \p layoutType maps an argument type to the type that is laid out like its
  /// data. \p dataLayout must outlive this object.
  ArgumentLayouts(mlir::ModuleOp mod, const llvm::DataLayout &dataLayout,
                  LayoutTypeFn layoutType = getArgumentLayoutType);
  ~ArgumentLayouts();

  /// Size in bytes of the data for an argument of type \p ty.
  std::size_t getSize(mlir::Type ty) {
    return dataLayout.getTypeAllocSize(translate(ty));
  }

  /// Member offsets of the data for a struct argument of type \p ty. The
  /// reference stays valid for the lifetime of this object.
  const llvm::StructLayout &getStructLayout(cudaq::cc::StructType ty);

private:
  struct Translator;

  llvm::Type *translate(mlir::Type ty) {
    auto iter = translated.find(ty);
    return iter != translated.end() ? iter->second : translateSlow(ty);
  }
  llvm::Type *translateSlow(mlir::Type ty);

  mlir::ModuleOp mod;
  const llvm::DataLayout &dataLayout;
  LayoutTypeFn layoutType;
  std::unique_ptr<Translator> translator;
  llvm::DenseMap<mlir::Type, llvm::Type *> translated;
};

} // namespace cudaq_internal::compiler
