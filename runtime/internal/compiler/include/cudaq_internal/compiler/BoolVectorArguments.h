/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include <memory>
#include <span>
#include <vector>

namespace cudaq_internal::compiler {

/// Rewrites the arguments that C++ code passes to a kernel so that none holds
/// a `std::vector<bool>`. That type stores bits, in a way the library chooses,
/// and has another size than other vectors, so argument conversion never reads
/// one. Each is replaced with a vector of one byte per bool, also when it is
/// nested in other vectors, in structs or in arrays.
///
/// Call this only on the arguments of a C++ kernel. Python builds its
/// arguments without `std::vector<bool>`.
class BoolVectorArguments {
public:
  /// Returns \p args, with a rewritten copy in place of each argument whose
  /// type in \p kernelTy holds a vector of `bools`. The copies belong to this
  /// object, and they point into the original arguments, so both must outlive
  /// the use of the result. If there is nothing to rewrite, the result is
  /// \p args itself.
  std::span<void *const> rewrite(mlir::ModuleOp mod,
                                 mlir::FunctionType kernelTy,
                                 std::span<void *const> args);

private:
  std::vector<void *> rewritten;
  std::vector<std::unique_ptr<char[]>> storage;
};

} // namespace cudaq_internal::compiler
