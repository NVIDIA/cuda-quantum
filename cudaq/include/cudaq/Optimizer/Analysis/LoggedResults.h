/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include <cstddef>

namespace mlir {
class OpBuilder;
namespace func {
class FuncOp;
}
} // namespace mlir

namespace cudaq::opt {

/// The kernel declares the output it makes with `log_output`: a struct kernel
/// declares its type, and a function does with the `self` argument it takes.
inline bool declaresOutput(mlir::Operation *func) {
  return func->hasAttr(cudaq::outputTypeAttrName) ||
         func->hasAttr(cudaq::kernelSelfArgAttrName);
}

/// Set by `log-order-measurements` on a kernel it has put in the order of its
/// log: the measurements that remain are the output, in the order they are made.
inline constexpr const char kLogOrderedAttrName[] = "cudaq-log-ordered";

/// The measurements that the bits a kernel logs came from, in the order the
/// kernel logs them.
///
/// A target that can report only the results of measurements has no way to
/// report any other output. The kernel's output is then the bits of the
/// measurements it logs, in the order it logs them. Number the measurements in
/// that order (the map gives each one its position), mark them with
/// `LoggedResult`, and remove the logging: the `quake.evince` operations, the
/// buffers that held the bits, and the stores into them. Return failure, with the
/// reason as an error, if the kernel logs something that is not the result of a
/// measurement. A kernel that logs anything but bits, or nothing, is left as it
/// is and the map is empty.
///
/// The kernel must be straight-line code but for one shape: a register that is
/// measured in a loop and logged whole, which is one measurement for the
/// positions of the whole register, in order.
mlir::LogicalResult
planLoggedResults(mlir::func::FuncOp func,
                  llvm::DenseMap<mlir::Operation *, std::size_t> &rank,
                  mlir::OpBuilder &builder);

/// Erase what reads the result of \p r and nothing else reads: the conversions
/// of the bit that logging it left behind.
void eraseDeadBitUsers(mlir::Value r);

} // namespace cudaq::opt
