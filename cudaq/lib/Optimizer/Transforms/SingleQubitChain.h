/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"

namespace cudaq::opt {

/// A maximal sequence of gates on one target qubit, in execution order, with
/// the same controls and control polarities throughout. Each operation threads
/// the `!quake.wire` values of the previous one, possibly through the results
/// of single-block `cc.scope` operations.
struct SingleQubitChain {
  llvm::SmallVector<mlir::Operation *> operations;
  llvm::SmallVector<mlir::Value> inputs;
};

/// Returns whether an operation may be part of a chain.
using SingleQubitChainPredicate = llvm::function_ref<bool(mlir::Operation *)>;

/// The queries below are stateless: each reads the current IR and holds no
/// handles across calls, so they stay valid while the IR is rewritten between
/// them. A chain member is an operation accepted by `isSupported` whose wires
/// are all `!quake.wire` and whose input wires are each used exactly once.
/// Wires are linear, so "next" and "previous" are one relation read in two
/// directions: `getPrevInChain(getNextInChain(op)) == op` and
/// `getNextInChain(getPrevInChain(op)) == op` whenever the inner call is
/// non-null. The only structured control flow a chain crosses is an ordinary
/// single-block `cc.scope`, which has exactly one `cc.continue`, so a scope
/// result has exactly one producer and no merge is possible.

/// The operation that continues the chain after `operation`, or null.
mlir::Operation *getNextInChain(mlir::Operation *operation,
                                SingleQubitChainPredicate isSupported);

/// The operation that precedes `operation` in its chain, or null.
mlir::Operation *getPrevInChain(mlir::Operation *operation,
                                SingleQubitChainPredicate isSupported);

/// Whether `operation` is a chain member that nothing precedes. Only heads
/// start a chain, so each chain is walked once.
bool isChainHead(mlir::Operation *operation,
                 SingleQubitChainPredicate isSupported);

/// Visit each chain in `block` whose head is an operation of `block`, in block
/// order. The chain is built when it is reached, so it reflects every rewrite
/// made by earlier visits, and it is valid only until `visit` returns. `visit`
/// may erase the operations of the chain it is given, for example with
/// `replaceSingleQubitChain`, and may create operations before or after the
/// chain. It must not erase any other operation.
void forEachSingleQubitChain(
    mlir::Block &block, SingleQubitChainPredicate isSupported,
    llvm::function_ref<void(SingleQubitChain &)> visit);

/// Replace the chain with `replacements`, which take the place of the wire
/// results of its first operation and must dominate every use of the chain's
/// results, and erase the chain's operations.
void replaceSingleQubitChain(SingleQubitChain &&chain,
                             mlir::ValueRange replacements);

/// Call `rewriteBlock` on each block of `region`, then visit the regions of
/// the operations that remain in that block. A rewrite in a nested block may
/// erase operations that follow the enclosing operation, when a chain leaves a
/// `cc.scope`, so the next operation is read only after the nested visit
/// returns. `Operation::walk` reads it in advance and is not safe here.
void forEachNestedBlock(mlir::Region &region,
                        llvm::function_ref<void(mlir::Block &)> rewriteBlock);

} // namespace cudaq::opt
