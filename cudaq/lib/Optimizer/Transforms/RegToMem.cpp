/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "PassDetails.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Transforms/Passes.h"
#include "cudaq/Todo.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_REGTOMEM
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

#define DEBUG_TYPE "regtomem"

using namespace mlir;

#define RAW(X) cudaq::quake::X
#define RAW_MEASURE_OPS MEASURE_OPS(RAW)
#define RAW_GATE_OPS GATE_OPS(RAW)
#define RAW_QUANTUM_OPS QUANTUM_OPS(RAW)

static unsigned successorIndex(Operation *terminator, Block *successor) {
  for (auto iter : llvm::enumerate(terminator->getSuccessors()))
    if (iter.value() == successor)
      return iter.index();
  cudaq::emitFatalError(terminator->getLoc(), "successor block not found");
  return ~0u;
}

using BlockSet = SmallPtrSet<Block *, 4>;

namespace {
/// Register to memory analysis.
///
/// This is currently specific to quantum operations and wire values. It
/// computes all the equivalence classes to ascertain all mutually exclusive
/// wire values. If a particular wire's use comes from multiple wire
/// declarations (i.e., the specific op is shared by different parts of a
/// circuit), then transformation back to memory semantics is prevented.
///
/// Rationale: Adding quantum references must be handled conservatively. For
/// instance, should CSE perform block merging, it would naively be
/// straightforward to introduce new quantum references that serve as copies of
/// qubit wire values. However, introduction of such phantom qubit copies is not
/// allowed as it is not possible to copy a qubit.
struct RegToMemAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RegToMemAnalysis)

  RegToMemAnalysis(func::FuncOp f) { performAnalysis(f); }

  bool failed() const { return analysisFailed; }

  // This is the cardinality of the number of null wires in the function.
  unsigned getCardinality() const { return cardinality; }

  std::optional<unsigned> idFromValue(Value v) const {
    if (!eqClasses.contains(toOpaque(v)))
      return std::nullopt;
    return setIds.find(eqClasses.getLeaderValue(toOpaque(v)))->second;
  }

  ArrayRef<Operation *> getWires() const { return theWires; }

  ArrayRef<cudaq::quake::UnwrapOp> getUnwrapReferences() const {
    return unwrapRefs;
  }

private:
  void *toOpaque(Value v) const { return v.getAsOpaquePointer(); }

  void insertBlockArgumentToEqClass(Value v) {
    if (auto arg = dyn_cast_or_null<BlockArgument>(v)) {
      auto *block = arg.getOwner();
      auto argNum = arg.getArgNumber();
      for (auto *pred : block->getPredecessors()) {
        auto *term = pred->getTerminator();
        auto i = successorIndex(term, block);
        Value u = cast<BranchOpInterface>(term).getSuccessorOperands(i)[argNum];
        if (eqClasses.contains(toOpaque(u)))
          eqClasses.unionSets(toOpaque(v), toOpaque(u));
        else
          insertToEqClass(u, v);
      }
    }
  }

  void insertToEqClass(Value v) {
    if (cudaq::quake::isLinearValueForm(v))
      eqClasses.insert(toOpaque(v));
    insertBlockArgumentToEqClass(v);
  }

  /// Is this a quake.unwrap that is in our definitions set?
  bool isUnwrapRef(Value v) {
    // Every unwrap is inserted into eqClasses by the initial walk.
    if (auto unwrap = v.getDefiningOp<cudaq::quake::UnwrapOp>())
      return eqClasses.contains(toOpaque(unwrap));
    return false;
  }

  void insertToEqClass(Value v, Value u) {
    LLVM_DEBUG(llvm::dbgs() << "add eqv of " << v << " and " << u << "\n");
    if (cudaq::quake::isLinearValueForm(v) || isUnwrapRef(v))
      eqClasses.unionSets(toOpaque(v), toOpaque(u));
    insertBlockArgumentToEqClass(v);
  }

  // Multiple borrows of the same wire count as only one unique wire. Ensure
  // that we count them correctly.
  void collectBorrowWires(func::FuncOp func) {
    DenseMap<StringRef, DenseMap<std::int32_t, Value>> uniqBorrows;
    func.walk([&](cudaq::quake::BorrowWireOp borrow) {
      LLVM_DEBUG(llvm::dbgs() << "adding borrow : " << borrow << '\n');
      theWires.push_back(borrow.getOperation());
      auto iter = uniqBorrows.find(borrow.getSetName());
      if (iter == uniqBorrows.end()) {
        uniqBorrows[borrow.getSetName()][borrow.getIdentity()] = borrow;
        eqClasses.insert(toOpaque(borrow));
        ++cardinality;
        return;
      }
      auto iter2 = iter->second.find(borrow.getIdentity());
      if (iter2 == iter->second.end()) {
        uniqBorrows[borrow.getSetName()][borrow.getIdentity()] = borrow;
        eqClasses.insert(toOpaque(borrow));
        ++cardinality;
        return;
      }
      insertToEqClass(iter2->second, borrow);
    });
  }

  // Collect all linear type values from a generic iterable range into a
  // temporary vector.
  template <typename A>
  SmallVector<Value> collectLinearValues(A &&vals) {
    SmallVector<Value> result;
    for (Value v : vals)
      if (cudaq::quake::isLinearType(v.getType()))
        result.push_back(v);
    return result;
  }
  void performAnalysis(func::FuncOp func) {
    collectBorrowWires(func);
    func.walk([&](Operation *op) {
      if (auto nwire = dyn_cast<cudaq::quake::NullWireOp>(op)) {
        LLVM_DEBUG(llvm::dbgs() << "adding |0> : " << nwire << '\n');
        theWires.push_back(nwire.getOperation());
        eqClasses.insert(toOpaque(nwire));
        ++cardinality;
      } else if (auto unwrap = dyn_cast<cudaq::quake::UnwrapOp>(op)) {
        LLVM_DEBUG(llvm::dbgs() << "adding unwrap: " << unwrap << '\n');
        unwrapRefs.push_back(unwrap);
        eqClasses.insert(toOpaque(unwrap));
        ++cardinality;
      }
    });
    func.walk([&](Operation *op) {
      if (isa<RAW_MEASURE_OPS>(op)) {
        auto wireOpnds = collectLinearValues(op->getOperands());
        for (auto [t, r] : llvm::zip(wireOpnds, op->getResults().drop_front()))
          insertToEqClass(t, r);
      } else if (auto barrier = dyn_cast<cudaq::quake::BarrierOp>(op)) {
        auto wireTargs = collectLinearValues(barrier.getTargets());
        for (auto [t, r] : llvm::zip(wireTargs, barrier.getWires()))
          insertToEqClass(t, r);
      } else if (isa<RAW_GATE_OPS>(op)) {
        auto gate = cast<cudaq::quake::OperatorInterface>(op);
        // Check that the IR is not in the pruned control form.
        if (llvm::any_of(gate.getControls(), [](Value v) {
              return isa<cudaq::quake::ControlType>(v.getType());
            })) {
          op->emitError("must use linear-ctrl-form before regtomem");
          analysisFailed = true;
          return;
        }
        auto wireCtrls = collectLinearValues(gate.getControls());
        for (auto [t, r] : llvm::zip(wireCtrls, op->getResults()))
          insertToEqClass(t, r);
        auto wireTargs = collectLinearValues(gate.getTargets());
        for (auto [t, r] : llvm::zip(
                 wireTargs, op->getResults().drop_front(wireCtrls.size())))
          insertToEqClass(t, r);
      } else if (auto reset = dyn_cast<cudaq::quake::ResetOp>(op)) {
        auto wireTargs =
            collectLinearValues(ArrayRef<Value>{reset.getTargets()});
        for (auto [t, r] : llvm::zip(wireTargs, reset.getResults()))
          insertToEqClass(t, r);
      } else if (auto logOut = dyn_cast<cudaq::quake::EvinceOp>(op)) {
        // Wire inputs and outputs are the same qubit; union them so that ops
        // downstream of the pass-through can still resolve their alloca id.
        unsigned resultIdx = 0;
        for (Value arg : logOut.getArgs())
          if (cudaq::quake::isLinearType(arg.getType()))
            insertToEqClass(arg, logOut.getOuts()[resultIdx++]);
      } else if (auto sink = dyn_cast<cudaq::quake::SinkOp>(op)) {
        insertToEqClass(sink.getTarget());
      } else if (auto ret = dyn_cast<cudaq::quake::ReturnWireOp>(op)) {
        insertToEqClass(ret.getTarget());
      } else if (auto ccif = dyn_cast<cudaq::cc::IfOp>(op)) {
        if (!ccif.getLinearArgs().empty()) {
          if (!ccif.hasThen() || !ccif.hasElse()) {
            analysisFailed = true;
            return;
          }
          for (auto [v, u] :
               llvm::zip(ccif.getThenEntryArguments(), ccif.getLinearArgs()))
            insertToEqClass(v, u);
          for (auto [v, u] :
               llvm::zip(ccif.getElseEntryArguments(), ccif.getLinearArgs()))
            insertToEqClass(v, u);
        }
      } else if (auto cont = dyn_cast<cudaq::cc::ContinueOp>(op)) {
        auto *parent = cont->getParentOp();
        if (auto ccif = dyn_cast<cudaq::cc::IfOp>(parent)) {
          for (auto iter : llvm::enumerate(cont.getOperands()))
            if (cudaq::quake::isLinearType(iter.value().getType()))
              insertToEqClass(ccif.getResult(iter.index()), iter.value());
        } else if (auto scope = dyn_cast<cudaq::cc::ScopeOp>(parent)) {
          // A wire that a scope returns is the same qubit as the wire its
          // `cc.continue` passes out, as for `cc.if` above.
          for (auto iter : llvm::enumerate(cont.getOperands())) {
            Type ty = iter.value().getType();
            if (cudaq::quake::isLinearType(ty)) {
              insertToEqClass(scope.getResult(iter.index()), iter.value());
            } else if (cudaq::quake::isQuantumValueType(ty)) {
              analysisFailed = true;
              return;
            }
          }
        } else {
          // TODO: handle cc::LoopOp.
          analysisFailed = true;
          return;
        }
      } else if (auto branch = dyn_cast<BranchOpInterface>(op)) {
        const unsigned numSuccs = branch->getNumSuccessors();
        for (unsigned i = 0; i < numSuccs; ++i) {
          auto succOperands = branch.getSuccessorOperands(i);
          for (auto [so, fo] :
               llvm::zip(branch->getSuccessor(i)->getArguments(),
                         succOperands.getForwardedOperands()))
            if (cudaq::quake::isLinearType(so.getType()))
              insertToEqClass(so, fo);
        }
      }
    });
    LLVM_DEBUG(llvm::dbgs() << "The cardinality " << cardinality
                            << ". The number of equivalence classes "
                            << eqClasses.getNumClasses() << ".\n");
    if (cardinality != eqClasses.getNumClasses()) {
      analysisFailed = true;
      return;
    }
    unsigned id = 0;
    for (auto i = eqClasses.begin(), end = eqClasses.end(); i != end; ++i)
      if ((*i)->isLeader()) {
        void *leader = const_cast<void *>(*eqClasses.findLeader(**i));
        setIds.insert(std::make_pair(leader, id++));
      }
  }

  // For debugging purposes.
  void dump() const {
    for (auto i = eqClasses.begin(); i != eqClasses.end(); ++i) {
      if (!(*i)->isLeader())
        continue;
      llvm::errs() << "Set {\n";
      for (auto e = eqClasses.member_begin(**i); e != eqClasses.member_end();
           ++e)
        llvm::errs() << "  " << Value::getFromOpaquePointer(*e) << '\n';
      llvm::errs() << "}\n";
    }
  }

  SmallVector<Operation *> theWires;
  SmallVector<cudaq::quake::UnwrapOp> unwrapRefs;
  llvm::EquivalenceClasses<void *> eqClasses;
  DenseMap<void *, unsigned> setIds;
  unsigned cardinality = 0;
  bool analysisFailed = false;
};

template <typename OP>
class CollapseWrappers : public OpRewritePattern<OP> {
public:
  using Base = OpRewritePattern<OP>;
  explicit CollapseWrappers(MLIRContext *ctx, RegToMemAnalysis &analysis,
                            ArrayRef<Value> allocas)
      : Base(ctx), analysis(analysis), allocas(allocas) {}

  LogicalResult matchAndRewrite(OP op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto findLookupValue = [&](Value v) -> Value {
      // Check whether `v` is a quake.unwrap first, to avoid address clashes in
      // `analysis`
      if (auto u = v.template getDefiningOp<cudaq::quake::UnwrapOp>())
        return u.getRefValue();
      if (auto id = analysis.idFromValue(v))
        return allocas[*id];
      return v;
    };
    auto collect = [&](auto values) {
      SmallVector<Value> args;
      for (auto v : values)
        args.push_back(findLookupValue(v));
      return args;
    };
    auto eraseWrapUsers = [&](auto op) {
      for (auto *usr : op->getUsers())
        if (isa<cudaq::quake::WrapOp>(usr))
          rewriter.eraseOp(usr);
    };

    auto wireTy = cudaq::quake::WireType::get(rewriter.getContext());
    if constexpr (cudaq::quake::isMeasure<OP>) {
      auto args = collect(op.getOperands());
      auto nameAttr = op.getRegisterNameAttr();
      eraseWrapUsers(op);
      auto newOp =
          OP::create(rewriter, loc, ArrayRef<Type>{op.getMeasOut().getType()},
                     args, nameAttr);
      op.getResult(0).replaceAllUsesWith(newOp.getResult(0));
      rewriter.eraseOp(op);
    } else if constexpr (std::is_same_v<OP, cudaq::quake::BarrierOp>) {
      auto targets = collect(op.getTargets());
      eraseWrapUsers(op);
      OP::create(rewriter, loc, TypeRange{}, targets);
      rewriter.eraseOp(op);
    } else if constexpr (std::is_same_v<OP, cudaq::quake::ResetOp>) {
      // Reset is a special case.
      auto targ = findLookupValue(op.getTargets());
      eraseWrapUsers(op);
      cudaq::quake::ResetOp::create(rewriter, loc, TypeRange{}, targ);
      Value unwrap =
          cudaq::quake::UnwrapOp::create(rewriter, loc, wireTy, targ);
      rewriter.replaceOp(op, {unwrap});
    } else if constexpr (std::is_same_v<OP, cudaq::quake::SinkOp>) {
      auto targ = findLookupValue(op.getTarget());
      rewriter.replaceOpWithNewOp<cudaq::quake::DeallocOp>(op, targ);
    } else if constexpr (std::is_same_v<OP, cudaq::quake::ReturnWireOp>) {
      rewriter.eraseOp(op);
    } else {
      auto ctrls = collect(op.getControls());
      auto targs = collect(op.getTargets());
      eraseWrapUsers(op);
      OP::create(rewriter, loc, op.getIsAdj(), op.getParameters(), ctrls, targs,
                 op.getNegatedQubitControlsAttr());
      // Recreate results only for operands that were wires. Non-wire controls
      // and targets are already in memory form and have no result to replace.
      SmallVector<Value> unwraps;
      for (auto [original, t] : llvm::zip(op.getControls(), ctrls)) {
        if (!isa<cudaq::quake::WireType>(original.getType()))
          continue;
        unwraps.push_back(
            cudaq::quake::UnwrapOp::create(rewriter, loc, wireTy, t));
      }
      for (auto [original, t] : llvm::zip(op.getTargets(), targs)) {
        if (!isa<cudaq::quake::WireType>(original.getType()))
          continue;
        unwraps.push_back(
            cudaq::quake::UnwrapOp::create(rewriter, loc, wireTy, t));
      }
      rewriter.replaceOp(op, unwraps);
    }
    return success();
  }

  RegToMemAnalysis &analysis;
  ArrayRef<Value> allocas;
};

struct EraseWiresBranch : public OpRewritePattern<cf::BranchOp> {
  explicit EraseWiresBranch(MLIRContext *ctx, BlockSet &blocks)
      : OpRewritePattern(ctx), blocks(blocks) {}

  LogicalResult matchAndRewrite(cf::BranchOp branch,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> newOperands;
    for (auto v : branch.getDestOperands()) {
      if (cudaq::quake::isLinearType(v.getType()))
        blocks.insert(branch.getDest());
      else
        newOperands.push_back(v);
    }
    rewriter.replaceOpWithNewOp<cf::BranchOp>(branch, newOperands,
                                              branch.getDest());
    return success();
  }

  BlockSet &blocks;
};

struct EraseWiresCondBranch : public OpRewritePattern<cf::CondBranchOp> {
  explicit EraseWiresCondBranch(MLIRContext *ctx, BlockSet &blocks)
      : OpRewritePattern(ctx), blocks(blocks) {}

  LogicalResult matchAndRewrite(cf::CondBranchOp branch,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> newTrueOperands;
    for (auto v : branch.getTrueDestOperands()) {
      if (cudaq::quake::isLinearType(v.getType()))
        blocks.insert(branch.getTrueDest());
      else
        newTrueOperands.push_back(v);
    }
    SmallVector<Value> newFalseOperands;
    for (auto v : branch.getFalseDestOperands()) {
      if (cudaq::quake::isLinearType(v.getType()))
        blocks.insert(branch.getFalseDest());
      else
        newFalseOperands.push_back(v);
    }
    rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        branch, branch.getCondition(), branch.getTrueDest(), newTrueOperands,
        branch.getFalseDest(), newFalseOperands);
    return success();
  }
  BlockSet &blocks;
};
} // namespace

/// Rebuild every `cc.continue` in \p region without its wire operands. Once a
/// region's qubits are back on references, it no longer passes wires out.
static void dropWireOperandsOfContinues(Region &region,
                                        PatternRewriter &rewriter) {
  for (auto &block : region)
    for (auto &op : block)
      if (auto cont = dyn_cast<cudaq::cc::ContinueOp>(op)) {
        SmallVector<Value> operands;
        for (auto v : cont.getOperands())
          if (!cudaq::quake::isLinearType(v.getType()))
            operands.push_back(v);
        OpBuilder builder(cont);
        cudaq::cc::ContinueOp::create(builder, cont.getLoc(), operands);
        rewriter.eraseOp(cont);
      }
}

/// The values that replace the results of \p op, which \p newOp rebuilds
/// without wire results. A wire result becomes a `quake.unwrap` of its qubit's
/// allocation, and any other result becomes the next result of \p newOp.
static SmallVector<Value> replaceWireResults(Operation *op, Operation *newOp,
                                             RegToMemAnalysis &analysis,
                                             ArrayRef<Value> allocas,
                                             PatternRewriter &rewriter) {
  auto wireTy = cudaq::quake::WireType::get(rewriter.getContext());
  SmallVector<Value> replacements;
  unsigned i = 0;
  for (auto v : op->getResults()) {
    if (cudaq::quake::isLinearType(v.getType())) {
      auto id = analysis.idFromValue(v);
      assert(id);
      replacements.push_back(cudaq::quake::UnwrapOp::create(
          rewriter, op->getLoc(), wireTy, allocas[*id]));
    } else {
      replacements.push_back(newOp->getResult(i++));
    }
  }
  return replacements;
}

namespace {

/// Rewrite a `cc.scope` that returns wires as one that does not, as
/// `EraseWiresIf` does for `cc.if`. A scope returns wires when a loop body
/// allocates a local value: each unrolled iteration keeps its scope for that
/// allocation, and the qubits the body uses pass out through the scope's
/// results.
struct EraseWiresScope : public OpRewritePattern<cudaq::cc::ScopeOp> {
  explicit EraseWiresScope(MLIRContext *ctx, RegToMemAnalysis &analysis,
                           ArrayRef<Value> allocas)
      : OpRewritePattern(ctx), analysis(analysis), allocas(allocas) {}

  LogicalResult matchAndRewrite(cudaq::cc::ScopeOp scope,
                                PatternRewriter &rewriter) const override {
    // The builder for `cc.scope` adds an entry block, which would stay empty
    // in front of the blocks moved in below, so build the operation directly.
    OperationState state(scope.getLoc(),
                         cudaq::cc::ScopeOp::getOperationName());
    for (auto ty : scope.getResultTypes())
      if (!cudaq::quake::isLinearType(ty))
        state.addTypes(ty);
    state.addAttributes(scope->getAttrs());
    state.addRegion();
    auto newScope = cast<cudaq::cc::ScopeOp>(rewriter.create(state));
    rewriter.inlineRegionBefore(scope.getRegion(), newScope.getRegion(),
                                newScope.getRegion().end());
    dropWireOperandsOfContinues(newScope.getRegion(), rewriter);
    rewriter.replaceOp(scope, replaceWireResults(scope, newScope, analysis,
                                                 allocas, rewriter));
    return success();
  }

  RegToMemAnalysis &analysis;
  ArrayRef<Value> allocas;
};

struct EraseWiresIf : public OpRewritePattern<cudaq::cc::IfOp> {
  explicit EraseWiresIf(MLIRContext *ctx, RegToMemAnalysis &analysis,
                        ArrayRef<Value> allocas)
      : OpRewritePattern(ctx), analysis(analysis), allocas(allocas) {}

  // Rewriting the cc.if operation is done in a single step here. It can
  // probably be decomposed into smaller steps. We eliminate the original
  // cc.if's wire arguments, entry block arguments, prune the cc.continue's
  // return list, and replace any users of the wire outputs with quake.unwrap
  // operations.
  LogicalResult matchAndRewrite(cudaq::cc::IfOp ifOp,
                                PatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    auto wireTy = cudaq::quake::WireType::get(ctx);

    // Create a new if operation, pruning the result type and discarding the
    // operands of the original if operation.
    SmallVector<Type> newIfTy;
    for (auto ty : ifOp.getResultTypes())
      if (!cudaq::quake::isLinearType(ty))
        newIfTy.push_back(ty);
    auto origThenArgs = ifOp.getThenRegion().front().getArguments();
    auto origElseArgs = ifOp.getElseRegion().front().getArguments();
    auto newIf = cudaq::cc::IfOp::create(
        rewriter, ifOp.getLoc(), newIfTy, ifOp.getCondition(),
        [&](OpBuilder &, Location, Region &region) {
          rewriter.inlineRegionBefore(ifOp.getThenRegion(), region,
                                      region.end());
        },
        [&](OpBuilder &, Location, Region &region) {
          rewriter.inlineRegionBefore(ifOp.getElseRegion(), region,
                                      region.end());
        });

    // Erase entry block arguments and prune the cc.continue operations.
    auto replaceArgsContinues = [&](Region &region,
                                    MutableArrayRef<BlockArgument> origArgs) {
      auto &entry = region.front();
      const unsigned count = entry.getNumArguments();
      {
        OpBuilder builder(ctx);
        builder.setInsertionPointToStart(&entry);
        for (auto [arg, from] : llvm::zip(entry.getArguments(), origArgs)) {
          auto id = analysis.idFromValue(from);
          assert(id);
          auto unwrap = cudaq::quake::UnwrapOp::create(builder, ifOp.getLoc(),
                                                       wireTy, allocas[*id]);
          arg.replaceAllUsesWith(unwrap);
        }
      }
      entry.eraseArguments(0, count);
      dropWireOperandsOfContinues(region, rewriter);
    };
    replaceArgsContinues(newIf.getThenRegion(), origThenArgs);
    replaceArgsContinues(newIf.getElseRegion(), origElseArgs);

    // Replace any original uses with uses of a mix of the new if op's values
    // (if not type wire) or quake.unwrap operations (only if type wire).
    rewriter.replaceOp(
        ifOp, replaceWireResults(ifOp, newIf, analysis, allocas, rewriter));
    return success();
  }

  RegToMemAnalysis &analysis;
  ArrayRef<Value> allocas;
};

/// Convert a wire-form quake.evince back to ref form. Each wire result is
/// replaced by its wire input (pass-through), and the op is rebuilt with the
/// corresponding alloca refs so it is legal after regtomem.
class CollapseEvinceWires : public OpRewritePattern<cudaq::quake::EvinceOp> {
public:
  explicit CollapseEvinceWires(MLIRContext *ctx, RegToMemAnalysis &analysis,
                               ArrayRef<Value> allocas)
      : OpRewritePattern(ctx), analysis(analysis), allocas(allocas) {}

  LogicalResult matchAndRewrite(cudaq::quake::EvinceOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> newArgs;
    unsigned resultIdx = 0;
    for (Value arg : op.getArgs()) {
      if (cudaq::quake::isLinearType(arg.getType())) {
        // RAUW the wire result with its input (pass-through) so users of the
        // result keep a valid value after we erase this op.
        op.getOuts()[resultIdx++].replaceAllUsesWith(arg);
        if (auto id = analysis.idFromValue(arg))
          newArgs.push_back(allocas[*id]);
      } else {
        newArgs.push_back(arg);
      }
    }
    auto newOp = cudaq::quake::EvinceOp::create(rewriter, op.getLoc(), newArgs);
    for (auto namedAttr : op->getAttrs())
      newOp->setAttr(namedAttr.getName(), namedAttr.getValue());
    rewriter.eraseOp(op);
    return success();
  }

  RegToMemAnalysis &analysis;
  ArrayRef<Value> allocas;
};

#define NOWRAP(OP) CollapseWrappers<cudaq::quake::OP>
#define NOWRAP_QUANTUM_OPS QUANTUM_OPS(NOWRAP)

class RegToMemPass : public cudaq::opt::impl::RegToMemBase<RegToMemPass> {
public:
  using RegToMemBase::RegToMemBase;

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    auto *ctx = &getContext();

    // 1) Run the analysis to find all potential variables and create their
    // equivalence classes.
    RegToMemAnalysis analysis(func);
    if (analysis.failed()) {
      LLVM_DEBUG(llvm::dbgs()
                 << "regtomem dataflow analysis for \"" << func.getName()
                 << "\" failed.\nAll wire uses must remain disjoint from the "
                    "source null/borrow to the sink/return operation.\n");
      return;
    }

    // 2) Replace each quake.null_wire with a quake.alloca.
    SmallVector<Value> allocas(analysis.getCardinality());
    SmallVector<Value> borrowAllocas;
    for (auto *nwire : llvm::reverse(analysis.getWires())) {
      OpBuilder builder(ctx);
      const bool fromWire = isa<cudaq::quake::BorrowWireOp>(nwire);
      if (fromWire)
        builder.setInsertionPointToStart(&func.getBody().front());
      else
        builder.setInsertionPoint(nwire);
      auto qrefTy = cudaq::quake::RefType::get(ctx);
      Value a = cudaq::quake::AllocaOp::create(builder, nwire->getLoc(), qrefTy,
                                               Value{});
      if (fromWire)
        borrowAllocas.push_back(a);
      if (auto opt = analysis.idFromValue(nwire->getResult(0))) {
        allocas[*opt] = a;
      } else {
        nwire->emitOpError("analysis failed: wire not seen\n");
        signalPassFailure();
        return;
      }
    }
    for (auto unwrap : analysis.getUnwrapReferences()) {
      if (auto opt = analysis.idFromValue(unwrap)) {
        allocas[*opt] = unwrap.getRefValue();
      } else {
        unwrap.emitOpError("analysis failed (unwrap)\n");
        signalPassFailure();
        return;
      }
    }
    LLVM_DEBUG(llvm::dbgs() << "After placing allocations:\n"
                            << func << "\n\n");

    // 3) Replace each gate pattern (either wrapped or value-ssa form) with a
    // gate in memory-ssa form.
    auto hasNoWires = [](Operation *op) {
      return op->getOperands().empty() ||
             !llvm::any_of(op->getOperands(), [](Value v) {
               return v && cudaq::quake::isLinearType(v.getType());
             });
    };
    BlockSet fixupBlocks;
    RewritePatternSet patterns(ctx);
    patterns
        .insert<NOWRAP_QUANTUM_OPS, CollapseWrappers<cudaq::quake::BarrierOp>,
                CollapseWrappers<cudaq::quake::ResetOp>,
                CollapseWrappers<cudaq::quake::ReturnWireOp>,
                CollapseWrappers<cudaq::quake::SinkOp>, EraseWiresIf,
                EraseWiresScope, CollapseEvinceWires>(ctx, analysis, allocas);
    patterns.insert<EraseWiresBranch, EraseWiresCondBranch>(ctx, fixupBlocks);
    ConversionTarget target(*ctx);
    target.addDynamicallyLegalOp<RAW_QUANTUM_OPS, cudaq::quake::BarrierOp,
                                 cudaq::quake::ResetOp, cf::BranchOp,
                                 cf::CondBranchOp, cudaq::cc::IfOp,
                                 cudaq::quake::EvinceOp>(
        [&](Operation *op) { return hasNoWires(op); });
    target.addDynamicallyLegalOp<cudaq::cc::ScopeOp>(
        [](cudaq::cc::ScopeOp scope) {
          return llvm::none_of(scope.getResultTypes(), [](Type ty) {
            return cudaq::quake::isLinearType(ty);
          });
        });
    target.addIllegalOp<cudaq::quake::SinkOp, cudaq::quake::ReturnWireOp>();
    target.addLegalOp<cudaq::quake::UnwrapOp, cudaq::quake::DeallocOp>();
    target.addLegalDialect<cudaq::cc::CCDialect>();
    if (failed(applyPartialConversion(func, target, std::move(patterns)))) {
      func.emitError("error converting to memory form\n");
      signalPassFailure();
      return;
    }
    LLVM_DEBUG(llvm::dbgs() << "After converting to memory SSA form:\n"
                            << func << "\n\n");

    // 4) Cleanup all the block arguments, NullWireOp, or UnwrapOp.
    cleanupBlocks(fixupBlocks);
    func.walk([&](Operation *op) -> WalkResult {
      if (isa<cudaq::quake::NullWireOp, cudaq::quake::BorrowWireOp,
              cudaq::quake::UnwrapOp>(op) &&
          op->getUses().empty()) {
        op->erase();
        return WalkResult::skip();
      }
      if (isa<func::ReturnOp>(op) && !borrowAllocas.empty()) {
        OpBuilder builder(op);
        for (auto v : borrowAllocas)
          cudaq::quake::DeallocOp::create(builder, func.getLoc(), v);
      }
      return WalkResult::advance();
    });
    LLVM_DEBUG(llvm::dbgs() << "After cleanup:\n" << func << "\n\n");
  }

  void cleanupBlocks(const BlockSet &blocks) {
    for (auto *b : blocks) {
      unsigned i = 0;
      for (auto arg : b->getArguments()) {
        if (cudaq::quake::isLinearType(arg.getType()))
          b->eraseArgument(i);
        else
          ++i;
      }
    }
  }
};
} // namespace
