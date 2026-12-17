/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2025 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// These patterns are used by the loft-array-alloc and cc-loop-unroll passes.

// This file must be included after a `using namespace mlir;` as it uses bare
// identifiers from that namespace.

#include "llvm/ADT/SetVector.h"

namespace {
class AllocaPattern : public OpRewritePattern<cudaq::cc::AllocaOp> {
public:
  explicit AllocaPattern(MLIRContext *ctx, DominanceInfo &di, StringRef fn)
      : OpRewritePattern(ctx), dom(di), funcName(fn) {}

  LogicalResult matchAndRewrite(cudaq::cc::AllocaOp alloc,
                                PatternRewriter &rewriter) const override {
    SmallVector<Operation *> stores;
    if (!isGoodCandidate(alloc, stores, dom))
      return failure();

    LLVM_DEBUG(llvm::dbgs() << "Candidate was found\n");
    auto allocTy = alloc.getElementType();
    auto arrTy = cast<cudaq::cc::ArrayType>(allocTy);
    auto eleTy = arrTy.getElementType();

    SmallVector<Attribute> values;

    // Every element of `stores` must be a cc::StoreOp with a ConstantOp as the
    // value argument. Build the array attr to attach to a cc.const_array.
    for (auto *op : stores) {
      auto store = cast<cudaq::cc::StoreOp>(op);
      auto *valOp = store.getValue().getDefiningOp();
      if (auto con = dyn_cast<arith::ConstantOp>(valOp))
        values.push_back(con.getValueAttr());
      else if (auto con = dyn_cast<complex::ConstantOp>(valOp))
        values.push_back(con.getValueAttr());
      else
        return alloc.emitOpError("could not fold");
    }

    // Create the cc.const_array.
    auto valuesAttr = rewriter.getArrayAttr(values);
    auto loc = alloc.getLoc();
    Value conArr =
        cudaq::cc::ConstantArrayOp::create(rewriter, loc, arrTy, valuesAttr);

    assert(conArr && "must have created the constant array");
    LLVM_DEBUG(llvm::dbgs() << "constant array is:\n" << conArr << '\n');
    bool cannotEraseAlloc = false;

    // Collect all the stores, casts, and compute_ptr to be erased safely and in
    // topological order.
    llvm::SetVector<Operation *> opsToErase;

    // Rewalk all the uses of alloc, u, which must be cc.cast or cc.compute_ptr.
    // For each u remove a store and replace a load with a cc.extract_value.
    for (auto *user : alloc->getUsers()) {
      if (!user)
        continue;
      std::int32_t offset = 0;
      bool dynamicIndex = false;
      if (auto cptr = dyn_cast<cudaq::cc::ComputePtrOp>(user)) {
        if (auto index = cptr.getConstantIndex(0))
          offset = *index;
        else
          dynamicIndex = true;
      }
      bool isLive = false;
      if (!isa<cudaq::cc::CastOp, cudaq::cc::ComputePtrOp>(user) ||
          dynamicIndex) {
        // A pointer with a dynamic index reads an element that is not known
        // here. It and its loads stay, and the array stays in memory for them
        // to read, now initialized by one store of the constant array in place
        // of the sequence of element stores.
        cannotEraseAlloc = isLive = true;
      } else {
        for (auto *useuser : user->getUsers()) {
          if (!useuser)
            continue;
          if (auto load = dyn_cast<cudaq::cc::LoadOp>(useuser)) {
            // This load reads the array through a cast to another element
            // type. Python does that for a `list[bool]`, which it stores as
            // `i8` and reads as `i1`. Replacing the load with an element of
            // the constant array would hand its users an `i8` where they
            // expect an `i1`, which fails verification. Leave the load alone
            // and keep the array in memory for it to read.
            if (load.getType() != eleTy) {
              cannotEraseAlloc = isLive = true;
              continue;
            }
            rewriter.setInsertionPointAfter(useuser);
            LLVM_DEBUG(llvm::dbgs() << "replaced load\n");
            // rewriter.replaceOpWithNewOp<cudaq::cc::ExtractValueOp>(
            //     load, eleTy, conArr,
            //     ArrayRef<cudaq::cc::ExtractValueArg>{offset});

            auto extractValue = cudaq::cc::ExtractValueOp::create(
                rewriter, loc, eleTy, conArr,
                ArrayRef<cudaq::cc::ExtractValueArg>{offset});
            rewriter.replaceAllUsesWith(load, extractValue);
            opsToErase.insert(load);
            continue;
          }
          if (isa<cudaq::cc::StoreOp>(useuser)) {
            opsToErase.insert(useuser);
            continue;
          }
          LLVM_DEBUG(llvm::dbgs() << "alloc is live\n");
          cannotEraseAlloc = isLive = true;
        }
      }
      if (!isLive)
        opsToErase.insert(user);
    }

    for (auto *e : opsToErase)
      rewriter.eraseOp(e);

    if (cannotEraseAlloc) {
      rewriter.setInsertionPointAfter(alloc);
      cudaq::cc::StoreOp::create(rewriter, loc, conArr, alloc);
      return success();
    }
    rewriter.eraseOp(alloc);
    return success();
  }

  // Determine if \p alloc is a legit candidate for promotion to a constant
  // array value. \p scoreboard is a vector of store operations. Each element of
  // the allocated array must be written to exactly 1 time, and the scoreboard
  // is used to track these stores. \p dom is the dominance info for this
  // function (to ensure the stores happen before uses).
  //
  // The finished array may be read. A read through the pointer that initialized
  // an element is a read of that element. A read through any other pointer that
  // is only loaded from, with a constant or a dynamic index, is also allowed. A
  // dynamic read could be of any element, so every store must precede it. A
  // pointer that is stored through again, or that escapes, disqualifies the
  // array.
  static bool isGoodCandidate(cudaq::cc::AllocaOp alloc,
                              SmallVectorImpl<Operation *> &scoreboard,
                              DominanceInfo &dom) {
    if (alloc.getSeqSize())
      return false;
    auto arrTy = dyn_cast<cudaq::cc::ArrayType>(alloc.getElementType());
    if (!arrTy || arrTy.isUnknownSize())
      return false;
    auto arrEleTy = arrTy.getElementType();
    if (!isa<IntegerType, FloatType, ComplexType>(arrEleTy))
      return false;

    // There must be at least `size` uses to initialize the entire array.
    auto size = arrTy.getSize();
    if (std::distance(alloc->getUses().begin(), alloc->getUses().end()) < size)
      return false;

    // Keep a scoreboard for every element in the array. Every element *must* be
    // stored to with a constant exactly one time.
    scoreboard.resize(size);
    for (int i = 0; i < size; i++)
      scoreboard[i] = nullptr;

    SmallVector<Operation *> toGlobalUses;
    SmallVector<SmallPtrSet<Operation *, 2>> loadSets(size);

    auto getWriteOp = [&](auto op, std::int32_t index) -> Operation * {
      Operation *theStore = nullptr;
      for (auto &use : op->getUses()) {
        Operation *u = use.getOwner();
        if (!u)
          return nullptr;

        if (auto store = dyn_cast<cudaq::cc::StoreOp>(u)) {
          if (op.getOperation() == store.getPtrvalue().getDefiningOp()) {
            if (theStore) {
              LLVM_DEBUG(llvm::dbgs()
                         << "more than 1 store to element of array\n");
              return nullptr;
            }
            LLVM_DEBUG(llvm::dbgs() << "found store: " << store << "\n");
            theStore = u;
          }
          continue;
        }
        if (isa<cudaq::quake::InitializeStateOp, cudaq::quake::CreateStateOp>(
                u)) {
          toGlobalUses.push_back(u);
          continue;
        }
        if (isa<cudaq::cc::LoadOp>(u)) {
          loadSets[index].insert(u);
          continue;
        }
        return nullptr;
      }
      return theStore &&
                     isa_and_present<arith::ConstantOp, complex::ConstantOp>(
                         dyn_cast<cudaq::cc::StoreOp>(theStore)
                             .getValue()
                             .getDefiningOp())
                 ? theStore
                 : nullptr;
    };

    // A pointer into the array is only read when every use of it is a load.
    auto isOnlyRead = [](Operation *ptr) {
      return llvm::all_of(ptr->getUsers(), [](Operation *user) {
        return isa<cudaq::cc::LoadOp>(user);
      });
    };

    auto unsizedArrTy = cudaq::cc::ArrayType::get(arrEleTy);
    auto ptrUnsizedArrTy = cudaq::cc::PointerType::get(unsizedArrTy);
    auto ptrArrEleTy = cudaq::cc::PointerType::get(arrEleTy);
    for (auto &use : alloc->getUses()) {
      // All uses *must* be a degenerate cc.cast, cc.compute_ptr, or
      // cc.init_state.
      auto *op = use.getOwner();
      if (!op) {
        LLVM_DEBUG(llvm::dbgs() << "use was not an op\n");
        return false;
      }
      if (auto cptr = dyn_cast<cudaq::cc::ComputePtrOp>(op)) {
        // The verifier of `cc.compute_ptr` guarantees that a constant index is
        // within the array.
        auto index = cptr.getConstantIndex(0);
        if (index)
          if (auto w = getWriteOp(cptr, *index)) {
            if (!scoreboard[*index]) {
              scoreboard[*index] = w;
              continue;
            }
            LLVM_DEBUG(llvm::dbgs() << "element is initialized twice\n");
            return false;
          }
        // This pointer does not initialize an element. If it is only ever read
        // through, it is a use of the finished array. A pointer with a constant
        // index has already recorded its loads against that element (see
        // `getWriteOp`). The loads through a pointer with a dynamic index could
        // read any element, so all of the stores must precede each of them.
        if (isOnlyRead(cptr)) {
          if (!index)
            for (Operation *load : cptr->getUsers())
              toGlobalUses.push_back(load);
          continue;
        }
        LLVM_DEBUG(llvm::dbgs()
                   << "pointer is written or escapes: " << *op << '\n');
        return false;
      }
      if (auto cast = dyn_cast<cudaq::cc::CastOp>(op)) {
        // Process casts that are used in store ops.
        if (cast.getType() == ptrArrEleTy) {
          if (auto w = getWriteOp(cast, 0)) {
            if (!scoreboard[0]) {
              scoreboard[0] = w;
              continue;
            }
            LLVM_DEBUG(llvm::dbgs() << "element is initialized twice\n");
            return false;
          }
          // A cast of the array to its first element that is only read.
          if (isOnlyRead(cast))
            continue;
          return false;
        }
        // Process casts that are used in quake.init_state or
        // quake.create_state.
        if (cast.getType() == ptrUnsizedArrTy) {
          if (cast->hasOneUse()) {
            auto &use = *cast->getUses().begin();
            Operation *u = use.getOwner();
            if (isa_and_present<cudaq::quake::InitializeStateOp,
                                cudaq::quake::CreateStateOp>(u)) {
              toGlobalUses.push_back(u);
              continue;
            }
          }
          return false;
        }
        LLVM_DEBUG(llvm::dbgs() << "unexpected cast: " << *op << '\n');
        toGlobalUses.push_back(op);
        continue;
      }
      if (isa<cudaq::quake::InitializeStateOp, cudaq::quake::CreateStateOp>(
              op)) {
        toGlobalUses.push_back(op);
        continue;
      }
      LLVM_DEBUG(llvm::dbgs() << "unexpected use: " << *op << '\n');
      toGlobalUses.push_back(op);
    }

    bool ok = std::all_of(scoreboard.begin(), scoreboard.end(),
                          [](bool b) { return b; });
    LLVM_DEBUG(llvm::dbgs() << "all elements of array are set: " << ok << '\n');
    if (ok) {
      // Verify dominance relations.

      // For all stores, the store of an element $e$ must dominate all loads of
      // $e$.
      for (int i = 0; i < size; ++i) {
        for (auto *load : loadSets[i])
          if (!dom.dominates(scoreboard[i], load)) {
            LLVM_DEBUG(llvm::dbgs()
                       << "store " << scoreboard[i]
                       << " doesn't dominate load: " << *load << '\n');
            return false;
          }
      }

      // For all global uses, all of the stores must dominate every use.
      for (auto *glob : toGlobalUses) {
        for (auto *store : scoreboard)
          if (!dom.dominates(store, glob)) {
            LLVM_DEBUG(llvm::dbgs()
                       << "store " << store << " doesn't dominate op: " << *glob
                       << '\n');
            return false;
          }
      }
    }
    return ok;
  }

  DominanceInfo &dom;
  StringRef funcName;
};
/// A constant array that has to stay in memory, because a read at a dynamic
/// index needs it there, is initialized by one store of the `cc.const_array`.
/// Loop unrolling can turn those dynamic indices into constants, and each load
/// at a constant index is then an element of the constant array. Replace such a
/// load with a `cc.extract_value`, and drop the array from memory when nothing
/// reads it any more. Without this, the reads at constant indices stay as loads
/// from the array in memory, and so does the constant array that initializes
/// it.
class LiftedArrayPattern : public OpRewritePattern<cudaq::cc::AllocaOp> {
public:
  explicit LiftedArrayPattern(MLIRContext *ctx, DominanceInfo &di)
      : OpRewritePattern(ctx), dom(di) {}

  LogicalResult matchAndRewrite(cudaq::cc::AllocaOp alloc,
                                PatternRewriter &rewriter) const override {
    if (alloc.getSeqSize())
      return failure();
    auto arrTy = dyn_cast<cudaq::cc::ArrayType>(alloc.getElementType());
    if (!arrTy || arrTy.isUnknownSize())
      return failure();
    auto eleTy = arrTy.getElementType();

    // The array is initialized by exactly one store of a constant array, and it
    // is otherwise used only through pointers to its elements.
    cudaq::cc::StoreOp init;
    for (auto *user : alloc->getUsers()) {
      if (auto store = dyn_cast<cudaq::cc::StoreOp>(user)) {
        if (store.getPtrvalue() != alloc.getResult() || init ||
            !store.getValue().getDefiningOp<cudaq::cc::ConstantArrayOp>())
          return failure();
        init = store;
      } else if (!isa<cudaq::cc::CastOp, cudaq::cc::ComputePtrOp>(user)) {
        return failure();
      }
    }
    if (!init)
      return failure();
    Value conArr = init.getValue();

    bool changed = false;
    bool stillRead = false;
    SmallVector<Operation *> pointers;
    for (auto *user : alloc->getUsers())
      if (user != init.getOperation())
        pointers.push_back(user);
    for (auto *pointer : pointers) {
      std::int32_t offset = 0;
      if (auto cptr = dyn_cast<cudaq::cc::ComputePtrOp>(pointer)) {
        auto index = cptr.getConstantIndex(0);
        if (!index || cptr.getRawConstantIndices().size() != 1) {
          stillRead = true;
          continue;
        }
        offset = *index;
      }
      // Only loads of an element, after the initialization, are replaced. A
      // load through a cast to another element type is left alone.
      SmallVector<cudaq::cc::LoadOp> loads;
      bool onlyLoads = true;
      for (auto *use : pointer->getUsers()) {
        auto load = dyn_cast<cudaq::cc::LoadOp>(use);
        if (!load || load.getType() != eleTy ||
            !dom.properlyDominates(init.getOperation(), load.getOperation())) {
          onlyLoads = false;
          break;
        }
        loads.push_back(load);
      }
      if (!onlyLoads) {
        stillRead = true;
        continue;
      }
      for (auto load : loads) {
        rewriter.setInsertionPoint(load);
        auto element = cudaq::cc::ExtractValueOp::create(
            rewriter, load.getLoc(), eleTy, conArr,
            ArrayRef<cudaq::cc::ExtractValueArg>{offset});
        rewriter.replaceOp(load, element.getResult());
      }
      rewriter.eraseOp(pointer);
      changed = true;
    }
    if (!changed)
      return failure();
    if (!stillRead) {
      rewriter.eraseOp(init);
      rewriter.eraseOp(alloc);
    }
    return success();
  }

private:
  DominanceInfo &dom;
};
/// A load of an element of a constant global array, at a constant index, is the
/// value of that element in the initializer of the global. Replace the load
/// with the constant. The array is read in place through `cc.address_of`,
/// possibly through a `cc.cast` to the element type, and possibly through a
/// `cc.compute_ptr` with one constant index. Loop unrolling creates such reads:
/// a read at the index of the loop becomes a read at a constant index, and the
/// elements of an array that is read in a loop are, by then, a global.
class ConstantGlobalLoadPattern : public OpRewritePattern<cudaq::cc::LoadOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(cudaq::cc::LoadOp load,
                                PatternRewriter &rewriter) const override {
    Value pointer = load.getPtrvalue();
    std::int64_t offset = 0;
    if (auto cptr = pointer.getDefiningOp<cudaq::cc::ComputePtrOp>()) {
      auto index = cptr.getConstantIndex(0);
      if (!index || cptr.getRawConstantIndices().size() != 1)
        return failure();
      offset = *index;
      pointer = cptr.getBase();
    }
    if (auto cast = pointer.getDefiningOp<cudaq::cc::CastOp>())
      pointer = cast.getValue();
    auto address = pointer.getDefiningOp<cudaq::cc::AddressOfOp>();
    if (!address)
      return failure();
    auto global = SymbolTable::lookupNearestSymbolFrom<cudaq::cc::GlobalOp>(
        load, address.getGlobalNameAttr());
    if (!global || !global.getConstant())
      return failure();
    auto arrTy = dyn_cast<cudaq::cc::ArrayType>(global.getGlobalType());
    if (!arrTy || arrTy.isUnknownSize())
      return failure();
    Type eleTy = arrTy.getElementType();
    if (load.getType() != eleTy || offset < 0 ||
        offset >= static_cast<std::int64_t>(arrTy.getSize()))
      return failure();

    // The element of the initializer, which is a dense or an array attribute.
    Attribute element;
    if (auto dense =
            dyn_cast_if_present<DenseElementsAttr>(global.getValueAttr())) {
      if (dense.getNumElements() != static_cast<std::int64_t>(arrTy.getSize()))
        return failure();
      element = *(dense.getValues<Attribute>().begin() + offset);
    } else if (auto array =
                   dyn_cast_if_present<ArrayAttr>(global.getValueAttr())) {
      if (array.size() != static_cast<std::size_t>(arrTy.getSize()))
        return failure();
      element = array[offset];
    } else {
      return failure();
    }
    auto typed = dyn_cast_if_present<TypedAttr>(element);
    if (!typed || typed.getType() != eleTy ||
        !isa<IntegerType, FloatType>(eleTy))
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(load, eleTy, typed);
    return success();
  }
};
} // namespace
