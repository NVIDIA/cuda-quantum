/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "SingleQubitChain.h"
#include "cudaq/Optimizer/Dialect/CC/CCDialect.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeDialect.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <gtest/gtest.h>
#include <string>

using namespace mlir;

static bool isGate(Operation *op) {
  return isa<cudaq::quake::OperatorInterface>(op);
}

namespace {

/// Parse `text` and expose the gates of its one function in textual order.
struct Fixture {
  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  SmallVector<Operation *> gates;

  explicit Fixture(StringRef text) {
    context.loadDialect<cudaq::quake::QuakeDialect, cudaq::cc::CCDialect,
                        func::FuncDialect, cf::ControlFlowDialect>();
    module = parseSourceString<ModuleOp>(text, &context);
    EXPECT_TRUE(module);
    if (!module)
      return;
    module->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isGate(op))
        gates.push_back(op);
    });
  }

  Operation *next(unsigned i) {
    return cudaq::opt::getNextInChain(gates[i], isGate);
  }
  Operation *prev(unsigned i) {
    return cudaq::opt::getPrevInChain(gates[i], isGate);
  }
  bool head(unsigned i) { return cudaq::opt::isChainHead(gates[i], isGate); }

  /// next and prev are one relation read in two directions.
  void expectInverse() {
    for (Operation *op : gates) {
      if (Operation *n = cudaq::opt::getNextInChain(op, isGate))
        EXPECT_EQ(cudaq::opt::getPrevInChain(n, isGate), op);
      if (Operation *p = cudaq::opt::getPrevInChain(op, isGate))
        EXPECT_EQ(cudaq::opt::getNextInChain(p, isGate), op);
    }
  }
};
} // namespace

TEST(SingleQubitChainTest, StraightLine) {
  Fixture f(R"(func.func @f(%w: !quake.wire) -> !quake.wire {
    %0 = quake.h %w : (!quake.wire) -> !quake.wire
    %1 = quake.t %0 : (!quake.wire) -> !quake.wire
    %2 = quake.s %1 : (!quake.wire) -> !quake.wire
    return %2 : !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  EXPECT_TRUE(f.head(0));
  EXPECT_FALSE(f.head(1));
  EXPECT_FALSE(f.head(2));
  EXPECT_EQ(f.next(0), f.gates[1]);
  EXPECT_EQ(f.next(1), f.gates[2]);
  EXPECT_EQ(f.next(2), nullptr);
  EXPECT_EQ(f.prev(0), nullptr);
  EXPECT_EQ(f.prev(2), f.gates[1]);
  f.expectInverse();
}

// Wires that comingle in every pairing: each gate consumes lanes that come
// from two different gates, so no gate continues another's chain.
TEST(SingleQubitChainTest, ComminglingWiresAreSeparateChains) {
  Fixture f(R"(func.func @f(%a: !quake.wire, %b: !quake.wire,
                            %c: !quake.wire) -> (!quake.wire, !quake.wire,
                                                 !quake.wire) {
    %0:2 = quake.x [%b] %a : (!quake.wire, !quake.wire) -> (!quake.wire, !quake.wire)
    %1:2 = quake.x [%c] %0#0 : (!quake.wire, !quake.wire) -> (!quake.wire, !quake.wire)
    %2:2 = quake.x [%0#1] %1#1 : (!quake.wire, !quake.wire) -> (!quake.wire, !quake.wire)
    return %2#0, %1#0, %2#1 : !quake.wire, !quake.wire, !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT_TRUE(f.head(i));
    EXPECT_EQ(f.next(i), nullptr);
    EXPECT_EQ(f.prev(i), nullptr);
  }
  f.expectInverse();
}

TEST(SingleQubitChainTest, ControlledChainNeedsTheSameLanes) {
  Fixture f(R"(func.func @f(%c: !quake.wire, %t: !quake.wire)
      -> (!quake.wire, !quake.wire) {
    %0:2 = quake.x [%c] %t : (!quake.wire, !quake.wire) -> (!quake.wire, !quake.wire)
    %1:2 = quake.x [%0#0] %0#1 : (!quake.wire, !quake.wire) -> (!quake.wire, !quake.wire)
    %2:2 = quake.x [%1#1] %1#0 : (!quake.wire, !quake.wire) -> (!quake.wire, !quake.wire)
    return %2#0, %2#1 : !quake.wire, !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  // The second gate repeats the lanes of the first. The third swaps the
  // control and the target, so it starts a new chain.
  EXPECT_EQ(f.next(0), f.gates[1]);
  EXPECT_EQ(f.prev(1), f.gates[0]);
  EXPECT_EQ(f.next(1), nullptr);
  EXPECT_TRUE(f.head(2));
  f.expectInverse();
}

TEST(SingleQubitChainTest, ChainCrossesAnOrdinaryScope) {
  Fixture f(R"(func.func @f(%w: !quake.wire) -> !quake.wire {
    %0 = quake.t %w : (!quake.wire) -> !quake.wire
    %1 = cc.scope -> (!quake.wire) {
      %2 = quake.s %0 : (!quake.wire) -> !quake.wire
      cc.continue %2 : !quake.wire
    }
    %3 = quake.t %1 : (!quake.wire) -> !quake.wire
    return %3 : !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  EXPECT_EQ(f.next(0), f.gates[1]);
  EXPECT_EQ(f.next(1), f.gates[2]);
  EXPECT_EQ(f.prev(1), f.gates[0]);
  EXPECT_EQ(f.prev(2), f.gates[1]);
  EXPECT_TRUE(f.head(0));
  EXPECT_FALSE(f.head(1));
  EXPECT_FALSE(f.head(2));
  f.expectInverse();
}

TEST(SingleQubitChainTest, ChainCrossesNestedScopes) {
  Fixture f(R"(func.func @f(%w: !quake.wire) -> !quake.wire {
    %0 = quake.t %w : (!quake.wire) -> !quake.wire
    %1 = cc.scope -> (!quake.wire) {
      %2 = cc.scope -> (!quake.wire) {
        %3 = quake.s %0 : (!quake.wire) -> !quake.wire
        cc.continue %3 : !quake.wire
      }
      cc.continue %2 : !quake.wire
    }
    %4 = quake.t %1 : (!quake.wire) -> !quake.wire
    return %4 : !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  EXPECT_EQ(f.next(0), f.gates[1]);
  EXPECT_EQ(f.next(1), f.gates[2]);
  EXPECT_EQ(f.prev(2), f.gates[1]);
  EXPECT_EQ(f.prev(1), f.gates[0]);
  f.expectInverse();
}

// An atomic scope blocks only wires that cross its boundary.
TEST(SingleQubitChainTest, AtomicScopeBlocksCrossingOnly) {
  Fixture f(R"(func.func @f(%a: !quake.wire, %b: !quake.wire)
      -> (!quake.wire, !quake.wire) {
    %0 = quake.t %a : (!quake.wire) -> !quake.wire
    %1 = cc.scope -> (!quake.wire) atomic {
      %2 = quake.s %0 : (!quake.wire) -> !quake.wire
      %3 = quake.t %2 : (!quake.wire) -> !quake.wire
      cc.continue %3 : !quake.wire
    }
    %4 = cc.scope -> (!quake.wire) atomic {
      %5 = quake.t %b : (!quake.wire) -> !quake.wire
      %6 = quake.s %5 : (!quake.wire) -> !quake.wire
      cc.continue %6 : !quake.wire
    }
    return %1, %4 : !quake.wire, !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 5u);
  // Entering an atomic scope is refused, in both directions.
  EXPECT_EQ(f.next(0), nullptr);
  EXPECT_EQ(f.prev(1), nullptr);
  // A chain inside one is intact.
  EXPECT_EQ(f.next(1), f.gates[2]);
  EXPECT_EQ(f.prev(2), f.gates[1]);
  EXPECT_EQ(f.next(3), f.gates[4]);
  f.expectInverse();
}

// A scope with several exits merges its results, so the wire leaving it has no
// single producer. A chain must neither leave such a scope nor be reached
// through one.
TEST(SingleQubitChainTest, MultiExitScopeIsRefused) {
  Fixture f(R"(func.func @f(%c: i1) -> !quake.wire {
    %0 = cc.scope -> (!quake.wire) {
      cf.cond_br %c, ^bb1, ^bb2
    ^bb1:
      %1 = quake.null_wire
      %2 = quake.t %1 : (!quake.wire) -> !quake.wire
      cc.continue %2 : !quake.wire
    ^bb2:
      %3 = quake.null_wire
      %4 = quake.h %3 : (!quake.wire) -> !quake.wire
      cc.continue %4 : !quake.wire
    }
    %5 = quake.s %0 : (!quake.wire) -> !quake.wire
    return %5 : !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT_EQ(f.next(i), nullptr) << i;
    EXPECT_EQ(f.prev(i), nullptr) << i;
    EXPECT_TRUE(f.head(i)) << i;
  }
  f.expectInverse();
}

// The verifier lets one wire have several uses only when a `cf.cond_br`
// forwards it down both arms. Such a wire does not continue a chain, and the
// gates that receive it as a block argument start their own chains: a chain
// never follows a wire across a CFG edge.
TEST(SingleQubitChainTest, BranchForwardedWireEndsAChain) {
  Fixture f(R"(func.func @f(%w: !quake.wire, %c: i1) -> !quake.wire {
    %0 = quake.h %w : (!quake.wire) -> !quake.wire
    cf.cond_br %c, ^bb1(%0 : !quake.wire), ^bb2(%0 : !quake.wire)
  ^bb1(%a: !quake.wire):
    %1 = quake.t %a : (!quake.wire) -> !quake.wire
    return %1 : !quake.wire
  ^bb2(%b: !quake.wire):
    %2 = quake.s %b : (!quake.wire) -> !quake.wire
    return %2 : !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 3u);
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT_EQ(f.next(i), nullptr) << i;
    EXPECT_EQ(f.prev(i), nullptr) << i;
    EXPECT_TRUE(f.head(i)) << i;
  }
  f.expectInverse();
}

// The visit reaches each head once, in block order, with a chain that is
// current when it is reached, even after an earlier visit rewrote the IR.
TEST(SingleQubitChainTest, ForEachVisitsHeadsInOrderAndSurvivesErasure) {
  Fixture f(R"(func.func @f(%a: !quake.wire, %b: !quake.wire)
      -> (!quake.wire, !quake.wire) {
    %0 = quake.h %a : (!quake.wire) -> !quake.wire
    %1 = quake.t %b : (!quake.wire) -> !quake.wire
    %2 = quake.t %0 : (!quake.wire) -> !quake.wire
    %3 = quake.s %1 : (!quake.wire) -> !quake.wire
    %4 = quake.s %2 : (!quake.wire) -> !quake.wire
    return %4, %3 : !quake.wire, !quake.wire
  })");
  ASSERT_EQ(f.gates.size(), 5u);
  auto func = f.module->lookupSymbol<func::FuncOp>("f");
  ASSERT_TRUE(func);
  SmallVector<unsigned> sizes;
  SmallVector<std::string> headNames;
  cudaq::opt::forEachSingleQubitChain(
      func.getBody().front(), isGate, [&](cudaq::opt::SingleQubitChain &chain) {
        sizes.push_back(chain.operations.size());
        headNames.push_back(
            chain.operations.front()->getName().getStringRef().str());
        // Collapse the chain into one new gate placed before its head, as a
        // rewrite does, erasing the old operations.
        Operation *head = chain.operations.front();
        OpBuilder builder(head);
        SmallVector<Value> target{chain.inputs.front()};
        auto h = cudaq::quake::createAndThreadGate<cudaq::quake::HOp>(
            builder, head->getLoc(), UnitAttr{}, {}, {}, target);
        replaceSingleQubitChain(std::move(chain), h.getWires());
      });
  ASSERT_EQ(sizes.size(), 2u);
  EXPECT_EQ(sizes[0], 3u);
  EXPECT_EQ(sizes[1], 2u);
  EXPECT_EQ(headNames[0], "quake.h");
  EXPECT_EQ(headNames[1], "quake.t");
  // Each chain became one gate.
  unsigned remaining = 0;
  func.walk([&](Operation *op) { remaining += isGate(op); });
  EXPECT_EQ(remaining, 2u);
  EXPECT_TRUE(succeeded(verify(*f.module)));
}
