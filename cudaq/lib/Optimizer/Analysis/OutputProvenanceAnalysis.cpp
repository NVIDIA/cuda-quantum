/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/Analysis/OutputProvenanceAnalysis.h"
#include "cudaq/Frontend/nvqpp/AttributeNames.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;
using namespace cudaq;

namespace {
using Kind = opt::OutputPosition::Kind;

/// A qubit reference resolved to its root. An unknown index means "some element
/// of the register", and an opaque value is one the analysis cannot see
/// through, so it is assumed to overlap every other qubit.
struct Resolved {
  Value root;
  std::optional<std::int64_t> index;
  bool opaque = false;
};

bool overlaps(const Resolved &a, const Resolved &b) {
  if (a.opaque || b.opaque)
    return true;
  if (a.root != b.root)
    return false;
  return !a.index || !b.index || *a.index == *b.index;
}

/// Look through the operations that only select among the qubits of a register.
Resolved resolve(Value v) {
  std::optional<std::int64_t> index;
  while (true) {
    Operation *def = v.getDefiningOp();
    if (auto extract = dyn_cast_or_null<quake::ExtractRefOp>(def)) {
      // The element selected, when the index is a constant.
      index = std::nullopt;
      auto raw = extract.getRawIndex();
      if (raw != quake::ExtractRefOp::kDynamicIndex) {
        index = raw;
      } else if (extract.getIndex()) {
        APInt c;
        if (matchPattern(extract.getIndex(), m_ConstantInt(&c)))
          index = c.getSExtValue();
      }
      v = extract.getVeq();
      continue;
    }
    if (isa_and_nonnull<quake::SubVeqOp>(def)) {
      // The position in a sub-register is relative to the sub-register, so it
      // no longer names an element of the root.
      index = std::nullopt;
      v = def->getOperand(0);
      continue;
    }
    if (isa_and_nonnull<quake::RelaxSizeOp>(def)) {
      v = def->getOperand(0);
      continue;
    }
    break;
  }
  Operation *def = v.getDefiningOp();
  bool known = !def || isa<quake::AllocaOp>(def);
  return {v, index, !known};
}

/// The qubits one measurement acts on, in order. `width` is set to false when a
/// register of unknown size is measured.
SmallVector<Resolved> measuredQubits(Operation *meas, bool &widthKnown) {
  SmallVector<Resolved> qubits;
  widthKnown = true;
  auto interface = cast<quake::MeasurementInterface>(meas);
  for (Value target : interface.getTargets()) {
    Resolved r = resolve(target);
    if (auto veq = dyn_cast<quake::VeqType>(target.getType())) {
      if (!veq.hasSpecifiedSize()) {
        widthKnown = false;
        qubits.push_back({r.root, std::nullopt, r.opaque});
        continue;
      }
      // A whole register that is an allocation: element j is root[j].
      bool whole = target.getDefiningOp<quake::AllocaOp>() ||
                   (target.getDefiningOp<quake::RelaxSizeOp>() &&
                    target.getDefiningOp()
                        ->getOperand(0)
                        .getDefiningOp<quake::AllocaOp>());
      for (std::int64_t j = 0, n = veq.getSize(); j < n; ++j)
        qubits.push_back({r.root,
                          whole ? std::optional<std::int64_t>(j) : std::nullopt,
                          r.opaque});
    } else {
      qubits.push_back(r);
    }
  }
  return qubits;
}

/// The classical values that depend on a bit: follow it through the pure
/// operations that compute with it.
struct Slice {
  SmallVector<Operation *, 2> measurements;
  bool otherLeaf = false;
  bool throughCall = false;
};

void collect(Value v, Slice &slice) {
  Operation *def = v.getDefiningOp();
  if (!def) {
    slice.otherLeaf = true;
    return;
  }
  if (auto disc = dyn_cast<quake::DiscriminateOp>(def)) {
    Operation *meas = disc.getMeasurement().getDefiningOp();
    if (meas && isa<quake::MeasurementInterface>(meas)) {
      if (!llvm::is_contained(slice.measurements, meas))
        slice.measurements.push_back(meas);
    } else {
      slice.otherLeaf = true;
    }
    return;
  }
  if (isa<func::CallOp, quake::ApplyOp>(def)) {
    slice.otherLeaf = true;
    slice.throughCall = true;
    return;
  }
  if (def->getName().getStringRef().starts_with("arith.")) {
    for (Value operand : def->getOperands())
      collect(operand, slice);
    return;
  }
  slice.otherLeaf = true;
}

/// The straight-line entry code of a function: the body itself and the
/// `cc.scope` regions nested in it.
bool inStraightLineCode(Operation *op, func::FuncOp func) {
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp()) {
    if (p == func.getOperation())
      return true;
    if (!isa<cc::ScopeOp>(p))
      return false;
  }
  return false;
}

/// Empty if a measurement could be deferred to the end of the kernel, otherwise
/// the reason it could not.
std::string whyNotTerminal(Operation *meas, func::FuncOp func,
                           const llvm::DenseSet<Operation *> &outputOps) {
  if (!inStraightLineCode(meas, func))
    return "the measurement is not in straight-line code of the kernel";

  // Its result may only flow into output.
  SmallVector<Value> work(meas->getResults().begin(), meas->getResults().end());
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (Operation *user : v.getUsers()) {
      // The bits of a vector that is built element by element are widened and
      // stored into its buffer: that is output too, and it was checked to be.
      if (outputOps.contains(user)) {
        work.append(user->getResults().begin(), user->getResults().end());
        continue;
      }
      if (isa<quake::EvinceOp, quake::DiscriminateOp>(user) ||
          user->getName().getStringRef().starts_with("arith.")) {
        work.append(user->getResults().begin(), user->getResults().end());
        continue;
      }
      return "the result is used by " + user->getName().getStringRef().str();
    }
  }

  // Its qubits may not be used again.
  bool widthKnown;
  SmallVector<Resolved> qubits = measuredQubits(meas, widthKnown);
  for (Operation *op = meas->getNextNode(); op; op = op->getNextNode()) {
    std::string culprit;
    auto check = [&](Operation *inner) {
      // These only derive one reference from another; the operations that use
      // the derived reference are checked in their own right.
      if (isa<quake::ExtractRefOp, quake::SubVeqOp, quake::RelaxSizeOp,
              quake::VeqSizeOp, quake::DeallocOp, quake::EvinceOp>(inner))
        return;
      for (Value operand : inner->getOperands()) {
        if (!quake::isQuantumType(operand.getType()))
          continue;
        Resolved r = resolve(operand);
        for (const Resolved &q : qubits)
          if (overlaps(q, r)) {
            if (culprit.empty())
              culprit = inner->getName().getStringRef().str();
            return;
          }
      }
    };
    check(op);
    op->walk([&](Operation *inner) {
      if (inner != op)
        check(inner);
    });
    if (!culprit.empty())
      return "the qubit is used by " + culprit + " after its measurement";
  }
  return {};
}

/// The bit stored in each element of the stack buffer that \p init views, if
/// the buffer is written the way the frontend writes a vector of bits built
/// element by element: a `cc.alloca` of an array of bytes, one `cc.store` of a
/// widened bit to each element, at a constant index, before the vector is
/// logged, and no other use of the buffer. The stores and the widening are
/// added to \p outputOps. Empty if the buffer is anything else.
SmallVector<Value> storedBits(cc::SequenceInitOp init, Operation *evince,
                              llvm::DenseSet<Operation *> &outputOps) {
  Value buffer = init.getBuffer();
  while (auto cast = buffer.getDefiningOp<cc::CastOp>())
    buffer = cast.getOperand();
  auto alloca = buffer.getDefiningOp<cc::AllocaOp>();
  if (!alloca)
    return {};
  auto ptrTy = dyn_cast<cc::PointerType>(alloca.getType());
  auto arrTy =
      ptrTy ? dyn_cast<cc::ArrayType>(ptrTy.getElementType()) : cc::ArrayType{};
  if (!arrTy || arrTy.isUnknownSize())
    return {};
  const std::uint64_t n = arrTy.getSize();
  SmallVector<Value> bits(n);
  SmallVector<Operation *> stores;
  llvm::DenseSet<Operation *> widened;

  // One pointer to element \p index: it has exactly one use, a store.
  auto element = [&](Value ptr, std::uint64_t index) {
    if (index >= n || bits[index] || !ptr.hasOneUse())
      return false;
    auto store = dyn_cast<cc::StoreOp>(*ptr.getUsers().begin());
    if (!store || store.getPtrvalue() != ptr ||
        store->getBlock() != evince->getBlock() ||
        !store->isBeforeInBlock(evince))
      return false;
    Value value = store.getValue();
    if (auto widen = value.getDefiningOp<cc::CastOp>()) {
      if (!widen.getOperand().getType().isInteger(1))
        return false;
      widened.insert(widen);
      value = widen.getOperand();
    }
    if (!value.getType().isInteger(1))
      return false;
    bits[index] = value;
    stores.push_back(store);
    return true;
  };

  for (Operation *user : alloca->getUsers()) {
    if (auto cast = dyn_cast<cc::CastOp>(user)) {
      auto to = dyn_cast<cc::PointerType>(cast.getType());
      if (!to)
        return {};
      if (to.getElementType().isInteger(8)) {
        // A pointer to the first element.
        if (!element(cast, 0))
          return {};
      } else if (!llvm::all_of(cast->getUsers(), [&](Operation *u) {
                   return u == init.getOperation();
                 })) {
        // The only other use of the buffer is the view the vector is.
        return {};
      }
      continue;
    }
    if (auto ptr = dyn_cast<cc::ComputePtrOp>(user)) {
      auto idx = ptr.getRawConstantIndices();
      if (!ptr.getDynamicIndices().empty() || idx.size() != 1 ||
          idx[0] == cc::ComputePtrOp::getDynamicIndexValue() || idx[0] < 0 ||
          !element(ptr, idx[0]))
        return {};
      continue;
    }
    return {};
  }
  if (llvm::any_of(bits, [](Value v) { return !v; }))
    return {};
  outputOps.insert(stores.begin(), stores.end());
  outputOps.insert(widened.begin(), widened.end());
  return bits;
}

void classify(Value v, Operation *evince, func::FuncOp func,
              SmallVectorImpl<opt::OutputPosition> &out, bool &statik,
              bool &complete, llvm::DenseSet<Operation *> &outputOps) {
  opt::OutputPosition pos;
  pos.evince = evince;
  pos.type = v.getType();

  auto fail = [&](Kind kind, std::string reason) {
    pos.kind = kind;
    pos.reason = std::move(reason);
    out.push_back(std::move(pos));
  };

  // A vector of bits: one position per bit, if it is a register of known size.
  if (auto seq = dyn_cast<cc::SequenceType>(v.getType())) {
    pos.type = seq.getElementType();
    auto disc = v.getDefiningOp<quake::DiscriminateOp>();
    Operation *meas = disc ? disc.getMeasurement().getDefiningOp() : nullptr;
    if (!meas || !isa<quake::MeasurementInterface>(meas)) {
      // A vector made from its elements, of a length that is known, is a
      // position for each of its elements.
      if (auto init = v.getDefiningOp<cc::SequenceInitOp>()) {
        // A vector written element by element, each of which is a bit: the
        // position of each is that of its bit.
        SmallVector<Value> bits = storedBits(init, evince, outputOps);
        if (!bits.empty()) {
          for (Value bit : bits)
            classify(bit, evince, func, out, statik, complete, outputOps);
          return;
        }
        std::optional<std::uint64_t> length;
        if (Value len = init.getLength()) {
          APInt value;
          if (matchPattern(len, m_ConstantInt(&value)))
            length = value.getZExtValue();
        } else if (auto ptrTy =
                       dyn_cast<cc::PointerType>(init.getBuffer().getType())) {
          if (auto arrTy = dyn_cast<cc::ArrayType>(ptrTy.getElementType());
              arrTy && !arrTy.isUnknownSize())
            length = arrTy.getSize();
        }
        if (length) {
          for (std::uint64_t i = 0; i < *length; ++i) {
            opt::OutputPosition each = pos;
            each.kind = Kind::Other;
            each.reason = "an element of a vector that is not a measurement";
            out.push_back(std::move(each));
          }
          return;
        }
      }
      // The number of records that this vector logs is not known.
      statik = false;
      return fail(Kind::Other,
                  "the vector is not the outcome of a measurement");
    }
    bool widthKnown;
    SmallVector<Resolved> qubits = measuredQubits(meas, widthKnown);
    std::string why = whyNotTerminal(meas, func, outputOps);
    if (!widthKnown) {
      statik = false;
      pos.kind = Kind::Direct;
      pos.measurements.push_back(meas);
      pos.qubit = opt::OutputQubit{qubits.front().root, std::nullopt};
      pos.terminal = why.empty();
      pos.reason = "a register of unknown size";
      out.push_back(std::move(pos));
      return;
    }
    for (const Resolved &q : qubits) {
      opt::OutputPosition each = pos;
      each.kind = Kind::Direct;
      each.measurements.push_back(meas);
      each.qubit = opt::OutputQubit{q.root, q.index};
      each.terminal = why.empty();
      each.reason = why;
      out.push_back(std::move(each));
    }
    return;
  }

  if (quake::isQuantumType(v.getType()))
    return fail(Kind::Other, "a quantum value is not an output");

  if (!v.getType().isInteger(1))
    return fail(Kind::Other, "not a bit");

  Slice slice;
  collect(v, slice);
  if (slice.throughCall) {
    complete = false;
    return fail(Kind::Other,
                "the value comes back through a call; inline the kernel first");
  }
  if (slice.measurements.empty())
    return fail(Kind::Other, "the value does not come from a measurement");

  pos.measurements = slice.measurements;
  std::string why;
  for (Operation *meas : slice.measurements) {
    std::string w = whyNotTerminal(meas, func, outputOps);
    if (!w.empty() && why.empty())
      why = w;
  }
  pos.terminal = why.empty();
  pos.reason = why;

  // Direct: the logged bit is the discriminated outcome of one measurement of
  // one qubit, with nothing else mixed in.
  auto disc = v.getDefiningOp<quake::DiscriminateOp>();
  if (disc && !slice.otherLeaf && slice.measurements.size() == 1) {
    bool widthKnown;
    SmallVector<Resolved> qubits =
        measuredQubits(slice.measurements.front(), widthKnown);
    if (widthKnown && qubits.size() == 1) {
      pos.kind = Kind::Direct;
      pos.qubit = opt::OutputQubit{qubits.front().root, qubits.front().index};
      out.push_back(std::move(pos));
      return;
    }
  }
  pos.kind = Kind::Derived;
  out.push_back(std::move(pos));
}

//===----------------------------------------------------------------------===//
// The number of `quake.evince` calls on the paths of a function.
//===----------------------------------------------------------------------===//

constexpr unsigned kUnbounded = opt::CallRange::unbounded;

struct Rng {
  unsigned lo = 0;
  unsigned hi = 0;
};
using MaybeRng = std::optional<Rng>;

unsigned saturatingAdd(unsigned a, unsigned b) {
  return (a == kUnbounded || b == kUnbounded || a > kUnbounded - b) ? kUnbounded
                                                                    : a + b;
}
Rng operator+(Rng a, Rng b) {
  return {saturatingAdd(a.lo, b.lo), saturatingAdd(a.hi, b.hi)};
}
Rng hull(Rng a, Rng b) { return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)}; }
MaybeRng hull(MaybeRng a, MaybeRng b) {
  if (!a)
    return b;
  if (!b)
    return a;
  return hull(*a, *b);
}

/// What the paths that start at an operation (or a region) do. `fall` is the
/// range of calls on the paths that continue after it, and `exit` is the range
/// on the paths that leave the function inside it. An empty one means that no
/// path does that.
struct Flow {
  MaybeRng fall;
  MaybeRng exit;
};

bool isUserEvince(Operation *op) { return isa<quake::EvinceOp>(op); }

bool isFunctionExit(Operation *op) {
  return isa<func::ReturnOp, cc::UnwindReturnOp>(op);
}

/// A call may run a kernel that logs, and this analysis does not look in it.
bool isCall(Operation *op) {
  return isa<func::CallOp, quake::ApplyOp, cc::CallCallableOp,
             cc::CallIndirectCallableOp>(op);
}

template <typename Pred>
bool anyIn(Operation *op, Pred pred) {
  bool found = false;
  op->walk([&](Operation *inner) {
    if (pred(inner))
      found = true;
  });
  return found;
}

Flow flowOfRegion(Region &region, bool isBody);

/// The flow of an operation we know nothing about that has regions: they may
/// run any number of times, including none.
Flow unknownFlow(Operation *op) {
  bool logs =
      anyIn(op, [](Operation *o) { return isUserEvince(o) || isCall(o); });
  bool exits = anyIn(op, isFunctionExit);
  Rng any{0, logs ? kUnbounded : 0};
  return {any, exits ? MaybeRng(any) : std::nullopt};
}

Flow flowOfOp(Operation *op) {
  if (isUserEvince(op))
    return {Rng{1, 1}, std::nullopt};
  if (isCall(op))
    return {Rng{0, kUnbounded}, std::nullopt};
  if (isFunctionExit(op))
    return {std::nullopt, Rng{0, 0}};
  if (op->getNumRegions() == 0)
    return {Rng{0, 0}, std::nullopt};
  if (auto scope = dyn_cast<cc::ScopeOp>(op))
    return flowOfRegion(scope.getInitRegion(), /*isBody=*/false);
  if (auto ifOp = dyn_cast<cc::IfOp>(op)) {
    Flow thenFlow = flowOfRegion(ifOp.getThenRegion(), /*isBody=*/false);
    Flow elseFlow = flowOfRegion(ifOp.getElseRegion(), /*isBody=*/false);
    return {hull(thenFlow.fall, elseFlow.fall),
            hull(thenFlow.exit, elseFlow.exit)};
  }
  // A loop, and every other operation that holds regions.
  return unknownFlow(op);
}

/// The paths through the blocks of a function body that has control flow. A
/// cycle makes the upper bound unbounded.
struct BlockGraph {
  DenseMap<Block *, Flow> own;
  DenseMap<Block *, MaybeRng> memo;
  DenseSet<Block *> active;
  bool cyclic = false;

  MaybeRng exitRange(Block *block) {
    auto it = memo.find(block);
    if (it != memo.end())
      return it->second;
    Flow flow = own[block];
    MaybeRng result = flow.exit;
    active.insert(block);
    if (flow.fall)
      for (Block *next : block->getSuccessors()) {
        if (active.count(next)) {
          cyclic = true;
          continue;
        }
        if (MaybeRng rest = exitRange(next))
          result = hull(result, *flow.fall + *rest);
      }
    active.erase(block);
    return memo[block] = result;
  }
};

Flow flowOfRegion(Region &region, bool isBody) {
  if (region.empty())
    return {Rng{0, 0}, std::nullopt};
  if (region.hasOneBlock()) {
    MaybeRng fall = Rng{0, 0};
    MaybeRng exit;
    for (Operation &op : region.front()) {
      Flow flow = flowOfOp(&op);
      if (flow.exit)
        exit = hull(exit, *fall + *flow.exit);
      if (!flow.fall)
        return {std::nullopt, exit};
      fall = *fall + *flow.fall;
    }
    return {fall, exit};
  }
  // Several blocks. Only the body of the function itself is followed.
  if (!isBody)
    return unknownFlow(region.getParentOp());
  BlockGraph graph;
  for (Block &block : region) {
    Flow flow{Rng{0, 0}, std::nullopt};
    MaybeRng exit;
    MaybeRng fall = Rng{0, 0};
    for (Operation &op : block) {
      Flow f = flowOfOp(&op);
      if (f.exit)
        exit = hull(exit, *fall + *f.exit);
      if (!f.fall) {
        fall = std::nullopt;
        break;
      }
      fall = *fall + *f.fall;
    }
    flow.fall = fall;
    flow.exit = exit;
    graph.own[&block] = flow;
  }
  MaybeRng result = graph.exitRange(&region.front());
  if (result && graph.cyclic)
    result->hi = kUnbounded;
  return {std::nullopt, result};
}

/// The range of the number of calls in one execution of \p f.
opt::CallRange callRangeOf(func::FuncOp f) {
  Flow flow = flowOfRegion(f.getBody(), /*isBody=*/true);
  MaybeRng all = hull(flow.fall, flow.exit);
  if (!all)
    return {0, kUnbounded};
  return {all->lo, all->hi};
}
} // namespace

opt::OutputProvenanceAnalysis::OutputProvenanceAnalysis(func::FuncOp f)
    : func(f.getOperation()) {
  if (f.empty())
    return;
  callRange = callRangeOf(f);
  unsigned sites = 0;
  llvm::DenseSet<Operation *> outputOps;
  f.walk<WalkOrder::PreOrder>([&](quake::EvinceOp evince) {
    sawEvince = true;
    ++sites;
    for (Value arg : evince.getArgs())
      classify(arg, evince, f, positions, statik, complete, outputOps);
  });
  // Each call is executed exactly once on every path when every path makes as
  // many calls as there are sites. A site that is executed on some paths only,
  // or more than once, makes the number of calls differ from the number of
  // sites on some path.
  straightLine = callRange.isExact() && callRange.min == sites;
  if (!straightLine)
    statik = false;
}

std::string
opt::OutputProvenanceAnalysis::describe(const OutputQubit &qubit) const {
  std::string name;
  unsigned ordinal = 0;
  bool found = false;
  func->walk([&](quake::AllocaOp alloc) {
    if (!found && alloc.getResult() == qubit.root)
      found = true;
    else if (!found)
      ++ordinal;
  });
  if (found) {
    name = "alloca#" + std::to_string(ordinal);
  } else if (auto arg = dyn_cast<BlockArgument>(qubit.root)) {
    name = "arg#" + std::to_string(arg.getArgNumber());
  } else {
    name = "?";
  }
  if (qubit.index)
    name += "[" + std::to_string(*qubit.index) + "]";
  return name;
}

opt::OutputPresence opt::outputPresence(ModuleOp module, func::FuncOp entry) {
  SymbolTable symbols(module);
  llvm::DenseSet<Operation *> visited;
  SmallVector<func::FuncOp> work{entry};
  bool unresolved = false;
  while (!work.empty()) {
    func::FuncOp f = work.pop_back_val();
    if (!visited.insert(f).second || f.empty())
      continue;
    bool found = false;
    f.walk([&](Operation *op) {
      if (isa<quake::EvinceOp>(op)) {
        found = true;
        return;
      }
      auto follow = [&](Operation *callee) {
        if (auto next = dyn_cast_or_null<func::FuncOp>(callee))
          work.push_back(next);
        else
          unresolved = true;
      };
      if (auto call = dyn_cast<func::CallOp>(op))
        follow(symbols.lookup(call.getCallee()));
      else if (auto apply = dyn_cast<quake::ApplyOp>(op)) {
        if (apply.getCallee())
          follow(symbols.lookup(apply.getCallee()->getRootReference()));
        else
          unresolved = true;
      } else if (isa<cc::CallCallableOp, cc::CallIndirectCallableOp>(op)) {
        unresolved = true;
      }
    });
    if (found)
      return OutputPresence::Yes;
  }
  return unresolved ? OutputPresence::Unknown : OutputPresence::No;
}

std::optional<std::string>
opt::checkOutputConstruction(func::FuncOp entry,
                             const OutputProvenanceAnalysis &analysis) {
  auto attr = entry->getAttrOfType<TypeAttr>(cudaq::outputTypeAttrName);
  if (!attr)
    return std::nullopt;
  Type declared = attr.getValue();
  // The values logged, one for each `log_output` call site, in order. A vector
  // of bits is one value that the analysis expands to a position for each bit.
  SmallVector<Type> logged;
  Operation *previous = nullptr;
  for (const auto &pos : analysis.getPositions())
    if (pos.evince != previous) {
      logged.push_back(pos.evince->getOperand(0).getType());
      previous = pos.evince;
    }

  const CallRange range = analysis.getCallRange();
  const bool orderKnown = analysis.hasStaticCallCount();
  auto fail = [&](const std::string &why) -> std::optional<std::string> {
    std::string message;
    llvm::raw_string_ostream os(message);
    os << "kernel '" << entry.getName() << "' logs " << why
       << ", which cannot construct its output type " << declared;
    return message;
  };
  // An error only if no path can make \p want calls.
  auto outsideRange = [&](std::size_t want) -> std::optional<std::string> {
    if (range.contains(want))
      return std::nullopt;
    std::string have;
    if (range.isExact())
      have = std::to_string(range.min);
    else if (range.min > want)
      have = "at least " + std::to_string(range.min);
    else
      have = "at most " + std::to_string(range.max);
    return fail(have + " value(s) instead of " + std::to_string(want));
  };

  // A whole value of the output type: the copy constructor. Each call is one
  // value, so exactly one may be executed.
  if (!logged.empty() &&
      llvm::all_of(logged, [&](Type t) { return t == declared; }))
    return outsideRange(1);

  Type element;
  std::optional<std::size_t> arity; // fixed number of values, if any
  SmallVector<Type> members;
  if (isa<cudaq::cc::SequenceType>(declared)) {
    // The size of a sequence is not in its type, so there is no telling when
    // its last element has been logged: it is logged whole, in one call.
    element = declared;
    arity = 1;
  } else if (auto arr = dyn_cast<cudaq::cc::ArrayType>(declared)) {
    element = arr.getElementType();
    arity = arr.getSize();
  } else if (auto str = dyn_cast<cudaq::cc::StructType>(declared)) {
    members.assign(str.getMembers().begin(), str.getMembers().end());
    arity = members.size();
  } else {
    element = declared;
    arity = 1;
  }

  if (arity)
    if (auto message = outsideRange(*arity))
      return message;
  // The members of a struct are matched in order, which is known only when
  // every call is executed exactly once.
  if (!orderKnown && !members.empty())
    return std::nullopt;
  for (std::size_t i = 0; i < logged.size(); ++i) {
    Type want = members.empty() ? element : members[i];
    if (logged[i] != want) {
      std::string got;
      llvm::raw_string_ostream os(got);
      os << "a value of type " << logged[i] << " as value " << i << " where "
         << want << " is needed";
      return fail(got);
    }
  }
  return std::nullopt;
}
