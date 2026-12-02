/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include <cstdint>
#include <optional>
#include <string>

namespace mlir {
class Operation;
class ModuleOp;
namespace func {
class FuncOp;
}
} // namespace mlir

namespace cudaq::opt {

/// A qubit, named by where it comes from: a `quake.alloca` (or a block
/// argument) and, when the qubit is one element of a register, the index of the
/// element. An unknown index means "some element of the register".
struct OutputQubit {
  mlir::Value root;
  std::optional<std::int64_t> index;
};

/// One position in the ordered output of a kernel. A position is one bit (or
/// one classical value) that a `quake.evince` makes observable. A
/// `quake.evince` of a vector of bits occupies one position per bit.
struct OutputPosition {
  enum class Kind {
    /// The value is the outcome of one measurement of one qubit.
    Direct,
    /// The value is a classical function of one or more measurements (or a
    /// measurement of several qubits at once, such as `quake.mpp`).
    Derived,
    /// The value does not come from a measurement.
    Other,
  };
  Kind kind = Kind::Other;
  /// The `quake.evince` that logs the value.
  mlir::Operation *evince = nullptr;
  /// The type of the logged value (the element type for a vector of bits).
  mlir::Type type;
  /// The measurements the value depends on. One for `Direct`.
  llvm::SmallVector<mlir::Operation *, 2> measurements;
  /// The qubit measured. Only for `Direct`.
  std::optional<OutputQubit> qubit;
  /// Every measurement behind the value could be deferred to the end of the
  /// kernel: each one sits in straight-line code, its result flows only into
  /// output, and its qubit is not used again. Final-state sampling and
  /// `observe` both need this. Only meaningful for `Direct` and `Derived`.
  bool terminal = false;
  /// Why the position is not `Direct`, or not `terminal`. Empty otherwise.
  std::string reason;
};

/// The number of `quake.evince` calls one execution of a function makes, as a
/// range. The bounds are sound: every path through the function makes a number
/// of calls inside the range, and a loop, or anything else whose count is not
/// known, widens the upper bound to `unbounded`. A call to another function is
/// not followed.
struct CallRange {
  static constexpr unsigned unbounded = ~0u;
  unsigned min = 0;
  unsigned max = 0;
  bool isExact() const { return min == max; }
  bool contains(unsigned n) const { return min <= n && n <= max; }
};

/// The ordered output of an entry-point kernel, read off the user-written
/// `quake.evince` operations of the function in program order.
///
/// This is a real MLIR analysis: it is constructed from the function, it is
/// obtained with `getAnalysis` (or `getChildAnalysis` from a module pass), and
/// the `AnalysisManager` caches it and invalidates it unless a pass preserves
/// it. It looks only at the body of one function. A call is opaque to it: a
/// value that comes back through a call is reported as `Other`, and the schema
/// is marked incomplete, so the function should be inlined first. This keeps
/// the analysis from depending on any other function, so a pass that changes a
/// callee cannot leave it stale.
///
/// The analysis understands the reference form of Quake: `quake.alloca`,
/// `quake.extract_ref`, `quake.subveq`, `quake.relax_size`, measurements that
/// produce `!quake.measure` handles, and `quake.discriminate`. Classical
/// memory should already be promoted to registers (`memtoreg{quantum=0}`).
/// Compiler-generated `quake.evince` operations are not user output and are
/// skipped.
class OutputProvenanceAnalysis {
public:
  explicit OutputProvenanceAnalysis(mlir::func::FuncOp func);

  /// The positions, in the order the `quake.evince` operations are written.
  llvm::ArrayRef<OutputPosition> getPositions() const { return positions; }

  /// The number and the order of the positions are known before the kernel
  /// runs: every `quake.evince` is in straight-line code of the function and
  /// every vector it logs has a known size.
  bool isStatic() const { return statik; }

  /// Every `quake.evince` is executed exactly once on every path through the
  /// function, so the number of calls is known. A vector that has an unknown
  /// size does not change this: it is still one call. Two calls in the
  /// branches of one `if` are not exactly-once: each is executed on some paths
  /// only, although the number of calls on a path may be known.
  bool hasStaticCallCount() const { return straightLine; }

  /// The number of `quake.evince` calls in one execution of the function. It is
  /// path-sensitive: the two arms of an `if` that each log once are the range
  /// [1,1]. Where the count cannot be known, such as a call in a loop, the
  /// range is wide and says so.
  CallRange getCallRange() const { return callRange; }

  /// Every position could be classified. False when a logged value comes back
  /// through a call.
  bool isComplete() const { return complete; }

  /// The function itself contains a user-written `quake.evince`.
  bool hasEvince() const { return !positions.empty() || sawEvince; }

  /// A short, stable name for a qubit, for messages: `alloca#N[i]` for the
  /// N-th `quake.alloca` of the function, or `arg#N[i]` for a block argument.
  std::string describe(const OutputQubit &qubit) const;

private:
  mlir::Operation *func;
  llvm::SmallVector<OutputPosition> positions;
  CallRange callRange;
  bool statik = true;
  bool straightLine = true;
  bool complete = true;
  bool sawEvince = false;
};

/// Whether a kernel logs an output anywhere, counting the kernels it calls.
enum class OutputPresence {
  Yes,     ///< some reachable kernel contains a user-written `quake.evince`.
  No,      ///< none does, and every call was followed.
  Unknown, ///< none was found, but a call could not be resolved.
};

/// Follow `func.call` and `quake.apply` from `entry` through `module`. This
/// crosses functions, so it is a query and not a cached analysis.
OutputPresence outputPresence(mlir::ModuleOp module, mlir::func::FuncOp entry);

/// The calls of `log_output` are, in aggregate, the arguments of a constructor
/// of the output type that \p entry declares. Check that the values logged, in
/// order, can construct it: a whole value of that type (the copy constructor),
/// one value for a scalar, one value for each member of a struct, one value
/// for each element of a fixed-size array, and a whole value for a sequence,
/// whose size the type does not know. Return the message of the error, or
/// nothing if they can, or if the kernel declares no output type.
///
/// A scalar, a whole value and a struct take a fixed number of calls. The check
/// claims only what it can prove: it is an error if the range of the number of
/// calls on the paths of the kernel (`getCallRange`) cannot contain that
/// number. If the number of calls is not known, such as a call in a loop or in
/// another kernel, there is no error here. Each launch checks the values a shot
/// logged.
std::optional<std::string>
checkOutputConstruction(mlir::func::FuncOp entry,
                        const OutputProvenanceAnalysis &analysis);

} // namespace cudaq::opt
