/***********************************************************-*- tablegen -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#ifndef CUDAQ_OPTIMIZER_DIALECT_QUAKE_OPS
#define CUDAQ_OPTIMIZER_DIALECT_QUAKE_OPS

//===----------------------------------------------------------------------===//
// High-level CUDA-Q support
//===----------------------------------------------------------------------===//

include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/IR/RegionKindInterface.td"
include "cudaq/Optimizer/Dialect/CC/CCTypes.td"
include "cudaq/Optimizer/Dialect/Quake/QuakeDialect.td"
include "cudaq/Optimizer/Dialect/Quake/QuakeInterfaces.td"
include "cudaq/Optimizer/Dialect/Quake/QuakeTypes.td"
include "cudaq/Optimizer/Dialect/Traits.td"

//===----------------------------------------------------------------------===//
// Base operation definition.
//===----------------------------------------------------------------------===//

class QuakeOp<string mnemonic, list<Trait> traits = []> :
    Op<QuakeDialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Alloca, Dealloc: allocation of quantum references
//===----------------------------------------------------------------------===//

def quake_AllocaOp : QuakeOp<"alloca", [MemoryEffects<[MemAlloc, MemWrite]>]> {
  let summary = "Allocates a reference or collection of references to wires.";
  let description = [{
    The `alloca` operation allocates either a single quantum reference or a
    vector of quantum references. The size of the vector may be provided either
    statically as part of the type or dynamically as an integer-like argument,
    `size`. The return value will be a quantum reference, type `!quake.ref`,
    or a vector of such, type `!quake.veq<N>`.

    All references are assumed to be initialized to the value `|0>` initially.
    See also the `null_wire` op.

    The `AddDeallocs` and `UnwindLowering` passes will insert deallocation ops
    for the scopes in which allocations appear automatically. This is helpful
    for generating code for targets such as QIR, which require allocation/
    deallocation pairs.

    Examples:
    ```mlir
      // Allocate a single qubit
      %qubit = quake.alloca !quake.ref

      // Allocate a qubit register with a size known at compilation time
      %veq = quake.alloca !quake.veq<4> {name = "quantum"}

      // Allocate a qubit register with a size known at runtime time
      %veq = quake.alloca(%size : i32) !quake.veq<?>
    ```

    Canonicalization for this op will fold constant vector sizes directly into
    the type.

    See DeallocOp.
  }];

  let arguments = (ins
    Optional<AnySignlessInteger>:$size
  );
  let results = (outs
    AnyRefType:$ref_or_vec
  );

  let builders = [
    OpBuilder<(ins ), [{
      return build($_builder, $_state, $_builder.getType<RefType>(), {});
    }]>,
    OpBuilder<(ins "size_t":$size), [{
      return build($_builder, $_state, $_builder.getType<VeqType>(size), {});
    }]>,
    OpBuilder<(ins "mlir::Type":$ty), [{
      return build($_builder, $_state, ty, {});
    }]>
  ];

  let assemblyFormat = [{
    qualified(type($ref_or_vec)) (`[` $size^ `:` type($size) `]`)? attr-dict
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    bool hasInitializedState() {
      auto *self = getOperation();
      return self->hasOneUse() &&
        mlir::isa<cudaq::quake::InitializeStateOp>(*self->getUsers().begin());
    }

    cudaq::quake::InitializeStateOp getInitializedState();
  }];
}

def quake_InitializeStateOp : QuakeOp<"init_state",
    [MemoryEffects<[MemAlloc, MemWrite]>]> {
  let summary = "Initialize the quantum state to a specific complex vector.";
  let description = [{
    Given a !cc.ptr pointing to a complex data array of size 2**N, where N is
    the number of qubits in the targets operand, initialize the state of those
    target qubits to the provided state vector. This operation returns a new
    quake.veq instance. There should be no other uses of the input veq value,
    \em{targets}, that was allocated. This supports a RAII (resource allocation
    is initialization) semantics on the qubits in the vector.
  }];

  let arguments = (ins
    NonStruqRefType:$targets,
    AnyStateInitType:$state
  );
  let results = (outs VeqType);

  let assemblyFormat = [{
    $targets `,` $state `:` functional-type(operands, results) attr-dict
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def quake_DeallocOp : QuakeOp<"dealloc"> {
  let summary = "Deallocates a collection of qubits.";
  let description = [{
    The `dealloc` operation deallocates a quantum reference. The deallocation
    can be a single quantum reference, `!quake.ref`, or a vector of quantum
    references, `!quake.veq<N>`.

    Deallocations are automatically inserted by the `AddDeallocs` and
    `UnwindLowering` passes.

    Example:
    ```mlir
      %1 = quake.alloca !quake.veq<4>
      ...
      quake.dealloc %1 : !quake.veq<4>
    ```

    See AllocaOp.
  }];

  let arguments = (ins
    Arg<AnyRefType, "qubit reference (or vector) to deallocate",
    [MemFree]>:$reference
  );

  let assemblyFormat = [{
    $reference `:` qualified(type($reference)) attr-dict
  }];

  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// Veq reference manipulation primitives
//===----------------------------------------------------------------------===//

def quake_ConcatOp : QuakeOp<"concat", [Pure]> {
  let summary = "Construct a veq from a list of other ref/veq values.";
  let description = [{
    The `concat` operation allows one to concatenate a list of SSA-values of
    either type `ref`, `struq`, or `veq` into a new `veq` vector.

    `concat` can also perform size relaxation as a side-effect if the result
    type is specified as `!quake.veq<?>`.

    Example:
    ```mlir
      %v1 = quake.concat %ra, %vb, %rc : (!quake.ref, !quake.veq<?>,
                                          !quake.ref) -> !quake.veq<?>
      %v2 = quake.concat %rd, %ve, %rf : (!quake.ref, !quake.veq<3>,
                                          !quake.ref) -> !quake.veq<5>
      %v3 = quake.concat %vg, %vh, %vi : (!quake.veq<3>, !quake.veq<2>,
                                          !quake.veq<4>) -> !quake.veq<?>
      %v4 = quake.concat %sj : (!quake.struq<!quake.veq<2>, !quake.ref>) ->
                                !quake.veq<3>
      %v5 = quake.concat %sk : (!quake.struq<!quake.veq<2>, !quake.ref>) ->
                                !quake.veq<?>
    ```
  }];

  let arguments = (ins Variadic<AnyRefType>:$targets);
  let results = (outs VeqType);

  let assemblyFormat = [{
    $targets attr-dict `:` functional-type(operands, results)
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def quake_ExtractRefOp : QuakeOp<"extract_ref", [Pure]> {
  let summary = "Extract a quantum reference from a quantum vector.";
  let description = [{
    The `extract_ref` operation extracts a quantum reference from a vector of
    quantum references.

    The following example extracts the quantum reference at position 0 from a
    vector of references. The vector, in this case, has unknown size.

    Example:
    ```mlir
      %zero = arith.constant 0 : i32
      %qr = quake.extract_ref %qv[%zero] : (!quake.veq<?>, i32) -> !quake.ref
    ```
  }];

  let arguments = (ins
    VeqType:$veq,
    Optional<AnySignlessIntegerOrIndex>:$index,
    I64Attr:$rawIndex
  );
  let results = (outs RefType:$ref);

  let builders = [
    OpBuilder<(ins "mlir::Value":$veq, "mlir::Value":$index,
                   "mlir::IntegerAttr":$rawIndex), [{
      return build($_builder, $_state, $_builder.getType<RefType>(), veq,
                   index, rawIndex);
    }]>,
    OpBuilder<(ins "mlir::Value":$veq, "mlir::Value":$index), [{
      return build($_builder, $_state, $_builder.getType<RefType>(), veq,
                   index, ExtractRefOp::kDynamicIndex);
    }]>,
    OpBuilder<(ins "mlir::Value":$veq, "std::size_t":$rawIndex), [{
      auto i64Ty = $_builder.getI64Type();
      return build($_builder, $_state, $_builder.getType<RefType>(), veq,
                   mlir::Value{}, mlir::IntegerAttr::get(i64Ty, rawIndex));
    }]>
  ];

  let assemblyFormat = [{
    $veq `[` custom<RawIndex>($index, $rawIndex) `]` `:`
      functional-type(operands, results) attr-dict
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static constexpr std::size_t kDynamicIndex =
      std::numeric_limits<std::size_t>::max();

    bool hasConstantIndex() { return !getIndex(); }
    std::size_t getConstantIndex() { return getRawIndex(); }
  }];
}

def quake_RelaxSizeOp : QuakeOp<"relax_size", [Pure]> {
  let summary = "Relax the constant size on a !veq to be unknown.";
  let description = [{
    At times, the IR needs to forget the length of an SSA-value of type
    `!quake.veq<N>` and demote it to type `!quake.veq<?>` where the size is
    said to be unknown. This demotion is required to preserve a valid,
    strongly-typed IR.

    Example:
    ```mlir
      %uqv = quake.relax_size %qv : (!quake.veq<4>) -> !quake.veq<?>
    ```
  }];

  let arguments = (ins VeqType:$inputVec);
  let results = (outs VeqType);

  let assemblyFormat = [{
    $inputVec `:` functional-type(operands, results) attr-dict
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def quake_SubVeqOp : QuakeOp<"subveq", [AttrSizedOperandSegments, Pure]> {
  let summary = "Extract a subvector from a veq reference value.";
  let description = [{
    The `subveq` operation returns a subvector of references, type
    `!quake.veq<N>` from a vector of references, type `!quake.veq<M>`, where
    `M >= N`.

    In the following example, the operation produces an SSA-value with 5
    references. These references may be indexed from 0 to 4 via `%qr` and are
    the same references as those from 2 to 6 indexed via `%qv`. Specifically,
    the returned vector, `%qr`, is not a constructor and does not own the
    references; it simply makes a copy as a new (shorter) vector. Therefore,
    subvectors need never be deallocated.

    Example:
    ```mlir
      %0 = arith.constant 2 : i32
      %1 = arith.constant 6 : i32
      %qr = quake.subveq %qv, %0, %1 : (!quake.veq<?>, i32, i32) ->
                                        !quake.veq<5>
    ```
  }];

  let arguments = (ins
    VeqType:$veq,
    Optional<AnySignlessIntegerOrIndex>:$lower,
    Optional<AnySignlessIntegerOrIndex>:$upper,
    I64Attr:$rawLower,
    I64Attr:$rawUpper
  );
  let results = (outs VeqType:$qsub);

  let assemblyFormat = [{
    $veq `,` custom<RawIndex>($lower, $rawLower) `,` custom<RawIndex>($upper,
      $rawUpper) `:` functional-type(operands, results) attr-dict
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let builders = [
    OpBuilder<(ins "mlir::Type":$veqTy, "mlir::Value":$input,
                   "mlir::Value":$lower, "mlir::Value":$upper), [{
      return build($_builder, $_state, veqTy, input, lower, upper,
        cudaq::quake::SubVeqOp::kDynamicIndex,
        cudaq::quake::SubVeqOp::kDynamicIndex);
    }]>,
    OpBuilder<(ins "mlir::Type":$veqTy, "mlir::Value":$input,
                   "std::int64_t":$lower, "std::int64_t":$upper), [{
      return build($_builder, $_state, veqTy, input, {}, {}, lower, upper);
    }]>
  ];

  let extraClassDeclaration = [{
    static constexpr std::size_t kDynamicIndex =
      std::numeric_limits<std::size_t>::max();

    bool hasConstantLowerBound() { return getRawLower() != kDynamicIndex; }
    bool hasConstantUpperBound() { return getRawUpper() != kDynamicIndex; }
    std::size_t getConstantLowerBound() { return getRawLower(); }
    std::size_t getConstantUpperBound() { return getRawUpper(); }
  }];
}

def quake_VeqSizeOp : QuakeOp<"veq_size", [Pure]> {
  let summary = "Return the size of a veq.";
  let description = [{
    Returns the size of a value of type `!quake.veq<n>`. If the vector has a
    static size, the static size is returned (effectively as a constant). If
    the size of the vector is dynamic, the size value will be an SSA-value.

    Examples:
    ```mlir
      %0 = quake.alloca !quake.veq<4>
      // %1 will be 4 with canonicalization.
      %1 = quake.veq_size %0 : (!quake.veq<4>) -> i64

      %2 = ... : !quake.veq<?>
      // %3 may not be computed until runtime.
      %3 = quake.veq_size %2 : (!quake.veq<?>) -> i64
    ```
  }];

  let arguments = (ins VeqType:$veq);
  let results = (outs AnySignlessIntegerOrIndex:$size);

  let assemblyFormat = [{
    $veq `:` functional-type(operands, results) attr-dict
  }];

  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// Application, ComputeAction(Uncompute)
//===----------------------------------------------------------------------===//

def quake_ApplyOp : QuakeOp<"apply",
    [AttrSizedOperandSegments, CallOpInterface, QuantumSideEffects]> {
  let summary = "Abstract application of a function in Quake.";
  let description = [{
    User-defined kernels define both predicated and unpredicated functions.
    The predicated form is implicitly defined. To simplify lowering, the
    unpredicated function may be defined while an ApplyOp may use the
    implied predicated function. A subsequent pass will then instantiate both
    the unpredicated and predicated variants.
  }];

  let arguments = (ins
    OptionalAttr<SymbolRefAttr>:$callee,
    Optional<cc_CallableType>:$indirect_callee,
    UnitAttr:$is_adj,
    Variadic<AnyQType>:$controls,
    Variadic<AnyType>:$actuals,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );
  let results = (outs Variadic<AnyType>);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasCanonicalizer = 1;

  let builders = [
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::SymbolRefAttr":$callee,
                   "mlir::UnitAttr":$is_adj,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$args), [{
      return build($_builder, $_state, retTy, callee, {}, is_adj, controls,
                   args, {}, {});
    }]>,
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::SymbolRefAttr":$callee,
                   "bool":$is_adj,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$args), [{
      return build($_builder, $_state, retTy, callee, {}, is_adj, controls,
                   args, {}, {});
    }]>,
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::Value":$callable,
                   "mlir::UnitAttr":$is_adj,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$args), [{
      return build($_builder, $_state, retTy, mlir::SymbolRefAttr{}, callable,
                   is_adj, controls, args, {}, {});
    }]>,
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::Value":$callable,
                   "bool":$is_adj,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$args), [{
      return build($_builder, $_state, retTy, mlir::SymbolRefAttr{}, callable,
                   is_adj, controls, args, {}, {});
    }]>,

    // CallOp like builders. adj=false, controls=[]
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::StringRef":$callee,
                   "mlir::ValueRange":$args), [{
      auto *ctx = $_builder.getContext();
      return build($_builder, $_state, retTy,
                   mlir::SymbolRefAttr::get(ctx, callee), {}, /*is_adj=*/false,
                   mlir::ValueRange{}, args, {}, {});
    }]>,
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::Value":$callable,
                   "mlir::ValueRange":$args), [{
      return build($_builder, $_state, retTy, mlir::SymbolRefAttr{}, callable,
                   /*is_adj=*/false, mlir::ValueRange{}, args, {}, {});
    }]>,

    // CallOpInterface builders using CallInterfaceCallable variant.
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::CallInterfaceCallable":$call_variant,
                   "mlir::ValueRange":$ctrls,
                   "mlir::ValueRange":$args), [{
      if (auto indirect = dyn_cast<mlir::Value>(call_variant))
        return build($_builder, $_state, retTy, mlir::SymbolRefAttr{}, indirect,
                     /*is_adj=*/false, ctrls, args, {}, {});
      auto sym = cast<mlir::SymbolRefAttr>(call_variant);
      return build($_builder, $_state, retTy, sym, mlir::Value{},
                   /*is_adj=*/false, ctrls, args, {}, {});
    }]>,
    OpBuilder<(ins "mlir::TypeRange":$retTy,
                   "mlir::CallInterfaceCallable":$call_variant,
                   "bool":$is_adj,
                   "mlir::ValueRange":$args), [{
      if (auto indirect = dyn_cast<mlir::Value>(call_variant))
        return build($_builder, $_state, retTy, mlir::SymbolRefAttr{}, indirect,
                     is_adj, mlir::ValueRange{}, args, {}, {});
      auto sym = cast<mlir::SymbolRefAttr>(call_variant);
      return build($_builder, $_state, retTy, sym, mlir::Value{}, is_adj,
                   mlir::ValueRange{}, args, {}, {});
    }]>
  ];

  let extraClassDeclaration = [{
    static constexpr llvm::StringRef getCalleeAttrNameStr() { return "callee"; }

    mlir::FunctionType getFunctionType();

    /// Get the argument operands to the called function.
    operand_range getArgOperands() {
      if (getControls().empty())
        return {operand_begin(), operand_end()};
      return {getActuals().begin(), getActuals().end()};
    }

    mlir::MutableOperandRange getArgOperandsMutable() {
      auto range0 = getODSOperandIndexAndLength(0);
      auto range2 = getODSOperandIndexAndLength(2);
      auto mutableRange = ::mlir::MutableOperandRange(getOperation(),
        range0.first, range2.second);
      return mutableRange;
    }

    bool applyToVariant() {
      return getIsAdj() || !getControls().empty();
    }

    /// Return only the formal results of the callee; i.e., the results that
    /// correspond to the called function's declared return types. This does not
    /// include appended wire values.
    ///
    /// Note: if the callee already accepts linear types directly, the
    /// function's own return type must handle those values and no new types are
    /// appended to the results.
    mlir::ResultRange getFormalResults() {
      unsigned formalCount = getFunctionType().getResults().size();
      return getResults().take_front(formalCount);
    }

    /// Return the results that are the pass-through linear-type (wire/cable)
    /// actuals appended after the formal results, in left-to-right order.
    /// Empty when the callee already declares linear types in its signature.
    mlir::ResultRange getLinearResults() {
      unsigned formalCount = getFunctionType().getResults().size();
      return getResults().drop_front(formalCount);
    }

    /// Return the callee of this operation.
    mlir::CallInterfaceCallable getCallableForCallee() {
      if (getCallee())
        return (*this)->getAttrOfType<mlir::SymbolRefAttr>(getCalleeAttrName());
      return getIndirectCallee();
    }

    /// Set the callee for this operation.
    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr(getCalleeAttrName(),
                       llvm::cast<mlir::SymbolRefAttr>(callee));
    }
  }];
}

// A ComputeActionOp will be transformed into a series of CallOps.
def quake_ComputeActionOp : QuakeOp<"compute_action", [QuantumSideEffects]> {
  let summary = "Captures the compute/action/uncompute high-level idiom.";
  let description = [{
    CUDA-Q supports the high-level compute, action, uncompute idiom by
    providing a custom template function (class) that takes pure kernels (a
    callable like a λ) as arguments. This operation captures uses of the idiom
    and can be systematically expanded into a quantum circuit via successive
    transformations.

    The `is_dagger` attribute can be used to "reverse" this idiom to one of
    uncompute, action, compute.

    The uncompute step is generated automatically by generating the adjoint of
    the compute kernel.
  }];

  let arguments = (ins
    UnitAttr:$is_dagger,
    cc_CallableType:$compute,
    cc_CallableType:$action
  );

  let assemblyFormat = [{
    (`<` `dag` $is_dagger^ `>`)? $compute `,` $action `:`
      qualified(type(operands)) attr-dict
  }];
}

def quake_ApplyNoiseOp : QuakeOp<"apply_noise",
    [AttrSizedOperandSegments, QuantumSideEffects]> {
  let summary = "Apply a noise operation to qubits.";
  let description = [{
    This operation provides support for the `cudaq::apply_noise` template
    function. This function is only valid is simulation contexts where the
    simulator is part of the same process as the C++ host executable itself.

    A noise operator is the application of a Kraus channel to a selected set
    of qubits. This is a point-wise annotation approach that a user might
    deploy to introduce "noise" to their circuit under simulation. It is unlike
    a general (unitary) gate application in that there is no notion of controls
    or an adjoint.
  }];

  let arguments = (ins
    OptionalAttr<FlatSymbolRefAttr>:$noise_func,
    Optional<AnySignlessInteger>:$key,
    Variadic<AnyType>:$parameters,
    Variadic<NonStruqRefType>:$qubits
  );

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
  let hasCanonicalizer = 1;

  let builders = [
    OpBuilder<(ins "mlir::StringRef":$noise_func,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, mlir::TypeRange{},
        mlir::FlatSymbolRefAttr::get($_builder.getContext(), noise_func), {},
        parameters, targets);
    }]>,
    OpBuilder<(ins "mlir::FlatSymbolRefAttr":$noise_func,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, mlir::TypeRange{}, noise_func, {},
        parameters, targets);
    }]>,
    OpBuilder<(ins "mlir::Value":$key,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, mlir::TypeRange{},
        mlir::FlatSymbolRefAttr{}, key, parameters, targets);
    }]>
  ];

  let extraClassDeclaration = [{
    static constexpr mlir::StringRef getNoiseFuncAttrNameStr() {
      return "noise_func";
    }
  }];
}

//===----------------------------------------------------------------------===//
// Memory and register conversion instructions: These operations are useful for
// intermediate conversions between memory-SSA and value-SSA semantics and vice
// versa of the IR. They mainly exist during the conversion process.
//===----------------------------------------------------------------------===//

def quake_UnwrapOp : QuakeOp<"unwrap"> {
  let summary = "Unwrap a reference to a wire and return the wire value.";
  let description = [{
    A quantum reference is an SSA-value that is associated with a volatile
    quantum wire. The unwrap operation allows conversion from the reference
    value semantics (memory SSA) to the volatile quantum wire value semantics
    when/as desired. The binding of a reference value corresponds to a
    particular data flow of volatile quantum wire values.

    Unwrap and wrap operations should (typically) form pairs as in the following
    example.

    ```mlir
      %0 = ... : !quake.ref
      %1 = quake.unwrap %0 : (!quake.ref) -> !quake.wire
      %2 = quake.rx (%dbl) %1 : (f64, !quake.wire) -> !quake.wire
      quake.wrap %2 to %0 : !quake.wire, !quake.ref
    ```
  }];

  let arguments = (ins Arg<RefType,"",[MemRead]>:$ref_value);
  let results = (outs WireType);
  let hasVerifier = 1;

  let assemblyFormat = [{
    $ref_value `:` functional-type(operands, results) attr-dict
  }];
}

def quake_WrapOp : QuakeOp<"wrap"> {
  let summary = "Wrap a wire value with its reference.";
  let description = [{
    Each data flow of a volatile wire in a quantum circuit may be associated
    and identified with an invariant and unique quantum reference value of type
    `!ref`. The wrap operation provides a means of returning a quantum value,
    a wire, back to the reference value domain.
  }];

  let arguments = (ins
    WireType:$wire_value,
    Arg<RefType,"",[MemWrite]>:$ref_value
  );
  let assemblyFormat = [{
    $wire_value `to` $ref_value `:` qualified(type(operands)) attr-dict
  }];

  let hasCanonicalizer = 1;
}

def quake_WrapNewOp : QuakeOp<"wrap_new"> {
  let summary = "Wrap a wire value and bind to a fresh, new reference.";
  let description = [{
    In some cases, a wire value may appear in the IR without any associated
    reference, such as from a `quake.null_wire`. This may be problematic if
    the wire is used in an indirect fashion (as a reference) as there is no
    obvious reference value to use. This operation allows the wire value to be
    bound to a fresh, new reference value temporarily. It is expected that this
    reference will be "reclaimed" by using a `quake.unwrap` operation on said
    reference in a post-dominant position in the IR.

    Example:
    ```mlir
    %10 = quake.null_wire
    %11 = quake.wrap_new %10 : (!quake.wire) -> !quake.ref
    call @kernel_taking_ref(%11) : (!quake.ref) -> ()
    %12 = quake.unwrap %11 : (!quake.ref) -> !quake.wire
    ```
  }];

  let arguments = (ins WireType:$wire_value);
  let results = (outs Arg<RefType,"",[MemAlloc]>);
  let assemblyFormat = [{
    $wire_value `:` functional-type(operands, results) attr-dict
  }];
  let hasCanonicalizer = 1;
}

def quake_CallByRefOp : QuakeOp<"call_by_ref",
    [CallOpInterface, SymbolUserOpInterface, QuantumSideEffects]> {
  let summary = "[Deprecated] Call a kernel casting wires to refs.";
  let description = [{
    DEPRECATED: `quake.apply` (a plain, unpredicated, uncontrolled apply) now
    subsumes this op's capability -- coercing wire/cable actuals to a callee's
    reference-typed formals and threading the results back. Nothing in the
    compiler still produces `call_by_ref`; it is retained only so that
    hand-written or previously-serialized IR using it continues to parse and
    lower. Do not emit new `call_by_ref` ops; use `quake.apply` instead.

    This operation performs a wrap operation on the wire arguments, calls the
    kernel argument, and unwraps the reference arguments back to wires in a
    macro step.

    Example:
    ```mlir
    // Specialization to cable4 of external `foo` device-only kernel.
    func.func @foo(%a: !quake.veq<?>)
    func.func @foo.wire.c4(%a: !quake.cable<4>) -> !quake.cable<4> {
      %0 = quake.call_by_ref @foo(%a) : (!quake.cable<4>) -> !quake.cable<4>
      return %0 : !quake.cable<4>
    }

    func.func @bar(%a: i32, %b: !quake.veq<?>) -> f64
    func.func @bar.wire.c3(%a: i32 , %b: !quake.cable<3>) ->
         (f64, !quake.cable<3>) {
      %0:2 = quake.call_by_ref @bar(%a, %b) : (i32, !quake.cable<3>) ->
         (f64, !quake.cable<3>)
      return %0#0, %0#1 : (f64, !quake.cable<3>)
    }
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$args,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );
  let results = (outs Variadic<AnyType>);

  let assemblyFormat = [{
    $callee `(` $args `)` `:` functional-type(operands, results) attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::FlatSymbolRefAttr":$callee,
                   "mlir::TypeRange":$results,
                   "mlir::ValueRange":$args), [{
      return build($_builder, $_state, results, callee, args, {}, {});
    }]>
  ];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    operand_range getArgOperands() {
      return {operand_begin(), operand_end()};
    }

    mlir::MutableOperandRange getArgOperandsMutable() {
      return getArgsMutable();
    }

    mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<mlir::SymbolRefAttr>(getCalleeAttrName());
    }

    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr(getCalleeAttrName(),
                       llvm::cast<mlir::SymbolRefAttr>(callee));
    }

    mlir::LogicalResult verifySymbolUses(mlir::SymbolTableCollection &);

  }];
}

def quake_BatchOp : QuakeOp<"batch", [CallOpInterface, SymbolUserOpInterface]> {
  let summary = "Run a kernel a given number of times as independent executions.";
  let description = [{
    Runs the kernel `callee` `count` times with the same arguments, which are
    evaluated once when the operation starts. Each run is an execution of its
    own: it allocates its own qubits and shares no state with the other runs,
    other than the arguments. Everything a run publishes is kept apart from
    the other runs. The operation has no results; a value the kernel returns is
    discarded.

    Unlike a call, the callee does not run as a part of the caller. Do not
    inline the callee, and do not merge, reorder, or hoist the operation. As
    with a call, the operation is not known to be free of effects.

    The arguments must be classical.

    Example:
    ```mlir
    quake.batch @experiment(%theta : f64) count %shots
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<AnyType>:$args,
    I64:$count,
    // Required by `CallOpInterface`.
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let assemblyFormat = [{
    $callee `(` ($args^ `:` type($args))? `)` `count` $count attr-dict
  }];

  let extraClassDeclaration = [{
    operand_range getArgOperands() { return getArgs(); }

    mlir::MutableOperandRange getArgOperandsMutable() {
      return getArgsMutable();
    }

    mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<mlir::SymbolRefAttr>(getCalleeAttrName());
    }

    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr(getCalleeAttrName(),
                       llvm::cast<mlir::SymbolRefAttr>(callee));
    }

    mlir::LogicalResult verifySymbolUses(mlir::SymbolTableCollection &);
  }];
}

//===----------------------------------------------------------------------===//
// Qubit value semantics: NullWire, Sink
//===----------------------------------------------------------------------===//

def quake_NullWireOp : QuakeOp<"null_wire"> {
  let summary = "Initial state of a wire.";
  let description = [{
    |0> - the initial state of a wire when first constructed. A wire is assumed
    to be defined in the |0> state as its initial state.

    There is an unlimited number of virtual null wires. See `quake.borrow_wire`
    when constraining the number of qubits to a finite set.
  }];

  // This op has no dependence on classical memory and should not need to be
  // ordered using memory constraints. They are used as a workaround to prevent
  // MLIR from mistakenly reordering operations when the IR is a mix of quantum
  // value and quantum reference semantics. This workaround is applied to sink,
  // borrow_wire, and return_wire as well.
  let results = (outs
    Arg<WireType, "wire created", [MemRead, MemWrite]>
  );
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict";
}

def quake_SinkOp : QuakeOp<"sink"> {
  let summary = "Sink for a qubit that will no longer be used in the circuit.";
  let description = [{
    The `quake.sink` operation is used to mark a particular wire in the value
    semantics as "free" at the end of a circuit. `quake.sink` is specifically
    used to free (virtual) wires obtained via `quake.null_wire`.

    This op is similar to the dealloc op in the reference semantics. It is also
    similar to `quake.return_wire` when using wire sets.

    Example:
    ```mlir
      quake.sink %0 : !quake.wire
    ```
  }];

  let arguments = (ins
    Arg<AnyQLinearType, "wire to sink", [MemRead, MemWrite]>:$target
  );
  let assemblyFormat = [{
     $target `:` type(operands) attr-dict
  }];
}

def quake_NullCableOp : QuakeOp<"null_cable"> {
  let summary = "Create a new cable of individual wires, all at null state.";
  let description = [{
    This operation can be used as syntactic sugar to create a number of wires,
    each of which is in the null state, all in one operation. This op has
    identical semantics to a series of `quake.null_wire` operations.
  }];

  let results = (outs
    Arg<CableType, "cable created", [MemRead, MemWrite]>:$cableType
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    type($cableType) attr-dict
  }];
}

def quake_BundleCableOp : QuakeOp<"bundle_cable", [Pure]> {
  let summary = "Bundle a list of wire values into a single cable value.";
  let description = [{
    This operation can be used as syntactic sugar to logically bind any number
    of quantum wires together in a cable value. The resulting cable must have
    a size that exactly matches the arity of the arguments.

    The order of the wires as presented at the `bundle_cable` operation will be
    the exact same order as will be found in the results of a `split_cable`
    operation.
  }];

  let arguments = (ins Variadic<WireType>:$wires);
  let results = (outs CableType);

  let assemblyFormat = [{
    $wires `:` functional-type(operands, results) attr-dict
  }];
  let hasVerifier = 1;
}

def quake_SplitCableOp : QuakeOp<"split_cable", [Pure]> {
  let summary = "Split a cable exposing all the wires it contains.";
  let description = [{
    This operation can be used as syntactic sugar at a point where wires bundled
    into a cable need to be dealt with individually. This operation exposes all
    the wires in a cable as individual wire values. All resulting wires have
    linear types and must be used exactly one time after this operation.
  }];

  let arguments = (ins CableType:$cable);
  let results = (outs Variadic<WireType>);

  let assemblyFormat = [{
    $cable `:` functional-type(operands, results) attr-dict
  }];
  let hasVerifier = 1;
}

def quake_DetachWireOp : QuakeOp<"detach_wire", [Pure]> {
  let summary = "Split a cable exposing a single wire and a new cable.";
  let description = [{
    This operation can be used as syntactic sugar for extracting a single wire
    value from out of a cable value. The remaining wires in the cable are
    retained in a new cable with a size reduced by 1. The relative positions in
    the new cable are maintained, with the wires after the removed wire's
    position all shifted down by 1.

    This syntactic sugar is provided to capture a common array-like idiom and
    give the illusion that cables can be used like an imperative array.

    Example:
    ```mlir
      // create a cable with 3 wires: 0, 1, and 2
      %20 = quake.null_cable !quake.cable<3>
      %21:2 = quake.detach_wire %20[1] : (!quake.cable<3>) -> (!quake.wire,
                                                            !quake.cable<2>)
      // %21#0 contains wire 1 previously at position 1 in %20
      // %21#1 contains wire 0 at position 0, and wire 2 at position 1
    ```

    See also `quake.attach_wire`.
  }];

  let arguments = (ins
    CableType:$cable,
    I64Attr:$index
  );
  let results = (outs
    WireType:$wireOut,
    CableType:$cableOut
  );

  let assemblyFormat = [{
    $cable `[` $index `]` `:` functional-type(operands, results) attr-dict
  }];
  let hasVerifier = 1;
}

def quake_AttachWireOp : QuakeOp<"attach_wire", [Pure]> {
  let summary = "Compose a cable from a single wire and an existing cable.";
  let description = [{
    This operation can be used as syntactic sugar for inserting a single wire
    value into a cable value. This is a pure insertion operation and the wire
    will be placed in the specified position. Wires in the cable argument will
    be shifted by 1 if at and above the requested position to facilitate the
    insertion operation. For example, this means an insertion at position 0 will
    necessarily shift all the wires in the original cable argument up by 1.
    (See also the example.)

    This syntactic sugar is provided to capture a common array-like idiom and
    give the illusion that cables can be used like an imperative array.

    Example:
    ```mlir
      // create a cable with 3 wires: 0, 1, and 2
      %20 = quake.null_cable !quake.cable<3>
      %21:2 = quake.detach_wire %20[1] : (!cable<3>) -> (!wire, !cable<2>)
      // %21#0 contains wire 1 previous at position 1 in %20
      // %21#1 contains wire 0 at position 0, and wire 2 at position 1
      %22 = quake.attach_wire %21#0, %21#1[2] : (!wire, !cable<2>) ->
            (!cable<3>)
      // %22 contains wire 0 at position 0, wire 2 at position 1,
      // and wire 1 at position 2 as they were originally created in %20
    ```

    See also `quake.detach_wire`.
  }];

  let arguments = (ins
    WireType:$wire,
    CableType:$cable,
    I64Attr:$index
  );
  let results = (outs CableType:$cableOut);

  let assemblyFormat = [{
    $wire `,` $cable `[` $index `]` `:` functional-type(operands, results)
      attr-dict
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Qubit assignment: WireSet, BorrowWire, ReturnWire
//===----------------------------------------------------------------------===//

def quake_WireSetOp : QuakeOp<"wire_set", [IsolatedFromAbove, Symbol]> {
  let summary = "Define a set of wires with a constant cardinality.";
  let description = [{
    At some point during a compilation, we may wish to refine our quantum
    circuits from using an unlimited set of virtual references/wires to using
    a finite set of qubits/wires.

    A wire set is a top-level object in the module that defines the properties
    of the target that we wish to reason about.

    Example:
    ```mlir
      quake.wire_set @phys[8]
    ```
  }];

  let arguments = (ins
    StrAttr:$sym_name,
    I32Attr:$cardinality,
    OptionalAttr<ElementsAttr>:$adjacency
  );

  let hasCustomAssemblyFormat = 1;
}

def quake_BorrowWireOp : QuakeOp<"borrow_wire"> {
  let summary = "Borrow a specific wire from a wire set.";
  let description = [{
    To obtain a specific wire from a wire set, the wire must be borrowed. Once
    it is borrowed, it is undefined for any other operation to attempt to
    borrow the same wire (as determined by the identity value).

    It is an error to specify an identity that is outside the interval
    `[0 .. n)` where `n` is the cardinality of the wire set. (This will raise
    a verification error.)

    A borrowed wire must be returned to the wire set when the circuit is no
    longer using it. See `return_wire`.

    Example:
    ```mlir
      quake.wire_set @phys[8]

      func.func @qernel() {
        ...
        %6 = quake.borrow_wire @phys[4] : !wire
        ...
        quake.return_wire %6 : !wire
        ...
      }
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$set_name,
    I32Attr:$identity
  );
  let results = (outs
    Arg<WireType, "wire borrowed", [MemRead, MemWrite]>
  );

  let hasVerifier = 1;
  let assemblyFormat = [{
    $set_name `[` $identity `]` `:` type(results) attr-dict
  }];
}

def quake_ReturnWireOp : QuakeOp<"return_wire"> {
  let summary = "Return a borrowed wire to a wire set.";
  let description = [{
    When a wire is no longer needed for further use it must be returned to the
    wire set from which it was borrowed. The `return_wire` operation returns
    the wire.
  }];

  let arguments = (ins
    Arg<WireType, "wire to return", [MemRead, MemWrite]>:$target
  );
  let assemblyFormat = "$target `:` type(operands) attr-dict";
}

//===----------------------------------------------------------------------===//
// Struq handling
//===----------------------------------------------------------------------===//

def quake_MakeStruqOp : QuakeOp<"make_struq", [Pure]> {
  let summary = "create a quantum struct from a set of quantum references";
  let description = [{
    Given a list of values of quantum reference type, creates a new quantum
    product reference type. This is a logical grouping and does not imply any
    new quantum references are created.

    This operation can be useful for grouping a number of values of type `veq`
    into a logical product type, which may be passed to a pure device kernel
    as a single unit, for example. These product types may always be erased into
    a vector of the quantum references used to compose them via a make_struq op.
  }];

  let arguments = (ins Variadic<NonStruqRefType>:$veqs);
  let results = (outs StruqType);
  let hasVerifier = 1;

  let assemblyFormat = [{
    $veqs `:` functional-type(operands, results) attr-dict
  }];
}

def quake_GetMemberOp : QuakeOp<"get_member", [Pure]> {
  let summary = "extract quantum references from a quantum struct";
  let description = [{
    The get_member operation can be used to extract a set of quantum references
    from a quantum struct (product) type. The fields in the quantum struct are
    indexed from 0 to $n-1$ where $n$ is the number of fields. An index outside
    of this range will produce a verification error.
  }];

  let arguments = (ins
    StruqType:$struq,
    I32Attr:$index
  );
  let results = (outs NonStruqRefType);
  let hasCanonicalizer = 1;
  let hasVerifier = 1;

  let assemblyFormat = [{
    $struq `[` $index `]` `:` functional-type(operands, results) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// ToControl, FromControl pair
//===----------------------------------------------------------------------===//

def quake_ToControlOp : QuakeOp<"to_ctrl", [Pure]> {
  let summary = "Convert a wire value to a control value.";
  let description = [{
    This operation makes the conversion of a wire value to a control value
    explicit in the quake IR. These values have different semantics in the IR.
    This op ensures these semantics via the type system.

    A value of type control is (nearly) an SSA-value. Once defined, via the
    `to_ctrl` operation, it can be used as an argument to other operations.
    These uses are qualified. They must be in control argument positions and
    these operations must dominate a `from_ctrl` operation that returns the
    control qubit back to a wire. The operand value and result value of a
    `to_ctrl` may NOT be used as arguments to the same operation.
  }];

  let arguments = (ins WireType:$qubit);
  let results = (outs ControlType);

  let assemblyFormat = [{
    $qubit `:` functional-type(operands, results) attr-dict
  }];
}

def quake_FromControlOp : QuakeOp<"from_ctrl", [Pure]> {
  let summary = "Convert a control value to a wire value.";
  let description = [{
    This operation makes the conversion of a control value to a wire value
    explicit in the quake IR. These values have different semantics in the IR.
    This op ensures these semantics via the type system.
  }];

  let arguments = (ins ControlType:$ctrlbit);
  let results = (outs WireType);
  let hasVerifier = 1;

  let assemblyFormat = [{
    $ctrlbit `:` functional-type(operands, results) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Reset
//===----------------------------------------------------------------------===//

def quake_ResetOp : QuakeOp<"reset", [QuantumGate,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Reset the wire to the |0> (|0..0>) state.";
  let description = [{
    The `quake.reset` operation resets a wire to the |0> (|0..0>) state. It
    may take an argument that is either a reference to a wire, type `!ref`,
    or a wire, type `!wire`.

    Example:
    ```mlir
      quake.reset %0 : (!quake.ref) -> ()
      %2 = quake.reset %1 : (!quake.wire) -> !quake.wire
    ```
  }];

  let arguments = (ins
    AnyQTargetType:$targets
  );
  let results = (outs
    Variadic<AnyQLinearType>:$wires
  );
  let hasVerifier = 1;

  let assemblyFormat = [{
     $targets `:` functional-type(operands, results) attr-dict
  }];

  let extraClassDeclaration = [{
    void getEffectsImpl(mlir::SmallVectorImpl<mlir::SideEffects::
        EffectInstance<mlir::MemoryEffects::Effect>> &effects) {
      cudaq::quake::getResetEffectsImpl(effects, getTargetsMutable());
    }
  }];
}

//===----------------------------------------------------------------------===//
// Measurements, Discriminate
//===----------------------------------------------------------------------===//

class Measurement<string mnemonic> : QuakeOp<mnemonic, [MeasurementInterface,
    QuantumMeasure, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins
    Variadic<AnyQTargetType>:$targets,
    OptionalAttr<StrAttr>:$registerName
  );
  // The classical result of a measurement is one of:
  //   - !quake.measure                 (a single measurement),
  //   - !cc.sequence<!quake.measure>   (a vector of measurements).
  // `!quake.measure` is the IR form of `cudaq::measure_handle`, and is lowered
  // to `i64` by `--convert-to-qir-api`'s `TypeConverter`.
  let results = (outs
    AnyTypeOf<[MeasureType, SequenceOf<[MeasureType]>]>:$measOut,
    Variadic<AnyQLinearType>:$wires
  );

  let assemblyFormat = [{
    $targets (`name` $registerName^)? `:` functional-type(operands, results)
      attr-dict
  }];

  code OpBaseDeclaration = [{
    void getEffectsImpl(mlir::SmallVectorImpl<mlir::SideEffects::EffectInstance<
      mlir::MemoryEffects::Effect>> &effects) {
      cudaq::quake::getMeasurementEffectsImpl(effects, getTargetsMutable());
    }
  }];

  let hasVerifier = 1;
}

def MxOp : Measurement<"mx"> {
  let summary = "Measurement along the x-axis";
  let description = [{
    The `mx` operation measures the state of qubits into classical bits
    represented by a `i1` (or a vector of `i1`), along the x-axis.

    The state of the qubits is collapsed into one of the computational basis
    states, i.e., either |0> or |1>. A `reset` operation can guarantee that the
    qubit returns to a |0> state, and thus it can be used for further
    computation. Another option is to deallocate the qubit using `dealloc`.
  }];
  let extraClassDeclaration = OpBaseDeclaration;
}

def MyOp : Measurement<"my"> {
  let summary = "Measurement along the y-axis";
  let description = [{
    The `my` operation measures the state of qubits into classical bits
    represented by a `i1` (or a vector of `i1`), along the y-axis.

    The state of the qubit is collapsed into one of the computational basis
    states, i.e., either |0> or |1>. A `reset` operation can guarantee that the
    qubit returns to a |0> state, and thus it can be used for further
    computation. Another option is to deallocate the qubit using `dealloc`.
  }];
  let extraClassDeclaration = OpBaseDeclaration;
}

def MzOp : Measurement<"mz"> {
  let summary = "Measurement along the z-axis";
  let description = [{
    The `mz` operation measures the state of qubits into a classical bits
    represented by a `i1` (or a vector of `i1`), along the z-axis---the
    so-called computational basis.

    The state of the qubit is collapsed into one of the computational basis
    states, i.e., either |0> or |1>. A `reset` operation can guarantee that the
    qubit returns to a |0> state, and thus it can be used for further
    computation. Another option is to deallocate the qubit using `dealloc`.
  }];
  let extraClassDeclaration = OpBaseDeclaration;
}

def MppOp : QuakeOp<"mpp", [AttrSizedOperandSegments, MeasurementInterface,
    QuantumMeasure, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Measurement of a Pauli product";
  let description = [{
    The `mpp` operation measures a tensor product of Pauli operators over its
    targets and yields one classical bit, which is the eigenvalue of the
    product (0 for +1 and 1 for -1). Unlike `mx`, `my`, and `mz`, which
    measure each target independently and return one result per qubit, `mpp`
    always returns a single `!quake.measure`, no matter how many qubits it
    acts on.

    The Pauli product is a Pauli word whose characters are the Paulis `I`, `X`,
    `Y`, and `Z`, applied to the qubits of the targets in order. The word is
    exactly that of `exp_pauli`: either a string literal or a runtime value (a
    pointer or a character span). The length of a literal must equal the
    number of qubits in the targets when that count is known statically. The
    contents of a runtime word cannot be checked by the verifier.

    The optional `negated` keyword measures the negation of the Pauli product,
    that is, the product with its eigenvalues swapped. The recorded bit is then
    the complement of the outcome of the same measurement without `negated`.

    The state of the targets is projected onto the eigenspace of the measured
    product. A value-form `mpp` returns the targets' wires in order, as `mx`,
    `my`, and `mz` do.

    Example:
    ```mlir
      // Measure X (x) Z on two qubits and get one bit.
      %m = quake.mpp %q0, %q1 to "XZ" : (!quake.ref, !quake.ref) -> !quake.measure
      // The negated product, in value form.
      %m, %w:2 = quake.mpp %a, %b negated to "ZZ" : (!quake.wire,
          !quake.wire) -> (!quake.measure, !quake.wire, !quake.wire)
      // A runtime Pauli word.
      %s = cc.string_literal "XYZ" : !cc.ptr<!cc.array<i8 x 4>>
      %m = quake.mpp %v to %s : (!quake.veq<3>, !cc.ptr<!cc.array<i8 x 4>>) ->
          !quake.measure
    ```
  }];

  let arguments = (ins
    Variadic<AnyQTargetType>:$targets,
    Optional<AnyTypeOf<[cc_PointerType, cc_CharSpanType]>>:$pauli,
    OptionalAttr<StrAttr>:$pauliLiteral,
    UnitAttr:$negated,
    OptionalAttr<StrAttr>:$registerName
  );
  // The result is always a single measurement, never a sequence.
  let results = (outs
    MeasureType:$measOut,
    Variadic<AnyQLinearType>:$wires
  );

  let assemblyFormat = [{
    $targets (`negated` $negated^)? `to` custom<RawString>($pauli, $pauliLiteral)
      (`name` $registerName^)? `:` functional-type(operands, results) attr-dict
  }];

  let extraClassDeclaration = [{
    void getEffectsImpl(mlir::SmallVectorImpl<mlir::SideEffects::EffectInstance<
      mlir::MemoryEffects::Effect>> &effects) {
      cudaq::quake::getMeasurementEffectsImpl(effects, getTargetsMutable());
    }

    /// An mpp measures all of its targets as one Pauli product.
    bool isJointMeasurement() { return true; }
  }];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def quake_DiscriminateOp : QuakeOp<"discriminate",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
     DeclareOpInterfaceMethods<ConditionallySpeculatable>]> {
  let summary = "Converts a measurement to a classical integral value.";
  let description = [{
    Quake's measurement operators return a value of type `!quake.measure`,
    which is also the IR form of `cudaq::measure_handle`. The discriminate
    operation converts it to a classical integral value.
    The result is typically an `i1`, but might be `i2` for qutrits, or `i8`
    for general qudits.

    While a measurement of a wire changes/corrupts the state of the wire, the
    model maintains that the classical measurement value is non-volatile.
    Multiple applications of discriminate on the same scalar measurement
    handle yield the same result, so the scalar form is treated as pure.

    The vector form (`!cc.sequence<!quake.measure>`) operates on a
    `(data_ptr, size)` descriptor that aliases mutable backing storage;
    storing a new measurement
    into a slot through that storage changes the result of a subsequent
    discriminate of the same descriptor. The vector form therefore
    declares a `MemoryEffects::Read` effect and is not speculatable, so
    CSE/LICM cannot fold or hoist it across writes to the backing
    storage.
  }];

  let arguments = (ins
    AnyTypeOf<[MeasureType, SequenceOf<[MeasureType]>]>:$measurement
  );
  let results = (outs
    AnyTypeOf<[AnySignlessInteger, SequenceOf<[AnySignlessInteger]>]>
  );

  let assemblyFormat = [{
    $measurement `:` functional-type(operands, results) attr-dict
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Quantum gates
//===----------------------------------------------------------------------===//

class QuakeOperator<string mnemonic, int numParameters = -1,
                    int numTargets = -1, list<Trait> traits = [],
                    dag extraArgs = (ins)>
    : QuakeOp<mnemonic,
        !listconcat([QuantumGate, AttrSizedOperandSegments, OperatorInterface,
          DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
          NumParameters<numParameters>, NumTargets<numTargets>],
          traits)> {

  dag commonArguments = !con(extraArgs, (ins
    UnitAttr:$is_adj,
    Variadic<AnyFloat>:$parameters,
    Variadic<AnyQType>:$controls,
    Variadic<AnyQTargetType>:$targets,
    OptionalAttr<DenseBoolArrayAttr>:$negated_qubit_controls
  ));
  let arguments = commonArguments;
  let results = (outs
    Variadic<AnyQLinearType>:$wires
  );

  let builders = [
    OpBuilder<(ins "mlir::UnitAttr":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::DenseBoolArrayAttr":$negates), [{
      return build($_builder, $_state, mlir::TypeRange{}, is_adj, parameters,
                   controls, targets, negates);
    }]>,
    OpBuilder<(ins "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::DenseBoolArrayAttr":$negates), [{
      return build($_builder, $_state, mlir::TypeRange{}, is_adj, parameters,
                   controls, targets, negates);
    }]>,
    OpBuilder<(ins "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, is_adj, parameters, controls, targets,
                   {});
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, /*is_adj=*/false, parameters, controls,
                   targets);
    }]>,
    OpBuilder<(ins "bool":$is_adj,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, is_adj, mlir::ValueRange{}, controls,
                   targets);
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, /*is_adj=*/false, controls, targets);
    }]>,
    OpBuilder<(ins "bool":$is_adj,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, is_adj, mlir::ValueRange{}, targets);
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, /*is_adj=*/false, targets);
    }]>
  ];

  string commonAssemblyFormat = [{
    ( `<` `adj` $is_adj^ `>` )? ( `(` $parameters^ `)` )?
    (`[` $controls^ (`neg` $negated_qubit_controls^ )? `]`)?
    $targets
  }];
  string commonAssemblyTail = [{
    `:` functional-type(operands, results) attr-dict
  }];
  let assemblyFormat = commonAssemblyFormat # commonAssemblyTail;

  let hasVerifier = 1;
  let hasCanonicalizer = 1;

  code elementAccessors = !if(!eq(numParameters, 0), "",
      !if(!eq(numParameters, 1),
        "    mlir::Value getParameter() { return getParameters()[0]; }\n",
        "    mlir::Value getParameter(unsigned i) { return getParameters()[i]; }\n"))
  # !if(!eq(numTargets, 0), "",
      !if(!eq(numTargets, 1),
        "    mlir::Value getTarget() { return getTargets()[0]; }\n",
        "    mlir::Value getTarget(unsigned i) { return getTargets()[i]; }\n"));

  code extraClassDeclaration = [{
    //===------------------------------------------------------------------===//
    // MemoryEffects interface
    //===------------------------------------------------------------------===//

    void getEffectsImpl(mlir::SmallVectorImpl<mlir::SideEffects::EffectInstance<
      mlir::MemoryEffects::Effect>> &effects) {
      // Effects refer to operand slots. Read their ranges without materializing
      // the segment-size attributes used by the mutable accessors.
      auto controls = getControls();
      auto targets = getTargets();
      cudaq::quake::getOperatorEffectsImpl(effects,
          {controls.getBase(), controls.size()}, {targets.getBase(), targets.size()});
    }

    //===------------------------------------------------------------------===//
    // Properties
    //===------------------------------------------------------------------===//

    bool isAdj() { return getIsAdj(); }

    //===------------------------------------------------------------------===//
    // Element Access
    //===------------------------------------------------------------------===//

    unsigned getNumParameters() { return getParameters().size(); }

    unsigned getNumTargets() { return getTargets().size(); }

    unsigned getNumControls() { return getControls().size(); }
  }]
  # elementAccessors
  # [{
    //===------------------------------------------------------------------===//
    // Operator interface
    //===------------------------------------------------------------------===//

    using Matrix = mlir::SmallVectorImpl<std::complex<double>>;

    void getOperatorMatrix(Matrix &matrix);
  }];
}

class OneTargetOp<string mnemonic, list<Trait> traits = []> :
    QuakeOperator<mnemonic, /*numParameters=*/0, /*numTargets=*/1, traits>;

class OneTargetParamOp<string mnemonic, list<Trait> traits = []> :
    QuakeOperator<mnemonic, /*numParameters=*/1, /*numTargets=*/1, traits>;

class TwoTargetOp<string mnemonic, list<Trait> traits = []> :
    QuakeOperator<mnemonic, /*numParameters=*/0, /*numTargets=*/2, traits>;

//===----------------------------------------------------------------------===//
// Unitary quantum transformations
//===----------------------------------------------------------------------===//

def quake_ExpPauliOp : QuakeOperator<"exp_pauli"> {
  let summary = "General Pauli tensor product rotation";
  let description = [{
    This operation affects a general Pauli tensor product rotation on
    the input qubits. The number of Pauli characters in the input Pauli word
    string must equal the number of qubits in the veq. Mathematically, this
    operation applies exp(i theta P) where P is a general Pauli tensor product.
  }];

  let arguments = !con(commonArguments, (ins
    Optional<AnyTypeOf<[cc_PointerType, cc_CharSpanType]>>:$pauli,
    OptionalAttr<StrAttr>:$pauliLiteral
  ));

  let assemblyFormat = commonAssemblyFormat # [{
    `to` custom<RawString>($pauli, $pauliLiteral)
  }] # commonAssemblyTail;

  let builders = [
    OpBuilder<(ins "mlir::UnitAttr":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::DenseBoolArrayAttr":$negates,
                   "mlir::Value":$pauli), [{
      return build($_builder, $_state, mlir::TypeRange{}, is_adj, parameters,
                   controls, targets, negates, pauli, mlir::StringAttr{});
    }]>,
    OpBuilder<(ins "mlir::UnitAttr":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::DenseBoolArrayAttr":$negates,
                   "mlir::StringRef":$pauliLiteral), [{
      return build($_builder, $_state, mlir::TypeRange{}, is_adj, parameters,
                   controls, targets, negates, mlir::Value{},
                   $_builder.getStringAttr(pauliLiteral));
    }]>,
    OpBuilder<(ins "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::Value":$pauli), [{
      return build($_builder, $_state, mlir::TypeRange{}, is_adj, parameters,
                   controls, targets, {}, pauli, mlir::StringAttr{});
    }]>,
    OpBuilder<(ins "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::StringRef":$pauliLiteral), [{
      return build($_builder, $_state, mlir::TypeRange{}, is_adj, parameters,
                   controls, targets, {}, mlir::Value{},
                   $_builder.getStringAttr(pauliLiteral));
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::Value":$pauli), [{
      return build($_builder, $_state, mlir::TypeRange{}, /*is_adj=*/false,
                   parameters, controls, targets, {}, pauli,
                   mlir::StringAttr{});
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::StringRef":$pauliLiteral), [{
      return build($_builder, $_state, mlir::TypeRange{}, /*is_adj=*/false,
                   parameters, controls, targets, {}, mlir::Value{},
                   $_builder.getStringAttr(pauliLiteral));
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::Value":$pauli), [{
      return build($_builder, $_state, mlir::TypeRange{}, /*is_adj=*/false,
                   {}, controls, targets, {}, pauli, mlir::StringAttr{});
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::StringRef":$pauliLiteral), [{
      return build($_builder, $_state, mlir::TypeRange{}, /*is_adj=*/false,
                   {}, controls, targets, {}, mlir::Value{},
                   $_builder.getStringAttr(pauliLiteral));
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$targets,
                   "mlir::Value":$pauli), [{
      return build($_builder, $_state, mlir::TypeRange{}, /*is_adj=*/false,
                   {}, {}, targets, {}, pauli, mlir::StringAttr{});
    }]>,
    OpBuilder<(ins "mlir::ValueRange":$targets,
                   "mlir::StringRef":$pauliLiteral), [{
      return build($_builder, $_state, mlir::TypeRange{}, /*is_adj=*/false,
                   {}, {}, targets, {}, mlir::Value{},
                   $_builder.getStringAttr(pauliLiteral));
    }]>
  ];

  // The angle is optional and the targets are variadic, so neither count is
  // fixed. Both accessors keep a default index because callers that have
  // already checked the counts read the first element positionally.
  let elementAccessors = [{
    mlir::Value getParameter(unsigned i = 0u) { return getParameters()[i]; }

    mlir::Value getTarget(unsigned i = 0u) { return getTargets()[i]; }
  }];
}

def HOp : OneTargetOp<"h", [Hermitian]> {
  let summary = "Hadamard operation";
  let description = [{
    This is a π rotation about the X+Z axis, and has the effect of changing the
    computation basis from |0> (|1>) to |+> (|->) and vice-versa, meaning that
    it enables one to create a superposition of basis states.

    Matrix representation:
    ```
    H = (1 / sqrt(2)) * | 1   1 |
                        | 1  -1 |
    ```

    Circuit symbol:
    ```
     ┌───┐
    ─┤ H ├─
     └───┘
    ```
  }];
}

def PhaseOp : OneTargetParamOp<"phase", [Rotation]> {
  let summary = "phase correction attached to quantum dataflow";
  let description = [{
    Represents a scalar phase correction. With no controls, it denotes
    `exp(i phi) I`, a global phase. With controls, it applies that phase only
    to the branch satisfying the ordered control predicate. The scalar target
    is solely an ordering and wire-flow anchor and does not affect the
    represented unitary. Producers must choose an anchor outside the control
    predicate so that an exact anchored lowering remains available for
    non-scalar controls.

    Matrix representation:
    ```
    Phase(phi) = | exp(i phi)      0     |
                 |     0      exp(i phi) |
    ```

    Circuit symbol (the displayed wire is the ordering and wire-flow anchor):
    ```
     ┌──────────┐
    ─┤ Phase(φ) ├─
     └──────────┘
    ```
  }];

  let hasCanonicalizer = 1;
}

def PhasedRxOp : QuakeOperator<"phased_rx", /*numParameters=*/2,
                   /*numTargets=*/1, [Rotation]> {
  let summary = "an arbitrary rotation θ around the cos(φ)x + sin(φ)y axis";
  let description = [{
    Matrix representation:
    ```
    PhasedRx(θ,φ) = |        cos(θ/2)        -iexp(-iφ) * sin(θ/2) |
                    |  -iexp(iφ) * sin(θ/2)         cos(θ/2)       |
    ```

    Circuit symbol:
    ```
     ┌───────────────┐
    ─┤ PhasedRx(θ,φ) ├─
     └───────────────┘
    ```
  }];
}

def R1Op : OneTargetParamOp<"r1", [Rotation]> {
  let summary = "an arbitrary rotation about the |1> state";
  let description = [{
    Matrix representation:
    ```
    R1(λ) = | 1     0    |
            | 0  exp(iλ) |
    ```

    Circuit symbol:
    ```
     ┌───────┐
    ─┤ R1(λ) ├─
     └───────┘
    ```
  }];
}

def RxOp : OneTargetParamOp<"rx", [Rotation]> {
  let summary = "an arbitrary rotation about the X axis";
  let description = [{
    Matrix representation:
    ```
    Rx(θ) = |  cos(θ/2)  -isin(θ/2) |
            | -isin(θ/2)  cos(θ/2)  |
    ```

    Circuit symbol:
    ```
     ┌───────┐
    ─┤ Rx(θ) ├─
     └───────┘
    ```
  }];
}

def RyOp : OneTargetParamOp<"ry", [Rotation]> {
  let summary = "an arbitrary rotation about the Y axis";
  let description = [{
    Matrix representation:
    ```
    Ry(θ) = | cos(θ/2)  -sin(θ/2) |
            | sin(θ/2)   cos(θ/2) |
    ```

    Circuit symbol:
    ```
     ┌───────┐
    ─┤ Ry(θ) ├─
     └───────┘
    ```
  }];
}

def RzOp : OneTargetParamOp<"rz", [Rotation]> {
  let summary = "an arbitrary rotation about the Z axis";
  let description = [{
    Matrix representation:
    ```
    Rz(λ) = | exp(-iλ/2)      0     |
            |     0       exp(iλ/2) |
    ```

    Circuit symbol:
    ```
     ┌───────┐
    ─┤ Rz(λ) ├─
     └───────┘
    ```
  }];
}

def SOp : OneTargetOp<"s"> {
  let summary = "S operation (aka, P or Sqrt(Z))";
  let description = [{
    This operation applies to its target a π/2 rotation about the Z axis.

    Matrix representation:
    ```
    S = | 1   0 |
        | 0   i |
    ```

    Circuit symbol:
    ```
     ┌───┐
    ─┤ S ├─
     └───┘
    ```
  }];
}

def SwapOp : TwoTargetOp<"swap", [Hermitian]> {
  let summary = "Swap operation";
  let description = [{
    This operation swaps the states of two qubits.

    Matrix representation:
    ```
    Swap = | 1 0 0 0 |
           | 0 0 1 0 |
           | 0 1 0 0 |
           | 0 0 0 1 |
    ```

    Circuit symbol:
    ```
    ─X─
     │
    ─X─
    ```
  }];
}

def TOp : OneTargetOp<"t"> {
  let summary = "T operation";
  let description = [{
    This operation applies to its target a π/4 rotation about the Z axis.

    Matrix representation:
    ```
    T = | 1      0     |
        | 0  exp(iπ/4) |
    ```

    Circuit symbol:
    ```
     ┌───┐
    ─┤ T ├─
     └───┘
    ```
  }];
}

def U2Op : QuakeOperator<"u2", /*numParameters=*/2, /*numTargets=*/1,
             [Rotation]> {
  let summary = "generic rotation about the X+Z axis";
  let description = [{
    The two parameters are Euler angles: φ and λ.

    Matrix representation:
    ```
    U2(φ,λ) = 1/sqrt(2) * | 1        -exp(iλ)       |
                          | exp(iφ)   exp(i(λ + φ)) |
    ```

    Circuit symbol:
    ```
     ┌─────────┐
    ─┤ U2(φ,λ) ├─
     └─────────┘
    ```
  }];
}

def U3Op : QuakeOperator<"u3", /*numParameters=*/3, /*numTargets=*/1,
             [Rotation]> {
  let summary = "the universal three-parameters operator";
  let description = [{
    The three parameters are Euler angles: θ, φ, and λ.

    NOTE: U3 is a generalization of U2 that covers all single-qubit rotations.

    Matrix representation:
    ```
    U3(θ,φ,λ) = | cos(θ/2)            -exp(iλ) * sin(θ/2)       |
                | exp(iφ) * sin(θ/2)   exp(i(λ + φ)) * cos(θ/2) |
    ```

    Circuit symbol:
    ```
     ┌───────────┐
    ─┤ U3(θ,φ,λ) ├─
     └───────────┘
    ```
  }];
}

def XOp : OneTargetOp<"x", [Hermitian]> {
  let summary = "Pauli-X operation (aka, NOT)";
  let description = [{
    Matrix representation:
    ```
    X = | 0  1 |
        | 1  0 |
    ```

    Circuit symbol:
    ```
     ┌───┐
    ─┤ X ├─
     └───┘
    ```
  }];
}

def YOp : OneTargetOp<"y", [Hermitian]> {
  let summary = "Pauli-Y operation";
  let description = [{
    Matrix representation:
    ```
    Y = | 0  -i |
        | i   0 |
    ```

    Circuit symbol:
    ```
     ┌───┐
    ─┤ Y ├─
     └───┘
    ```
  }];
}

def ZOp : OneTargetOp<"z", [Hermitian]> {
  let summary = "Pauli-Z operation.";
  let description = [{
    Matrix representation:
    ```
    Z = | 1   0 |
        | 0  -1 |
    ```

    Circuit symbol:
    ```
     ┌───┐
    ─┤ Z ├─
     └───┘
    ```
  }];
}

def CustomUnitaryCallOp : QuakeOperator<"custom_unitary_call",
    /*numParameters=*/-1, /*numTargets=*/-1, [],
    (ins SymbolRefAttr:$generator)> {
  let summary = "Custom unitary call operation.";
  let description = [{
    Custom unitary operation leveraging a `SymbolRefAttr` describing the
    unitary data generator function.
  }];

  let builders = [
    OpBuilder<(ins "mlir::SymbolRefAttr":$generator,
                   "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::DenseBoolArrayAttr":$negates), [{
      return build($_builder, $_state, mlir::TypeRange{}, generator, is_adj,
                   parameters, controls, targets, negates);
    }]>,
    OpBuilder<(ins "mlir::SymbolRefAttr":$generator,
                   "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, generator, is_adj, parameters, controls,
                   targets, {});
    }]>,
    OpBuilder<(ins "mlir::SymbolRefAttr":$generator,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets), [{
      return build($_builder, $_state, generator,  /*is_adj=*/false,
                   mlir::ValueRange{}, controls, targets);
    }]>
  ];

  let assemblyFormat = [{
    $generator
  }] # commonAssemblyFormat # commonAssemblyTail;

  let hasVerifier = 1;
}

def CustomUnitaryConstantOp : QuakeOperator<"custom_unitary_constant",
    /*numParameters=*/-1, /*numTargets=*/-1, [],
    (ins SymbolRefAttr:$matrix)> {
  let summary = "Custom unitary constant operation.";
  let description = [{
    Custom unitary operation that references the unitary constant data.
  }];

  let builders = [
    OpBuilder<(ins "mlir::SymbolRefAttr":$matrix,
                   "bool":$is_adj,
                   "mlir::ValueRange":$parameters,
                   "mlir::ValueRange":$controls,
                   "mlir::ValueRange":$targets,
                   "mlir::DenseBoolArrayAttr":$negates), [{
      return build($_builder, $_state, mlir::TypeRange{}, matrix, is_adj,
                   parameters, controls, targets, negates);
    }]>
  ];

  let assemblyFormat = [{
    $matrix
  }] # commonAssemblyFormat # commonAssemblyTail;

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Quantum states
//===----------------------------------------------------------------------===//

def quake_CreateStateOp : QuakeOp<"create_state"> {
  let summary = "Create state from data";
  let description = [{
    This operation takes a pointer to state data and creates a quantum state,
    where state data is a pointer to an array of float or complex numbers
    along with the its length (number of elements in the array).
    The operation can be optimized away in DeleteStates pass, or replaced
    by an intrinsic runtime call on simulators.

    ```mlir
      %0 = quake.create_state %data %len :
           (!cc.ptr<!cc.array<complex<f64> x 8>>, i64) -> !cc.ptr<!quake.state>
    ```
  }];

  // Not Pure: the state is created from the contents of memory at this point,
  // so it must not be reordered with stores to that memory, and each execution
  // creates a distinct state.
  //
  // Model this as a read of the data plus a (re)allocation of the result. The
  // op is not literally an allocator, but the state it produces supersedes the
  // data buffer, and consumers must not use that buffer for anything else; the
  // create_state/delete_state pair acts like a new allocation. A write effect
  // on the data would be closer to "in place", but it would keep an unused
  // create_state alive, and we want dead ones erased by the canonicalizer.
  let arguments = (ins
    Arg<cc_PointerType, "state data", [MemRead]>:$data,
    AnySignlessInteger:$length
  );
  let results = (outs Arg<PointerOf<[quake_StateType]>, "", [MemAlloc]>:$result);
  let assemblyFormat = [{
      $data `,` $length `:` functional-type(operands, results) attr-dict
  }];
}

def QuakeOp_DeleteStateOp : QuakeOp<"delete_state"> {
  let summary = "Delete quantum state";
  let description =  [{
    This operation takes a pointer to the state and deletes the state object.
    The operation can be created in in DeleteStates pass, and replaced later
    by an intrinsic runtime call on simulators.

    ```mlir
      quake.delete_state %state : !cc.ptr<!quake.state>
    ```
  }];

  let arguments = (ins PointerOf<[quake_StateType]>:$state);
  let assemblyFormat = [{
      $state `:` type(operands) attr-dict
  }];
}

def quake_GetNumberOfQubitsOp : QuakeOp<"get_number_of_qubits", [Pure] > {
  let summary = "Get number of qubits from a quantum state";
  let description = [{
    This operation takes a pointer to the state as an argument and returns
    a number of qubits in the state. The operation can be optimized away in
    some passes like ReplaceStateByKernel or DeleteStates, or replaced by an
    intrinsic runtime call when the target is one of the simulators.

    ```mlir
      %0 = quake.get_number_of_qubits %state : (!cc.ptr<!quake.state>) -> i64
    ```
  }];

  let arguments = (ins PointerOf<[quake_StateType]>:$state);
  let results = (outs AnySignlessInteger:$result);
  let assemblyFormat = [{
      $state `:` functional-type(operands, results) attr-dict
  }];
}

def QuakeOp_MaterializeStateOp : QuakeOp<"materialize_state", [Pure] > {
  let summary = "Get state from kernel with the provided name.";
  let description = [{
    This operation is created by argument synthesis of state pointer arguments
    for quantum devices.

    It takes two kernel names as symbol references:
      - @num_qubits for determining the size of the allocation to initialize
      - @init for initializing the state the same way as the original kernel
        passed to `cudaq::get_state`.

    This operation will return the state of the original kernel called with
    arguments passed to `cudaq::get_state`.

    The operation may be replaced by calls to the @num_qubits and @init calls,
    which will reproduce the specified state in the `ReplaceStateByKernel`
    pass.

    ```mlir
      %0 = quake.materialize_state @num_qubits, @init : !cc.ptr<!quake.state>
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$numQubitsFunc,
    FlatSymbolRefAttr:$initFunc
  );
  let results = (outs PointerOf<[quake_StateType]>:$result);
  let assemblyFormat = [{
     $numQubitsFunc `,` $initFunc `:` qualified(type(results)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// EvinceOp
//===----------------------------------------------------------------------===//

def quake_EvinceOp : QuakeOp<"evince"> {
  let summary = "Marks a value in the IR as evincive (observable).";
  let description = [{
    This operation is a high-level \e abstraction for the necessary and
    sufficient functionality to make values evincive, observable to the outside.
    This may lower further to actual recording of the value to a \e virtual
    output device produced by a well-defined CUDA-Q kernel.

    \e How this is accomplished and the details thereof are not the concern
    of Quake or the `evince` operation. The presence of this operation
    explicitly denotes that a \e value in Quake is \e observable in the
    computational sense. This restricts the types of optimizations that may
    be applied; such as, the value cannot be trivially erased.

    This operation may be purely annotative to record that certain values in the
    IR may not be fully optimized away.

    The semantics of this operation are very clear. Arguments are considered
    observable and live, and this operation \e explicitly denotes I/O
    side-effects, whether those side-effects are reified in the final code
    generation or not.

    The lowering of this operation is heavily context dependent. The target and
    launch policies of an entry-point kernel will interplay with an abstract
    virtual output stream from the virtual device. Different policies are fully
    expected to adapt the virtual output stream to data structures pertinent to
    the launch policy itself. Each policy (or the absence of policy) defines
    different data structures (I/O) as defined in the CUDA-Q specification.

    This operation explicitly threads linear types.

    Do not read this overly literally. Using this operation on a value of
    quantum type simply does \e not mean that a qubit is anything more than
    evincive and interesting.

    An `evince` that carries the `record` attribute is an explicit user record
    (`cudaq::record` / `cudaq.record`). It has exactly one classical operand and
    no results; quantum operands are rejected. `label` is the optional
    user-supplied string literal.
  }];

  let arguments = (ins
    Variadic<AnyType>:$args,
    UnitAttr:$compilerGenerated,
    OptionalAttr<StrAttr>:$label,
    // TEMPORARY(implicit-output): once implicit output is removed and the
    // return values of `run` are records, every `evince` is an explicit record
    // and this attribute can go.
    UnitAttr:$record
  );
  let results = (outs Variadic<AnyQLinearType>:$outs);
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
  let builders = [
    OpBuilder<(ins "mlir::ValueRange":$args,
                   CArg<"bool", "false">:$compilerGenerated), [{
      llvm::SmallVector<mlir::Type> resultTypes;
      for (mlir::Value v : args)
        if (cudaq::quake::isLinearType(v.getType()))
          resultTypes.push_back(v.getType());
      build($_builder, $_state, resultTypes, args, compilerGenerated,
            /*label=*/nullptr, /*record=*/false);
    }]>
  ];
  let assemblyFormat =
      "$args `:` functional-type(operands, results) attr-dict";
}

#endif // CUDAQ_OPTIMIZER_DIALECT_QUAKE_OPS
