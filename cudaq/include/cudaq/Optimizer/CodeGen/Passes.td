/********************************************************** -*- tablegen -*- ***
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#ifndef CUDAQ_OPT_OPTIMIZER_CODEGEN_PASSES
#define CUDAQ_OPT_OPTIMIZER_CODEGEN_PASSES

// The passes in this file should appear in alphabetical order. This file
// follows the LLVM coding conventions with a maximum line length of 80 columns.
// Any PR that does not follow these rules should have a Request Changes review.

include "mlir/Pass/PassBase.td"

def LQCloudGateDecomposition : Pass<"lqcloud-gate-decomposition", "mlir::ModuleOp"> {
  let summary = "Validate LQCloud inputs and lower scalar Z to Rz";
  let dependentDialects = ["mlir::arith::ArithDialect", "cudaq::quake::QuakeDialect"];
}

def CCToLLVM : Pass<"cc-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert CC dialect (and others) to LLVM-IR.";
  let description = [{
    Complete the conversion of modules from 'CC dialect' to LLVM-IR dialect.
    This is the final step before generating LLVM code. It would typically be
    used after `-quake-to-cc` when a simulator is the target.
  }];

  let dependentDialects = [
    "cudaq::codegen::CodeGenDialect", "mlir::LLVM::LLVMDialect"
  ];
}

def ConvertToQIR : Pass<"quake-to-qir", "mlir::ModuleOp"> {
  let summary = "Lower Quake to QIR.";
  let description = [{
    Converts Quake to QIR (as LLVM-IR). The add-dealloc pass should be run
    before this pass in order to properly generate deallocations for allocated
    QIR qubits.
  }];

  let dependentDialects = [
    "cudaq::codegen::CodeGenDialect", "mlir::LLVM::LLVMDialect",
    "mlir::arith::ArithDialect", "mlir::complex::ComplexDialect",
    "cudaq::cc::CCDialect"
  ];
}

def DelayMeasurements : Pass<"delay-measurements", "mlir::func::FuncOp"> {
  let summary = "Move measurements as late as possible";
  let description = [{
    Move measurements as late as possible. This is useful for a Base Profile
    QIR program.
  }];
}

def ElideEvinceCopy : Pass<"elide-evince-copy", "mlir::func::FuncOp"> {
  let summary = "Remove the heap copy of a result that is logged.";
  let description = [{
    A kernel returns a vector by copying its data to the heap, as the data
    would otherwise vanish with the kernel's stack frame. Once the kernel is
    inlined into the function that logs its result with `quake.evince`, the data
    stays alive until that function returns, so the copy is not needed to log
    it. This pass removes the `malloc` and the `memcpy`, and logs the original
    data.

    A kernel that returns a sequence made by measurement, such as a
    `std::vector<bool>`, copies the data of the sequence. When that copy is only
    logged, the logged value is the sequence itself.

    The same rewrite is part of `evince-to-output-log`. This pass applies only
    that rewrite and leaves `quake.evince` in place, for a target that receives
    the Quake code and logs the result itself. Such a target cannot be given
    heap allocation calls.
  }];
  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::func::FuncDialect"];
}

def EraseCompilerGeneratedEvince :
    Pass<"erase-implicit-output", "mlir::func::FuncOp"> {
  let summary = "Erase compiler-generated quake.evince operations.";
  let description = [{
    Erases all `quake.evince` operations that carry the `cc.cg_output`
    attribute, indicating they were injected by the compiler (e.g. by the
    `inject-implicit-output` pass) rather than written explicitly by the user.
  }];
}

def EvinceToOutputLog : Pass<"evince-to-output-log", "mlir::ModuleOp"> {
  let summary = "Lower quake.evince to the QIR output logging functions.";
  let description = [{
    A kernel publishes a classical result with `quake.evince`, such as the
    value that `cudaq::detail::log_output` logs. This pass converts each `quake.evince`
    into calls to the QIR output recording functions, with the label that
    identifies the type of the value, so a kernel can run as a batch of shots
    on the QPU and produce a log of the data from each execution.

    A vector that a kernel returned by copying it to the heap does not need the
    copy to be logged, once the kernel is inlined into the function that logs
    it. The copy and its allocation are removed.
  }];
  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::func::FuncDialect",
                           "mlir::LLVM::LLVMDialect",
                           "mlir::arith::ArithDialect"];
  let options = [
    Option<"allowDynamicResult", "allow-dynamic-result", "bool",
           /*default=*/"true",
           "Allow dynamic-size vector result logging. Set to false for targets "
           "that require statically-known output record counts (e.g., targets "
           "that don't support full QIR).">,
  ];
}

def LowerToCG : Pass<"lower-to-cg", "mlir::ModuleOp"> {
  let summary = "Lower Quake to CG dialect.";
  let description = [{
    Lower the Quake IR to the codegen dialect. The codegen dialect is used to
    fuse small DAGs of IR into larger macro operations just prior to the final
    codegen. This allows conversions to take place on the macro operations and
    avoid some of the limitations of an MLIR conversion pass.
  }];
  let dependentDialects = [ "cudaq::codegen::CodeGenDialect" ];
}

def QIRToQIRProfile : Pass<"convert-to-qir-profile"> {
  let summary =
    "Lower full QIR further to the specific QIR Profile.";
  let description = [{
    This is run after lowering a Quake kernel to full QIR.

    This is a subpass of the pipeline to convert to the specific QIR Profile.

    This pass lowers various QIR DAGs to the specific QIR Profile. See
    https://github.com/qir-alliance/qir-spec/blob/main/specification/v0.1/7_Profiles.md
  }];

  let options = [
    Option<"convertTo", "convert-to", "std::string", "\"qir-base\"",
           "Which QIR profile to convert to (default is 'qir-base')">
  ];

  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
  let constructor = "cudaq::opt::createQIRToQIRProfilePass(\"qir-base\")";
}

def QIRToQIRProfileFunc : Pass<"quake-to-qir-func",
                            "mlir::LLVM::LLVMFuncOp"> {
  let summary = "Analyze kernels and add attributes and record calls.";
  let description = [{
    This is a (function) subpass of the pipeline to convert to specific QIR
    Profile.

    Each function with a body is analyzed for qubit allocations and qubit
    measurements. Attributes for the total count of qubits are added to the
    LLVMFuncOp. Additionally, measurements are collected and recording marker
    functions are added to the final block in the function.
  }];

  let options = [
    Option<"convertTo", "convert-to", "std::string", /*default=*/"\"qir-base\"",
           "Which QIR profile to convert to (default is 'qir-base')">
  ];

  let constructor = "cudaq::opt::createConvertToQIRFuncPass(\"qir-base\")";
}

def QIRToQIRProfilePrep : Pass<"qir-profile-prep", "mlir::ModuleOp"> {
  let summary =
    "Prepare the IR for rewriting to the base profile or adaptive profile";
  let description = [{
    This is a (module) subpass of the pipeline to convert to a specific QIR
    Profile.

    Before we can convert the functions to the specific profile, we have to do
    a bit of bookkeeping on the module itself. That preparation is done in
    this pass. Specifically, we create all the function declarations that we
    may need and add them to the ModuleOp a priori. This avoids multi-threading
    conflicts when rewriting matching DAGs independently.
  }];

  let constructor = "cudaq::opt::createQIRProfilePreparationPass()";
}

def QirInsertArrayRecord : Pass<"qir-insert-array-record", "mlir::ModuleOp"> {
  let summary = "Analyze result recording calls and insert new instructions for QIR";
  let description = [{
    This pass runs after QIR prep and conversion passes, then inserts array
    recording instruction based on the number of result recording calls.
  }];
}

def QuakeToCC : Pass<"quake-to-cc", "mlir::ModuleOp"> {
  let summary = "Lower Quake to CC.";
  let description = [{
    Converts Quake to CC. The `add-dealloc` pass should be run before this pass
    in order to properly generate deallocations for allocated qubits.

    This is the second of 2 passes to lower quake code to cc code. The
    `quake-to-cc-prep` pass must be run first. After these passes the code will
    be in the CC dialect, with calls back to the runtime, specifically the
    execution manager.
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::LLVM::LLVMDialect"];
}

def QuakeToCCPrep : Pass<"quake-to-cc-prep", "mlir::ModuleOp"> {
  let summary = "Prepare for lowering Quake to CC.";
  let description = [{
    Do the preparation work on the module. This pass must be run before the
    `quake-to-cc` pass is run.
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::LLVM::LLVMDialect"];
}

def QuakeToQIRAPI : Pass<"quake-to-qir-api"> {
  let summary = "Convert the Quake dialect to the QIR API.";
  let description = [{
    This pass converts Quake operations to the QIR API as expressed in terms
    of function calls to QIR functions.

    Which QIR functions are to be used is parameterized on the `api` option.

    This pass can lower to either use the obsolete opaque structure types (per
    the QIR spec) or to use LLVM's currently supported opaque pointers. In the
    latter case, type information is fully understood from the function names
    themselves.
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::arith::ArithDialect",
      "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect",
      "mlir::LLVM::LLVMDialect", "cudaq::codegen::CodeGenDialect"];

  let options = [
    Option<"api", "api", "std::string", /*default=*/"\"full\"",
           "Select the QIR API to use.">,
    Option<"opaquePtr", "opaque-pointer", "bool", /*default=*/"true",
           "Use opaque pointers.">
  ];
}

def QuakeToQIRAPIFinal : Pass<"quake-to-qir-api-final", "mlir::ModuleOp"> {
  let summary = "Convert the Quake dialect to the QIR API finalization.";
  let description = [{
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::arith::ArithDialect",
      "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect",
      "mlir::LLVM::LLVMDialect", "cudaq::codegen::CodeGenDialect"];

  let options = [
    Option<"api", "api", "std::string", /*default=*/"\"full\"",
           "Select the QIR API to use.">
  ];
}

def QuakeToQIRAPIPrep : Pass<"quake-to-qir-api-prep", "mlir::ModuleOp"> {
  let summary = "Convert the Quake dialect to the QIR API preparation.";
  let description = [{
  }];
  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::arith::ArithDialect",
      "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect",
      "mlir::LLVM::LLVMDialect", "cudaq::codegen::CodeGenDialect"];
  let options = [
    Option<"api", "api", "std::string", /*default=*/"\"full\"",
           "Select the QIR API to use.">,
    Option<"opaquePtr", "opaque-pointer", "bool", /*default=*/"true",
           "Use opaque pointers.">
  ];
}

def RemoveMeasurements : Pass<"remove-measurements"> {
  let summary =
    "Remove measurements and output recording calls from a QIR program";
  let description = [{
    Some backends perform implicit measurements on all qubits at the end of the
    kernel, which is a distinct problem for compiler-generated qubits (as is
    done in the multicontrol-decomposition pass) because the user cannot tell
    the difference between measurement results for their qubits and measurement
    results for compiler-generated qubits. This pass enables the compiler to
    strip out the measurements and output recording calls from a QIR program to
    prevent that problem. This pass MUST be run after normal measurements and
    output recording calls have been generated because that metadata must be
    extracted from the program to allow reconstruction of the outputs from the
    backend.
  }];
}

def WireSetToNullWires : Pass<"wireset-to-null-wires", "mlir::ModuleOp"> {
  let summary = "Replace wires borrowed from wire sets with null wires";
  let description = [{
    Replaces each wire borrowed from a `quake.wire_set` with a
    `quake.null_wire`, turns each `quake.return_wire` into a `quake.sink`, and
    removes the wire sets.

    Simulators run QIR without a profile, which gives each null wire a new
    qubit but has no way to lower `quake.borrow_wire`. A kernel ends up on
    borrowed wires when it is mapped onto a device, for example:
    `assign-wire-indices` borrows every qubit from a new wire set before
    mapping, and `qubit-mapping` borrows the device's qubits from one it
    creates. The entry block's null wires are created in identity order, so
    the qubits are allocated in the wire set's order.
  }];
}

def WireSetToProfileQIR : Pass<"wireset-to-profile-qir", "mlir::func::FuncOp"> {
  let summary = "Convert quake using wire sets to a profile of QIR";
  let description = [{
    This pass takes quake in "value semantics" form and after it has been
    converted to use wire sets (qubit management, mapping, etc.) and converts
    the code to CC dialect with QIR calls, etc.
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::LLVM::LLVMDialect",
      "mlir::func::FuncDialect", "mlir::arith::ArithDialect"];
  let options = [
    Option<"convertTo", "convert-to", "std::string", /*default=*/"\"qir-base\"",
           "Select the profile to convert wire sets to.">
  ];
}

def WireSetToProfileQIRPost :
    Pass<"wireset-to-profile-qir-post", "mlir::ModuleOp"> {
  let summary = "Post processing for lowering wire sets to a profile of QIR";
  let description = [{
    This pass should be run immediately after wireset-to-profile-qir.
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::func::FuncDialect",
                           "mlir::LLVM::LLVMDialect"];
}

def WireSetToProfileQIRPrep :
    Pass<"wireset-to-profile-qir-prep", "mlir::ModuleOp"> {
  let summary = "Prepare for lowering wire sets to a profile of QIR";
  let description = [{
    This pass should be run immediately before wireset-to-profile-qir.
  }];

  let dependentDialects = ["cudaq::cc::CCDialect", "mlir::func::FuncDialect",
                           "mlir::LLVM::LLVMDialect"];
}

#endif // CUDAQ_OPT_OPTIMIZER_CODEGEN_PASSES
