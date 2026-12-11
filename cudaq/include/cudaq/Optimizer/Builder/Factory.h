/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Types.h"
#include "mlir/Transforms/DialectConversion.h"
#include <complex>
#include <vector>

namespace llvm {
class DataLayout;
}

namespace cudaq::quake {
class StateType;
}

namespace cudaq {
namespace cc {
class CharspanType;
class LoopOp;
class PointerType;
class StructType;
} // namespace cc

namespace opt {

template <typename T>
  requires std::integral<T>
T convertBitsToBytes(T bits) {
  return (bits + 7) / 8;
}

constexpr const char disableQubitCombineAttrName[] = "cc.no_qubit_combine";

/// Unit attribute placed on a `cc.scope` by `stack-frame-prealloc` when the
/// scope can execute at most once per function activation. Lowering such a
/// scope to CFG need not fence its classical allocations with a
/// `stacksave`/`stackrestore` pair, so storage that escapes the scope stays
/// live.
constexpr const char noStackFenceAttrName[] = "cc.no_stack_fence";

namespace factory {

constexpr const char targetTripleAttrName[] = "llvm.triple";
constexpr const char targetDataLayoutAttrName[] = "llvm.data_layout";

/// `sizeof(std::vector<bool>)` minus the size of a pointer. The size is read
/// from the module attribute set by `cudaq-quake`, if present.
std::size_t getStdVecBoolPaddingSize(mlir::ModuleOp module);

//===----------------------------------------------------------------------===//
// Type builders
//===----------------------------------------------------------------------===//

/// Return the LLVM-IR dialect void type.
inline mlir::Type getVoidType(mlir::MLIRContext *ctx) {
  return mlir::LLVM::LLVMVoidType::get(ctx);
}

inline mlir::Type getCharType(mlir::MLIRContext *ctx) {
  return mlir::IntegerType::get(ctx, /*bits=*/8);
}

/// Return the LLVM-IR dialect `ptr` type.
inline mlir::Type getPointerType(mlir::MLIRContext *ctx) {
  return mlir::LLVM::LLVMPointerType::get(ctx);
}

/// The type of a dynamic buffer as returned via the runtime.
cudaq::cc::StructType getDynamicBufferType(mlir::MLIRContext *ctx);

/// Extract the element type of a `sret` return result.
mlir::Type getSRetElementType(mlir::FunctionType funcTy, mlir::ModuleOp module);

/// Do not use this yet. Opaque pointers are all or nothing.
inline mlir::Type getOpaquePointerType(mlir::MLIRContext *ctx) {
  return mlir::LLVM::LLVMPointerType::get(ctx, /*addressSpace=*/0);
}

/// Return the LLVM-IR dialect type: `ptr`. (changed for modern LLVM.)
inline mlir::Type getPointerType(mlir::Type ty) {
  return factory::getPointerType(ty.getContext());
}

cudaq::cc::PointerType getIndexedObjectType(mlir::Type eleTy);

mlir::Type genArgumentBufferType(mlir::Type ty);

/// Build an LLVM struct type with all the arguments and then all the results.
/// If the type is a std::vector, then add an i64 to the struct for the
/// length. The actual data values will be appended to the end of the
/// dynamically sized struct.
///
/// A kernel signature of
/// ```c++
///   i32_t operator() (i16_t, std::vector<double>, double);
/// ```
/// will generate the LLVM struct
/// ```llvm
///   { i16, i64, double, i32 }
/// ```
/// where the values of the vector argument are pass-by-value and appended to
/// the end of the struct as a sequence of \i n double values.
///
/// The leading `startingArgIdx + 1` parameters are omitted from the struct.
///
/// NB: It is DEEPLY INCORRECT to add a packed attribute to this data structure
/// and pass it to other APIs, since there is absolutely, positively NO chance
/// that foreign code will be able to decode this buffer correctly. To do so
/// requires information that is erased by the NVQ++ compiler.
cudaq::cc::StructType buildInvokeStructType(mlir::FunctionType funcTy,
                                            std::size_t startingArgIdx = 0);

/// Return the LLVM-IR dialect type: `[length x i8]`.
inline mlir::Type getStringType(mlir::MLIRContext *ctx, std::size_t length) {
  return mlir::LLVM::LLVMArrayType::get(mlir::IntegerType::get(ctx, 8), length);
}

/// Return the QPU-side version of a `std::vector<T>` when lowered to a plain
/// old C `struct`. Currently, the QPU-side struct is `{ T*, i64 }` where the
/// fields are the buffer pointer and a length (in number of elements). The size
/// of each element (which shall be a basic numeric type) is inferred from
/// \p eleTy (`T`).
inline mlir::LLVM::LLVMStructType stdVectorImplType(mlir::Type eleTy) {
  auto *ctx = eleTy.getContext();
  // Map sequence<complex<T>> to sequence<struct<T,T>>
  if (auto cTy = mlir::dyn_cast<mlir::ComplexType>(eleTy)) {
    llvm::SmallVector<mlir::Type> types = {cTy.getElementType(),
                                           cTy.getElementType()};
    eleTy = mlir::LLVM::LLVMStructType::getLiteral(ctx, types);
  }
  auto elePtrTy = cudaq::opt::factory::getPointerType(eleTy);
  auto i64Ty = mlir::IntegerType::get(ctx, 64);
  llvm::SmallVector<mlir::Type> eleTys = {elePtrTy, i64Ty};
  return mlir::LLVM::LLVMStructType::getLiteral(ctx, eleTys);
}

/// Used to convert `StateType*` to a pointer in LLVM-IR.
inline mlir::Type stateImplType(mlir::Type eleTy) {
  return cudaq::opt::factory::getPointerType(eleTy.getContext());
}

// Generate host side type for std::string. The result is the type of a block of
// bytes and the length to allocate. This allows for the creation of code to
// allocate a variable, stride across such a variable, etc. The ModuleOp must
// contain the size of a pauli_word in its attributes.
cudaq::cc::ArrayType genHostStringType(mlir::ModuleOp module);

// Host side types for std::vector
cudaq::cc::StructType stlVectorType(mlir::Type eleTy);

//===----------------------------------------------------------------------===//
// Constant builders
//===----------------------------------------------------------------------===//

/// Generate an LLVM IR dialect constant with type `i32` for a specific value.
inline mlir::LLVM::ConstantOp genLlvmI32Constant(mlir::Location loc,
                                                 mlir::OpBuilder &builder,
                                                 std::int32_t val) {
  auto idx = builder.getI32IntegerAttr(val);
  auto i32Ty = builder.getI32Type();
  return mlir::LLVM::ConstantOp::create(builder, loc, i32Ty, idx);
}

inline mlir::LLVM::ConstantOp genLlvmI64Constant(mlir::Location loc,
                                                 mlir::OpBuilder &builder,
                                                 std::int64_t val) {
  auto idx = builder.getI64IntegerAttr(val);
  auto i64Ty = builder.getI64Type();
  return mlir::LLVM::ConstantOp::create(builder, loc, i64Ty, idx);
}

inline mlir::Value createFloatConstant(mlir::Location loc,
                                       mlir::OpBuilder &builder,
                                       llvm::APFloat value,
                                       mlir::FloatType type) {
  return mlir::arith::ConstantFloatOp::create(builder, loc, type, value);
}

inline mlir::Value createFloatConstant(mlir::Location loc,
                                       mlir::OpBuilder &builder, double value,
                                       mlir::FloatType type) {
  if (type == builder.getF32Type())
    return createFloatConstant(loc, builder, llvm::APFloat((float)value), type);
  return createFloatConstant(loc, builder, llvm::APFloat(value), type);
}

inline mlir::Value createF64Constant(mlir::Location loc,
                                     mlir::OpBuilder &builder, double value) {
  return createFloatConstant(loc, builder, value, builder.getF64Type());
}

/// Materialize `multiple * pi` using the common floating-point construction
/// and rounding convention for the requested result type.
inline mlir::Value createPiConstant(mlir::Location location,
                                    mlir::OpBuilder &builder,
                                    mlir::FloatType type,
                                    double multiple = 1.0) {
  return cudaq::opt::factory::createFloatConstant(location, builder,
                                                  multiple * M_PI, type);
}

/// Return the integer value if \p v is an integer constant.
std::optional<std::uint64_t> maybeValueOfIntConstant(mlir::Value v);

/// Return the floating point value if \p v is a floating-point constant.
std::optional<double> maybeValueOfFloatConstant(mlir::Value v);

/// Is \p v defined by a `ConstantLike` `Operation`?
bool isConstantOp(mlir::Value v);

/// Create a temporary on the stack. The temporary is created such that it is
/// \em{not} control dependent (other than on function entry).
mlir::Value createLLVMTemporary(mlir::Location loc, mlir::OpBuilder &builder,
                                mlir::Type type, std::size_t size = 1);
mlir::Value createTemporary(mlir::Location loc, mlir::OpBuilder &builder,
                            mlir::Type type, std::size_t size = 1);

//===----------------------------------------------------------------------===//

inline mlir::Block *addEntryBlock(mlir::LLVM::GlobalOp initVar) {
  auto *entry = new mlir::Block;
  initVar.getRegion().push_back(entry);
  return entry;
}

/// Return an i64 array where element `k` is `N` if the
/// operand `k` is `veq<N>` and 0 otherwise.
/// \p originalControls contains the pre-conversion quake control values,
/// used to distinguish `veq` from ref types (necessary with opaque pointers
/// where both convert to the same !llvm.ptr type).
mlir::Value packIsArrayAndLengthArray(mlir::Location loc,
                                      mlir::ConversionPatternRewriter &rewriter,
                                      mlir::ModuleOp parentModule,
                                      std::size_t numOperands,
                                      mlir::ValueRange operands,
                                      mlir::ValueRange originalControls);

mlir::FlatSymbolRefAttr
createLLVMFunctionSymbol(mlir::StringRef name, mlir::Type retType,
                         mlir::ArrayRef<mlir::Type> inArgTypes,
                         mlir::ModuleOp module, bool isVar = false);

mlir::func::FuncOp createFunction(mlir::StringRef name,
                                  mlir::ArrayRef<mlir::Type> retTypes,
                                  mlir::ArrayRef<mlir::Type> inArgTypes,
                                  mlir::ModuleOp module);

void createGlobalCtorCall(mlir::ModuleOp mod, mlir::FlatSymbolRefAttr ctor);

/// Builds a simple invariant loop. A simple invariant loop is a loop that is
/// guaranteed to execute the body of the loop \p totalIterations times. Early
/// exits are not allowed. This builder threads the loop control value, which
/// will be returned as the value \p totalIterations when the loop exits.
cc::LoopOp
createInvariantLoop(mlir::OpBuilder &builder, mlir::Location loc,
                    mlir::Value totalIterations,
                    llvm::function_ref<void(mlir::OpBuilder &, mlir::Location,
                                            mlir::Region &, mlir::Block &)>
                        bodyBuilder);

/// Builds a monotonic loop. A monotonic loop is a loop that is guaranteed to
/// execute the body of the loop from \p start to (but not including) \p stop
/// stepping by \p step times. Exceptional conditions will cause the loop body
/// to execute 0 times. Early exits are not allowed. This builder threads the
/// loop control value, which will be returned as the value \p stop (or the next
/// value near \p stop) when the loop exits.
cc::LoopOp
createMonotonicLoop(mlir::OpBuilder &builder, mlir::Location loc,
                    mlir::Value start, mlir::Value stop, mlir::Value step,
                    llvm::function_ref<void(mlir::OpBuilder &, mlir::Location,
                                            mlir::Region &, mlir::Block &)>
                        bodyBuilder);

bool hasHiddenSRet(mlir::FunctionType funcTy);

/// Check a function to see if argument 0 has the `sret` attribute. Typically,
/// one may find this on a host-side entry point function.
bool hasSRet(mlir::func::FuncOp funcOp);

/// Convert the function type \p funcTy to a signature compatible with the code
/// on the host side. This will add hidden arguments, such as the `this`
/// pointer, convert some results to `sret` pointers, etc. \p numObjectPtrs is
/// the number of leading object pointers, `this` and `self`, which is 0 for a
/// plain function, 1 for a member function, and 1 more for a kernel with a
/// `self` argument.
mlir::FunctionType toHostSideFuncType(mlir::FunctionType funcTy,
                                      unsigned numObjectPtrs,
                                      mlir::ModuleOp module);

/// Convert device type, \p ty, to host side type.
mlir::Type convertToHostSideType(mlir::Type ty, mlir::ModuleOp module);

// Return `true` if the given type corresponds to a standard vector type
// according to our convention.
// The convention is a `ptr<struct<ptr<T>, ptr<T>, ptr<T>>>`.
bool isSequenceArg(mlir::Type type);

bool isX86_64(mlir::ModuleOp);
bool isAArch64(mlir::ModuleOp);

/// A small structure may be passed as two arguments on the host side. (e.g., on
/// the X86-64 ABI.) If \p ty is not a `struct`, this returns `false`. Note
/// also, some small structs may be packed into a single register.
bool structUsesTwoArguments(mlir::Type ty);

std::optional<std::int64_t> getIntIfConstant(mlir::Value value);
std::optional<llvm::APFloat> getDoubleIfConstant(mlir::Value value);

/// Create a `cc.cast` operation, if it is needed.
mlir::Value createCast(mlir::OpBuilder &builder, mlir::Location loc,
                       mlir::Type toType, mlir::Value fromValue,
                       bool signExtend = false, bool zeroExtend = false);

/// Extract complex matrix from a `cc.global`
std::vector<std::complex<double>>
readGlobalConstantArray(cudaq::cc::GlobalOp &global);

std::pair<mlir::func::FuncOp, /*alreadyDefined=*/bool>
getOrAddFunc(mlir::Location loc, mlir::StringRef funcName,
             mlir::FunctionType funcTy, mlir::ModuleOp module);

void mergeModules(mlir::ModuleOp into, mlir::ModuleOp from);

/// A kernel is fully synthesized when it has at least one formal argument
/// and every formal argument has been folded into the body (no uses remain).
inline bool isFullySynthesized(mlir::func::FuncOp funcOp) {
  auto args = funcOp.getArguments();
  if (args.empty())
    return false;
  for (mlir::Value arg : args)
    if (!arg.use_empty())
      return false;
  return true;
}
} // namespace factory

std::size_t getDataSize(llvm::DataLayout &dataLayout, mlir::Type ty);
std::size_t getDataOffset(llvm::DataLayout &dataLayout, mlir::Type ty,
                          std::size_t off);
} // namespace opt
} // namespace cudaq
