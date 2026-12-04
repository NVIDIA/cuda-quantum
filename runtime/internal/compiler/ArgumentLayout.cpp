/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/ArgumentLayout.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/Optimizer/Dialect/CC/CCTypes.h"
#include "cudaq/qis/pauli_word.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/LLVMContext.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"

using namespace mlir;

Type cudaq_internal::compiler::getArgumentLayoutType(Type ty, ModuleOp mod) {
  auto *ctx = ty.getContext();
  if (isa<cudaq::cc::SequenceType>(ty)) {
    // Three pointers, whatever the elements are.
    return cudaq::opt::factory::stlVectorType(IntegerType::get(ctx, 8));
  }
  if (isa<cudaq::cc::CharspanType>(ty)) {
    // `convertToHostSideType` gives a string as a byte array, which has the
    // size of the C++ object but not its alignment. Use an array of pointers
    // so that a struct member lands on the same boundary as in the C++ struct.
    static_assert(alignof(cudaq::pauli_word) == alignof(void *) &&
                  sizeof(cudaq::pauli_word) % sizeof(void *) == 0 &&
                  "pauli_word must be laid out as a whole number of pointers");
    auto ptrTy = cudaq::cc::PointerType::get(IntegerType::get(ctx, 8));
    return cudaq::cc::ArrayType::get(
        ctx, ptrTy, sizeof(cudaq::pauli_word) / sizeof(void *));
  }
  if (auto strTy = dyn_cast<cudaq::cc::StructType>(ty)) {
    SmallVector<Type> members;
    for (auto mem : strTy.getMembers())
      members.push_back(getArgumentLayoutType(mem, mod));
    return cudaq::cc::StructType::get(ctx, members, strTy.getPacked());
  }
  if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(ty)) {
    if (arrTy.isUnknownSize())
      return ty;
    return cudaq::cc::ArrayType::get(
        ctx, getArgumentLayoutType(arrTy.getElementType(), mod),
        arrTy.getSize());
  }
  return cudaq::opt::factory::convertToHostSideType(ty, mod);
}

struct cudaq_internal::compiler::ArgumentLayouts::Translator {
  Translator(MLIRContext *ctx) : converter(ctx), translator(llvmContext) {
    cudaq::opt::populateCCTypeConversions(&converter);
  }
  LLVMTypeConverter converter;
  llvm::LLVMContext llvmContext;
  LLVM::TypeToLLVMIRTranslator translator;
};

cudaq_internal::compiler::ArgumentLayouts::ArgumentLayouts(
    ModuleOp mod, const llvm::DataLayout &dataLayout, LayoutTypeFn layoutType)
    : mod(mod), dataLayout(dataLayout), layoutType(layoutType) {}

cudaq_internal::compiler::ArgumentLayouts::~ArgumentLayouts() = default;

const llvm::StructLayout &
cudaq_internal::compiler::ArgumentLayouts::getStructLayout(
    cudaq::cc::StructType ty) {
  return *dataLayout.getStructLayout(cast<llvm::StructType>(translate(ty)));
}

llvm::Type *cudaq_internal::compiler::ArgumentLayouts::translateSlow(Type ty) {
  if (!translator)
    translator = std::make_unique<Translator>(ty.getContext());
  auto *llvmTy = translator->translator.translateType(
      translator->converter.convertType(layoutType(ty, mod)));
  translated.try_emplace(ty, llvmTy);
  return llvmTy;
}
