/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/LayoutInfo.h"
#include "common/DeviceCodeRegistry.h"
#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/CodeGen/QIROpaqueStructTypes.h"
#include "cudaq/runtime/logger/logger.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Types.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"

using namespace mlir;

cudaq_internal::compiler::LayoutInfoType
cudaq_internal::compiler::getTargetLayout(ModuleOp mod,
                                          cudaq::cc::StructType structTy) {
  StringRef dataLayoutSpec = "";
  if (auto attr = mod->getAttr(cudaq::opt::factory::targetDataLayoutAttrName))
    dataLayoutSpec = cast<StringAttr>(attr);
  else
    throw std::runtime_error("No data layout attribute is set on the module.");

  auto dataLayout = llvm::DataLayout(dataLayoutSpec);
  llvm::LLVMContext context;
  LLVMTypeConverter converter(structTy.getContext());
  cudaq::opt::initializeTypeConversions(converter);
  auto llvmDialectTy = converter.convertType(structTy);
  LLVM::TypeToLLVMIRTranslator translator(context);
  auto *llvmStructTy =
      cast<llvm::StructType>(translator.translateType(llvmDialectTy));
  auto *layout = dataLayout.getStructLayout(llvmStructTy);
  auto strSize = layout->getSizeInBytes();
  std::vector<std::size_t> fieldOffsets;
  for (std::size_t i = 0, I = structTy.getMembers().size(); i != I; ++i)
    fieldOffsets.emplace_back(layout->getElementOffset(i));
  return {strSize, fieldOffsets};
}

cudaq_internal::compiler::LayoutInfoType
cudaq_internal::compiler::getResultBufferLayout(ModuleOp mod, Type resultTy) {
  std::size_t bufferSize = 0;
  std::vector<std::size_t> fieldOffsets;

  TypeSwitch<Type, void>(resultTy)
      .Case([&](IntegerType ty) {
        bufferSize =
            ty.getIntOrFloatBitWidth() == 1 ? sizeof(bool) : sizeof(long);
      })
      .Case([&](ComplexType) { bufferSize = 2 * sizeof(double); })
      .Case([&](Float64Type) { bufferSize = sizeof(double); })
      .Case([&](Float32Type) { bufferSize = sizeof(float); })
      .Case([&](cudaq::cc::SequenceType) {
        struct vec {
          void *data;
          std::size_t length;
        };
        bufferSize = sizeof(vec);
      })
      .Case([&](cudaq::cc::StructType ty) {
        auto [size, offsets] = getTargetLayout(mod, ty);
        bufferSize = size;
        fieldOffsets = std::move(offsets);
      })
      .Case([&](cudaq::cc::CallableType) {})
      .Default([](Type ty) {
        std::string msg;
        {
          llvm::raw_string_ostream os(msg);
          ty.print(os);
        }
        throw std::runtime_error("Unsupported CUDA-Q kernel return type - " +
                                 msg + ".\n");
      });

  return {bufferSize, std::move(fieldOffsets)};
}
