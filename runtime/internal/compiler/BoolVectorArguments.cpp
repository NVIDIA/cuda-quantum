/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq_internal/compiler/BoolVectorArguments.h"
#include "cudaq_internal/compiler/ArgumentLayout.h"
#include "cudaq/Optimizer/Builder/Factory.h"
#include "cudaq/Optimizer/Dialect/CC/CCTypes.h"
#include <cstring>

using namespace mlir;
using cudaq_internal::compiler::ArgumentLayouts;

static bool holdsBoolVector(Type ty) {
  if (auto seqTy = dyn_cast<cudaq::cc::SequenceType>(ty)) {
    Type eleTy = seqTy.getElementType();
    return eleTy.isInteger(1) || holdsBoolVector(eleTy);
  }
  if (auto strTy = dyn_cast<cudaq::cc::StructType>(ty))
    return llvm::any_of(strTy.getMembers(), holdsBoolVector);
  if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(ty))
    return !arrTy.isUnknownSize() && holdsBoolVector(arrTy.getElementType());
  return false;
}

/// The type that is laid out like the C++ object the caller passes for a
/// kernel argument of type \p ty. It differs from `getArgumentLayoutType` in
/// one way: a vector of bools is a `std::vector<bool>`, which may have another
/// size than other vectors.
static Type callerLayoutType(Type ty, ModuleOp mod) {
  auto *ctx = ty.getContext();
  if (auto seqTy = dyn_cast<cudaq::cc::SequenceType>(ty))
    if (seqTy.getElementType().isInteger(1))
      return cudaq::opt::factory::convertToHostSideType(ty, mod);
  if (auto strTy = dyn_cast<cudaq::cc::StructType>(ty)) {
    SmallVector<Type> members;
    for (auto mem : strTy.getMembers())
      members.push_back(callerLayoutType(mem, mod));
    return cudaq::cc::StructType::get(ctx, members, strTy.getPacked());
  }
  if (auto arrTy = dyn_cast<cudaq::cc::ArrayType>(ty))
    if (!arrTy.isUnknownSize())
      return cudaq::cc::ArrayType::get(
          ctx, callerLayoutType(arrTy.getElementType(), mod), arrTy.getSize());
  return cudaq_internal::compiler::getArgumentLayoutType(ty, mod);
}

namespace {
class Rewriter {
public:
  Rewriter(ModuleOp mod, const llvm::DataLayout &dataLayout,
           std::vector<std::unique_ptr<char[]>> &storage)
      : caller(mod, dataLayout, callerLayoutType), converted(mod, dataLayout),
        storage(storage) {}

  /// Rewrite the C++ object of type \p ty at \p src into a new buffer.
  char *rewrite(Type ty, const char *src) {
    char *dst = allocate(converted.getSize(ty));
    rewrite(ty, src, dst);
    return dst;
  }

private:
  using VectorHeader = const char *[3];

  char *allocate(std::size_t size) {
    if (!size)
      return nullptr;
    storage.push_back(std::make_unique<char[]>(size));
    return storage.back().get();
  }

  static void writeVector(char *dst, const char *data, std::size_t size) {
    VectorHeader header = {data, data + size, data + size};
    std::memcpy(dst, header, sizeof(header));
  }

  /// Write to \p dst the object of type \p ty at \p src, with each
  /// `std::vector<bool>` in it as a vector of bytes.
  void rewrite(Type ty, const char *src, char *dst) {
    if (!holdsBoolVector(ty)) {
      // Laid out the same on both sides. The copy shares what \p src owns.
      std::memcpy(dst, src, converted.getSize(ty));
      return;
    }
    if (auto seqTy = dyn_cast<cudaq::cc::SequenceType>(ty)) {
      Type eleTy = seqTy.getElementType();
      if (eleTy.isInteger(1)) {
        const auto &bits = *reinterpret_cast<const std::vector<bool> *>(src);
        char *bytes = allocate(bits.size());
        for (std::size_t i = 0, n = bits.size(); i < n; ++i)
          bytes[i] = bits[i];
        writeVector(dst, bytes, bits.size());
        return;
      }
      const auto &header = *reinterpret_cast<const VectorHeader *>(src);
      const std::size_t callerStep = caller.getSize(eleTy);
      const std::size_t step = converted.getSize(eleTy);
      const std::size_t count = (header[1] - header[0]) / callerStep;
      char *elements = allocate(count * step);
      for (std::size_t i = 0; i < count; ++i)
        rewrite(eleTy, header[0] + i * callerStep, elements + i * step);
      writeVector(dst, elements, count * step);
      return;
    }
    if (auto strTy = dyn_cast<cudaq::cc::StructType>(ty)) {
      const auto &callerLayout = caller.getStructLayout(strTy);
      const auto &layout = converted.getStructLayout(strTy);
      for (auto iter : llvm::enumerate(strTy.getMembers())) {
        auto i = iter.index();
        rewrite(iter.value(), src + callerLayout.getElementOffset(i),
                dst + layout.getElementOffset(i));
      }
      return;
    }
    auto arrTy = cast<cudaq::cc::ArrayType>(ty);
    Type eleTy = arrTy.getElementType();
    const std::size_t callerStep = caller.getSize(eleTy);
    const std::size_t step = converted.getSize(eleTy);
    for (std::size_t i = 0, n = arrTy.getSize(); i < n; ++i)
      rewrite(eleTy, src + i * callerStep, dst + i * step);
  }

  ArgumentLayouts caller;
  ArgumentLayouts converted;
  std::vector<std::unique_ptr<char[]>> &storage;
};
} // namespace

std::span<void *const> cudaq_internal::compiler::BoolVectorArguments::rewrite(
    ModuleOp mod, FunctionType kernelTy, std::span<void *const> args) {
  auto inputs = kernelTy.getInputs();
  const std::size_t count = std::min(inputs.size(), args.size());
  std::size_t first = 0;
  while (first < count && !(args[first] && holdsBoolVector(inputs[first])))
    ++first;
  if (first == count)
    return args;

  StringRef dataLayoutSpec = "";
  if (auto attr = mod->getAttr(cudaq::opt::factory::targetDataLayoutAttrName))
    dataLayoutSpec = cast<StringAttr>(attr);
  llvm::DataLayout dataLayout{dataLayoutSpec};
  Rewriter rewriter(mod, dataLayout, storage);
  rewritten.assign(args.begin(), args.end());
  for (std::size_t i = first; i < count; ++i)
    if (args[i] && holdsBoolVector(inputs[i]))
      rewritten[i] =
          rewriter.rewrite(inputs[i], static_cast<const char *>(args[i]));
  return rewritten;
}
