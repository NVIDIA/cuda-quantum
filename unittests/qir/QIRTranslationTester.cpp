/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/CodeGenConfig.h"
#include "cudaq_internal/compiler/RuntimeMLIR.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
std::unique_ptr<llvm::Module> parse(llvm::LLVMContext &ctx,
                                    const std::string &text) {
  llvm::SMDiagnostic err;
  auto module = llvm::parseAssemblyString(text, err, ctx);
  EXPECT_TRUE(module) << err.getMessage().str();
  return module;
}

std::size_t countCallsTo(llvm::Module &module, llvm::StringRef callee) {
  std::size_t count = 0;
  for (auto &func : module)
    for (auto &block : func)
      for (auto &inst : block)
        if (auto *call = llvm::dyn_cast<llvm::CallBase>(&inst))
          if (call->getCalledFunction() &&
              call->getCalledFunction()->getName() == callee)
            ++count;
  return count;
}

// The entry point calls through a function pointer that it was given.
const char *indirectCall = R"(
  define void @entry(ptr %fp) {
    call void %fp()
    ret void
  })";

const char *recordsOutput = R"(
  declare void @__quantum__rt__result_record_output(ptr, ptr)
  define void @entry() {
    call void @__quantum__rt__result_record_output(ptr null, ptr null)
    ret void
  })";
} // namespace

// Filtering the code patterns that a target does not want looks at the callee
// of every call. An indirect call has none, which used to be dereferenced.
TEST(FilterSpecificCodePatterns, indirectCallCannotBeFollowed) {
  llvm::LLVMContext ctx;
  auto module = parse(ctx, indirectCall);
  ASSERT_TRUE(module);
  for (auto select : {&cudaq::CodeGenConfig::outputLog,
                      &cudaq::CodeGenConfig::eraseStackBounding,
                      &cudaq::CodeGenConfig::eraseRecordCalls}) {
    cudaq::CodeGenConfig config;
    config.*select = true;
    try {
      [[maybe_unused]] auto unused =
          cudaq_internal::compiler::filterSpecificCodePatterns(module.get(),
                                                               config);
      FAIL() << "expected an exception";
    } catch (const std::runtime_error &e) {
      EXPECT_NE(std::string(e.what()).find("indirect call"), std::string::npos)
          << e.what();
    }
  }
}

// Nothing is filtered, so nothing is looked at.
TEST(FilterSpecificCodePatterns, nothingSelectedLeavesCallsAlone) {
  llvm::LLVMContext ctx;
  auto module = parse(ctx, indirectCall);
  ASSERT_TRUE(module);
  cudaq::CodeGenConfig config;
  EXPECT_TRUE(
      mlir::succeeded(cudaq_internal::compiler::filterSpecificCodePatterns(
          module.get(), config)));
}

TEST(FilterSpecificCodePatterns, directCallsAreFiltered) {
  llvm::LLVMContext ctx;
  auto module = parse(ctx, recordsOutput);
  ASSERT_TRUE(module);
  cudaq::CodeGenConfig config;
  config.eraseRecordCalls = true;
  EXPECT_TRUE(
      mlir::succeeded(cudaq_internal::compiler::filterSpecificCodePatterns(
          module.get(), config)));
  EXPECT_EQ(countCallsTo(*module, "__quantum__rt__result_record_output"), 0u);
}
