/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// This tool takes a snippet of CUDA-Q code, translates it to the Quake
/// dialect, runs user-specified passes, and prints the result. (Note that Quake
/// is a "minimalist" dialect, so translating to Quake can and does make use of
/// other MLIR dialects as well. These other dialects are convenient but not the
/// salient part of this tool.)

#include "nvqpp_config.h"
#include "cudaq/Frontend/nvqpp/ASTBridge.h"
#include "cudaq/Optimizer/Builder/OptimizationLevel.h"
#include "cudaq/Optimizer/Builder/Runtime.h"
#include "cudaq/Optimizer/Dialect/CC/CCDialect.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeDialect.h"
#include "cudaq/Optimizer/InitAllDialects.h"
#include "cudaq/Optimizer/Support/Verifier.h"
#include "cudaq/Support/Version.h"
#include "clang/CodeGen/BackendUtil.h"
#include "clang/CodeGen/CodeGenAction.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include <filesystem>

// LeakSanitizer suppression, currently necessary to successfully compile with
// ASan.
// TODO: find cause of leak and fix it (see
// https://github.com/NVIDIA/cuda-quantum/issues/3780).
#if defined(__SANITIZE_ADDRESS__) ||                                           \
    defined(__has_feature) && __has_feature(address_sanitizer)
extern "C" const char *__lsan_default_suppressions() {
  return "leak:llvm::SmallVectorBase<unsigned int>::grow_pod\n";
}
#endif

using namespace llvm;

static constexpr const char toolName[] = "cudaq-quake";
static constexpr const char apiChangeNotice[] =
    "The CUDA-Q `sample` and `observe` algorithmic primitives will change in "
    "a future release. Existing code may require updates. See "
    "https://nvidia.github.io/cuda-quantum/latest/using/migration/"
    "upcoming_changes.html for details.";

//===----------------------------------------------------------------------===//
// Command line options.
//===----------------------------------------------------------------------===//

static cl::opt<std::string>
    inputFilename(cl::Positional, cl::desc("<input file>"), cl::init("-"));

static cl::opt<std::string> outputFilename("o",
                                           cl::desc("Specify output filename"),
                                           cl::value_desc("filename"),
                                           cl::init("-"));

static cl::list<std::string>
    kernelNames("filter", cl::desc("Names of quantum kernels to convert."));

static cl::opt<std::string> emitLLVMFile(
    "emit-llvm-file",
    cl::desc("Emit the LLVM IR for the C++ input. An optional filename may be "
             "specified with --emit-llvm-file=<path>; otherwise writes to "
             "<input-basename>.ll."),
    cl::value_desc("filename"), cl::init(""), cl::ValueOptional);

static cl::opt<bool>
    verifyMode("verify", cl::desc("Run in diagnostic verification mode."),
               cl::init(false));

static cl::opt<bool> noSimplify(
    "no-simplify",
    cl::desc("Disable passes to simplify the code after the bridge."),
    cl::init(false));

// The bridge does not inline calls between kernels, so there is nothing to
// disable here. The option is accepted so that `nvq++` can give every tool in
// the pipeline the same flag.
static cl::opt<bool> disableInlining(
    "disable-inlining",
    cl::desc("Accepted for compatibility with the other tools. The bridge "
             "does not inline calls between kernels."),
    cl::init(false));

static cl::opt<int> quantumOptLevel(
    "quantum-opt-level",
    cl::desc(
        "Mark all kernels in the translation unit with a "
        "`quake.optimization_level` attribute (0 to 3). This attribute "
        "overrides any optimization level option specified at compile time."),
    cl::init(-1));

static cl::opt<bool> astDump("ast-dump", cl::desc("Dump the ast."),
                             cl::init(false));

static cl::opt<bool> verboseClang("v",
                                  cl::desc("Add -v to clang tool arguments."),
                                  cl::init(false));

static cl::opt<bool> debugMode("g", cl::desc("Add -g to clang tool arguments."),
                               cl::init(false));

static cl::opt<std::string>
    resourceDir("resource-dir",
                cl::desc("Specify the clang resource directory"), cl::init(""));

static cl::list<std::string>
    macroDefines("D", cl::desc("Define preprocessor macro."));

static cl::list<std::string> includePath("I", cl::desc("Include file path."));

static cl::list<std::string>
    systemIncludePath("J", cl::desc("System include file path."));

static cl::list<std::string>
    extraClangArgs("Xcudaq", cl::desc("Extra options to pass to clang++"));

static cl::opt<std::string> stdCpp(
    "std",
    cl::desc("Specify the C++ standard (c++20, c++23). The default is c++20."),
    cl::init("c++20"));

// Dependency-file generation. nvq++ compiles __qpu__ kernels through this tool
// (cudaq-quake -> llc -> object merge) instead of a plain clang -c, so the
// GNU-style -MD/-MT/-MF flags CMake/Ninja rely on for header tracking never
// reach a clang driver. Rather than forward them (clang::tooling strips
// dependency-file flags via getClangStripDependencyFileAdjuster()), the driver
// translates them into these options, which are passed to ASTBridgeAction (via
// its constructor) to drive clang's DependencyFileGenerator off the same
// preprocessor pass this tool already runs. No extra object is produced.
static cl::opt<std::string> dependencyFile(
    "dependency-file",
    cl::desc("Write Makefile-syntax header dependencies to this file (the -MF "
             "target of the GNU-style dependency flags)."),
    cl::value_desc("filename"), cl::init(""));

static cl::list<std::string> dependencyTargets(
    "dependency-target",
    cl::desc("Target name(s) for the emitted dependency rule (the -MT value). "
             "May be given multiple times; defaults to the -o output."));

static cl::opt<bool> dependencySystemHeaders(
    "dependency-system-headers",
    cl::desc("Include system headers in the dependency file (-MD semantics). "
             "When false, system headers are omitted (-MMD semantics)."),
    cl::init(false));

inline bool isStdinInput(StringRef str) { return str == "-"; }

//===----------------------------------------------------------------------===//
// Helper classes.
//===----------------------------------------------------------------------===//

namespace {
/// Consumer that runs a pair of AST consumers at the same time.
class CudaQASTConsumer : public clang::ASTConsumer {
public:
  CudaQASTConsumer(std::unique_ptr<clang::ASTConsumer> &consumer0,
                   std::unique_ptr<clang::ASTConsumer> &consumer1) {
    assert(consumer0 && consumer1 && "AST Consumers must be instantiated");
    consumers.emplace_back(consumer1.release());
    consumers.emplace_back(consumer0.release());
  }

  virtual ~CudaQASTConsumer() {
    for (auto *p : consumers)
      delete p;
    consumers.clear();
  }

  // The following is boilerplate to override all the virtual functions that
  // appear in the union of the two AST consumers, namely clang::BackendConsumer
  // and nvqpp::MLIRASTConsumer.
  template <typename A, typename B>
  inline void applyConsumers(void (clang::ASTConsumer::*fun)(A), B &&arg) {
    for (auto *c : consumers)
      (c->*fun)(arg);
  }
  void HandleTranslationUnit(clang::ASTContext &ctxt) override {
    applyConsumers(&clang::ASTConsumer::HandleTranslationUnit, ctxt);
  }
  void HandleCXXStaticMemberVarInstantiation(clang::VarDecl *VD) override {
    applyConsumers(&clang::ASTConsumer::HandleCXXStaticMemberVarInstantiation,
                   std::move(VD));
  }
  void Initialize(clang::ASTContext &Ctx) override {
    applyConsumers(&clang::ASTConsumer::Initialize, Ctx);
  }
  bool HandleTopLevelDecl(clang::DeclGroupRef D) override {
    bool result = true;
    for (auto *c : consumers)
      result = result && c->HandleTopLevelDecl(D);
    return result;
  }
  void HandleInlineFunctionDefinition(clang::FunctionDecl *D) override {
    applyConsumers(&clang::ASTConsumer::HandleInlineFunctionDefinition,
                   std::move(D));
  }
  void HandleInterestingDecl(clang::DeclGroupRef D) override {
    applyConsumers(&clang::ASTConsumer::HandleInterestingDecl, std::move(D));
  }
  void HandleTagDeclDefinition(clang::TagDecl *D) override {
    applyConsumers(&clang::ASTConsumer::HandleTagDeclDefinition, std::move(D));
  }
  void HandleTagDeclRequiredDefinition(const clang::TagDecl *D) override {
    applyConsumers(&clang::ASTConsumer::HandleTagDeclRequiredDefinition,
                   std::move(D));
  }
  void CompleteTentativeDefinition(clang::VarDecl *D) override {
    applyConsumers(&clang::ASTConsumer::CompleteTentativeDefinition,
                   std::move(D));
  }
  void AssignInheritanceModel(clang::CXXRecordDecl *RD) override {
    applyConsumers(&clang::ASTConsumer::AssignInheritanceModel, std::move(RD));
  }
  void HandleVTable(clang::CXXRecordDecl *RD) override {
    applyConsumers(&clang::ASTConsumer::HandleVTable, std::move(RD));
  }

private:
  SmallVector<clang::ASTConsumer *, 2> consumers;
};

/// Action to create both the LLVM IR for the entire C++ compilation unit and to
/// translate the CUDA-Q kernels.
class CudaQAction : public clang::EmitLLVMAction {
public:
  using Base = clang::EmitLLVMAction;
  using MangledKernelNamesMap = cudaq::ASTBridgeAction::MangledKernelNamesMap;

  CudaQAction(mlir::OwningOpRef<mlir::ModuleOp> &module,
              MangledKernelNamesMap &kernelNames,
              const cudaq::ASTBridgeAction::DependencyFileOptions &depOpts)
      : mlirAction(module, kernelNames, depOpts) {}
  virtual ~CudaQAction() = default;

  std::unique_ptr<clang::ASTConsumer>
  CreateASTConsumer(clang::CompilerInstance &ci, StringRef inFile) override {
    // Force the classical LLVM IR to be written to the requested path. The
    // clang tooling invocation strips/ignores a "-o" passed through its args,
    // so set the frontend output file directly here before the base
    // EmitLLVMAction computes its output stream. When empty, the base derives
    // the name from the input file (<input-basename>.ll).
    if (!emitLLVMFile.empty())
      ci.getFrontendOpts().OutputFile = emitLLVMFile.getValue();
    auto llvmConsumer = this->Base::CreateASTConsumer(ci, inFile);
    auto mlirConsumer = mlirAction.CreateASTConsumer(ci, inFile);
    return std::make_unique<CudaQASTConsumer>(llvmConsumer, mlirConsumer);
  }

private:
  cudaq::ASTBridgeAction mlirAction;
};

} // namespace

template <typename ACTION>
bool runTool(mlir::OwningOpRef<mlir::ModuleOp> &module,
             CudaQAction::MangledKernelNamesMap &mangledKernelNameMap,
             StringRef cplusplusCode, std::vector<std::string> &clArgs,
             const std::string &inputFileName,
             const cudaq::ASTBridgeAction::DependencyFileOptions &depFileOpts) {
  assert(cplusplusCode.size() > 0);
  assert(clArgs.size() > 0);
  if (!clang::tooling::runToolOnCodeWithArgs(
          std::make_unique<ACTION>(module, mangledKernelNameMap, depFileOpts),
          cplusplusCode, clArgs, inputFileName, toolName)) {
    errs() << "error: could not translate ";
    if (inputFilename == "-")
      errs() << "input";
    else
      errs() << "file '" << inputFilename;
    errs() << '\n';
    return true; // failed
  }
  return false;
}

/// @brief Retrieve the path of this executable, borrowed from
/// the Clang Driver
std::string getExecutablePath(const char *argv0, bool canonicalPrefixes) {
  if (!canonicalPrefixes) {
    SmallString<128> executablePath(argv0);
    if (!llvm::sys::fs::exists(executablePath))
      if (llvm::ErrorOr<std::string> p =
              llvm::sys::findProgramByName(executablePath))
        executablePath = *p;
    return std::string(executablePath.str());
  }
  void *p = (void *)(intptr_t)getExecutablePath;
  return llvm::sys::fs::getMainExecutable(argv0, p);
}

//===----------------------------------------------------------------------===//
// Main entry point into the cudaq-quake tool.
//===----------------------------------------------------------------------===//

int main(int argc, char **argv) {
  // Set the bug report message to indicate users should file issues on
  // nvidia/cuda-quantum
  llvm::setBugReportMsg(cudaq::bugReportMsg);

  // We need the location of this cudaq-quake executable so that we can get the
  // install path
  std::string executablePath = getExecutablePath(argv[0], true);
  std::filesystem::path cudaqQuakePath{executablePath};
  auto installBinPath = cudaqQuakePath.parent_path();
  auto cudaqInstallPath = installBinPath.parent_path();

  // Resolve LLVM install path: try the build-time LLVM_ROOT first, then
  // the installer's lib/llvm/ subtree inside the CUDAQ prefix.
  std::filesystem::path llvmInstallPath{LLVM_ROOT};
  if (!std::filesystem::exists(llvmInstallPath))
    llvmInstallPath = cudaqInstallPath / "lib" / "llvm";

  std::filesystem::path resourceDirPath{resourceDir.getValue()};
#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)
  if (!std::filesystem::exists(resourceDirPath))
    resourceDirPath =
        llvmInstallPath / "lib" / "clang" / STR(LLVM_VERSION_MAJOR);
  if (!std::filesystem::exists(resourceDirPath)) {
    llvm::errs() << "Could not find a valid clang resource-dir.\n";
    return 1;
  }
#undef STR
#undef STR_HELPER

  // Process the command-line options, including reading in a file.
  [[maybe_unused]] llvm::InitLLVM unused(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, toolName);

  cudaq::ASTBridgeAction::DependencyFileOptions depFileOpts;
  if (!dependencyFile.empty()) {
    depFileOpts.outputFile = dependencyFile;
    depFileOpts.includeSystemHeaders = dependencySystemHeaders;
    if (dependencyTargets.empty())
      depFileOpts.targets.push_back(outputFilename);
    else
      depFileOpts.targets.assign(dependencyTargets.begin(),
                                 dependencyTargets.end());
    // The frontend runs through clang::tooling on an in-memory copy of the
    // source mapped to a virtual (bare) name, so the dependency generator would
    // record the main file under a non-existent relative path. Capture the real
    // path here so that entry can be rewritten (see ASTBridge.cpp).
    if (!isStdinInput(inputFilename)) {
      SmallString<256> mainReal;
      if (sys::fs::real_path(inputFilename, mainReal))
        mainReal.assign(inputFilename);
      depFileOpts.mainFileRealPath = std::string(mainReal);
    }
  }

  ErrorOr<std::unique_ptr<MemoryBuffer>> fileOrError =
      MemoryBuffer::getFileOrSTDIN(inputFilename);
  if (auto ec = fileOrError.getError()) {
    errs() << "Could not open file: " << ec.message() << '\n';
    return ec.value();
  }

  // Read the code into a memory buffer and setup MLIR.
  auto cplusplusCode = fileOrError.get()->getBuffer();
  mlir::DialectRegistry registry;
  cudaq::registerAllDialects(registry);
  mlir::MLIRContext context(registry);
  // TODO: Consider only loading the dialects we know we'll use.
  context.loadAllAvailableDialects();
  mlir::OpBuilder builder(&context);
  auto moduleOp = mlir::ModuleOp::create(builder.getUnknownLoc());
  mlir::OwningOpRef<mlir::ModuleOp> module(moduleOp);
  // Register trivial diagnostic handler so that notes, warnings, and
  // remark messages are not elided by default.
  context.getDiagEngine().registerHandler([&context](mlir::Diagnostic &diag) {
    const char *severity = "";
    switch (diag.getSeverity()) {
    case mlir::DiagnosticSeverity::Note:
      severity = "note";
      break;
    case mlir::DiagnosticSeverity::Warning:
      severity = "warning";
      break;
    case mlir::DiagnosticSeverity::Remark:
      severity = "remark";
      break;
    case mlir::DiagnosticSeverity::Error:
      severity = "error";
      break;
    }
    if (diag.getLocation() != mlir::Location(mlir::UnknownLoc::get(&context)))
      llvm::errs() << diag.getLocation() << ':';
    llvm::errs() << severity << ": " << diag.str() << '\n';
  });
  mlir::emitWarning(mlir::UnknownLoc::get(&context), apiChangeNotice);

  // Process arguments.
  std::vector<std::string> clArgs = {"-std=" + stdCpp, "-resource-dir",
                                     resourceDirPath.string()};
  if (verboseClang)
    clArgs.push_back("-v");

  if (debugMode)
    clArgs.push_back("-g");

  // Update the include path.
  for (auto &path : systemIncludePath) {
    clArgs.push_back("-isystem");
    clArgs.push_back(path);
  }

  // Configure C++ standard library headers. Try the CMake configure-time paths
  // first; if this binary has been relocated (e.g., via the installer), fall
  // back to the LLVM subtree resolved above (lib/llvm/include/...).
  std::filesystem::path resolvedLibcxxPath{std::string(CUDAQ_LIBCXX_PATH)};
  std::filesystem::path resolvedLibcxxTargetPath{
      std::string(CUDAQ_LIBCXX_TARGET_PATH)};
  const std::string sysrootPath = CUDAQ_SYSROOT_PATH;
  if (!resolvedLibcxxPath.empty() &&
      !std::filesystem::exists(resolvedLibcxxPath)) {
    resolvedLibcxxPath = llvmInstallPath / "include" / "c++" / "v1";
    resolvedLibcxxTargetPath =
        llvmInstallPath / "include" / LLVM_TARGET_TRIPLE / "c++" / "v1";
  }
  if (!resolvedLibcxxPath.empty() &&
      std::filesystem::exists(resolvedLibcxxPath)) {
    clArgs.push_back("-nostdinc++");
    if (std::filesystem::exists(resolvedLibcxxTargetPath)) {
      clArgs.push_back("-isystem");
      clArgs.push_back(resolvedLibcxxTargetPath.string());
    }
    clArgs.push_back("-isystem");
    clArgs.push_back(resolvedLibcxxPath.string());
    if (!sysrootPath.empty()) {
      clArgs.push_back("-isysroot");
      clArgs.push_back(sysrootPath);
    }
  } else if (!sysrootPath.empty()) {
    clArgs.push_back("-isysroot");
    clArgs.push_back(sysrootPath);
  }

  // If the cudaq.h does not exist in the installation directory, fallback onto
  // the source install.
  std::filesystem::path cudaqIncludeDir = cudaqInstallPath / "include";
  auto cudaqHeader = cudaqIncludeDir / "cudaq.h";
  bool useFallbackIncludes = false;
  if (!std::filesystem::exists(cudaqHeader)) {
    // need to fall back to the build environment.
    cudaqIncludeDir = std::string(FALLBACK_CUDAQ_INCLUDE_DIR);
    useFallbackIncludes = true;
  }
  // One final check here, do we have this header, if not we cannot proceed.
  if (!std::filesystem::exists(cudaqIncludeDir / "cudaq.h")) {
    llvm::errs() << "Invalid CUDA-Q install configuration, cannot find "
                    "CUDA-Q include directory.\n";
    return 1;
  }

  // Attach the relative path of the file, if any. The directory the file
  // resides in has highest priority.
  std::string relativePath = sys::path::parent_path(inputFilename).str();
  if (!relativePath.empty())
    clArgs.push_back("-I" + relativePath);

  for (auto &path : includePath)
    clArgs.push_back("-I" + path);

  // Add the default path to the cudaq headers.
  clArgs.push_back("-I" + cudaqIncludeDir.string());

  // Add the new runtime include path if needed
  if (useFallbackIncludes) {
    clArgs.push_back("-I" + std::string(FALLBACK_REFACTORED_CUDAQ_INCLUDE_DIR));
    clArgs.push_back("-I" +
                     std::string(FALLBACK_CUDAQ_INTERNAL_COMPILER_INCLUDE_DIR));
    clArgs.push_back("-I" + std::string(FALLBACK_CUDAQ_SUPPORT_DIR));
    clArgs.push_back("-I" + std::string(FALLBACK_JSON_INCLUDE_DIR));
  }
  // Add preprocessor macro definitions, if any.
  for (auto &def : macroDefines)
    clArgs.push_back("-D" + def);

  // Pass verify mode if requested.
  if (verifyMode) {
    clArgs.push_back("-Xclang");
    clArgs.push_back("-verify");
  }
  // Pass -ast-dump if requested.
  if (astDump) {
    clArgs.push_back("-Xclang");
    clArgs.push_back("-ast-dump");
  }

  for (auto &xtra : extraClangArgs)
    clArgs.push_back(xtra);

  // Allow a user to specify extra args for clang via an environment variable.
  if (auto extraArgs = std::getenv("CUDAQ_CLANG_EXTRA_ARGS")) {
    std::stringstream ss;
    ss << extraArgs;
    std::string part;
    std::vector<std::string> localArgs;
    while (std::getline(ss, part, ' '))
      clArgs.push_back(part);
  }

  if (quantumOptLevel < -1 || quantumOptLevel > 3) {
    llvm::errs() << "Invalid --quantum-opt-level " << quantumOptLevel
                 << "; expected an integer between 0 and 3.\n";
    return 1;
  }

  // Set the mangled kernel names map.
  CudaQAction::MangledKernelNamesMap mangledKernelNameMap;

  const bool emitLLVM = emitLLVMFile.getNumOccurrences() > 0;

  std::string inputFile = isStdinInput(inputFilename)
                              ? std::string("input.cc")
                              : sys::path::filename(inputFilename).str();
  if (auto rc = emitLLVM ? runTool<CudaQAction>(module, mangledKernelNameMap,
                                                cplusplusCode, clArgs,
                                                inputFile, depFileOpts)
                         : runTool<cudaq::ASTBridgeAction>(
                               module, mangledKernelNameMap, cplusplusCode,
                               clArgs, inputFile, depFileOpts))
    return rc;

  // Success! Dump the IR and exit.
  std::error_code ec;
  ToolOutputFile out(outputFilename, ec, sys::fs::OF_None);
  if (ec) {
    errs() << "Failed to open output file '" << outputFilename << "'\n";
    return ec.value();
  }
  if (!moduleOp.getBody()->empty()) {
    if (quantumOptLevel >= 0)
      for (auto func : moduleOp.getOps<mlir::func::FuncOp>())
        if (!cudaq::runtime::getOptimizationLevel(func))
          cudaq::runtime::setOptimizationLevel(
              func, static_cast<unsigned>(quantumOptLevel));
    if (!mangledKernelNameMap.empty()) {
      SmallVector<mlir::NamedAttribute> names;
      for (auto [key, value] : mangledKernelNameMap)
        names.emplace_back(mlir::StringAttr::get(&context, key),
                           mlir::StringAttr::get(&context, value));
      auto mapAttr = mlir::DictionaryAttr::get(&context, names);
      moduleOp->setAttr(cudaq::runtime::mangledNameMap, mapAttr);
    }

    // Running the verifier to make it easier to track down errors.
    // The canonicalizer and symbol DCE passes cleanup unused artifacts
    // generated by the bridge.
    mlir::PassManager pm(&context);
    pm.addPass(std::make_unique<cudaq::VerifierPass>());
    if (!noSimplify) {
      pm.addPass(mlir::createCanonicalizerPass());
      pm.addPass(mlir::createSymbolDCEPass());
    }
    if (failed(pm.run(moduleOp))) {
      moduleOp->dump();
      llvm::errs() << "Passes failed!\n";
    } else {
      mlir::OpPrintingFlags opf;
      opf.enableDebugInfo(/*enable=*/true,
                          /*pretty=*/false);
      moduleOp.print(out.os(), opf);
      out.os() << '\n';
      out.keep();
    }
  }

  return 0;
}
