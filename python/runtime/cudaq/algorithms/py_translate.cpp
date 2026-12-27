/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "py_translate.h"
#include "common/Timing.h"
#include "cudaq_internal/compiler/TracePassInstrumentation.h"
#include "runtime/cudaq/platform/py_alt_launch_kernel.h"
#include "utils/OpaqueArguments.h"
#include "cudaq/Optimizer/CodeGen/OpenQASMEmitter.h"
#include "cudaq/Optimizer/CodeGen/Passes.h"
#include "cudaq/algorithms/policies.h"
#include "cudaq/platform/default/python/QPU.h"
#include "cudaq/runtime/logger/logger.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

using namespace mlir;

/// @brief Run `cudaq::translate` on the provided kernel.
static std::string translate_impl(const std::string &shortName,
                                  MlirModule module, const std::string &format,
                                  nanobind::args runtimeArguments) {
  // Marker span identifying every nested pass / scoped trace as part of the
  // JIT-time pipeline triggered by cudaq.translate. The primary JIT marker
  // for kernel-call / sample / observe / estimate_resources lives in
  // cudaq::marshal_and_launch_module; cudaq.translate has its own JIT
  // pipeline that does not pass through that function, so it gets its own
  // marker here. Paired with cudaq.pipeline.aot emitted in compile_to_mlir.
  cudaq::ScopedTrace pipelineJitMarker(cudaq::TraceContext(__builtin_FUNCTION(),
                                                           __builtin_FILE(),
                                                           __builtin_LINE()),
                                       "cudaq.pipeline.jit");
  StringRef format_ = format;
  auto formatPair = format_.split(':');
  auto mod = unwrap(module);
  if (!mod->hasAttr(cudaq::runtime::pythonUniqueAttrName))
    throw std::runtime_error("Module is malformed for python. Requires unique "
                             "entry point attribute.");
  auto shortNameAttr = cast<mlir::StringAttr>(
      mod->getAttr(cudaq::runtime::pythonUniqueAttrName));
  std::string shortName_ = shortNameAttr.getValue().str();
  assert(shortName == shortName_ && "kernel names must match");
  std::string longName = cudaq::runtime::cudaqGenPrefixName + shortName;
  auto fn = mod.lookupSymbol<func::FuncOp>(longName);
  if (!fn)
    throw std::runtime_error(
        "Module is malformed for python. Unique entry point cannot be found.");
  // Translation compiles with `fullySpecialize` set, so it always substitutes
  // the argument values.
  auto opaques = cudaq::marshal_arguments_for_module_launch(
      mod, runtimeArguments, fn, /*specializeArguments=*/true);

  auto options = cudaq::get_compile_options(cudaq::other_policies{},
                                            cudaq::get_random_seed());
  return StringSwitch<std::function<std::string()>>(formatPair.first)
      .Cases({"qir", "qir-full", "qir-adaptive", "qir-base"},
             [&]() {
               // When there are arguments, the compiler expects the arguments
               // of a launch, which end with the storage for the result. A
               // kernel that returns a value is rejected as having the wrong
               // arity without it. When there are no arguments (none were
               // given, or none are used, as with a synthesized kernel), the
               // compiler has no arity to check, and adding the result storage
               // alone would make it expect the unused formal arguments.
               if (!opaques.empty())
                 cudaq::append_result_to_arguments(mod, fn, opaques);
               return cudaq::detail::lower_to_qir_llvm(shortName, mod, opaques,
                                                       format, options);
             })
      .Case("openqasm2",
            [&]() {
              // For translate to openqasm2, the user is required to (1)
              // synthesize the arguments \e before calling translate and (2)
              // provide no arguments in the translate call itself. Check the
              // latter condition now.
              if (!opaques.empty())
                throw std::runtime_error("Translation to OpenQASM 2.0 requires "
                                         "kernel to have 0 arguments.");
              return cudaq::detail::lower_to_openqasm(shortName, mod, opaques);
            })
      .Default([&]() {
        throw std::runtime_error("Invalid format to translate to: " + format);
        return "Failed to translate to " + format;
      })();
}

/// @brief Bind the translate cudaq function
void cudaq::bindPyTranslate(nanobind::module_ &mod) {
  mod.def("translate_impl", translate_impl,
          "See python documentation for translate.");
}
