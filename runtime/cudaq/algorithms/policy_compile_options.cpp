/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/ExecutionContext.h"
#include "cudaq/algorithms/policies.h"

// These are all "hidden friends", meaning that they are not declared anywhere
// outside of friend declarations within policy structs. This means they can
// only be discovered through ADL, using `cudaq::get_compile_options`.

namespace cudaq {

CompileOptions get_compile_options_impl(const other_policies &) {
  CompileOptions opts;
  // No codegen required: Tracing, state extraction and direct invocation do not
  // submit programs to remote backends.
  opts.emitTargetCode = false;
  // A kernel launched this way declares no output, and the state it leaves
  // behind (`get_state`, `draw`, `unitary`) is not logged. Dead quantum
  // elimination would see its qubits as dead and erase them.
  // TODO: Have such launches log the qubits they want, as `sample` does, and
  // drop this exemption.
  opts.keepUnusedQubits = true;
  return opts;
}

CompileOptions get_compile_options_impl(const sample_policy &policy) {
  CompileOptions opts;
  opts.storeReorderIdx = true;
  // `sample` does not support conditionals on measurement results.
  opts.failOnConditionalsOnMeasureResults = true;
  opts.addSampleMeasurements = true;
  return opts;
}

CompileOptions get_compile_options_impl(const observe_policy &policy) {
  CompileOptions opts;
  opts.measureObservable = policy.spin;
  return opts;
}

CompileOptions get_compile_options_impl(const dem_policy &policy) {
  CompileOptions opts;
  opts.emitJit = true;
  opts.emitTargetCode = false;
  opts.skipTargetLoweringPipeline = true;
  return opts;
}

CompileOptions get_compile_options_impl(const estimate_policy &policy) {
  CompileOptions opts;
  opts.emitResourceCounts = true;
  opts.emitJit = true;
  opts.emitTargetCode = false;
  // A kernel that logs no output would otherwise lose its unlogged qubits to
  // dead quantum elimination. The gate optimizations still run.
  // TODO: Drop this exemption once estimates follow the explicit-output rule.
  opts.keepUnusedQubits = true;
  return opts;
}

} // namespace cudaq
