/*******************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "ExecutionContext.h"
#include "DeviceCodeRegistry.h"
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
/// @brief Thread-local storage for the current execution context.
thread_local cudaq::ExecutionContext *currentExecutionContext = nullptr;
} // namespace

namespace cudaq {

ExecutionContext *getExecutionContext() { return currentExecutionContext; }

bool isInTracerMode() {
  return currentExecutionContext && currentExecutionContext->name == "tracer";
}

bool isInBatchMode() {
  return currentExecutionContext &&
         currentExecutionContext->totalIterations != 0;
}

bool isLastBatch() {
  return currentExecutionContext &&
         currentExecutionContext->totalIterations > 0 &&
         currentExecutionContext->batchIteration ==
             currentExecutionContext->totalIterations - 1;
}

std::size_t getCurrentQpuId() {
  return currentExecutionContext ? currentExecutionContext->qpuId : 0;
}

tracer_result detail::takeTracerResult() {
  if (!currentExecutionContext)
    throw std::runtime_error(
        "Cannot collect the kernel trace without an execution context.");
  bool hasConditionals =
      currentExecutionContext->hasConditionalsOnMeasureResults;
  const auto &kernelName = currentExecutionContext->kernelName;
  if (!kernelName.empty())
    hasConditionals |= kernelHasConditionalFeedback(kernelName);
  return {std::move(currentExecutionContext->kernelTrace), hasConditionals};
}

void detail::setExecutionContext(ExecutionContext *ctx) {
  currentExecutionContext = ctx;
}

void detail::resetExecutionContext() { currentExecutionContext = nullptr; }

void rethrowDeferredKernelException() {
  if (auto *ctx = getExecutionContext(); ctx && ctx->deferredKernelException) {
    auto deferred = ctx->deferredKernelException;
    ctx->deferredKernelException = nullptr;
    std::rethrow_exception(deferred);
  }
}
} // namespace cudaq
