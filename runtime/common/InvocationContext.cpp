/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "InvocationContext.h"
#include "cudaq/runtime/logger/logger.h"
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace {
// Lifecycle of kernel launch:
// 1. Idle: no kernel has been launched;
// 2. Pending: a kernel is ready for execution by the runtime;
// 3. claimed: a kernel being executed in the runtime.

struct Idle {};
struct Pending {
  /// Context to hand over from caller to callee (runtime)
  cudaq::InvocationContext context;
};
struct Claimed {};

/// The current state of kernel execution. Carries the invocation context during
/// the hand-over of kernel execution from an algorithm to the runtime.
thread_local std::variant<Idle, Pending, Claimed> handover;
} // namespace

//======= push/pop ==========

[[nodiscard]] cudaq::detail::LiveInvocationContext
cudaq::pushInvocationContext(InvocationContext ctx) {
  return detail::LiveInvocationContext(std::move(ctx));
}

std::optional<cudaq::InvocationContext> cudaq::popInvocationContext() noexcept {
  auto *pending = std::get_if<Pending>(&handover);
  if (!pending)
    return std::nullopt;
  std::optional<InvocationContext> claimed(std::move(pending->context));
  handover = Claimed{};
  return claimed;
}

bool cudaq::isInvocationContextClaimed() noexcept {
  return std::holds_alternative<Claimed>(handover);
}

//======= LiveInvocationContext ==========

cudaq::detail::LiveInvocationContext::LiveInvocationContext(
    InvocationContext ctx) {
  if (!std::holds_alternative<Idle>(handover))
    throw std::runtime_error(
        "Nested kernel launch: an algorithm cannot be called while another "
        "algorithm is launching its kernel on the same thread.");
  handover = Pending{std::move(ctx)};
}

cudaq::detail::LiveInvocationContext::~LiveInvocationContext() {
  // An exception already explains why there was no kernel launch.
  if (std::holds_alternative<Pending>(handover) &&
      std::uncaught_exceptions() == 0)
    CUDAQ_WARN("Unclaimed context: no kernel was launched by the algorithm");
  handover = Idle{};
}
