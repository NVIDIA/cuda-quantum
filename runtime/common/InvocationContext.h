/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/CompileOptions.h"
#include "common/CompiledModule.h"
#include "common/KernelArgs.h"
#include "cudaq/Target/CompileTarget.h"
#include "cudaq/algorithms/policies.h"
#include <cstddef>
#include <optional>

namespace cudaq {

struct RuntimeEndpoint;

/// The options that the runtime needs to launch a compiled kernel.
struct LaunchOptions {
  /// The QPU to launch on.
  std::size_t qpuId = 0;

  /// The policy to launch under, or no policy for a direct kernel launch.
  std::optional<AnyPolicy> policy{};

  /// The result produced by the policy launch. Points to the result type
  /// associated with `policy`.
  void *result = nullptr;
};

/// The data that an algorithm hands to the kernel it launches.
///
/// This is passed from caller to callee through a dedicated global slot (see
/// `pushInvocationContext` and `popInvocationContext` below).
struct InvocationContext {
  /// The target to compile the kernel for.
  CompileTarget target;

  /// The options to compile the kernel with, resolved from the launch policy
  /// and the runtime endpoint.
  CompileOptions compileOptions;

  /// The options to launch the compiled kernel with.
  LaunchOptions launchOptions;

  /// The runtime endpoint to launch on. Never null. It is owned by the
  /// platform and outlives the kernel launch.
  RuntimeEndpoint *endpoint;
};

namespace detail {

/// A RAII handle on the pending invocation context.
///
/// The invocation context is set on construction and cleared again on
/// destruction, with a warning if it was not claimed by then.
class [[nodiscard]] LiveInvocationContext {
public:
  explicit LiveInvocationContext(InvocationContext ctx);
  ~LiveInvocationContext();

  LiveInvocationContext(const LiveInvocationContext &) = delete;
  LiveInvocationContext &operator=(const LiveInvocationContext &) = delete;
};
} // namespace detail

/// Hand \p ctx over to the next kernel launch on this thread.
///
/// The kernel launch claims it with `cudaq::popInvocationContext`.
///
/// Returns a RAII object that must live until the algorithm's launch is over.
/// It clears the context if it was not claimed by then.
///
/// Launches can never be nested: any invocation context can only be claimed
/// once and there can never be two `LiveInvocationContext`s instances alive
/// simultaneously on one thread. Throws otherwise.
[[nodiscard]] detail::LiveInvocationContext
pushInvocationContext(InvocationContext ctx);

/// Claim the pending invocation context, if any.
///
/// This is non-`nullopt` if and only if the algorithm calling the kernel
/// pushed a context before the kernel launch. Use
/// `cudaq::claimInvocationContext` to fall back to the platform's default.
[[nodiscard]] std::optional<InvocationContext> popInvocationContext() noexcept;

/// Whether the current invocation context was already claimed.
[[nodiscard]] bool isInvocationContextClaimed() noexcept;

} // namespace cudaq
