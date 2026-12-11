
/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/
#pragma once

#include "common/KernelArgs.h"
#include "cudaq/Support/Tuple.h"
#include "cudaq/algorithms/policies.h"
#include <any>
#include <concepts>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

namespace cudaq {

class QPU;
class CompiledModule;

namespace detail {

template <launch_policy Policy>
using launch_fn_type = Policy::result_type (*)(std::any &impl,
                                               const Policy &policy,
                                               const CompiledModule &module,
                                               KernelArgs args);

/// A table of launch function pointers, one per policy in @c Policies.
///
/// Given the canonical policy tuple, this holds a heterogeneous tuple of
/// @c launch_fn_type<Policy> and exposes a type-keyed @c get accessor.
template <typename Policies>
class DispatchTable;

template <launch_policy... Ps>
class DispatchTable<std::tuple<Ps...>> {
public:
  DispatchTable() = default;

  /// Build the table by invoking @p factory once per policy. @p factory must be
  /// a callable with an explicit template parameter:
  /// ```
  /// auto table = DispatchTable::create([]<typename Policy> {
  ///   ... something that returns a launch_fn_type<Policy>
  /// });
  /// ```
  template <typename Factory>
  static DispatchTable create(Factory factory) {
    return DispatchTable{table_type{factory.template operator()<Ps>()...}};
  }

  /// Retrieve the launch function pointer registered for @p Policy.
  template <launch_policy Policy>
  launch_fn_type<Policy> get() const {
    return std::get<find_pos_v<Policy, std::tuple<Ps...>>>(fns);
  }

  /// Register the launch function pointer for @p Policy.
  template <launch_policy Policy>
  void set(launch_fn_type<Policy> fn) {
    std::get<find_pos_v<Policy, std::tuple<Ps...>>>(fns) = fn;
  }

private:
  using table_type = std::tuple<launch_fn_type<Ps>...>;

  explicit DispatchTable(table_type fns) : fns(std::move(fns)) {}

  table_type fns{};
};

} // namespace detail

struct RuntimeEndpoint {
  /// Launch function pointers for all supported policies, keyed by policy type.
  detail::DispatchTable<all_policies> dispatch;

  /// Whether the RuntimeEndpoint is a QPU simulator.
  bool isSimulator = true;
  /// Whether the RuntimeEndpoint executes on a remote machine.
  bool isRemote = false;
  /// Whether the RuntimeEndpoint executes an emulation of a remote QPU.
  bool isEmulated = false;
  /// Whether the RuntimeEndpoint consumes JIT-compiled artifacts.
  bool supportsJit = true;

  /// Store any RuntimeEndpoint state here. Passed by mutable reference to each
  /// launch invocation.
  std::any impl;

  /// Whether a single `run` launch executes every requested shot. When false,
  /// `run` launches the kernel once per shot, unless the endpoint is remote or
  /// emulated. This only selects how `run` is dispatched; it does not change
  /// how kernels are compiled.
  ///
  /// This field comes after `impl` so that existing positional initializers of
  /// this aggregate stay valid.
  bool runsAllShots = false;

  template <launch_policy Policy>
  typename Policy::result_type launchKernel(const Policy &policy,
                                            const CompiledModule &module,
                                            KernelArgs args) {
    auto fn = dispatch.get<Policy>();
    if (!fn) {
      throw std::runtime_error(std::string("Unsupported policy: '") +
                               get_policy_name(policy) + "'");
    }
    return fn(impl, policy, module, args);
  }

  /// Get the QPU wrapped by this RuntimeEndpoint (if any).
  ///
  /// Returns nullptr if the RuntimeEndpoint does not wrap a QPU.
  template <std::derived_from<QPU> T = QPU>
  T *getQPU() {
    auto ptr = std::any_cast<std::shared_ptr<QPU>>(&impl);
    if (!ptr)
      return nullptr;
    auto *qpu = ptr->get();
    if constexpr (std::is_same_v<T, QPU>) {
      return qpu;
    } else {
      return dynamic_cast<T *>(qpu);
    }
  }

  template <std::derived_from<QPU> T = QPU>
  const T *getQPU() const {
    const auto ptr = std::any_cast<std::shared_ptr<QPU>>(&impl);
    if (!ptr)
      return nullptr;
    const auto *qpu = ptr->get();
    if constexpr (std::is_same_v<T, QPU>) {
      return qpu;
    } else {
      return dynamic_cast<T *>(qpu);
    }
  }

  /// Create a RuntimeEndpoint from a QPU instance. Takes ownership of the QPU.
  static RuntimeEndpoint fromQPU(std::unique_ptr<QPU> qpu);
};

} // namespace cudaq
