/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file handler_registry.h
/// @brief The handlers a test server serves.  Each handler file registers its
///        function-table entry here from a static initializer, and the server
///        serves every entry registered.
///
/// A test picks its handlers by the implementations it compiles into its own
/// server (`cudaq_realtime_add_test_server(... HOST_HANDLERS ...)` or
/// `DEVICE_HANDLERS`).  Those files must be sources of the executable:
/// nothing references a registrar, so the linker would leave one in an
/// archive out of the binary.  An executable that does not read the registry,
/// such as a validation app calling a handler's setup function, carries its
/// entries unused.
///
/// One handler may have a file per path, `<name>_host.cpp` and
/// `<name>_device.cu` in this directory, and a validation app compiles both,
/// so entries are keyed by function id and dispatch mode.  The function id is
/// always `fnv1a_hash(name)`, filled in by the registrar, so a name and its id
/// cannot disagree.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

/// Completes a `DEVICE_CALL` entry for `dispatcher`: sets
/// `entry.handler.device_fn_ptr`, whose value depends on where the dispatch
/// kernel runs (this binary's own module for the 3-kernel ring, the run-time
/// linked module for unified).
using ResolveHandler = cudaq_status_t (*)(cudaq_function_entry_t &entry,
                                          cudaq_dispatcher_t *dispatcher,
                                          cudaq_kernel_type_t kernel_type);

struct HandlerRegistration {
  std::string name;
  /// Complete for `HOST_CALL`; `DEVICE_CALL` leaves the handler to `resolve`.
  cudaq_function_entry_t entry;
  ResolveHandler resolve = nullptr;
};

/// (function id, dispatch mode)
using HandlerKey = std::pair<std::uint32_t, std::uint8_t>;

struct HandlerRegistry {
  std::map<HandlerKey, HandlerRegistration> handlers;
  /// Registration problems, recorded rather than thrown from a static
  /// initializer; the server refuses to start while there are any.
  std::vector<std::string> errors;
};

/// The registry of this binary.  A function-local static, so registrars in
/// any translation unit can use it during static initialization.
inline HandlerRegistry &handler_registry() {
  static HandlerRegistry registry;
  return registry;
}

/// Registers `entry` as handler `name`, at static-initialization time:
///
///     `const HandlerRegistrar registrar{"rpc_increment", entry};`
struct HandlerRegistrar {
  HandlerRegistrar(const char *name, cudaq_function_entry_t entry,
                   ResolveHandler resolve = nullptr) {
    HandlerRegistry &registry = handler_registry();
    entry.function_id = fnv1a_hash(name);
    for (const auto &[key, other] : registry.handlers)
      if (key.first == entry.function_id && other.name != name)
        registry.errors.push_back("handlers '" + other.name + "' and '" + name +
                                  "' hash to the same function id");
    const HandlerKey key{entry.function_id, entry.dispatch_mode};
    if (!registry.handlers
             .emplace(key, HandlerRegistration{name, entry, resolve})
             .second)
      registry.errors.push_back("handler '" + std::string(name) +
                                "' is registered twice for dispatch mode " +
                                std::to_string(entry.dispatch_mode));
  }
};

} // namespace cudaq::realtime::testing
