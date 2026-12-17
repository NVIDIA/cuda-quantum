/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file host_handlers.h
/// @brief The `HOST_CALL` handlers the test server serves on the host path
///        (`--path=host`), one function-table entry each.
///
/// Serving another handler takes a function that fills its entry and one line
/// in `kHostHandlers`.  The device path (`--path=device`) serves the increment
/// handler alone.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"

// Provided by init_rpc_increment_function_table_host.cpp.
extern "C" void
setup_rpc_increment_function_table_host(cudaq_function_entry_t *h_entries);

/// Fills one function-table entry.
using HostEntrySetup = void (*)(cudaq_function_entry_t *entry);

inline constexpr HostEntrySetup kHostHandlers[] = {
    &setup_rpc_increment_function_table_host,
};
