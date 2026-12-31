/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file bridge_interface_api.cpp
/// @brief API implementation for transport layer bridge interface.
///
/// This file provides the implementation of the API functions declared in
/// bridge_interface.h.  It manages the loading of transport provider shared
/// libraries, retrieval of their interface structs, and dispatch of API calls
/// to the appropriate provider implementation based on the bridge handle.

#include "cudaq/realtime/daemon/bridge/bridge_interface.h"
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

// Defined in dispatcher/cudaq_realtime_api.cpp: forget the dispatcher `bridge`
// drives, once the bridge is destroyed.
namespace cudaq::realtime::detail {
void detach_bridge(cudaq_realtime_bridge_handle_t bridge);
}

namespace {
// Loaded provider libraries, keyed by the library name/path string the
// caller passed.  Keying by string (rather than by an enum slot) lets any
// number of distinct provider libraries coexist in one process.  Two
// spellings that resolve to the same library (e.g. a soname and its
// absolute path) simply cache two entries pointing at the same
// dlopen-refcounted library -- harmless.
std::unordered_map<std::string, cudaq_realtime_bridge_interface_t *>
    provider_interface_map;

std::unordered_map<cudaq_realtime_bridge_handle_t,
                   cudaq_realtime_bridge_interface_t *>
    bridge_handle_interface_map;

// Mutex to protect access to global maps (provider_interface_map and
// bridge_handle_interface_map) for thread safety.
std::shared_mutex bridge_interface_mutex;

/// @brief Library name the CUDAQ_PROVIDER_GPU_ROCE convenience enum resolves
/// to.  The library must be present at the load path (e.g., LD_LIBRARY_PATH).
const char *GpuRoce_Bridge_Lib = "libcudaq-realtime-bridge-gpu-roce.so";
} // namespace

cudaq_status_t cudaq_bridge_create_from_library(
    cudaq_realtime_bridge_handle_t *out_bridge_handle, const char *library,
    int argc, char **argv) {
  if (!out_bridge_handle || !library || !*library)
    return CUDAQ_ERR_INVALID_ARG;
  const std::string lib_name = library;

  // For create, hold an unique lock.
  std::unique_lock<std::shared_mutex> lock(bridge_interface_mutex);

  const auto it = provider_interface_map.find(lib_name);
  if (it != provider_interface_map.end()) {
    // Provider already loaded (e.g. a second bridge instance on the same
    // transport -- multiple independent rings per process).  The new handle
    // must be published in bridge_handle_interface_map exactly like the
    // first-load path, or every subsequent cudaq_bridge_* call on it fails
    // with an invalid-handle error.
    auto *bridge_interface = it->second;
    const auto status = bridge_interface->create(out_bridge_handle, argc, argv);
    if (status == CUDAQ_OK)
      bridge_handle_interface_map[*out_bridge_handle] = bridge_interface;
    return status;
  }

  dlerror(); // reset errors

  void *lib_handle = dlopen(lib_name.c_str(), RTLD_NOW);

  if (!lib_handle) {
    std::cerr << "ERROR: Failed to load bridge library '" << lib_name
              << "': " << dlerror() << std::endl;
    return CUDAQ_ERR_INTERNAL;
  }
  using GetInterfaceFunction = cudaq_realtime_bridge_interface_t *(*)();
  GetInterfaceFunction fcn = (GetInterfaceFunction)(intptr_t)dlsym(
      lib_handle, "cudaq_realtime_get_bridge_interface");
  if (!fcn) {
    std::cerr << "ERROR: Failed to resolve interface getter from '" << lib_name
              << "': " << dlerror() << std::endl;
    dlclose(lib_handle);
    return CUDAQ_ERR_INTERNAL;
  }

  cudaq_realtime_bridge_interface_t *bridge_interface = fcn();

  if (!bridge_interface) {
    std::cerr << "ERROR: Bridge interface getter returned null from '"
              << lib_name << "'" << std::endl;
    dlclose(lib_handle);
    return CUDAQ_ERR_INTERNAL;
  }

  // Reject a version mismatch BEFORE caching the interface.  The whole struct
  // is read from every provider, so a provider built against a different
  // header may be a different shape; continuing past this point would read
  // fields it never defined.
  if (bridge_interface->version != CUDAQ_REALTIME_BRIDGE_INTERFACE_VERSION) {
    std::cerr << "ERROR: Bridge interface version mismatch for '" << lib_name
              << "': this library was built against version "
              << CUDAQ_REALTIME_BRIDGE_INTERFACE_VERSION
              << ", provider reports " << bridge_interface->version
              << ".  Rebuild the provider against the matching CUDA-Q "
                 "realtime headers."
              << std::endl;
    dlclose(lib_handle);
    return CUDAQ_ERR_INTERNAL;
  }
  provider_interface_map[lib_name] = bridge_interface;
  // Run the create callback to allow the bridge to perform any initial setup
  const auto status = bridge_interface->create(out_bridge_handle, argc, argv);
  if (status == CUDAQ_OK) {
    bridge_handle_interface_map[*out_bridge_handle] = bridge_interface;
  }
  return status;
}

cudaq_status_t
cudaq_bridge_create(cudaq_realtime_bridge_handle_t *out_bridge_handle,
                    cudaq_realtime_transport_provider_t provider, int argc,
                    char **argv) {
  // Convenience wrapper: resolve the enum to a library name and defer to the
  // string-keyed path.
  if (provider == CUDAQ_PROVIDER_GPU_ROCE)
    return cudaq_bridge_create_from_library(out_bridge_handle,
                                            GpuRoce_Bridge_Lib, argc, argv);
  if (provider != CUDAQ_PROVIDER_EXTERNAL)
    return CUDAQ_ERR_INVALID_ARG;
  const char *bridgeLibPath = std::getenv("CUDAQ_REALTIME_BRIDGE_LIB");
  if (!bridgeLibPath) {
    std::cerr << "ERROR: CUDAQ_REALTIME_BRIDGE_LIB environment variable "
                 "not set for EXTERNAL provider"
              << std::endl;
    return CUDAQ_ERR_INVALID_ARG;
  }
  return cudaq_bridge_create_from_library(out_bridge_handle, bridgeLibPath,
                                          argc, argv);
}

cudaq_status_t cudaq_bridge_destroy(cudaq_realtime_bridge_handle_t bridge) {
  // For destroy, hold an unique lock.
  std::unique_lock<std::shared_mutex> lock(bridge_interface_mutex);

  const auto it = bridge_handle_interface_map.find(bridge);
  if (it == bridge_handle_interface_map.end()) {
    std::cerr << "ERROR: Invalid bridge handle in destroy" << std::endl;
    return CUDAQ_ERR_INVALID_ARG;
  }
  auto *bridge_interface = it->second;
  const auto status = bridge_interface->destroy(bridge);
  if (status == CUDAQ_OK) {
    bridge_handle_interface_map.erase(it);
    cudaq::realtime::detail::detach_bridge(bridge);
  }
  return status;
}

// Retrieve the transport context information for the given bridge.
namespace {
// Resolve the interface for `bridge` under a shared lock, but return it so
// the provider callback can be invoked AFTER the lock is dropped.  Provider
// callbacks may block indefinitely (e.g. a rendezvous connect waiting in
// accept() for the peer); holding the map lock across them would deadlock
// every other bridge call in the process, including the destroy that could
// cancel the stuck bridge.  Interface structs are statically allocated in
// provider libraries that are never unloaded, so the pointer stays valid
// after the lock is released.
cudaq_realtime_bridge_interface_t *
find_interface(cudaq_realtime_bridge_handle_t bridge, const char *what) {
  std::shared_lock<std::shared_mutex> lock(bridge_interface_mutex);
  const auto it = bridge_handle_interface_map.find(bridge);
  if (it == bridge_handle_interface_map.end()) {
    std::cerr << "ERROR: Invalid bridge handle in " << what << std::endl;
    return nullptr;
  }
  return it->second;
}
} // namespace

// Deprecated shim.  The ring shape is the new entry's business; UNIFIED still
// reaches a provider that implements the old entry (a launch override), and
// is refused for every other provider.  Both wrappers call the provider's
// entries directly, never each other.
cudaq_status_t cudaq_bridge_get_transport_context(
    cudaq_realtime_bridge_handle_t bridge,
    cudaq_realtime_transport_context_t context_type, void *out_context) {
  auto *bridge_interface = find_interface(bridge, "get_transport_context");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (!out_context)
    return CUDAQ_ERR_INVALID_ARG;
  if (context_type == RING_BUFFER) {
    auto *ring = static_cast<cudaq_ringbuffer_t *>(out_context);
    if (bridge_interface->get_ring_buffer)
      return bridge_interface->get_ring_buffer(bridge, ring);
    if (bridge_interface->get_transport_context)
      return bridge_interface->get_transport_context(bridge, RING_BUFFER, ring);
    return CUDAQ_ERR_UNSUPPORTED;
  }
  if (context_type != UNIFIED)
    return CUDAQ_ERR_INVALID_ARG;
  if (!bridge_interface->get_transport_context)
    return CUDAQ_ERR_UNSUPPORTED;
  return bridge_interface->get_transport_context(bridge, UNIFIED, out_context);
}

cudaq_status_t cudaq_bridge_connect(cudaq_realtime_bridge_handle_t bridge) {
  auto *bridge_interface = find_interface(bridge, "connect");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  return bridge_interface->connect(bridge);
}

cudaq_status_t cudaq_bridge_launch(cudaq_realtime_bridge_handle_t bridge) {
  auto *bridge_interface = find_interface(bridge, "launch");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  return bridge_interface->launch(bridge);
}

cudaq_status_t cudaq_bridge_disconnect(cudaq_realtime_bridge_handle_t bridge) {
  auto *bridge_interface = find_interface(bridge, "disconnect");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  return bridge_interface->disconnect(bridge);
}

//==============================================================================
// Optional capabilities.  A provider leaves the entries it does not implement
// NULL; missing capability => CUDAQ_ERR_UNSUPPORTED, except for
// set_function_table, where nothing to register is not an error.
//==============================================================================

cudaq_status_t
cudaq_bridge_get_cpu_dataplane(cudaq_realtime_bridge_handle_t bridge,
                               cudaq_cpu_dataplane_t *out_dataplane) {
  auto *bridge_interface = find_interface(bridge, "get_cpu_dataplane");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (!bridge_interface->get_cpu_dataplane)
    return CUDAQ_ERR_UNSUPPORTED;
  return bridge_interface->get_cpu_dataplane(bridge, out_dataplane);
}

cudaq_status_t
cudaq_bridge_get_endpoint_info(cudaq_realtime_bridge_handle_t bridge, char *buf,
                               size_t buf_len) {
  auto *bridge_interface = find_interface(bridge, "get_endpoint_info");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (!bridge_interface->get_endpoint_info)
    return CUDAQ_ERR_UNSUPPORTED;
  return bridge_interface->get_endpoint_info(bridge, buf, buf_len);
}

cudaq_status_t
cudaq_bridge_get_ring_geometry(cudaq_realtime_bridge_handle_t bridge,
                               std::uint32_t *out_num_slots,
                               std::uint32_t *out_slot_size) {
  auto *bridge_interface = find_interface(bridge, "get_ring_geometry");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (!bridge_interface->get_ring_geometry)
    return CUDAQ_ERR_UNSUPPORTED;
  return bridge_interface->get_ring_geometry(bridge, out_num_slots,
                                             out_slot_size);
}

cudaq_status_t
cudaq_bridge_get_ring_buffer(cudaq_realtime_bridge_handle_t bridge,
                             cudaq_ringbuffer_t *out_ring) {
  if (!out_ring)
    return CUDAQ_ERR_INVALID_ARG;
  auto *bridge_interface = find_interface(bridge, "get_ring_buffer");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (bridge_interface->get_ring_buffer)
    return bridge_interface->get_ring_buffer(bridge, out_ring);
  // A provider written before version 5 answers the ring shape through the
  // deprecated entry.
  if (bridge_interface->get_transport_context)
    return bridge_interface->get_transport_context(bridge, RING_BUFFER,
                                                   out_ring);
  return CUDAQ_ERR_UNSUPPORTED;
}

cudaq_status_t
cudaq_bridge_set_function_table(cudaq_realtime_bridge_handle_t bridge,
                                const cudaq_function_table_t *table) {
  if (!table || !table->entries || table->count == 0)
    return CUDAQ_ERR_INVALID_ARG;
  auto *bridge_interface = find_interface(bridge, "set_function_table");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (!bridge_interface->set_function_table)
    return CUDAQ_OK;
  return bridge_interface->set_function_table(bridge, table);
}

cudaq_status_t
cudaq_bridge_get_gpu_dataplane(cudaq_realtime_bridge_handle_t bridge,
                               cudaq_gpu_dataplane_t *out_dataplane) {
  if (!out_dataplane)
    return CUDAQ_ERR_INVALID_ARG;
  auto *bridge_interface = find_interface(bridge, "get_gpu_dataplane");
  if (!bridge_interface)
    return CUDAQ_ERR_INVALID_ARG;
  if (!bridge_interface->get_gpu_dataplane)
    return CUDAQ_ERR_UNSUPPORTED;
  return bridge_interface->get_gpu_dataplane(bridge, out_dataplane);
}
