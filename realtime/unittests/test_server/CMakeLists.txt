# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Transport-agnostic two-process test server
# ==============================================================================
# Service half of the realtime two-process tests: one server source, the
# reference wiring of a bridge provider to a dispatcher, serving the handlers
# built into its binary as HOST_CALL handlers on the host (--path=host) or
# DEVICE_CALL handlers on the GPU (--path=device).  Not tied to any one
# transport, hence its own directory rather than living under
# bridge_interface/<transport>/.
#
# Each test is an application with handlers of its own, so each builds its
# own server from this source and the handlers it chooses:
#
#   cudaq_realtime_add_test_server(<target> HANDLERS <name>...
#                                  [DEVICE] [DISPATCH_KERNELS <source>...])
#
# Each <name> links cudaq-realtime-handler-<name> and, with DEVICE,
# cudaq-realtime-handler-<name>-device (validation/handlers/), whose files
# register their function-table entries for the server to serve.  DEVICE
# builds the device path, available when
# CUDAQ_REALTIME_TEST_SERVER_HAS_DEVICE_PATH is set.  DISPATCH_KERNELS embeds
# an application's own dispatch kernel (cudaq_realtime_add_dispatch_kernel),
# for --dispatcher=.  Call it from the directory of the test that runs the
# server.

# The server source and what every build of it needs.
add_library(cudaq-realtime-test-server INTERFACE)
target_sources(cudaq-realtime-test-server INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/cudaq_realtime_test_server.cpp)

# Where to look for provider .so's named by --transport=<name>, so the tests
# resolve them out of the build tree without an install.  Both shipped
# providers set LIBRARY_OUTPUT_DIRECTORY to this directory.
target_compile_definitions(cudaq-realtime-test-server INTERFACE
  CUDAQ_REALTIME_BRIDGE_PROVIDER_DIR="${CMAKE_BINARY_DIR}/lib"
)

# The handler headers (handler_registry.h) bring the realtime and CUDA headers
# too.
target_link_libraries(cudaq-realtime-test-server INTERFACE
  cudaq-realtime-handler-headers
  cudaq-realtime
  cudaq-realtime-dispatch
  Threads::Threads
)

# The device path needs the dispatch kernels of libcudaq-realtime-dispatch.a
# device-linked with the handlers into one CUDA module.
if (TARGET cudaq-realtime-dispatch AND CMAKE_CUDA_COMPILER)
  set(CUDAQ_REALTIME_TEST_SERVER_HAS_DEVICE_PATH ON PARENT_SCOPE)
  message(STATUS "  - test servers: --path=device available")
endif()

function(cudaq_realtime_add_test_server target)
  cmake_parse_arguments(PARSE_ARGV 1 _arg "DEVICE" ""
    "HANDLERS;DISPATCH_KERNELS")
  if (NOT _arg_HANDLERS)
    message(FATAL_ERROR
      "cudaq_realtime_add_test_server(${target}): name its HANDLERS")
  endif()
  if (_arg_DEVICE AND NOT CUDAQ_REALTIME_TEST_SERVER_HAS_DEVICE_PATH)
    message(FATAL_ERROR
      "cudaq_realtime_add_test_server(${target}): DEVICE needs the device "
      "path, which this configuration does not build")
  endif()

  set(_handlers)
  foreach(_handler IN LISTS _arg_HANDLERS)
    set(_libraries cudaq-realtime-handler-${_handler})
    if (_arg_DEVICE)
      list(APPEND _libraries cudaq-realtime-handler-${_handler}-device)
    endif()
    foreach(_library IN LISTS _libraries)
      if (NOT TARGET ${_library})
        message(FATAL_ERROR "cudaq_realtime_add_test_server(${target}): "
          "no handler '${_handler}' (${_library})")
      endif()
    endforeach()
    list(APPEND _handlers ${_libraries})
  endforeach()

  add_executable(${target})
  target_link_libraries(${target} PRIVATE
    ${_handlers} cudaq-realtime-test-server)

  if (_arg_DEVICE)
    target_compile_definitions(${target} PRIVATE
      CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH)
    set_target_properties(${target} PROPERTIES
      LINKER_LANGUAGE CUDA
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
      CUDA_STANDARD 20
    )
    # driver_launch.h, which launches an application's own dispatch kernel.
    target_include_directories(${target} PRIVATE
      ${CUDAQ_REALTIME_TEST_DISPATCHERS_DIR})
    foreach(_kernel IN LISTS _arg_DISPATCH_KERNELS)
      cudaq_realtime_add_dispatch_kernel(${target} ${_kernel})
    endforeach()
  elseif (_arg_DISPATCH_KERNELS)
    message(FATAL_ERROR
      "cudaq_realtime_add_test_server(${target}): DISPATCH_KERNELS needs "
      "DEVICE")
  endif()

  # Providers are dlopen'd, not linked, so express the ordering explicitly for
  # whichever ones this configure builds.
  foreach(_provider cudaq-realtime-bridge-udp cudaq-realtime-bridge-cpu-roce
                    cudaq-realtime-bridge-gpu-roce)
    if (TARGET ${_provider})
      add_dependencies(${target} ${_provider})
    endif()
  endforeach()
endfunction()

message(STATUS "  - cudaq_realtime_add_test_server (two-process test servers)")
