# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# daqiri bridge provider: daqiri (https://github.com/NVIDIA/daqiri) behind the
# transport-provider interface.  Loaded at runtime via CUDAQ_REALTIME_BRIDGE_LIB
# / CUDAQ_PROVIDER_EXTERNAL like the other providers.  Built only with
# CUDAQ_REALTIME_ENABLE_DAQIRI=ON, against the daqiri install that
# scripts/install_devdeps.sh builds at the commit pinned in
# scripts/deps_common.sh (cudaq_realtime_build_daqiri); pass its prefix as
# DAQIRI_INSTALL_DIR.

set(DAQIRI_INSTALL_DIR "$ENV{DAQIRI_INSTALL_DIR}" CACHE PATH
    "daqiri install prefix, from cudaq_realtime_build_daqiri (scripts/deps_common.sh)")
find_package(daqiri CONFIG HINTS "${DAQIRI_INSTALL_DIR}")
if(NOT daqiri_FOUND)
  message(FATAL_ERROR
    "CUDAQ_REALTIME_ENABLE_DAQIRI needs a daqiri install: run "
    "scripts/install_devdeps.sh (or cudaq_realtime_build_daqiri from "
    "scripts/deps_common.sh) and pass -DDAQIRI_INSTALL_DIR=<its prefix>.")
endif()

# The daqiri commit the install was built from, as the provider reports it
# (e.g. 865f1c9, or 865f1c9+patches).
get_filename_component(_daqiri_prefix "${daqiri_DIR}/../../.." ABSOLUTE)
set(_daqiri_sha "unknown")
if(EXISTS "${_daqiri_prefix}/cudaq-realtime-daqiri-version")
  file(STRINGS "${_daqiri_prefix}/cudaq-realtime-daqiri-version" _daqiri_sha
       LIMIT_COUNT 1)
endif()

add_library(cudaq-realtime-bridge-daqiri SHARED
  daqiri_bridge.cpp
  daqiri_datagram.cpp
  daqiri_bridge_device.cu
)

target_include_directories(cudaq-realtime-bridge-daqiri
  PRIVATE
    ${CUDAQ_REALTIME_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_definitions(cudaq-realtime-bridge-daqiri
  PRIVATE DAQIRI_BRIDGE_DAQIRI_SHA="${_daqiri_sha}")

# daqiri's static libraries (daqiri plus one per engine) reference each other
# in both directions (the engines call back into daqiri, e.g.
# resolve_ipv4_neighbor), so link them as a RESCAN group
# (--start-group/--end-group).  The provider stays one self-contained .so.
set(_daqiri_link_targets daqiri::daqiri)
foreach(_engine IN ITEMS ibverbs rdma socket)
  if(TARGET daqiri::${_engine})
    list(APPEND _daqiri_link_targets daqiri::${_engine})
  endif()
endforeach()
list(JOIN _daqiri_link_targets "," _daqiri_link_group)

target_link_libraries(cudaq-realtime-bridge-daqiri
  PRIVATE
    "$<LINK_GROUP:RESCAN,${_daqiri_link_group}>"
    Threads::Threads
    CUDA::cudart
    CUDA::cuda_driver
)

# The device hooks are relocatable device code (-rdc), which a dispatcher links
# with its kernel at run time (device_code_contract.md).
set_target_properties(cudaq-realtime-bridge-daqiri PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

install(TARGETS cudaq-realtime-bridge-daqiri
  COMPONENT realtime-lib
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

message(STATUS "  - cudaq-realtime-bridge-daqiri (daqiri bridge provider, "
               "daqiri ${_daqiri_sha})")
