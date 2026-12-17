# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# A standalone consumer of an INSTALLED CUDA-Q Realtime package: configure this
# directory on its own, not as part of the realtime build.
#
#   cmake -S . -B build                        # finds /opt/nvidia/cudaq/realtime
#   cmake -S . -B build -DCUDAQ_REALTIME_DIR=<prefix>
#   cmake --build build && ./build/app_example
cmake_minimum_required(VERSION 4.0 FATAL_ERROR)

project(cudaq_realtime_app_example CXX)

# HINTS rather than PATHS: PATHS are searched after the system locations, so an
# explicit prefix would lose to an installation in the default one.
set(CUDAQ_REALTIME_DIR "" CACHE PATH
  "Path to an installed cudaq-realtime prefix")
find_package(cudaq-realtime CONFIG REQUIRED
  HINTS "${CUDAQ_REALTIME_DIR}" /opt/nvidia/cudaq/realtime)

add_executable(app_example app_example.cpp)

set_target_properties(app_example PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
)

# The host dispatch loop and the bridge loader both live in libcudaq-realtime,
# and the imported target carries the include directory and the CUDA runtime
# the public headers need.  A device dispatch kernel would additionally link
# cudaq::cudaq-realtime-dispatch; this example stays on the host path.
target_link_libraries(app_example PRIVATE cudaq::cudaq-realtime)
