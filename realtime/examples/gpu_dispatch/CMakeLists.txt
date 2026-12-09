# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
cmake_minimum_required(VERSION 4.0 FATAL_ERROR)

# A simple example demonstrating how to use the CUDA Quantum Realtime library.
project(dispatch_kernel)
find_package(CUDAToolkit REQUIRED)

enable_language(CUDA)

set(CUDAQ_REALTIME_DIR "" CACHE PATH
  "Path to an installed cudaq-realtime prefix")
find_package(cudaq-realtime CONFIG REQUIRED
  HINTS "${CUDAQ_REALTIME_DIR}" /opt/nvidia/cudaq/realtime)

add_executable(dispatch_kernel dispatch_kernel.cu)

set_target_properties(dispatch_kernel PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_STANDARD 20
)
set_target_properties(dispatch_kernel PROPERTIES CUDA_ARCHITECTURES "80;90")

target_link_libraries(dispatch_kernel PRIVATE
    cudaq::cudaq-realtime
    cudaq::cudaq-realtime-dispatch
)
