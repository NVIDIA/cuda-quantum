# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# The gtest half of the two-process test harness: header-only, not installed.
# The gtest-free half is installed under cudaq/realtime/testing/.
# Headers are included as "two_process/<name>.h".
add_library(cudaq-realtime-two-process INTERFACE)

# CUDA headers only (no CUDA link): cudaq_realtime.h includes <cuda_runtime.h>
# for one typedef, and the ring client uses its cudaq_ringbuffer_t.
target_include_directories(cudaq-realtime-two-process INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CUDAQ_REALTIME_INCLUDE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
)

# The handler contracts the expectations are built on (validation/handlers/).
target_link_libraries(cudaq-realtime-two-process INTERFACE
  GTest::gtest cudaq-realtime-handler-headers)
