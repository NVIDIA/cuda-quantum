# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# The Runtime component exposes the QDMI C ABI and keeps MQT Core's LLVM
# and MLIR libraries outside CUDA-Q's compiler and link dependencies.
find_package(mqt-core REQUIRED CONFIG COMPONENTS QDMICompiler)

set(LIBRARY_NAME cudaq-qdmi-qpu)
add_library(${LIBRARY_NAME} SHARED QDMIQPU.cpp)
target_include_directories(${LIBRARY_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/runtime)
target_link_libraries(${LIBRARY_NAME}
  PRIVATE
    cudaq
    cudaq-common
    cudaq-logger
    cudaq-mlir-runtime
    cudaq-operator
    cudaq-platform-default
    fmt::fmt-header-only
    MQT::CoreQDMICompiler
    MQT::CoreQDMIDriver
    nvqir)

add_target_config(qdmi)
install(TARGETS ${LIBRARY_NAME} DESTINATION lib COMPONENT Runtime)
