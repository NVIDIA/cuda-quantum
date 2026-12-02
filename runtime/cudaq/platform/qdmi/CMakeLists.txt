# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# The CUDA-Q QPU and MQT Core compiler use separate LLVM SDKs.
if(NOT APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The CUDA-Q QDMI target requires Linux or macOS")
endif()
set(CUDAQ_MQT_CORE_SOURCE_DIR "" CACHE PATH "Local MQT Core source directory")
if(NOT CUDAQ_MQT_CORE_SOURCE_DIR)
  include(FetchContent)
  # Fetch the sources without adding MQT Core to CUDA-Q's LLVM build.
  fetchcontent_declare(
    mqt_core
    URL https://codeload.github.com/munich-quantum-toolkit/core/tar.gz/b924fe7008a379974f97fd775865bfd94e1ad579
    URL_HASH SHA256=e912ce039d92bb68445e4d21b3803a908144b628f403e699c959e3839dc6883d
    SOURCE_SUBDIR .cudaq-fetch-only)
  fetchcontent_makeavailable(mqt_core)
  set(CUDAQ_MQT_CORE_SOURCE_DIR "${mqt_core_SOURCE_DIR}")
endif()

set(bridge_include_dir "${CUDAQ_MQT_CORE_SOURCE_DIR}/mlir/lib/Runtime/CUDAQ")
if(NOT EXISTS "${bridge_include_dir}/CoreBridge.h")
  message(FATAL_ERROR "The selected MQT Core source tree is missing the CUDA-Q bridge.")
endif()
set(CUDAQ_MQT_CORE_TOOLCHAIN_FILE "" CACHE FILEPATH "Optional toolchain for the MQT Core compiler")
set(core_build "${CMAKE_CURRENT_BINARY_DIR}/mqt-core-build")
set(private_dir "${core_build}/cudaq-private")
set(bridge
    "${private_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}cudaq-mqt-qdmi-private${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(core_args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>" -DBUILD_MQT_CORE_TESTS=OFF
    -DBUILD_MQT_CORE_QDMI_SC_DEVICE=OFF -DMQT_CORE_INSTALL=OFF)
if(CUDAQ_MQT_CORE_TOOLCHAIN_FILE)
  list(APPEND core_args "-DCMAKE_TOOLCHAIN_FILE=${CUDAQ_MQT_CORE_TOOLCHAIN_FILE}")
endif()
if(APPLE)
  string(REPLACE ";" "|" core_architectures "${CMAKE_OSX_ARCHITECTURES}")
  list(APPEND core_args "-DCMAKE_OSX_ARCHITECTURES=${core_architectures}"
       "-DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()

# Keep the private bridge in one configuration, independent of CUDA-Q's build.
get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(multi_config)
  set(core_generator CMAKE_GENERATOR Ninja)
endif()

include(ExternalProject)
externalproject_add(
  cudaq-mqt-core
  SOURCE_DIR "${CUDAQ_MQT_CORE_SOURCE_DIR}"
  BINARY_DIR "${core_build}"
  ${core_generator}
  LIST_SEPARATOR |
  CMAKE_ARGS ${core_args}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target cudaq-mqt-qdmi-private
  INSTALL_COMMAND ""
  BUILD_ALWAYS TRUE
  BUILD_BYPRODUCTS "${bridge}")

add_library(cudaq-mqt-qdmi-private SHARED IMPORTED)
set_target_properties(cudaq-mqt-qdmi-private PROPERTIES IMPORTED_LOCATION "${bridge}")
add_dependencies(cudaq-mqt-qdmi-private cudaq-mqt-core)

add_library(cudaq-qdmi-qpu SHARED QDMIQPU.cpp)
target_include_directories(
  cudaq-qdmi-qpu
  PRIVATE "${PROJECT_SOURCE_DIR}/runtime" "${bridge_include_dir}")
target_link_libraries(
  cudaq-qdmi-qpu
  PRIVATE
    cudaq
    cudaq-common
    cudaq-mlir-runtime
    cudaq-operator
    cudaq-platform-default
    cudaqMLIR
    cudaq-mqt-qdmi-private)
if(APPLE)
  set(plugin_origin "@loader_path")
else()
  set(plugin_origin "$ORIGIN")
endif()
set_property(TARGET cudaq-qdmi-qpu APPEND PROPERTY INSTALL_RPATH "${plugin_origin}/mqt-qdmi")
set_target_properties(
  cudaq-qdmi-qpu
  PROPERTIES
    BUILD_WITH_INSTALL_RPATH FALSE INSTALL_RPATH_USE_LINK_PATH FALSE LIBRARY_OUTPUT_DIRECTORY
    "${CMAKE_BINARY_DIR}/lib")

add_target_config(qdmi)
install(TARGETS cudaq-qdmi-qpu DESTINATION lib COMPONENT Runtime)
install(
  DIRECTORY "${private_dir}/"
  DESTINATION lib/mqt-qdmi
  COMPONENT Runtime
  USE_SOURCE_PERMISSIONS
  FILES_MATCHING
  PATTERN "*.so*"
  PATTERN "*.dylib"
  PATTERN "*.qdmi.json"
  PATTERN "mqt-core")
install(
  FILES "${CUDAQ_MQT_CORE_SOURCE_DIR}/LICENSE"
  DESTINATION lib/mqt-qdmi
  COMPONENT Runtime
  RENAME mqt-core-LICENSE)
