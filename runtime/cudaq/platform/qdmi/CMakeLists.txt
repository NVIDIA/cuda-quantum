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
if(CUDAQ_MQT_CORE_SOURCE_DIR)
  set(source_args SOURCE_DIR "${CUDAQ_MQT_CORE_SOURCE_DIR}")
elseif(FETCHCONTENT_SOURCE_DIR_MQT_CORE)
  set(source_args SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_MQT_CORE}")
else()
  set(source_args
      SOURCE_DIR "${CMAKE_BINARY_DIR}/_deps/mqt_core-src"
      URL https://codeload.github.com/munich-quantum-toolkit/core/tar.gz/5392e16adbb1e763c264fad6567c0a141a556aa5
      URL_HASH SHA256=f93440d3184fe37d0ac811872f9e41fdc9b13d77b10abcc9198789b8e89148c9)
endif()
set(CUDAQ_MQT_CORE_TOOLCHAIN_FILE "" CACHE FILEPATH "Optional toolchain for the MQT Core compiler")
set(core_build "${CMAKE_CURRENT_BINARY_DIR}/mqt-core-build")
set(private_dir "${core_build}/cudaq-private")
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

if(CMAKE_CONFIGURATION_TYPES)
  list(APPEND core_args -DCMAKE_CONFIGURATION_TYPES=Release)
  string(APPEND private_dir "/Release")
endif()
set(bridge
    "${private_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}cudaq-mqt-qdmi-private${CMAKE_SHARED_LIBRARY_SUFFIX}")

include(ExternalProject)
externalproject_add(
  cudaq-mqt-core
  ${source_args}
  BINARY_DIR "${core_build}"
  LIST_SEPARATOR |
  CMAKE_ARGS ${core_args}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --config Release --target cudaq-mqt-qdmi-private
  INSTALL_COMMAND ""
  BUILD_ALWAYS TRUE
  BUILD_BYPRODUCTS "${bridge}")
externalproject_get_property(cudaq-mqt-core SOURCE_DIR)

add_library(cudaq-mqt-qdmi-private SHARED IMPORTED)
set_target_properties(cudaq-mqt-qdmi-private PROPERTIES IMPORTED_LOCATION "${bridge}")
add_dependencies(cudaq-mqt-qdmi-private cudaq-mqt-core)

add_library(cudaq-qdmi-qpu SHARED QDMIQPU.cpp)
target_include_directories(
  cudaq-qdmi-qpu
  PRIVATE "${PROJECT_SOURCE_DIR}/runtime" "${SOURCE_DIR}/mlir/lib/Runtime/CUDAQ")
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
  FILES "${SOURCE_DIR}/LICENSE"
  DESTINATION lib/mqt-qdmi
  COMPONENT Runtime
  RENAME mqt-core-LICENSE)
