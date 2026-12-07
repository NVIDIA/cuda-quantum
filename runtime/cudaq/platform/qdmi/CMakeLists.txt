# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# The CUDA-Q QPU and MQT Core compiler use separate LLVM SDKs.
if(NOT APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The CUDA-Q QDMI target requires Linux or macOS")
endif()
set(CUDAQ_MQT_CORE_SOURCE_DIR "" CACHE PATH "Local MQT Core source directory")
set(core_source "${CUDAQ_MQT_CORE_SOURCE_DIR}")
if(NOT core_source)
  set(core_source "${FETCHCONTENT_SOURCE_DIR_MQT_CORE}")
endif()
if(NOT core_source)
  set(core_source "${CMAKE_BINARY_DIR}/_deps/mqt_core-src")
  set(download
      URL https://codeload.github.com/munich-quantum-toolkit/core/tar.gz/36665c2334511995871f08047df885176950975a
      URL_HASH SHA256=bc88ae58c8ae6db7559686634ac5a1fed6d7446785f1546ccec301d24fb3a248)
endif()
set(CUDAQ_MQT_CORE_TOOLCHAIN_FILE "" CACHE FILEPATH "Optional toolchain for the MQT Core compiler")
# Keep cached dependency revisions with the checkout or archive they came from.
string(MD5 source_id "${core_source};${download}")
set(core_build "${CMAKE_CURRENT_BINARY_DIR}/mqt-core-build/${source_id}")
set(private_dir "${core_build}/bin")
set(core_args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>" -DCMAKE_INSTALL_BINDIR=bin -DBUILD_MQT_CORE_TESTS=OFF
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
  SOURCE_DIR "${core_source}"
  ${download}
  BINARY_DIR "${core_build}"
  LIST_SEPARATOR |
  CMAKE_ARGS ${core_args}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --config Release --target cudaq-mqt-qdmi-private
  INSTALL_COMMAND ""
  BUILD_ALWAYS TRUE
  BUILD_BYPRODUCTS "${bridge}")

add_library(cudaq-qdmi-qpu SHARED QDMIQPU.cpp)
add_dependencies(cudaq-qdmi-qpu cudaq-mqt-core)
target_include_directories(
  cudaq-qdmi-qpu
  PRIVATE "${PROJECT_SOURCE_DIR}/runtime" "${core_source}/mlir/lib/Runtime/CUDAQ")
target_link_libraries(
  cudaq-qdmi-qpu
  PRIVATE
    cudaq
    cudaq-common
    cudaq-mlir-runtime
    cudaq-operator
    cudaq-platform-default
    cudaqMLIR
    "${bridge}")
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

# Use the same entry-point discovery as MQT Core in Python installations.
if("python" IN_LIST CUDAQ_ENABLE_PROJECTS)
  set(mqt_python "${core_source}/python/mqt/core")
  set(qdmi_package "cudaq/_qdmi")
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/python/${qdmi_package}")
  foreach(source IN ITEMS _qdmi_discovery.py plugins/cudaq.py)
    get_filename_component(name "${source}" NAME)
    file(CREATE_LINK "${mqt_python}/${source}" "${CMAKE_BINARY_DIR}/python/${qdmi_package}/${name}" SYMBOLIC)
    install(FILES "${mqt_python}/${source}" DESTINATION "${qdmi_package}" COMPONENT CUDAQuantumPythonModules)
  endforeach()
endif()

add_target_config(qdmi)
install(TARGETS cudaq-qdmi-qpu DESTINATION lib COMPONENT Runtime)
# Concurrent installations share the nested build's component manifest.
install(CODE "
  file(LOCK \"${core_build}/cudaq-install.lock\")
  set(strip_argument)
  if(CMAKE_INSTALL_DO_STRIP)
    set(strip_argument --strip)
  endif()
  execute_process(COMMAND \"${CMAKE_COMMAND}\" --install \"${core_build}\" --config Release
    --component CUDAQ --prefix \"\${CMAKE_INSTALL_PREFIX}/lib/mqt-qdmi\" \${strip_argument}
    COMMAND_ERROR_IS_FATAL ANY)
  file(STRINGS \"${core_build}/install_manifest_CUDAQ.txt\" installed)
  list(APPEND CMAKE_INSTALL_MANIFEST_FILES \${installed})
  file(LOCK \"${core_build}/cudaq-install.lock\" RELEASE)" COMPONENT Runtime)
