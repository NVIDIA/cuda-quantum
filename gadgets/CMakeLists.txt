# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

cmake_minimum_required(VERSION 3.23)

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}"
  CUDAQ_GADGETS_STANDALONE_BUILD)
set(CUDAQ_GADGETS_VERSION 0.1.0)

if(CUDAQ_GADGETS_STANDALONE_BUILD)
  project(cudaq-gadgets VERSION ${CUDAQ_GADGETS_VERSION} LANGUAGES C CXX)
  option(BUILD_SHARED_LIBS "Build shared libraries" ON)
  if(NOT DEFINED CMAKE_INSTALL_LIBDIR)
    set(CMAKE_INSTALL_LIBDIR lib CACHE PATH "Object code libraries")
  endif()
elseif(NOT DEFINED BUILD_SHARED_LIBS)
  set(BUILD_SHARED_LIBS ON)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
enable_language(CXX)

option(CUDAQ_GADGETS_BUILD_TESTS "Build cudaq-gadgets component tests"
  ${CUDAQ_GADGETS_STANDALONE_BUILD})

if(NOT TARGET cudaq-edem)
  add_subdirectory(../edem "${CMAKE_CURRENT_BINARY_DIR}/edem")
endif()

# Internal definitions; user-facing analysis and frontend.
add_subdirectory(definitions)
add_subdirectory(analysis)
add_subdirectory(frontend)

set(CUDAQ_GADGETS_TARGETS
  cudaq-gadgets-definitions cudaq-gadgets-analysis cudaq-gadgets-frontend)
foreach(target IN LISTS CUDAQ_GADGETS_TARGETS)
  target_compile_features(${target} PUBLIC cxx_std_20)
  set_target_properties(${target} PROPERTIES
    C_EXTENSIONS OFF
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    VERSION "${CUDAQ_GADGETS_VERSION}"
    SOVERSION 0
  )
endforeach()

set(CUDAQ_GADGETS_LIBRARY_COMPONENT Runtime)
set(CUDAQ_GADGETS_DEVELOPMENT_COMPONENT Development)
if(DEFINED CUDAQ_CORE_LIBRARY_COMPONENT)
  set(CUDAQ_GADGETS_LIBRARY_COMPONENT "${CUDAQ_CORE_LIBRARY_COMPONENT}")
endif()
if(DEFINED CUDAQ_CORE_DEVELOPMENT_COMPONENT)
  set(CUDAQ_GADGETS_DEVELOPMENT_COMPONENT "${CUDAQ_CORE_DEVELOPMENT_COMPONENT}")
endif()

install(TARGETS ${CUDAQ_GADGETS_TARGETS}
  EXPORT cudaq-gadgets-targets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    COMPONENT "${CUDAQ_GADGETS_LIBRARY_COMPONENT}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    COMPONENT "${CUDAQ_GADGETS_LIBRARY_COMPONENT}"
    NAMELINK_COMPONENT "${CUDAQ_GADGETS_DEVELOPMENT_COMPONENT}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    COMPONENT "${CUDAQ_GADGETS_DEVELOPMENT_COMPONENT}"
  FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT "${CUDAQ_GADGETS_DEVELOPMENT_COMPONENT}"
)

set(CUDAQ_GADGETS_CMAKE_INSTALL_DIR
  "${CMAKE_INSTALL_LIBDIR}/cmake/cudaq-gadgets")
configure_package_config_file(
  cmake/cudaq-gadgets-config.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/cudaq-gadgets-config.cmake"
  INSTALL_DESTINATION "${CUDAQ_GADGETS_CMAKE_INSTALL_DIR}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/cudaq-gadgets-config-version.cmake"
  VERSION "${CUDAQ_GADGETS_VERSION}"
  COMPATIBILITY SameMinorVersion)
install(EXPORT cudaq-gadgets-targets
  FILE cudaq-gadgets-targets.cmake
  NAMESPACE cudaq::
  DESTINATION "${CUDAQ_GADGETS_CMAKE_INSTALL_DIR}"
  COMPONENT "${CUDAQ_GADGETS_DEVELOPMENT_COMPONENT}")
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/cudaq-gadgets-config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/cudaq-gadgets-config-version.cmake"
  DESTINATION "${CUDAQ_GADGETS_CMAKE_INSTALL_DIR}"
  COMPONENT "${CUDAQ_GADGETS_DEVELOPMENT_COMPONENT}")

if(CUDAQ_GADGETS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()
