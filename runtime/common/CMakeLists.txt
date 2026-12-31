# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

include(HandleLLVMOptions)
set(LIBRARY_NAME cudaq-common)

set(COMMON_EXTRA_DEPS "")
set(COMMON_RUNTIME_SRC
  AnalogEmulation.cpp
  AnalogHamiltonian.cpp
  AnalogRydberg.cpp
  AnalysisScope.cpp
  CodeGenConfig.cpp
  cudaq_json.cpp
  CustomOp.cpp
  DeviceCodeRegistry.cpp
  Environment.cpp
  EstimateResult.cpp
  ExecutionContext.cpp
  Executor.cpp
  ExtraPayloadProvider.cpp
  Future.cpp
  InvocationContext.cpp
  NoiseModel.cpp
  RecordLogParser.cpp
  Resources.cpp
  RuntimeTarget.cpp
  SampleResult.cpp
  ServerHelper.cpp
  Trace.cpp
  CompiledModule.cpp
  KernelArgs.cpp
  "${CMAKE_BINARY_DIR}/runtime/common/Version.cpp"
)

# Create the cudaq-common library
add_library(${LIBRARY_NAME} SHARED ${COMMON_RUNTIME_SRC})

# Add into runtime_libs property
set_property(GLOBAL APPEND PROPERTY CUDAQ_RUNTIME_LIBS ${LIBRARY_NAME})

# Setup the includes
target_include_directories(${LIBRARY_NAME}
    PRIVATE .
        $<BUILD_INTERFACE:${LLVM_INCLUDE_DIRS}>
        ${CMAKE_SOURCE_DIR}/tpls/eigen
        ${CMAKE_SOURCE_DIR}/runtime
	${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(${LIBRARY_NAME}
  PUBLIC
    cudaq-operator
    CUDAQTargetConfig
  PRIVATE
    cudaq-logger
    fmt::fmt-header-only
)

# Bug in GCC 12 leads to spurious warnings (-Wrestrict)
# https://gcc.gnu.org/bugzilla/show_bug.cgi?id=105329
# Evaluate the compiler restriction in the consuming project too: installed
# targets may be used with a different compiler, and GCC 13 removed this option.
# Keep it CXX-only so nvcc does not forward it to a different CUDA host compiler.
target_compile_options(${LIBRARY_NAME} PUBLIC
  "$<$<AND:$<COMPILE_LANG_AND_ID:CXX,GNU>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,12.0.0>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,13.0.0>>:--param=evrp-mode=legacy>")

# We can only build the RestClient support if we have OpenSSL and REST is on.
if(OPENSSL_FOUND AND CUDAQ_ENABLE_REST)
  message(STATUS "OpenSSL Found, building REST Client.")

  target_sources(${LIBRARY_NAME} PRIVATE RestClient.cpp)
  # --start-group is a GNU ld flag for circular dependencies; Apple's ld doesn't support it
  if(APPLE)
    target_link_libraries(${LIBRARY_NAME} PRIVATE cpr::cpr ZLIB::ZLIB)
  else()
    target_link_libraries(${LIBRARY_NAME} PRIVATE cpr::cpr -Wl,--start-group ZLIB::ZLIB ${CMAKE_DL_LIBS})
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Keep private static HTTP and TLS libraries from binding provider calls.
    if(TARGET libcurl)
      set(rest_curl_target libcurl)
    else()
      set(rest_curl_target CURL::libcurl)
    endif()
    target_link_options(${LIBRARY_NAME} PRIVATE
      "LINKER:--exclude-libs,$<TARGET_FILE_NAME:${rest_curl_target}>"
      "LINKER:--exclude-libs,$<TARGET_FILE_NAME:OpenSSL::SSL>"
      "LINKER:--exclude-libs,$<TARGET_FILE_NAME:OpenSSL::Crypto>")
  endif()
  target_compile_definitions(${LIBRARY_NAME} PRIVATE -DCUDAQ_RESTCLIENT_AVAILABLE)
endif()


# Add a flag to indicate this is a debug build
string(TOUPPER "${CMAKE_BUILD_TYPE}" CUDAQ_UPPERCASE_CMAKE_BUILD_TYPE)
if (CUDAQ_UPPERCASE_CMAKE_BUILD_TYPE STREQUAL "DEBUG")
  target_compile_definitions(${LIBRARY_NAME} PUBLIC CUDAQ_DEBUG)
endif()

# Install the target
install(TARGETS ${LIBRARY_NAME}
        EXPORT cudaq-common-targets
        DESTINATION lib
        COMPONENT ${CUDAQ_CORE_LIBRARY_COMPONENT})
install(EXPORT cudaq-common-targets
        FILE CUDAQCommonTargets.cmake
        NAMESPACE cudaq::
        DESTINATION lib/cmake/cudaq
        COMPONENT ${CUDAQ_CORE_DEVELOPMENT_COMPONENT})
if(EXISTS "$ENV{CURL_INSTALL_PREFIX}/cacert.pem")
  # Copy to build directory so that developers can run from the build directory
  file(COPY "$ENV{CURL_INSTALL_PREFIX}/cacert.pem" DESTINATION "${CMAKE_BINARY_DIR}")
  # Also include it as an install target
  install(FILES "$ENV{CURL_INSTALL_PREFIX}/cacert.pem"
          DESTINATION .
          COMPONENT Runtime)
endif()
