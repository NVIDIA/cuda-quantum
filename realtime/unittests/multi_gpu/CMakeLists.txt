# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# =========================================================================== #
# test_mgpu_scenarios: multi-GPU validation scenarios over gpu_roce
# =========================================================================== #
# One test server per GPU (one gpu_roce bridge each), driven by cpu_roce
# callers in the test process; see test_mgpu_scenarios.cpp.  Needs RoCE ports
# and several GPUs: each case skips (or fails, under
# CUDAQ_REALTIME_REQUIRE_ROCE_TESTS) when they are missing.
#
# mgpu-test-server is the test server's source, compiled unchanged, with the
# mgpu handler in place of the increment handler (INTERIM, see
# mgpu_handlers.cu): the test server takes no external function table yet.
if (TARGET cudaq-realtime-bridge-gpu-roce AND
    TARGET cudaq-realtime-cpu-roce-transport AND
    TARGET cudaq-realtime-test-server)
  add_executable(mgpu-test-server
    ${CMAKE_CURRENT_SOURCE_DIR}/../test_server/cudaq_realtime_test_server.cpp
    ${CUDAQ_REALTIME_SOURCE_DIR}/validation/init_rpc_increment_function_table_host.cpp
    mgpu_handlers.cu
  )
  set_target_properties(mgpu-test-server PROPERTIES
    LINKER_LANGUAGE CUDA
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_STANDARD 20
  )
  target_include_directories(mgpu-test-server PRIVATE
    ${CUDAQ_REALTIME_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CUDAQ_REALTIME_TEST_DISPATCHERS_DIR}
  )
  target_compile_definitions(mgpu-test-server PRIVATE
    CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
    CUDAQ_REALTIME_BRIDGE_PROVIDER_DIR="${CMAKE_BINARY_DIR}/lib"
  )
  target_link_libraries(mgpu-test-server PRIVATE
    cudaq-realtime
    cudaq-realtime-dispatch
    Threads::Threads
  )
  add_dependencies(mgpu-test-server cudaq-realtime-bridge-gpu-roce)

  add_executable(test_mgpu_scenarios test_mgpu_scenarios.cpp)
  target_include_directories(test_mgpu_scenarios PRIVATE
    ${CUDAQ_REALTIME_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_compile_definitions(test_mgpu_scenarios PRIVATE
    MGPU_TEST_SERVER_PATH="$<TARGET_FILE:mgpu-test-server>"
    CUDAQ_REALTIME_REQUIRE_ROCE_TESTS=$<BOOL:${CUDAQ_REALTIME_REQUIRE_ROCE_TESTS}>
  )
  target_link_libraries(test_mgpu_scenarios PRIVATE
    GTest::gtest_main
    cudaq-realtime-two-process
    cudaq-realtime-cpu-roce-transport
    CUDA::cudart
    Threads::Threads
  )
  # The server is exec'd and the provider dlopen'd by it, neither linked.
  add_dependencies(test_mgpu_scenarios mgpu-test-server)

  # A case brings up to four servers up and down and runs a few seconds of
  # traffic; a hung one must not wait for the 1500 s default.
  cudaq_gtest_discover_tests(test_mgpu_scenarios DISCOVERY_TIMEOUT 120
    PROPERTIES TIMEOUT 300)
  message(STATUS "  - test_mgpu_scenarios (multi-GPU scenarios over gpu_roce)")
endif()
