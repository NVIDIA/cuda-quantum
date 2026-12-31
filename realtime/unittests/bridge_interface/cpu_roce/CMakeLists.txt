# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# CPU RoCE bridge provider tests
# ==============================================================================

if (TARGET cudaq-realtime-bridge-cpu-roce)
  add_executable(test_cpu_roce_bridge_config test_cpu_roce_bridge_config.cpp)
  target_link_libraries(test_cpu_roce_bridge_config PRIVATE
    GTest::gtest_main cudaq-realtime)
  add_dependencies(test_cpu_roce_bridge_config cudaq-realtime-bridge-cpu-roce)
  cudaq_gtest_discover_tests(test_cpu_roce_bridge_config
    TEST_PREFIX "test_cpu_roce_bridge_config.")
endif()

# End-to-end: spawn this test's server on a cpu_roce bridge and drive it from
# a caller transceiver in this process, under both dispatch shapes.  Needs
# RoCE: every case probes the transport and skips (or fails, under
# CUDAQ_REALTIME_REQUIRE_ROCE_TESTS) when it is unavailable.
if (TARGET cudaq-realtime-bridge-cpu-roce AND
    TARGET cudaq-realtime-test-server AND
    TARGET cudaq-realtime-cpu-roce-transport)
  # The service half, built with the handlers the test calls.
  cudaq_realtime_add_test_server(test_cpu_roce_two_process_server
    HOST_HANDLERS increment_host)

  add_executable(test_cpu_roce_two_process test_cpu_roce_two_process.cpp)

  target_include_directories(test_cpu_roce_two_process PRIVATE
    ${CUDAQ_REALTIME_INCLUDE_DIR}
  )

  target_compile_definitions(test_cpu_roce_two_process PRIVATE
    CUDAQ_REALTIME_TEST_SERVER_PATH="$<TARGET_FILE:test_cpu_roce_two_process_server>"
    CUDAQ_REALTIME_REQUIRE_ROCE_TESTS=$<BOOL:${CUDAQ_REALTIME_REQUIRE_ROCE_TESTS}>
  )

  target_link_libraries(test_cpu_roce_two_process PRIVATE
    GTest::gtest_main
    cudaq-realtime-two-process
    cudaq-realtime-cpu-roce-transport
    Threads::Threads
  )

  # The server is exec'd, not linked.
  add_dependencies(test_cpu_roce_two_process test_cpu_roce_two_process_server)

  # Each case takes seconds. A hung case must not wait for the 1500 s default.
  cudaq_gtest_discover_tests(test_cpu_roce_two_process DISCOVERY_TIMEOUT 120
    PROPERTIES TIMEOUT 120)
  message(STATUS
    "  - test_cpu_roce_two_process (cpu_roce dispatch, two processes)")
endif()
