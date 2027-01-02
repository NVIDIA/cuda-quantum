# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# FPGA stand-in that uses daqiri to call rpc_increment over UDP and measure
# round-trip times.

add_executable(fpga_proxy fpga_proxy.cpp)

target_include_directories(fpga_proxy PRIVATE ${CUDAQ_REALTIME_INCLUDE_DIR})
target_link_libraries(fpga_proxy
  PRIVATE cudaq-realtime-daqiri-deps Threads::Threads
)
set_target_properties(fpga_proxy PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

install(TARGETS fpga_proxy
  COMPONENT realtime-tools
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

message(STATUS "  - fpga_proxy (UDP RPC peer)")
