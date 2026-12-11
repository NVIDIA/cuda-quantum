# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# TODO: Move to a test framework that works in a standalone build.
add_executable(gadgets_core_test CoreTester.c)
target_link_libraries(gadgets_core_test PRIVATE cudaq::gadgets)
add_test(NAME gadgets_core COMMAND gadgets_core_test)
add_executable(gadgets_gadget_test GadgetTester.cpp)
target_link_libraries(gadgets_gadget_test PRIVATE cudaq::gadgets)
add_test(NAME gadgets_gadget COMMAND gadgets_gadget_test)
add_executable(gadgets_circuit_test CircuitTester.cpp)
target_link_libraries(gadgets_circuit_test PRIVATE cudaq::gadgets)
add_test(NAME gadgets_circuit COMMAND gadgets_circuit_test)
add_executable(gadgets_codes_test SubsystemCodeTester.cpp)
target_link_libraries(gadgets_codes_test PRIVATE cudaq::gadgets)
add_test(NAME gadgets_codes COMMAND gadgets_codes_test)
