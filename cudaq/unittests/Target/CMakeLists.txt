# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

add_cudaq_unittest("TargetUnitTests" "target-unit-tests"
    SOURCES
        CompileTargetTest.cpp
    LINKED_LIBS
        CUDAQTargetConfig
)

create_cudaq_unittest_check_target("TargetUnitTests" "target-unit-tests")
