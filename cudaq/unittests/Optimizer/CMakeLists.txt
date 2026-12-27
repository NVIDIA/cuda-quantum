# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

add_cudaq_unittest("OptimizerUnitTests" "optimizer-unit-tests"
    SOURCES
        HermitianTrait.cpp
        FactoryMergeModuleTest.cpp
        CommutationAwareRewriteTest.cpp
        DecompositionPatternsTest.cpp
        DecompositionPatternSelectionTest.cpp
        CliffordTSynthesisTester.cpp
        U3SynthesisTester.cpp
        StatePreparationTest.cpp
        SingleQubitChainTest.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/runtime
        ${CMAKE_SOURCE_DIR}/cudaq/lib/Optimizer/Transforms
    LINKED_LIBS
        MLIRArithDialect
        MLIRControlFlowDialect
        MLIRFuncDialect
        MLIRTransforms
        MLIRParser
        MLIRPass
        QuakeDialect
        CCDialect
        OptTransforms
        OptimBuilder
    COMPILE_OPTS
      -fno-rtti
)

create_cudaq_unittest_check_target("OptimizerUnitTests" "optimizer-unit-tests")

add_cudaq_unittest("AnalysisPassUnitTests" "analysis-passes"
    SOURCES
        CommutationAnalysisTest.cpp
        UnitaryOpGroupingTest.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/cudaq/lib/Optimizer/Analysis
    LINKED_LIBS
        MLIRArithDialect
        MLIRFuncDialect
        MLIRIR
        MLIRParser
        QuakeDialect
        CCDialect
        OptAnalysis
    COMPILE_OPTS
)

create_cudaq_unittest_check_target("AnalysisPassUnitTests" "analysis-passes")

add_cudaq_unittest("OutlinePartitionsTests" "outline-partitions"
    SOURCES
        OutlinePartitionsTest.cpp
    INCLUDES
        ${CMAKE_SOURCE_DIR}/cudaq/lib/Optimizer/Transforms
    LINKED_LIBS
        MLIRArithDialect
        MLIRFuncDialect
        MLIRParser
        MLIRPass
        MLIRIR
        QuakeDialect
        CCDialect
        OptTransforms
    COMPILE_OPTS
      -fno-rtti
)

create_cudaq_unittest_check_target("OutlinePartitionsTests" "outline-partitions")

add_cudaq_unittest("DeviceUnitTests" "device-unit-tests"
    SOURCES
        DeviceTest.cpp
    INCLUDES
    LINKED_LIBS
        MLIRIR
    COMPILE_OPTS
      -fno-rtti
)

create_cudaq_unittest_check_target("DeviceUnitTests" "device-unit-tests")

add_cudaq_unittest("test_quake_synth" "quake-synth"
    SOURCES
        QuakeSynthTester.cpp
    LINKED_LIBS
        cudaq
        cudaq-operator
        cudaq-mlir-runtime
        cudaq-builder
        cudaq-common
        cudaq-platform-default
        cudaqMLIR
        nvqir-qpp 
        nvqir
        cudaq-em-default
    LINK_OPTS
        $<$<AND:$<CXX_COMPILER_ID:GNU>,$<NOT:$<PLATFORM_ID:Darwin>>>:${CUDAQ_FORCE_LINK_FLAG}>
    COMPILE_OPTS
)
