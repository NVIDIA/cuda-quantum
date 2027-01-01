# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-braced-scalar-init")
endif()

add_cudaq_library(OptTransforms
  AddDeallocs.cpp
  AddMeasurements.cpp
  AddMetadata.cpp
  AggressiveInlining.cpp
  ApplyOpSpecialization.cpp
  ArgumentSynthesis.cpp
  BasisConversion.cpp
  BorrowChecking.cpp
  CableRoughIn.cpp
  ClassicalOptimization.cpp
  CliffordTAngle.cpp
  CliffordTSynthesis.cpp
  CombineMeasurements.cpp
  CombineQuantumAlloc.cpp
  CommutationAwareRewrite.cpp
  ConsolidateBroadcasts.cpp
  ConstantPropagation.cpp
  DeadQuantumElimination.cpp
  DeadStoreRemoval.cpp
  Decomposition.cpp
  DecompositionPatterns.cpp
  DecompositionPatternSelection.cpp
  DesugarCableOps.cpp
  DistributedDeviceCall.cpp
  EraseNoise.cpp
  EraseNopCalls.cpp
  EraseQEC.cpp
  EraseVectorCopyCtor.cpp
  EulerDecomposition.cpp
  ExpandControlNegations.cpp
  ExpandControlVeqs.cpp
  ExpandMeasurements.cpp
  ExpandVeqUses.cpp
  FactorQuantumAlloc.cpp
  Fuse1QToU3.cpp
  GenKernelExecution.cpp
  GenDeviceCodeLoader.cpp
  GetConcreteMatrix.cpp
  GlobalizeArrayValues.cpp
  HoistPhaseInvariantOps.cpp
  InjectImplicitOutput.cpp
  LambdaLifting.cpp
  LiftArrayAlloc.cpp
  LinearCtrlRelations.cpp
  LoopAnalysis.cpp
  LoopCableRotation.cpp
  LoopInductionFusion.cpp
  LoopNormalize.cpp
  LoopPeeling.cpp
  LoopUnroll.cpp
  LowerPhase.cpp
  LowerToCFG.cpp
  LowerUnwind.cpp
  Mapping.cpp
  MemToReg.cpp
  DependencyAnalysis.cpp
  MultiControlDecomposition.cpp
  NormalizeAtomicQuantumRegions.cpp
  NormalizePhasePlacement.cpp
  NormalizeSingleQubitCliffordT.cpp
  OutlinePartitions.cpp
  OutlineUnitaries.cpp
  PhaseFolding.cpp
  Pipelines.cpp
  PruneCtrlRelations.cpp
  PruneNegligibleRotations.cpp
  PyFrontendCleanup.cpp
  PySynthCallableBlockArgs.cpp
  QIRDeviceCall.cpp
  QuakePropagateMetadata.cpp
  QuakeSimplify.cpp
  QuakeSynthesizer.cpp
  RealtimeDeviceCall.cpp
  RefToVeqAlloc.cpp
  RegToMem.cpp
  ReplaceStateWithKernel.cpp
  ResetBeforeReuse.cpp
  ResourceCountPreprocess.cpp
  RunSemanticsHackery.cpp
  SROA.cpp
  ShrinkWrap.cpp
  SingleQubitChain.cpp
  SplitSpinTerms.cpp
  StackFramePrealloc.cpp
  StatePreparation.cpp
  StaticQubitTarget.cpp
  U3Synthesis.cpp
  UnitarySynthesis.cpp
  UnwindByDataFlow.cpp
  UpdateRegisterNames.cpp
  VariableCoalesce.cpp
  VerifyNoNoise.cpp
  VerifyProfileQuakeReferenceSemantics.cpp
  VerifyQuakeUnmappedProfile.cpp
  WiresToWiresets.cpp
  WriteAfterWriteElimination.cpp

  DEPENDS
    OptTransformsPassIncGen
    CCDialect
    QECDialect
    QuakeDialect
    
  LINK_LIBS PUBLIC
    CCDialect
    MLIRAnalysis
    MLIRIR
    MLIRTransforms
    OptAnalysis
    OptimBuilder
    QECDialect
    QuakeDialect
)

target_include_directories(OptTransforms SYSTEM
  PRIVATE ${CMAKE_SOURCE_DIR}/tpls/eigen
  PRIVATE ${CMAKE_SOURCE_DIR}/runtime
)

check_registered_mlir_lib(OptTransforms)

cudaq_target_link_libraries(OptTransforms PRIVATE cudaq-synth)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(CliffordTSynthesis.cpp PROPERTIES
    COMPILE_OPTIONS "-Wno-maybe-uninitialized")
endif()
