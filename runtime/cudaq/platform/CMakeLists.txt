# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

include(HandleLLVMOptions)
add_subdirectory(default)
if (CUDAQ_ENABLE_ORCA_BACKEND)
  add_subdirectory(orca)
endif()
if (CUDAQ_ENABLE_REST)
  add_subdirectory(mqpu)
endif()

add_subdirectory(fermioniq)

if (AWSSDK_ROOT AND CUDAQ_ENABLE_BRAKET_BACKEND)
  add_subdirectory(quera)
endif()

if (CUDAQ_ENABLE_PASQAL_BACKEND)
  add_subdirectory(pasqal)
endif()

option(CUDAQ_ENABLE_QDMI_BACKEND "Build the MQT Core QDMI target." OFF)
if (CUDAQ_ENABLE_QDMI_BACKEND)
  add_subdirectory(qdmi)
endif()
