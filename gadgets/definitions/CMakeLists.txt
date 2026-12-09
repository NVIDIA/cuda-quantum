# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

add_library(cudaq-gadgets-definitions
  lib/Pauli.cpp
  lib/Utils.cpp
  lib/circuit/Instructions.cpp
  lib/circuit/Standard.cpp
  lib/codes/SubsystemCode.cpp
  lib/gadget/Gadget.cpp
  lib/noise/Noise.cpp)
add_library(cudaq::gadgets-definitions ALIAS cudaq-gadgets-definitions)
target_sources(cudaq-gadgets-definitions PUBLIC
  FILE_SET HEADERS
  BASE_DIRS include
  FILES include/cudaq/gadgets/Pauli.h
    include/cudaq/gadgets/Utils.h
    include/cudaq/gadgets/circuit/Circuit.h
    include/cudaq/gadgets/circuit/Instructions.h
    include/cudaq/gadgets/circuit/Standard.h
    include/cudaq/gadgets/codes/SubsystemCode.h
    include/cudaq/gadgets/gadget/Gadget.h
    include/cudaq/gadgets/noise/Noise.h
)
set_target_properties(cudaq-gadgets-definitions PROPERTIES
  EXPORT_NAME gadgets-definitions)
