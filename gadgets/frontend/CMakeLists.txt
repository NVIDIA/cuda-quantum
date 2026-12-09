# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

add_library(cudaq-gadgets-frontend lib/Core.cpp)
add_library(cudaq::gadgets-frontend ALIAS cudaq-gadgets-frontend)
target_sources(cudaq-gadgets-frontend PUBLIC
  FILE_SET HEADERS
  BASE_DIRS include
  FILES include/cudaq/gadgets/Core.h
)
target_compile_features(cudaq-gadgets-frontend PUBLIC c_std_11)
set_target_properties(cudaq-gadgets-frontend PROPERTIES
  EXPORT_NAME gadgets-frontend)
