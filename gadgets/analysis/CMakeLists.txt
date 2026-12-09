# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

add_library(cudaq-gadgets-analysis lib/analysis.cpp)
add_library(cudaq::gadgets-analysis ALIAS cudaq-gadgets-analysis)
target_sources(cudaq-gadgets-analysis PUBLIC
  FILE_SET HEADERS
  BASE_DIRS include
  FILES include/cudaq/gadgets/analysis/analysis.h
)
target_link_libraries(cudaq-gadgets-analysis
  PUBLIC cudaq::gadgets-definitions cudaq::edem)
set_target_properties(cudaq-gadgets-analysis PROPERTIES
  EXPORT_NAME gadgets-analysis)
