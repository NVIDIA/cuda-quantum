/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/gadgets/utils.h"
#include <string>
#include <unordered_map>

/// The wire named name: a unique wire, the same one each time for a name.
inline cudaq::gadgets::wire_id wire(const std::string &name) {
  static std::unordered_map<std::string, cudaq::gadgets::wire_id> wires;
  auto found = wires.find(name);
  if (found == wires.end())
    found = wires.emplace(name, cudaq::gadgets::get_unique_wire()).first;
  return found->second;
}

/// "a0"_w is wire("a0").
inline cudaq::gadgets::wire_id operator""_w(const char *name, std::size_t) {
  return wire(name);
}
