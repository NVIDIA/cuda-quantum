/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "cudaq/edem/diagram.h"
#include "cudaq/edem/owned.hpp"
#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define CUDAQ_EDEM_DIAGRAM_CPP_LOCAL __attribute__((visibility("hidden")))
#else
#define CUDAQ_EDEM_DIAGRAM_CPP_LOCAL
#endif

namespace cudaq::edem {
inline namespace v0 {

/// C++17 convenience over cudaq_edem_contract, with the same move-only,
/// consumer-local owner as construction and serial composition. nodes holds
/// strictly increasing node indices; nullptr with a zero count contracts the
/// whole diagram. A null boundary keeps everything. Failure preserves result.
[[nodiscard]] CUDAQ_EDEM_DIAGRAM_CPP_LOCAL inline cudaq_edem_status
contract(const cudaq_edem_diagram &diagram, const std::uint32_t *nodes,
         std::uint32_t count, const cudaq_gf2_boundary *boundary,
         PackedEDEM &result,
         const cudaq_gf2_memory *memory = nullptr) noexcept {
  cudaq_gf2_owned_buffer owner{};
  cudaq_edem_view view{};
  auto status = cudaq_edem_contract(&diagram, nodes, count, boundary, memory,
                                    &owner, &view);
  if (status == CUDAQ_EDEM_OK)
    status = PackedEDEM::adopt(owner, result, memory);
  cudaq_gf2_owned_buffer_release(&owner);
  return status;
}

} // namespace v0
} // namespace cudaq::edem

#undef CUDAQ_EDEM_DIAGRAM_CPP_LOCAL
