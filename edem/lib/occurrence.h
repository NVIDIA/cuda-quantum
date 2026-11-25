/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "storage.h"
#include "vocabulary.h"
#include "cudaq/edem/core.h"
#include <cstdint>

#define EDEM_TRY(expression)                                                   \
  do {                                                                         \
    auto status_ = static_cast<cudaq_edem_status>(expression);                 \
    if (status_ != CUDAQ_EDEM_OK)                                              \
      return status_;                                                          \
  } while (false)

// What serial composition and diagram contraction read from one occurrence.
namespace cudaq_edem_private {
struct occurrence_info {
  cudaq_edem_shape shape{};
  std::uint32_t code_count = 0;
  std::uint64_t inputs = 0, outputs = 0, faults = 0, free_outputs = 0;
  std::uint64_t groups = 0, transfer_begin = 0, transfer_count = 0;
};

inline cudaq_edem_status location(const cudaq_edem_view &value,
                                  cudaq_edem_endpoint_direction direction,
                                  cudaq_edem_endpoint endpoint,
                                  std::uint32_t &width, std::uint64_t &offset) {
  cudaq_gf2_wire wire;
  EDEM_TRY(cudaq_edem_resolve_endpoint(&value, direction, endpoint, &wire));
  EDEM_TRY(
      cudaq_gf2_map_get_wire(&value.map, direction, wire, &width, &offset));
  return CUDAQ_EDEM_OK;
}

inline cudaq_edem_status describe(const cudaq_edem_view &value,
                                  occurrence_info &info) {
  EDEM_TRY(cudaq_edem_get_shape(&value, &info.shape));
  EDEM_TRY(cudaq_edem_get_code_count(&value, &info.code_count));
  EDEM_TRY(cudaq_gf2_map_vector_sizes(&value.map, &info.inputs, &info.outputs));
  for (cudaq_edem_endpoint_direction direction = CUDAQ_EDEM_INPUT;
       direction <= CUDAQ_EDEM_OUTPUT; ++direction) {
    std::uint32_t count =
        direction == CUDAQ_EDEM_OUTPUT
            ? info.shape.detector_ports_count +
                  info.shape.observable_ports_count +
                  info.shape.success_ports_count + info.shape.output_code_count
            : info.shape.fault_ports_count + info.shape.input_code_count;
    for (std::uint32_t i = 0; i < count; ++i) {
      cudaq_gf2_bundle bundle;
      EDEM_TRY(cudaq_gf2_map_get_bundle(&value.map, direction, i, &bundle));
      if (bundle.type < info.code_count)
        continue;
      if (direction == CUDAQ_EDEM_OUTPUT) {
        info.free_outputs += bundle.widths[0];
      } else {
        std::uint32_t width, groups;
        EDEM_TRY(cudaq_edem_get_fault(&value, i, &width, &groups));
        info.faults += width;
        info.groups += groups;
      }
    }
  }
  return CUDAQ_EDEM_OK;
}

inline bool add(std::uint64_t &sum, std::uint64_t value) {
  if (value > SIZE_MAX - sum)
    return false;
  sum += value;
  return true;
}

inline bool same_name(const cudaq_edem_code_presentation &a,
                      const cudaq_edem_code_presentation &b) {
  return cudaq_gf2_private::name_compare(a.name, a.name_size, b.name,
                                         b.name_size) == 0;
}

inline bool same_code(const cudaq_edem_code_presentation &a,
                      const cudaq_edem_code_presentation &b) {
  return same_name(a, b) && a.syndrome_count == b.syndrome_count &&
         a.virtual_outcome_count == b.virtual_outcome_count &&
         a.logical_qubit_count == b.logical_qubit_count;
}

inline cudaq_edem_status boundary_code(const cudaq_edem_view &value,
                                       cudaq_edem_endpoint_direction direction,
                                       std::uint32_t index,
                                       cudaq_edem_code_presentation &code) {
  cudaq_gf2_wire wire;
  EDEM_TRY(cudaq_edem_resolve_endpoint(&value, direction,
                                       {CUDAQ_EDEM_VIRTUAL, index}, &wire));
  cudaq_gf2_bundle bundle;
  EDEM_TRY(
      cudaq_gf2_map_get_bundle(&value.map, direction, wire.bundle, &bundle));
  return cudaq_edem_get_code(&value, bundle.type, &code);
}
} // namespace cudaq_edem_private
