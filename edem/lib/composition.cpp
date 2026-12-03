/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/
#pragma GCC visibility push(default)
#include "cudaq/edem/composition.h"
#pragma GCC visibility pop
#include "allocation.h"
#include "storage.h"
#include "vocabulary.h"
#include "cudaq/edem/format.h"
#include <cstdint>
#include <math.h>

using namespace cudaq_gf2_private;
using namespace cudaq_edem_private;

#define EDEM_TRY(expression)                                                   \
  do {                                                                         \
    auto status_ = static_cast<cudaq_edem_status>(expression);                 \
    if (status_ != CUDAQ_EDEM_OK)                                              \
      return status_;                                                          \
  } while (false)

namespace {
struct occurrence_info {
  cudaq_edem_shape shape{};
  std::uint32_t code_count = 0;
  std::uint64_t inputs = 0, outputs = 0, faults = 0, free_outputs = 0;
  std::uint64_t groups = 0, transfer_begin = 0, transfer_count = 0;
};

struct boundary_transfer {
  std::uint64_t input_offset = 0, output_offset = 0;
  std::uint32_t width = 0;
};

struct input_wire {
  cudaq_edem_endpoint endpoint{};
  std::uint32_t occurrence = 0, width = 0;
  std::uint64_t local_offset = 0;
};

struct output_wire {
  cudaq_edem_endpoint endpoint{};
  std::uint32_t occurrence = 0, width = 0;
  std::uint64_t local_offset = 0, response_offset = 0;
};

cudaq_edem_status location(const cudaq_edem_view &value,
                           cudaq_edem_endpoint_direction direction,
                           cudaq_edem_endpoint endpoint, std::uint32_t &width,
                           std::uint64_t &offset) {
  cudaq_gf2_wire wire;
  EDEM_TRY(cudaq_edem_resolve_endpoint(&value, direction, endpoint, &wire));
  EDEM_TRY(
      cudaq_gf2_map_get_wire(&value.map, direction, wire, &width, &offset));
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status describe(const cudaq_edem_view &value,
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

bool add(std::uint64_t &sum, std::uint64_t value) {
  if (value > SIZE_MAX - sum)
    return false;
  sum += value;
  return true;
}

bool same_name(const cudaq_edem_code_presentation &a,
               const cudaq_edem_code_presentation &b) {
  return name_compare(a.name, a.name_size, b.name, b.name_size) == 0;
}

bool same_code(const cudaq_edem_code_presentation &a,
               const cudaq_edem_code_presentation &b) {
  return same_name(a, b) && a.syndrome_count == b.syndrome_count &&
         a.virtual_outcome_count == b.virtual_outcome_count &&
         a.logical_qubit_count == b.logical_qubit_count;
}

cudaq_edem_status boundary_code(const cudaq_edem_view &value,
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

cudaq_edem_status
evaluate_column(const cudaq_edem_view *values,
                std::span<const occurrence_info> info, const input_wire &source,
                std::uint32_t column, std::span<const output_wire> outputs,
                std::span<const boundary_transfer> transfers,
                std::span<std::uint8_t> input, std::span<std::uint8_t> output,
                std::span<std::uint8_t> response) {
  // Inject one basis bit at its source occurrence, then carry only connected
  // code-boundary outputs forward. Free responses are collected at the
  // occurrence that produces them; earlier occurrences cannot contribute.
  std::fill(response.begin(), response.end(), std::uint8_t{0});
  for (std::uint64_t t = source.occurrence; t < info.size(); ++t) {
    const auto &current = info[t];
    std::fill_n(input.begin(), current.inputs, std::uint8_t{0});
    if (t > source.occurrence) {
      for (const auto &transfer :
           transfers.subspan(current.transfer_begin, current.transfer_count))
        if (transfer.width)
          std::memcpy(input.data() + transfer.input_offset,
                      output.data() + transfer.output_offset, transfer.width);
    }
    if (t == source.occurrence)
      input[source.local_offset + column] = 1;
    EDEM_TRY(cudaq_gf2_map_apply(&values[t].map, input.data(), current.inputs,
                                 output.data(), current.outputs));
    for (const auto &wire : outputs)
      if (wire.occurrence == t && wire.width)
        std::memcpy(response.data() + wire.response_offset,
                    output.data() + wire.local_offset, wire.width);
  }
  return CUDAQ_EDEM_OK;
}

constexpr std::uint32_t unopened = UINT32_MAX;

// What one bundle of the source becomes in the result of open_inputs.
struct bundle_role {
  cudaq_edem_endpoint endpoint{}; // of its first wire
  std::uint32_t opened = 0;       // an input code bundle turned fault port
  std::uint32_t width = 0;        // all its wires together
};
} // namespace

cudaq_edem_status cudaq_edem_get_shape(const cudaq_edem_view *value,
                                       cudaq_edem_shape *result) {
  if (!value || !result)
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  cudaq_gf2_map_shape map;
  std::uint32_t code_count;
  EDEM_TRY(cudaq_gf2_map_get_shape(&value->map, &map));
  EDEM_TRY(cudaq_edem_get_code_count(value, &code_count));
  cudaq_edem_shape shape{};
  for (cudaq_edem_endpoint_direction direction = CUDAQ_EDEM_INPUT;
       direction <= CUDAQ_EDEM_OUTPUT; ++direction) {
    std::uint32_t count = direction == CUDAQ_EDEM_OUTPUT
                              ? map.output_bundle_count
                              : map.input_bundle_count;
    for (std::uint32_t i = 0; i < count; ++i) {
      cudaq_gf2_bundle bundle;
      EDEM_TRY(cudaq_gf2_map_get_bundle(&value->map, direction, i, &bundle));
      if (bundle.type < code_count) {
        if (direction == CUDAQ_EDEM_OUTPUT)
          ++shape.output_code_count;
        else
          ++shape.input_code_count;
      } else {
        switch (free_kinds[bundle.type - code_count]) {
        case CUDAQ_EDEM_DETECTOR:
          ++shape.detector_ports_count;
          break;
        case CUDAQ_EDEM_FAULT:
          ++shape.fault_ports_count;
          break;
        case CUDAQ_EDEM_OBSERVABLE:
          ++shape.observable_ports_count;
          break;
        case CUDAQ_EDEM_SUCCESS:
          ++shape.success_ports_count;
          break;
        }
      }
    }
  }
  *result = shape;
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_is_dem(const cudaq_edem_view *value,
                                    std::uint32_t *result) {
  if (!result)
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  cudaq_edem_shape shape;
  EDEM_TRY(cudaq_edem_get_shape(value, &shape));
  *result = !shape.input_code_count && !shape.output_code_count;
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_project_dem(const cudaq_edem_view *value,
                                         const cudaq_gf2_memory *memory,
                                         cudaq_gf2_owned_buffer *owner,
                                         cudaq_edem_dem_view *result) {
  if (!owner || !result || !empty_owner(*owner) ||
      !valid_allocator(scratch_allocator(memory)) ||
      !valid_allocator(result_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  std::uint32_t closed;
  EDEM_TRY(cudaq_edem_is_dem(value, &closed));
  if (!closed)
    return CUDAQ_EDEM_INVALID_CONTENT;
  allocation storage(result_allocator(memory));
  EDEM_TRY(storage.reserve(value->map.size, CUDAQ_EDEM_PACKED_ALIGNMENT));
  std::memcpy(storage.data(), value->map.data, value->map.size);
  cudaq_edem_dem_view view{{{storage.data(), value->map.size}}};
  *owner = storage.relinquish();
  *result = view;
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_compose_chain(const cudaq_edem_view *values,
                                           std::uint32_t count,
                                           const cudaq_gf2_memory *memory,
                                           cudaq_gf2_owned_buffer *owner,
                                           cudaq_edem_view *result) {
  if (!count || !array_ok(values, count, sizeof(*values)) || !owner ||
      !result || !empty_owner(*owner) ||
      !valid_allocator(scratch_allocator(memory)) ||
      !valid_allocator(result_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;

  std::uint64_t code_capacity = 0, faults = 0, groups = 0, detectors = 0,
                observables = 0, successes = 0, columns = 0, response_size = 0,
                max_input = 0, max_output = 0, transfer_count = 0;
  occurrence_info first{}, last{};
  for (std::uint32_t t = 0; t < count; ++t) {
    occurrence_info current;
    EDEM_TRY(describe(values[t], current));
    if (!t)
      first = current;
    last = current;
    if (!add(code_capacity, current.code_count) ||
        !add(faults, current.shape.fault_ports_count) ||
        !add(detectors, current.shape.detector_ports_count) ||
        !add(observables, current.shape.observable_ports_count) ||
        !add(successes, current.shape.success_ports_count) ||
        !add(columns, current.faults) ||
        !add(response_size, current.free_outputs) ||
        !add(groups, current.groups) ||
        (t && !add(transfer_count, 3ull * current.shape.input_code_count)))
      return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
    max_input = std::max(max_input, current.inputs);
    max_output = std::max(max_output, current.outputs);
  }
  if (!add(columns, first.inputs - first.faults) ||
      !add(response_size, last.outputs - last.free_outputs) ||
      code_capacity > UINT32_MAX - free_type_count || faults > UINT32_MAX ||
      detectors > UINT32_MAX || observables > UINT32_MAX ||
      successes > UINT32_MAX ||
      detectors + observables + successes > UINT32_MAX)
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  std::uint64_t input_count = faults + 3ull * first.shape.input_code_count;
  std::uint64_t output_count =
      detectors + observables + successes + 3ull * last.shape.output_code_count;
  if (input_count > UINT32_MAX || output_count > UINT32_MAX ||
      (input_count && output_count > UINT32_MAX / input_count) ||
      columns > SIZE_MAX - input_count ||
      (columns + input_count &&
       output_count > SIZE_MAX / (columns + input_count)))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  // This serial reference path reserves one descriptor per endpoint pair and
  // evaluates each basis column twice: once to count nonzeros, then to fill
  // them. Storage therefore includes Cartesian zero-block bookkeeping.
  std::uint64_t block_count = input_count * output_count;
  std::uint64_t offset_count = output_count * (columns + input_count);
  std::uint64_t bytes = 0;
  if (!reserve_scratch<occurrence_info>(bytes, count) ||
      !reserve_scratch<boundary_transfer>(bytes, transfer_count) ||
      !reserve_scratch<cudaq_edem_code_presentation>(bytes, code_capacity) ||
      !reserve_scratch<std::uint32_t>(bytes, first.shape.input_code_count) ||
      !reserve_scratch<std::uint32_t>(bytes, last.shape.output_code_count) ||
      !reserve_scratch<cudaq_edem_fault_distribution>(bytes, faults) ||
      !reserve_scratch<cudaq_edem_fault_group>(bytes, groups) ||
      !reserve_scratch<std::uint32_t>(bytes, detectors) ||
      !reserve_scratch<std::uint32_t>(bytes, observables) ||
      !reserve_scratch<std::uint32_t>(bytes, successes) ||
      !reserve_scratch<input_wire>(bytes, input_count) ||
      !reserve_scratch<output_wire>(bytes, output_count) ||
      !reserve_scratch<cudaq_edem_matrix_block>(bytes, block_count) ||
      !reserve_scratch<std::uint64_t>(bytes, offset_count) ||
      !reserve_scratch<std::uint8_t>(bytes, max_input) ||
      !reserve_scratch<std::uint8_t>(bytes, max_output) ||
      !reserve_scratch<std::uint8_t>(bytes, response_size))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  allocation workspace(scratch_allocator(memory));
  EDEM_TRY(workspace.reserve(bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena a{static_cast<std::byte *>(workspace.data()), bytes};
  auto info = a.take<occurrence_info>(count);
  auto transfers = a.take<boundary_transfer>(transfer_count);
  auto codes = a.take<cudaq_edem_code_presentation>(code_capacity);
  auto input_codes = a.take<std::uint32_t>(first.shape.input_code_count);
  auto output_codes = a.take<std::uint32_t>(last.shape.output_code_count);
  auto distributions = a.take<cudaq_edem_fault_distribution>(faults);
  auto laws = a.take<cudaq_edem_fault_group>(groups);
  auto detector_ports_sizes = a.take<std::uint32_t>(detectors);
  auto observable_ports_sizes = a.take<std::uint32_t>(observables);
  auto success_ports_sizes = a.take<std::uint32_t>(successes);
  auto inputs = a.take<input_wire>(input_count);
  auto outputs = a.take<output_wire>(output_count);
  auto blocks = a.take<cudaq_edem_matrix_block>(block_count);
  auto offsets = a.take<std::uint64_t>(offset_count);
  auto input = a.take<std::uint8_t>(max_input);
  auto output = a.take<std::uint8_t>(max_output);
  auto response = a.take<std::uint8_t>(response_size);

  // Resolve boundary compatibility and record fault laws per occurrence.
  // Reusing a definition still creates distinct fault coordinates and laws.
  std::uint32_t code_count = 0;
  std::uint64_t fault_index = 0, group_index = 0, transfer_index = 0;
  for (std::uint32_t t = 0; t < count; ++t) {
    EDEM_TRY(describe(values[t], info[t]));
    if (t) {
      if (info[t - 1].shape.output_code_count != info[t].shape.input_code_count)
        return CUDAQ_EDEM_INVALID_CONTENT;
      info[t].transfer_begin = transfer_index;
      for (std::uint32_t p = 0; p < info[t].shape.input_code_count; ++p) {
        cudaq_edem_code_presentation left, right;
        EDEM_TRY(boundary_code(values[t - 1], CUDAQ_EDEM_OUTPUT, p, left));
        EDEM_TRY(boundary_code(values[t], CUDAQ_EDEM_INPUT, p, right));
        if (!same_code(left, right))
          return CUDAQ_EDEM_INVALID_CONTENT;
        for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL;
             kind <= CUDAQ_EDEM_LOGICAL; ++kind) {
          auto &transfer = transfers[transfer_index++];
          std::uint32_t output_width;
          EDEM_TRY(location(values[t - 1], CUDAQ_EDEM_OUTPUT, {kind, p},
                            output_width, transfer.output_offset));
          EDEM_TRY(location(values[t], CUDAQ_EDEM_INPUT, {kind, p},
                            transfer.width, transfer.input_offset));
          if (output_width != transfer.width)
            return CUDAQ_EDEM_INVALID_CONTENT;
        }
      }
      info[t].transfer_count = transfer_index - info[t].transfer_begin;
    }
    for (std::uint32_t p = 0; p < info[t].code_count; ++p) {
      cudaq_edem_code_presentation code;
      EDEM_TRY(cudaq_edem_get_code(&values[t], p, &code));
      std::uint32_t i = 0;
      while (i < code_count && !same_name(codes[i], code))
        ++i;
      if (i == code_count)
        codes[code_count++] = code;
      else if (!same_code(codes[i], code))
        return CUDAQ_EDEM_INVALID_CONTENT;
    }
    const std::uint32_t input_bundles =
        info[t].shape.fault_ports_count + info[t].shape.input_code_count;
    for (std::uint32_t p = 0; p < input_bundles; ++p) {
      cudaq_gf2_bundle bundle;
      EDEM_TRY(cudaq_gf2_map_get_bundle(&values[t].map, CUDAQ_EDEM_INPUT, p,
                                        &bundle));
      if (bundle.type < info[t].code_count)
        continue;
      std::uint32_t width, law_count;
      EDEM_TRY(cudaq_edem_get_fault(&values[t], p, &width, &law_count));
      distributions[fault_index] = {
          width, law_count, law_count ? laws.data() + group_index : nullptr};
      for (std::uint32_t g = 0; g < law_count; ++g)
        EDEM_TRY(cudaq_edem_get_group(&values[t], p, g, &laws[group_index++]));
      auto &wire = inputs[fault_index];
      wire.endpoint = {CUDAQ_EDEM_FAULT,
                       static_cast<std::uint32_t>(fault_index)};
      wire.occurrence = t;
      EDEM_TRY(cudaq_gf2_map_get_wire(&values[t].map, CUDAQ_EDEM_INPUT, {p, 0},
                                      &wire.width, &wire.local_offset));
      ++fault_index;
    }
  }
  for (cudaq_edem_endpoint_direction direction = CUDAQ_EDEM_INPUT;
       direction <= CUDAQ_EDEM_OUTPUT; ++direction) {
    auto destination =
        direction == CUDAQ_EDEM_OUTPUT ? output_codes : input_codes;
    std::uint32_t t = direction == CUDAQ_EDEM_OUTPUT ? count - 1 : 0;
    for (std::uint32_t p = 0; p < destination.size(); ++p) {
      cudaq_edem_code_presentation code;
      EDEM_TRY(boundary_code(values[t], direction, p, code));
      for (std::uint32_t i = 0; i < code_count; ++i)
        if (same_name(codes[i], code)) {
          destination[p] = i;
          break;
        }
    }
  }
  std::uint64_t in_index = faults;
  for (std::uint32_t p = 0; p < first.shape.input_code_count; ++p)
    for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
         ++kind) {
      auto &wire = inputs[in_index++];
      wire.endpoint = {kind, p};
      EDEM_TRY(location(values[0], CUDAQ_EDEM_INPUT, wire.endpoint, wire.width,
                        wire.local_offset));
    }
  std::uint64_t out_index = 0, response_offset = 0;
  for (std::uint32_t kind = CUDAQ_EDEM_DETECTOR; kind <= CUDAQ_EDEM_SUCCESS;
       ++kind) {
    auto sizes = kind == CUDAQ_EDEM_DETECTOR     ? detector_ports_sizes
                 : kind == CUDAQ_EDEM_OBSERVABLE ? observable_ports_sizes
                                                 : success_ports_sizes;
    std::uint32_t port = 0;
    for (std::uint32_t t = 0; t < count; ++t) {
      std::uint32_t n =
          kind == CUDAQ_EDEM_DETECTOR     ? info[t].shape.detector_ports_count
          : kind == CUDAQ_EDEM_OBSERVABLE ? info[t].shape.observable_ports_count
                                          : info[t].shape.success_ports_count;
      for (std::uint32_t p = 0; p < n; ++p) {
        auto &wire = outputs[out_index++];
        wire.endpoint = {kind, port};
        wire.occurrence = t;
        wire.response_offset = response_offset;
        EDEM_TRY(location(values[t], CUDAQ_EDEM_OUTPUT, {kind, p}, wire.width,
                          wire.local_offset));
        sizes[port++] = wire.width;
        response_offset += wire.width;
      }
    }
  }
  for (std::uint32_t p = 0; p < last.shape.output_code_count; ++p)
    for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
         ++kind) {
      auto &wire = outputs[out_index++];
      wire.endpoint = {kind, p};
      wire.occurrence = count - 1;
      wire.response_offset = response_offset;
      EDEM_TRY(location(values[count - 1], CUDAQ_EDEM_OUTPUT, wire.endpoint,
                        wire.width, wire.local_offset));
      response_offset += wire.width;
    }

  std::uint64_t offset_index = 0;
  for (std::uint64_t o = 0; o < output_count; ++o)
    for (std::uint64_t i = 0; i < input_count; ++i) {
      blocks[o * input_count + i] = {outputs[o].endpoint,
                                     inputs[i].endpoint,
                                     {outputs[o].width, inputs[i].width, 0,
                                      offsets.data() + offset_index, nullptr}};
      offset_index += std::uint64_t{inputs[i].width} + 1;
    }
  std::uint64_t nonzeros = 0;
  for (std::uint64_t i = 0; i < input_count; ++i)
    for (std::uint32_t column = 0; column < inputs[i].width; ++column) {
      EDEM_TRY(evaluate_column(values, info, inputs[i], column, outputs,
                               transfers, input, output, response));
      for (std::uint64_t o = 0; o < output_count; ++o) {
        auto &matrix = blocks[o * input_count + i].matrix;
        std::uint64_t hits = 0;
        for (std::uint32_t row = 0; row < outputs[o].width; ++row)
          hits += response[outputs[o].response_offset + row] != 0;
        if (!add(nonzeros, hits))
          return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
        matrix.nonzeros += hits;
        const_cast<std::uint64_t *>(matrix.column_offsets)[column + 1] =
            matrix.nonzeros;
      }
    }
  std::uint64_t row_bytes = 0;
  if (!reserve_scratch<std::uint32_t>(row_bytes, nonzeros))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  allocation row_storage(scratch_allocator(memory));
  EDEM_TRY(row_storage.reserve(row_bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena rows_arena{static_cast<std::byte *>(row_storage.data()), row_bytes};
  auto rows = rows_arena.take<std::uint32_t>(nonzeros);
  std::uint64_t row_index = 0;
  for (auto &block : blocks) {
    block.matrix.row_indices =
        block.matrix.nonzeros ? rows.data() + row_index : nullptr;
    row_index += block.matrix.nonzeros;
  }
  for (std::uint64_t i = 0; i < input_count; ++i)
    for (std::uint32_t column = 0; column < inputs[i].width; ++column) {
      EDEM_TRY(evaluate_column(values, info, inputs[i], column, outputs,
                               transfers, input, output, response));
      for (std::uint64_t o = 0; o < output_count; ++o) {
        auto &matrix = blocks[o * input_count + i].matrix;
        auto *indices = const_cast<std::uint32_t *>(matrix.row_indices);
        std::uint64_t position = matrix.column_offsets[column];
        for (std::uint32_t row = 0; row < outputs[o].width; ++row)
          if (response[outputs[o].response_offset + row])
            indices[position++] = row;
      }
    }
  cudaq_edem_description description{{first.shape.input_code_count,
                                      last.shape.output_code_count,
                                      static_cast<std::uint32_t>(faults),
                                      static_cast<std::uint32_t>(detectors),
                                      static_cast<std::uint32_t>(observables),
                                      static_cast<std::uint32_t>(successes)},
                                     {code_count, codes.data()},
                                     input_codes.data(),
                                     output_codes.data(),
                                     distributions.data(),
                                     detector_ports_sizes.data(),
                                     observable_ports_sizes.data(),
                                     success_ports_sizes.data(),
                                     block_count,
                                     blocks.data()};
  return cudaq_edem_construct(&description, memory, owner, result);
}

cudaq_edem_status cudaq_edem_open_inputs(const cudaq_edem_view *value,
                                         const cudaq_edem_opening *openings,
                                         std::uint32_t count,
                                         const cudaq_gf2_memory *memory,
                                         cudaq_gf2_owned_buffer *owner,
                                         cudaq_edem_view *result) {
  if (!array_ok(openings, count) || !owner || !result || !empty_owner(*owner) ||
      !valid_allocator(scratch_allocator(memory)) ||
      !valid_allocator(result_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  cudaq_edem_shape shape;
  cudaq_gf2_map_shape map;
  std::uint32_t code_count;
  EDEM_TRY(cudaq_edem_get_shape(value, &shape));
  EDEM_TRY(cudaq_edem_get_code_count(value, &code_count));
  EDEM_TRY(cudaq_gf2_map_get_shape(&value->map, &map));
  if (count > shape.input_code_count ||
      count > UINT32_MAX - shape.fault_ports_count)
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  for (std::uint32_t j = 0; j < count; ++j)
    if (openings[j].input_code >= shape.input_code_count ||
        openings[j].reserved || !isfinite(openings[j].prior) ||
        openings[j].prior < 0 || openings[j].prior > 1)
      return CUDAQ_EDEM_INVALID_ARGUMENT;

  // First pass over the bundles and blocks: sizes of the description.
  const std::uint32_t faults = shape.fault_ports_count + count,
                      free_outputs = shape.detector_ports_count +
                                     shape.observable_ports_count +
                                     shape.success_ports_count;
  std::uint64_t groups = 0, indicators = 0, merged = 0, merged_columns = 0,
                merged_nonzeros = 0;
  std::uint32_t widest = 0;
  for (std::uint32_t i = 0; i < map.input_bundle_count; ++i) {
    cudaq_gf2_bundle bundle;
    EDEM_TRY(
        cudaq_gf2_map_get_bundle(&value->map, CUDAQ_EDEM_INPUT, i, &bundle));
    if (bundle.type < code_count)
      continue;
    std::uint32_t size, law_count;
    EDEM_TRY(cudaq_edem_get_fault(value, i, &size, &law_count));
    groups += law_count;
  }
  std::uint64_t bytes = 0, role_bytes = 0;
  if (!reserve_scratch<std::uint32_t>(role_bytes, shape.input_code_count) ||
      !reserve_scratch<bundle_role>(role_bytes, map.input_bundle_count) ||
      !reserve_scratch<bundle_role>(role_bytes, map.output_bundle_count))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  allocation role_storage(scratch_allocator(memory));
  EDEM_TRY(role_storage.reserve(role_bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena roles{static_cast<std::byte *>(role_storage.data()), role_bytes};
  auto slot = roles.take<std::uint32_t>(shape.input_code_count);
  auto inputs = roles.take<bundle_role>(map.input_bundle_count);
  auto outputs = roles.take<bundle_role>(map.output_bundle_count);
  std::fill(slot.begin(), slot.end(), unopened);
  for (std::uint32_t j = 0; j < count; ++j) {
    if (slot[openings[j].input_code] != unopened)
      return CUDAQ_EDEM_INVALID_ARGUMENT;
    slot[openings[j].input_code] = j;
  }
  // Fault ports keep their ordinals; opened bundles follow them; the other
  // input code bundles close ranks.
  std::uint32_t fault = 0, code = 0, kept = 0;
  for (std::uint32_t i = 0; i < map.input_bundle_count; ++i) {
    cudaq_gf2_bundle bundle;
    EDEM_TRY(
        cudaq_gf2_map_get_bundle(&value->map, CUDAQ_EDEM_INPUT, i, &bundle));
    if (bundle.type >= code_count) {
      inputs[i] = {{CUDAQ_EDEM_FAULT, fault++}, 0, bundle.widths[0]};
      continue;
    }
    std::uint64_t width = 0;
    for (std::uint32_t w = 0; w < code_wire_count; ++w)
      width += bundle.widths[w];
    if (width > UINT32_MAX)
      return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
    const std::uint32_t j = slot[code++];
    if (j == unopened) {
      inputs[i] = {{CUDAQ_EDEM_VIRTUAL, kept++}, 0, 0};
      continue;
    }
    inputs[i] = {{CUDAQ_EDEM_FAULT, shape.fault_ports_count + j},
                 1,
                 static_cast<std::uint32_t>(width)};
    indicators += width;
    groups += width != 0;
    widest = std::max(widest, inputs[i].width);
  }
  std::uint32_t ordinals[4] = {};
  for (std::uint32_t i = 0; i < map.output_bundle_count; ++i) {
    cudaq_gf2_bundle bundle;
    EDEM_TRY(
        cudaq_gf2_map_get_bundle(&value->map, CUDAQ_EDEM_OUTPUT, i, &bundle));
    const bool free_bundle = bundle.type >= code_count;
    const cudaq_edem_port_kind kind =
        free_bundle ? free_kinds[bundle.type - code_count] : CUDAQ_EDEM_VIRTUAL;
    const std::uint32_t which = kind == CUDAQ_EDEM_DETECTOR     ? 0
                                : kind == CUDAQ_EDEM_OBSERVABLE ? 1
                                : kind == CUDAQ_EDEM_SUCCESS    ? 2
                                                                : 3;
    outputs[i] = {{kind, ordinals[which]++}, 0, bundle.widths[0]};
  }
  // The blocks from one opened bundle into one output wire become one block.
  // Packed blocks are sorted by output wire, then input wire, so they are
  // adjacent.
  std::uint64_t block_count = 0;
  for (std::uint64_t i = 0, end; i < map.block_count; i = end) {
    cudaq_gf2_map_matrix_block first, block;
    EDEM_TRY(cudaq_gf2_map_get_matrix_block(&value->map, i, &first));
    end = i + 1;
    ++block_count;
    if (!inputs[first.input.bundle].opened)
      continue;
    ++merged;
    merged_columns += std::uint64_t{inputs[first.input.bundle].width} + 1;
    merged_nonzeros += first.matrix.nonzeros;
    for (; end < map.block_count; ++end) {
      EDEM_TRY(cudaq_gf2_map_get_matrix_block(&value->map, end, &block));
      if (block.output.bundle != first.output.bundle ||
          block.output.wire != first.output.wire ||
          block.input.bundle != first.input.bundle)
        break;
      merged_nonzeros += block.matrix.nonzeros;
    }
  }
  if (!reserve_scratch<cudaq_edem_code_presentation>(bytes, code_count) ||
      !reserve_scratch<std::uint32_t>(bytes, shape.input_code_count - count) ||
      !reserve_scratch<std::uint32_t>(bytes, shape.output_code_count) ||
      !reserve_scratch<cudaq_edem_fault_distribution>(bytes, faults) ||
      !reserve_scratch<cudaq_edem_fault_group>(bytes, groups) ||
      !reserve_scratch<std::uint32_t>(bytes, widest) ||
      !reserve_scratch<double>(bytes, indicators) ||
      !reserve_scratch<std::uint32_t>(bytes, free_outputs) ||
      !reserve_scratch<cudaq_edem_matrix_block>(bytes, block_count) ||
      !reserve_scratch<std::uint64_t>(bytes, merged_columns) ||
      !reserve_scratch<std::uint32_t>(bytes, merged_nonzeros))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  allocation workspace(scratch_allocator(memory));
  EDEM_TRY(workspace.reserve(bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena a{static_cast<std::byte *>(workspace.data()), bytes};
  auto codes = a.take<cudaq_edem_code_presentation>(code_count);
  auto input_codes = a.take<std::uint32_t>(shape.input_code_count - count);
  auto output_codes = a.take<std::uint32_t>(shape.output_code_count);
  auto distributions = a.take<cudaq_edem_fault_distribution>(faults);
  auto laws = a.take<cudaq_edem_fault_group>(groups);
  auto ids = a.take<std::uint32_t>(widest);
  auto priors = a.take<double>(indicators);
  auto sizes = a.take<std::uint32_t>(free_outputs);
  auto blocks = a.take<cudaq_edem_matrix_block>(block_count);
  auto offsets = a.take<std::uint64_t>(merged_columns);
  auto rows = a.take<std::uint32_t>(merged_nonzeros);

  for (std::uint32_t i = 0; i < code_count; ++i)
    EDEM_TRY(cudaq_edem_get_code(value, i, &codes[i]));
  // The indicators of every new port are 0, 1, ...: a prefix of one list.
  for (std::uint32_t i = 0; i < widest; ++i)
    ids[i] = i;
  groups = indicators = 0;
  for (std::uint32_t i = 0; i < map.input_bundle_count; ++i) {
    cudaq_gf2_bundle bundle;
    EDEM_TRY(
        cudaq_gf2_map_get_bundle(&value->map, CUDAQ_EDEM_INPUT, i, &bundle));
    const auto &role = inputs[i];
    if (role.endpoint.kind == CUDAQ_EDEM_VIRTUAL) {
      input_codes[role.endpoint.index] = bundle.type;
      continue;
    }
    auto &distribution = distributions[role.endpoint.index];
    if (!role.opened) {
      std::uint32_t size, law_count;
      EDEM_TRY(cudaq_edem_get_fault(value, i, &size, &law_count));
      distribution = {size, law_count,
                      law_count ? laws.data() + groups : nullptr};
      for (std::uint32_t g = 0; g < law_count; ++g)
        EDEM_TRY(cudaq_edem_get_group(value, i, g, &laws[groups++]));
      continue;
    }
    distribution = {role.width, role.width != 0, nullptr};
    if (!role.width)
      continue;
    std::fill_n(priors.begin() + indicators, role.width,
                openings[role.endpoint.index - shape.fault_ports_count].prior);
    laws[groups] = {CUDAQ_EDEM_INDEPENDENT, role.width, ids.data(),
                    priors.data() + indicators};
    distribution.groups = laws.data() + groups++;
    indicators += role.width;
  }
  std::uint32_t free_index = 0, code_index = 0;
  for (std::uint32_t kind :
       {CUDAQ_EDEM_DETECTOR, CUDAQ_EDEM_OBSERVABLE, CUDAQ_EDEM_SUCCESS})
    for (std::uint32_t i = 0; i < map.output_bundle_count; ++i)
      if (outputs[i].endpoint.kind == kind)
        sizes[free_index++] = outputs[i].width;
  for (std::uint32_t i = 0; i < map.output_bundle_count; ++i) {
    if (outputs[i].endpoint.kind != CUDAQ_EDEM_VIRTUAL)
      continue;
    cudaq_gf2_bundle bundle;
    EDEM_TRY(
        cudaq_gf2_map_get_bundle(&value->map, CUDAQ_EDEM_OUTPUT, i, &bundle));
    output_codes[code_index++] = bundle.type;
  }

  block_count = merged_columns = merged_nonzeros = 0;
  for (std::uint64_t i = 0, end; i < map.block_count; i = end) {
    cudaq_gf2_map_matrix_block block;
    EDEM_TRY(cudaq_gf2_map_get_matrix_block(&value->map, i, &block));
    end = i + 1;
    const auto &from = inputs[block.input.bundle];
    const auto &to = outputs[block.output.bundle];
    auto &placed = blocks[block_count++];
    placed.output = {to.endpoint.kind + block.output.wire, to.endpoint.index};
    if (!from.opened) {
      placed.input = {from.endpoint.kind + block.input.wire,
                      from.endpoint.index};
      placed.matrix = block.matrix;
      continue;
    }
    // Columns of V, then S, then L; a wire without a block is zero.
    cudaq_gf2_bundle bundle;
    EDEM_TRY(cudaq_gf2_map_get_bundle(&value->map, CUDAQ_EDEM_INPUT,
                                      block.input.bundle, &bundle));
    const cudaq_gf2_wire output = block.output;
    const std::uint32_t source = block.input.bundle, height = block.matrix.rows;
    auto *column_offsets = offsets.data() + merged_columns;
    auto *row_indices = rows.data() + merged_nonzeros;
    std::uint64_t nonzeros = 0, column = 0;
    end = i;
    for (std::uint32_t w = 0; w < code_wire_count; ++w) {
      bool present = false;
      if (end < map.block_count) {
        EDEM_TRY(cudaq_gf2_map_get_matrix_block(&value->map, end, &block));
        present = block.output.bundle == output.bundle &&
                  block.output.wire == output.wire &&
                  block.input.bundle == source && block.input.wire == w;
      }
      for (std::uint32_t c = 0; c < bundle.widths[w]; ++c)
        column_offsets[column++] =
            nonzeros + (present ? block.matrix.column_offsets[c] : 0);
      if (!present)
        continue;
      std::copy_n(block.matrix.row_indices, block.matrix.nonzeros,
                  row_indices + nonzeros);
      nonzeros += block.matrix.nonzeros;
      ++end;
    }
    column_offsets[column] = nonzeros;
    placed.input = from.endpoint;
    placed.matrix = {height, from.width, nonzeros, column_offsets, row_indices};
    merged_columns += column + 1;
    merged_nonzeros += nonzeros;
  }
  const cudaq_edem_description description{
      {shape.input_code_count - count, shape.output_code_count, faults,
       shape.detector_ports_count, shape.observable_ports_count,
       shape.success_ports_count},
      {code_count, codes.data()},
      input_codes.data(),
      output_codes.data(),
      distributions.data(),
      sizes.data(),
      sizes.data() + shape.detector_ports_count,
      sizes.data() + shape.detector_ports_count + shape.observable_ports_count,
      block_count,
      blocks.data()};
  return cudaq_edem_construct(&description, memory, owner, result);
}
