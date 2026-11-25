/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma GCC visibility push(default)
#include "cudaq/edem/diagram.h"
#pragma GCC visibility pop
#include "allocation.h"
#include "storage.h"
#include "vocabulary.h"
#include "cudaq/edem/format.h"
#include <cstdint>

using namespace cudaq_gf2_private;
using namespace cudaq_edem_private;

#define EDEM_TRY(expression)                                                   \
  do {                                                                         \
    auto status_ = static_cast<cudaq_edem_status>(expression);                 \
    if (status_ != CUDAQ_EDEM_OK)                                              \
      return status_;                                                          \
  } while (false)

namespace {
// A checked EDEM view is its map, so a table of views is a table of maps.
static_assert(sizeof(cudaq_edem_view) == sizeof(cudaq_gf2_map_view) &&
              alignof(cudaq_edem_view) == alignof(cudaq_gf2_map_view));
static_assert(sizeof(cudaq_edem_packed_wire) == sizeof(cudaq_gf2_diagram_wire));
constexpr std::uint8_t magic[8] = {'C', 'Q', 'G', 'F', '2', 0, 0, 0};
constexpr std::uint32_t index_bits = 32;
constexpr std::uint32_t section_ids[] = {CUDAQ_EDEM_SECTION_REGISTRY,
                                         CUDAQ_EDEM_SECTION_NODES,
                                         CUDAQ_EDEM_SECTION_WIRES};
constexpr std::uint64_t section_count = std::size(section_ids);

bool valid_diagram(const cudaq_edem_diagram *diagram) {
  return diagram && array_ok(diagram->definitions, diagram->definition_count) &&
         array_ok(diagram->nodes, diagram->node_count) &&
         array_ok(diagram->wires, diagram->wire_count);
}

cudaq_gf2_diagram maps(const cudaq_edem_diagram &diagram) {
  return {diagram.definition_count,
          diagram.node_count,
          diagram.definitions ? &diagram.definitions->map : nullptr,
          diagram.nodes,
          diagram.wire_count,
          diagram.wires};
}

// A port's bundle and its place among the kinds of its side: fault ports
// before code bundles; detector, observable and success ports before code
// bundles.
constexpr std::uint32_t input_groups = 2, output_groups = 4;
cudaq_edem_status describe_port(const cudaq_edem_diagram &diagram,
                                cudaq_gf2_diagram_port port,
                                cudaq_edem_endpoint_direction direction,
                                const cudaq_edem_view *&value,
                                cudaq_gf2_bundle &bundle,
                                std::uint32_t &group) {
  if (port.node >= diagram.node_count ||
      diagram.nodes[port.node] >= diagram.definition_count)
    return CUDAQ_EDEM_INVALID_CONTENT;
  value = &diagram.definitions[diagram.nodes[port.node]];
  std::uint32_t codes;
  EDEM_TRY(cudaq_edem_get_code_count(value, &codes));
  if (cudaq_gf2_map_get_bundle(&value->map, direction, port.bundle, &bundle) !=
      CUDAQ_GF2_OK)
    return CUDAQ_EDEM_INVALID_CONTENT;
  if (bundle.type < codes) {
    group =
        direction == CUDAQ_EDEM_OUTPUT ? output_groups - 1 : input_groups - 1;
    return CUDAQ_EDEM_OK;
  }
  switch (free_kinds[bundle.type - codes]) {
  case CUDAQ_EDEM_OBSERVABLE:
    group = 1;
    break;
  case CUDAQ_EDEM_SUCCESS:
    group = 2;
    break;
  default: // a fault port on the input side, a detector port on the output
    group = 0;
  }
  return CUDAQ_EDEM_OK;
}

// The boundary of a contraction, each side grouped by kind; within a kind
// the given order is kept. starts[g] is where group g begins.
struct sorted_boundary {
  std::span<cudaq_gf2_diagram_port> inputs, outputs;
  std::uint32_t input_starts[input_groups + 1]{},
      output_starts[output_groups + 1]{};
};

cudaq_edem_status sort_side(const cudaq_edem_diagram &diagram,
                            cudaq_edem_endpoint_direction direction,
                            std::span<const cudaq_gf2_diagram_port> given,
                            std::span<cudaq_gf2_diagram_port> sorted,
                            std::span<std::uint32_t> starts) {
  const cudaq_edem_view *value;
  cudaq_gf2_bundle bundle;
  std::uint32_t group;
  std::fill(starts.begin(), starts.end(), 0);
  for (const auto port : given) {
    EDEM_TRY(describe_port(diagram, port, direction, value, bundle, group));
    ++starts[group + 1];
  }
  for (size_t g = 1; g < starts.size(); ++g)
    starts[g] += starts[g - 1];
  for (const auto port : given) {
    EDEM_TRY(describe_port(diagram, port, direction, value, bundle, group));
    sorted[starts[group]++] = port;
  }
  for (size_t g = starts.size() - 1; g > 0; --g)
    starts[g] = starts[g - 1];
  starts[0] = 0;
  return CUDAQ_EDEM_OK;
}

// Sort the given boundary, or the one that keeps everything when none is
// given. storage owns the lists.
cudaq_edem_status resolve_boundary(const cudaq_edem_diagram &diagram,
                                   const std::uint32_t *nodes,
                                   std::uint32_t count,
                                   const cudaq_gf2_boundary *boundary,
                                   const cudaq_gf2_memory *memory,
                                   allocation &storage, sorted_boundary &b) {
  const auto graph = maps(diagram);
  const cudaq_gf2_memory scratch{scratch_allocator(memory),
                                 scratch_allocator(memory)};
  cudaq_gf2_boundary all{};
  if (!boundary) {
    EDEM_TRY(cudaq_gf2_diagram_boundary(&graph, nodes, count, &scratch, nullptr,
                                        0, nullptr, 0, &all));
    boundary = &all;
  } else if (!array_ok(boundary->inputs, boundary->input_count) ||
             !array_ok(boundary->outputs, boundary->output_count)) {
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  }
  const std::uint64_t inputs = boundary->input_count,
                      outputs = boundary->output_count;
  if (inputs > UINT32_MAX || outputs > UINT32_MAX)
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  std::uint64_t bytes = 0;
  if (!reserve_scratch<cudaq_gf2_diagram_port>(bytes, inputs) ||
      !reserve_scratch<cudaq_gf2_diagram_port>(bytes, outputs) ||
      !reserve_scratch<cudaq_gf2_diagram_port>(bytes, inputs) ||
      !reserve_scratch<cudaq_gf2_diagram_port>(bytes, outputs))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  EDEM_TRY(storage.reserve(bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena a{static_cast<std::byte *>(storage.data()), bytes};
  b.inputs = a.take<cudaq_gf2_diagram_port>(inputs);
  b.outputs = a.take<cudaq_gf2_diagram_port>(outputs);
  std::span<const cudaq_gf2_diagram_port> given_inputs{
      boundary->inputs, static_cast<size_t>(inputs)},
      given_outputs{boundary->outputs, static_cast<size_t>(outputs)};
  if (boundary == &all) {
    auto listed_inputs = a.take<cudaq_gf2_diagram_port>(inputs);
    auto listed_outputs = a.take<cudaq_gf2_diagram_port>(outputs);
    EDEM_TRY(cudaq_gf2_diagram_boundary(&graph, nodes, count, &scratch,
                                        listed_inputs.data(), inputs,
                                        listed_outputs.data(), outputs, &all));
    given_inputs = listed_inputs;
    given_outputs = listed_outputs;
  }
  EDEM_TRY(sort_side(diagram, CUDAQ_EDEM_INPUT, given_inputs, b.inputs,
                     b.input_starts));
  return sort_side(diagram, CUDAQ_EDEM_OUTPUT, given_outputs, b.outputs,
                   b.output_starts);
}

bool same_name(const cudaq_edem_code_presentation &a,
               const cudaq_edem_code_presentation &b) {
  return name_compare(a.name, a.name_size, b.name, b.name_size) == 0;
}

std::uint64_t fingerprint(const cudaq_edem_view *definitions,
                          std::uint32_t count) {
  std::uint64_t hash = 14695981039346656037ull;
  auto add = [&](const void *data, std::uint64_t bytes) {
    auto *p = static_cast<const std::uint8_t *>(data);
    for (std::uint64_t i = 0; i < bytes; ++i)
      hash = (hash ^ p[i]) * 1099511628211ull;
  };
  add(&count, sizeof(count));
  for (std::uint32_t i = 0; i < count; ++i) {
    add(&definitions[i].map.size, sizeof(definitions[i].map.size));
    add(definitions[i].map.data, definitions[i].map.size);
  }
  return hash;
}

bool wire_before(const cudaq_gf2_diagram_wire &a,
                 const cudaq_gf2_diagram_wire &b) {
  return a.target.node < b.target.node ||
         (a.target.node == b.target.node && a.target.bundle < b.target.bundle);
}
} // namespace

cudaq_edem_status cudaq_edem_diagram_validate(const cudaq_edem_diagram *diagram,
                                              const cudaq_gf2_memory *memory) {
  if (!valid_diagram(diagram))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  const auto graph = maps(*diagram);
  return static_cast<cudaq_edem_status>(
      cudaq_gf2_diagram_validate(&graph, memory));
}

cudaq_edem_status
cudaq_edem_diagram_is_convex(const cudaq_edem_diagram *diagram,
                             const std::uint32_t *nodes, std::uint32_t count,
                             const cudaq_gf2_memory *memory,
                             std::uint32_t *result) {
  if (!valid_diagram(diagram))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  const auto graph = maps(*diagram);
  return static_cast<cudaq_edem_status>(
      cudaq_gf2_diagram_is_convex(&graph, nodes, count, memory, result));
}

cudaq_edem_status cudaq_edem_diagram_boundary(
    const cudaq_edem_diagram *diagram, const std::uint32_t *nodes,
    std::uint32_t count, const cudaq_gf2_memory *memory,
    cudaq_gf2_diagram_port *inputs, std::uint64_t input_capacity,
    cudaq_gf2_diagram_port *outputs, std::uint64_t output_capacity,
    cudaq_gf2_boundary *result) {
  if (!valid_diagram(diagram) || !result ||
      !valid_allocator(scratch_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  allocation storage(scratch_allocator(memory));
  sorted_boundary b;
  EDEM_TRY(
      resolve_boundary(*diagram, nodes, count, nullptr, memory, storage, b));
  if ((inputs && input_capacity < b.inputs.size()) ||
      (outputs && output_capacity < b.outputs.size()))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  if (inputs)
    std::copy(b.inputs.begin(), b.inputs.end(), inputs);
  if (outputs)
    std::copy(b.outputs.begin(), b.outputs.end(), outputs);
  *result = {b.inputs.size(), b.outputs.size(), inputs, outputs};
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_contract(const cudaq_edem_diagram *diagram,
                                      const std::uint32_t *nodes,
                                      std::uint32_t count,
                                      const cudaq_gf2_boundary *boundary,
                                      const cudaq_gf2_memory *memory,
                                      cudaq_gf2_owned_buffer *owner,
                                      cudaq_edem_view *result) {
  if (!valid_diagram(diagram) || !owner || !result || !empty_owner(*owner) ||
      !valid_allocator(scratch_allocator(memory)) ||
      !valid_allocator(result_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  allocation ports(scratch_allocator(memory));
  sorted_boundary b;
  EDEM_TRY(
      resolve_boundary(*diagram, nodes, count, boundary, memory, ports, b));

  // The linear part, with the bundles already in the EDEM's order.
  struct temporary {
    cudaq_gf2_owned_buffer owner{};
    ~temporary() { cudaq_gf2_owned_buffer_release(&owner); }
  } contracted;
  cudaq_gf2_map_view map;
  cudaq_gf2_map_shape map_shape;
  {
    const auto graph = maps(*diagram);
    const cudaq_gf2_boundary sorted{b.inputs.size(), b.outputs.size(),
                                    b.inputs.data(), b.outputs.data()};
    const cudaq_gf2_memory scratch{scratch_allocator(memory),
                                   scratch_allocator(memory)};
    EDEM_TRY(cudaq_gf2_diagram_contract(&graph, nodes, count, &sorted, &scratch,
                                        &contracted.owner, &map));
    EDEM_TRY(cudaq_gf2_map_get_shape(&map, &map_shape));
  }

  const std::uint32_t faults = b.input_starts[1],
                      input_codes = b.input_starts[2] - faults,
                      detectors = b.output_starts[1],
                      observables = b.output_starts[2] - detectors,
                      successes = b.output_starts[3] - b.output_starts[2],
                      free_outputs = b.output_starts[3],
                      output_codes = b.output_starts[4] - free_outputs;
  const cudaq_edem_view *value;
  cudaq_gf2_bundle bundle;
  std::uint32_t group;
  std::uint64_t groups = 0;
  for (std::uint32_t i = 0; i < faults; ++i) {
    std::uint32_t size, law_count;
    EDEM_TRY(describe_port(*diagram, b.inputs[i], CUDAQ_EDEM_INPUT, value,
                           bundle, group));
    EDEM_TRY(
        cudaq_edem_get_fault(value, b.inputs[i].bundle, &size, &law_count));
    groups += law_count;
  }
  std::uint64_t bytes = 0;
  if (!reserve_scratch<cudaq_edem_code_presentation>(
          bytes, std::uint64_t{input_codes} + output_codes) ||
      !reserve_scratch<std::uint32_t>(bytes, input_codes) ||
      !reserve_scratch<std::uint32_t>(bytes, output_codes) ||
      !reserve_scratch<cudaq_edem_fault_distribution>(bytes, faults) ||
      !reserve_scratch<cudaq_edem_fault_group>(bytes, groups) ||
      !reserve_scratch<std::uint32_t>(bytes, free_outputs) ||
      !reserve_scratch<cudaq_edem_matrix_block>(bytes, map_shape.block_count))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  allocation workspace(scratch_allocator(memory));
  EDEM_TRY(workspace.reserve(bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena a{static_cast<std::byte *>(workspace.data()), bytes};
  auto codes = a.take<cudaq_edem_code_presentation>(std::uint64_t{input_codes} +
                                                    output_codes);
  auto input_code_indices = a.take<std::uint32_t>(input_codes);
  auto output_code_indices = a.take<std::uint32_t>(output_codes);
  auto distributions = a.take<cudaq_edem_fault_distribution>(faults);
  auto laws = a.take<cudaq_edem_fault_group>(groups);
  auto sizes = a.take<std::uint32_t>(free_outputs);
  auto blocks = a.take<cudaq_edem_matrix_block>(map_shape.block_count);

  // Each listed fault port keeps its law. Reusing a definition still creates
  // distinct fault coordinates and laws.
  groups = 0;
  for (std::uint32_t i = 0; i < faults; ++i) {
    std::uint32_t size, law_count;
    EDEM_TRY(describe_port(*diagram, b.inputs[i], CUDAQ_EDEM_INPUT, value,
                           bundle, group));
    EDEM_TRY(
        cudaq_edem_get_fault(value, b.inputs[i].bundle, &size, &law_count));
    distributions[i] = {size, law_count,
                        law_count ? laws.data() + groups : nullptr};
    for (std::uint32_t g = 0; g < law_count; ++g)
      EDEM_TRY(
          cudaq_edem_get_group(value, b.inputs[i].bundle, g, &laws[groups++]));
  }
  for (std::uint32_t i = 0; i < free_outputs; ++i) {
    EDEM_TRY(describe_port(*diagram, b.outputs[i], CUDAQ_EDEM_OUTPUT, value,
                           bundle, group));
    sizes[i] = bundle.widths[0];
  }
  // The presentations of the listed code bundles, one per name.
  std::uint32_t code_count = 0;
  for (cudaq_edem_endpoint_direction direction = CUDAQ_EDEM_INPUT;
       direction <= CUDAQ_EDEM_OUTPUT; ++direction) {
    const bool output = direction == CUDAQ_EDEM_OUTPUT;
    const auto listed =
        output ? b.outputs.subspan(free_outputs) : b.inputs.subspan(faults);
    auto indices = output ? output_code_indices : input_code_indices;
    for (size_t i = 0; i < listed.size(); ++i) {
      cudaq_edem_code_presentation code;
      EDEM_TRY(
          describe_port(*diagram, listed[i], direction, value, bundle, group));
      EDEM_TRY(cudaq_edem_get_code(value, bundle.type, &code));
      std::uint32_t known = 0;
      while (known < code_count && !same_name(codes[known], code))
        ++known;
      if (known == code_count)
        codes[code_count++] = code;
      else if (codes[known].syndrome_count != code.syndrome_count ||
               codes[known].virtual_outcome_count !=
                   code.virtual_outcome_count ||
               codes[known].logical_qubit_count != code.logical_qubit_count)
        return CUDAQ_EDEM_INVALID_CONTENT;
      indices[i] = known;
    }
  }
  for (std::uint64_t i = 0; i < map_shape.block_count; ++i) {
    cudaq_gf2_map_matrix_block block;
    EDEM_TRY(cudaq_gf2_map_get_matrix_block(&map, i, &block));
    const std::uint32_t out = block.output.bundle, in = block.input.bundle;
    blocks[i].output =
        out < detectors ? cudaq_edem_endpoint{CUDAQ_EDEM_DETECTOR, out}
        : out < b.output_starts[2]
            ? cudaq_edem_endpoint{CUDAQ_EDEM_OBSERVABLE, out - detectors}
        : out < free_outputs
            ? cudaq_edem_endpoint{CUDAQ_EDEM_SUCCESS, out - b.output_starts[2]}
            : cudaq_edem_endpoint{CUDAQ_EDEM_VIRTUAL + block.output.wire,
                                  out - free_outputs};
    blocks[i].input =
        in < faults ? cudaq_edem_endpoint{CUDAQ_EDEM_FAULT, in}
                    : cudaq_edem_endpoint{CUDAQ_EDEM_VIRTUAL + block.input.wire,
                                          in - faults};
    blocks[i].matrix = block.matrix;
  }
  const cudaq_edem_description description{
      {input_codes, output_codes, faults, detectors, observables, successes},
      {code_count, codes.data()},
      input_code_indices.data(),
      output_code_indices.data(),
      distributions.data(),
      sizes.data(),
      sizes.data() + detectors,
      sizes.data() + b.output_starts[2],
      map_shape.block_count,
      blocks.data()};
  return cudaq_edem_construct(&description, memory, owner, result);
}

cudaq_edem_status
cudaq_edem_registry_fingerprint(const cudaq_edem_view *definitions,
                                std::uint32_t definition_count,
                                std::uint64_t *result) {
  if (!result || !array_ok(definitions, definition_count))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  for (std::uint32_t i = 0; i < definition_count; ++i)
    if (!definitions[i].map.data)
      return CUDAQ_EDEM_INVALID_ARGUMENT;
  *result = fingerprint(definitions, definition_count);
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_diagram_pack(const cudaq_edem_diagram *diagram,
                                          const cudaq_gf2_memory *memory,
                                          cudaq_gf2_owned_buffer *owner) {
  if (!owner || !empty_owner(*owner) ||
      !valid_allocator(result_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  EDEM_TRY(cudaq_edem_diagram_validate(diagram, memory));
  if (!little_endian())
    return CUDAQ_EDEM_UNSUPPORTED_VERSION;
  std::uint64_t registry;
  EDEM_TRY(cudaq_edem_registry_fingerprint(
      diagram->definitions, diagram->definition_count, &registry));

  // Header, the three payloads in section order, then the directory.
  const std::uint64_t counts[section_count] = {
      diagram->definition_count, diagram->node_count, diagram->wire_count};
  const std::uint64_t widths[section_count] = {
      sizeof(cudaq_edem_packed_registry), sizeof(std::uint32_t),
      sizeof(cudaq_edem_packed_wire)};
  cudaq_gf2_packed_header header{};
  cudaq_gf2_packed_section sections[section_count]{};
  std::uint64_t cursor = sizeof(header);
  for (std::uint64_t i = 0; i < section_count; ++i) {
    const std::uint64_t elements = i ? counts[i] : 1;
    if (elements > SIZE_MAX / widths[i])
      return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
    sections[i] = {section_ids[i], CUDAQ_GF2_SECTION_REQUIRED, counts[i],
                   elements * widths[i], 0};
    if (!reserve_payload(cursor, sections[i].bytes, sections[i].offset))
      return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  }
  std::memcpy(header.magic, magic, sizeof(magic));
  header.version = CUDAQ_EDEM_FORMAT_VERSION;
  header.kind = CUDAQ_EDEM_KIND_DIAGRAM;
  header.alignment = CUDAQ_EDEM_PACKED_ALIGNMENT;
  header.index_bits = index_bits;
  header.directory_count = section_count;
  header.directory_bytes = sizeof(sections);
  if (!reserve_packed<cudaq_gf2_packed_section>(cursor, section_count,
                                                header.directory_offset))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  header.size = cursor;

  allocation storage(result_allocator(memory));
  EDEM_TRY(storage.reserve(header.size, CUDAQ_EDEM_PACKED_ALIGNMENT));
  auto *data = static_cast<std::uint8_t *>(storage.data());
  std::memset(data, 0, header.size);
  std::memcpy(data, &header, sizeof(header));
  std::memcpy(data + header.directory_offset, sections, sizeof(sections));
  const cudaq_edem_packed_registry record{registry};
  std::memcpy(data + sections[0].offset, &record, sizeof(record));
  if (diagram->node_count)
    std::memcpy(data + sections[1].offset, diagram->nodes, sections[1].bytes);
  if (diagram->wire_count) {
    std::span wires(
        reinterpret_cast<cudaq_gf2_diagram_wire *>(data + sections[2].offset),
        static_cast<size_t>(diagram->wire_count));
    std::copy_n(diagram->wires, wires.size(), wires.begin());
    std::sort(wires.begin(), wires.end(), wire_before);
  }
  *owner = storage.relinquish();
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_diagram_read(const void *buffer,
                                          std::uint64_t bytes,
                                          const cudaq_edem_view *definitions,
                                          std::uint32_t definition_count,
                                          const cudaq_gf2_memory *memory,
                                          cudaq_edem_diagram *result) {
  if (!result || !buffer ||
      reinterpret_cast<uintptr_t>(buffer) % CUDAQ_EDEM_PACKED_ALIGNMENT ||
      bytes < sizeof(cudaq_gf2_packed_header) || bytes > SIZE_MAX ||
      !array_ok(definitions, definition_count))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  if (!little_endian())
    return CUDAQ_EDEM_UNSUPPORTED_VERSION;
  auto *data = static_cast<const std::uint8_t *>(buffer);
  const auto &header = *reinterpret_cast<const cudaq_gf2_packed_header *>(data);
  if (std::memcmp(header.magic, magic, sizeof(magic)) ||
      header.version != CUDAQ_EDEM_FORMAT_VERSION ||
      header.kind != CUDAQ_EDEM_KIND_DIAGRAM)
    return CUDAQ_EDEM_UNSUPPORTED_VERSION;
  if (header.size != bytes || header.alignment != CUDAQ_EDEM_PACKED_ALIGNMENT ||
      header.index_bits != index_bits || header.reserved ||
      header.directory_count != section_count ||
      header.directory_bytes !=
          section_count * sizeof(cudaq_gf2_packed_section) ||
      header.directory_offset % CUDAQ_EDEM_PACKED_ALIGNMENT ||
      header.directory_offset < sizeof(header) ||
      header.directory_offset > bytes ||
      header.directory_bytes != bytes - header.directory_offset)
    return CUDAQ_EDEM_INVALID_CONTENT;
  // Payloads follow the header in section order, without gaps other than
  // zero padding, and end at the directory.
  auto *sections = reinterpret_cast<const cudaq_gf2_packed_section *>(
      data + header.directory_offset);
  reader payloads{data, header.directory_offset, sizeof(header)};
  for (std::uint64_t i = 0; i < section_count; ++i)
    if (sections[i].id != section_ids[i] ||
        sections[i].flags != CUDAQ_GF2_SECTION_REQUIRED ||
        sections[i].count > UINT32_MAX ||
        !payloads.take_payload(sections[i].offset, sections[i].bytes))
      return CUDAQ_EDEM_INVALID_CONTENT;
  std::uint64_t end, aligned = payloads.cursor;
  if (!reserve_payload(aligned, 1, end) || end != header.directory_offset ||
      !zeros(data, payloads.cursor, header.directory_offset) ||
      sections[0].bytes != sizeof(cudaq_edem_packed_registry) ||
      sections[1].bytes != sections[1].count * sizeof(std::uint32_t) ||
      sections[2].bytes != sections[2].count * sizeof(cudaq_edem_packed_wire))
    return CUDAQ_EDEM_INVALID_CONTENT;

  std::uint64_t registry;
  EDEM_TRY(cudaq_edem_registry_fingerprint(definitions, definition_count,
                                           &registry));
  cudaq_edem_packed_registry record;
  std::memcpy(&record, data + sections[0].offset, sizeof(record));
  if (sections[0].count != definition_count || record.fingerprint != registry)
    return CUDAQ_EDEM_INVALID_CONTENT;
  const cudaq_edem_diagram diagram{
      definition_count,
      static_cast<std::uint32_t>(sections[1].count),
      definitions,
      reinterpret_cast<const std::uint32_t *>(data + sections[1].offset),
      sections[2].count,
      reinterpret_cast<const cudaq_gf2_diagram_wire *>(data +
                                                       sections[2].offset)};
  EDEM_TRY(cudaq_edem_diagram_validate(&diagram, memory));
  for (std::uint64_t i = 1; i < diagram.wire_count; ++i)
    if (!wire_before(diagram.wires[i - 1], diagram.wires[i]))
      return CUDAQ_EDEM_INVALID_CONTENT;
  *result = diagram;
  return CUDAQ_EDEM_OK;
}
