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
#include "occurrence.h"
#include "storage.h"
#include "vocabulary.h"
#include <cstdint>

using namespace cudaq_gf2_private;
using namespace cudaq_edem_private;

namespace {
constexpr std::uint64_t no_wire = UINT64_MAX;
constexpr std::uint32_t unselected = UINT32_MAX;

// The diagram's wiring per code bundle, and one selection of its nodes.
// Bundles are numbered node by node; base[n] is the first bundle of node n.
struct tables {
  std::span<std::uint64_t> input_base, output_base;
  std::span<std::uint64_t> driver, consumer; // wire index, or no_wire
  std::span<std::uint32_t> position;         // node -> place in selected
  std::span<std::uint32_t> selected;         // increasing node indices
  std::span<std::uint8_t> reached;           // scratch for the convexity pass
  std::span<occurrence_info> info;           // per selected node
};

struct boundary_transfer {
  std::uint64_t input_offset = 0, output_offset = 0;
  std::uint32_t width = 0, source = 0;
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

bool valid_diagram(const cudaq_edem_diagram *diagram) {
  return diagram &&
         array_ok(diagram->nodes, diagram->node_count,
                  sizeof(*diagram->nodes)) &&
         array_ok(diagram->wires, diagram->wire_count, sizeof(*diagram->wires));
}

// Allocate the tables and fill in the wiring; with select, also the selection.
// nodes == NULL with a zero count selects every node.
cudaq_edem_status prepare(const cudaq_edem_diagram &diagram,
                          const std::uint32_t *nodes, std::uint32_t count,
                          bool select, allocation &storage, tables &t) {
  const std::uint32_t node_count = diagram.node_count;
  if (select) {
    if (!nodes && count)
      return CUDAQ_EDEM_INVALID_ARGUMENT;
    if (!nodes)
      count = node_count;
    if (!count || count > node_count)
      return CUDAQ_EDEM_INVALID_ARGUMENT;
    for (std::uint32_t k = 0; nodes && k < count; ++k)
      if (nodes[k] >= node_count || (k && nodes[k - 1] >= nodes[k]))
        return CUDAQ_EDEM_INVALID_ARGUMENT;
  } else {
    count = 0;
  }
  std::uint64_t input_bundles = 0, output_bundles = 0;
  for (std::uint32_t n = 0; n < node_count; ++n) {
    cudaq_edem_shape shape;
    EDEM_TRY(cudaq_edem_get_shape(&diagram.nodes[n], &shape));
    input_bundles += shape.input_code_count;
    output_bundles += shape.output_code_count;
  }
  const std::uint64_t selection = select ? node_count : 0;
  std::uint64_t bytes = 0;
  if (!reserve_scratch<std::uint64_t>(bytes, std::uint64_t{node_count} + 1) ||
      !reserve_scratch<std::uint64_t>(bytes, std::uint64_t{node_count} + 1) ||
      !reserve_scratch<std::uint64_t>(bytes, input_bundles) ||
      !reserve_scratch<std::uint64_t>(bytes, output_bundles) ||
      !reserve_scratch<std::uint32_t>(bytes, selection) ||
      !reserve_scratch<std::uint32_t>(bytes, count) ||
      !reserve_scratch<std::uint8_t>(bytes, selection) ||
      !reserve_scratch<occurrence_info>(bytes, count))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  EDEM_TRY(storage.reserve(bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena a{static_cast<std::byte *>(storage.data()), bytes};
  t.input_base = a.take<std::uint64_t>(std::uint64_t{node_count} + 1);
  t.output_base = a.take<std::uint64_t>(std::uint64_t{node_count} + 1);
  t.driver = a.take<std::uint64_t>(input_bundles);
  t.consumer = a.take<std::uint64_t>(output_bundles);
  t.position = a.take<std::uint32_t>(selection);
  t.selected = a.take<std::uint32_t>(count);
  t.reached = a.take<std::uint8_t>(selection);
  t.info = a.take<occurrence_info>(count);

  input_bundles = output_bundles = 0;
  for (std::uint32_t n = 0; n < node_count; ++n) {
    cudaq_edem_shape shape;
    EDEM_TRY(cudaq_edem_get_shape(&diagram.nodes[n], &shape));
    t.input_base[n] = input_bundles;
    t.output_base[n] = output_bundles;
    input_bundles += shape.input_code_count;
    output_bundles += shape.output_code_count;
  }
  t.input_base[node_count] = input_bundles;
  t.output_base[node_count] = output_bundles;
  std::fill(t.driver.begin(), t.driver.end(), no_wire);
  std::fill(t.consumer.begin(), t.consumer.end(), no_wire);
  for (std::uint64_t i = 0; i < diagram.wire_count; ++i) {
    const auto &wire = diagram.wires[i];
    if (wire.source >= wire.target || wire.target >= node_count ||
        wire.output >=
            t.output_base[wire.source + 1] - t.output_base[wire.source] ||
        wire.input >= t.input_base[wire.target + 1] - t.input_base[wire.target])
      return CUDAQ_EDEM_INVALID_CONTENT;
    auto &consumer = t.consumer[t.output_base[wire.source] + wire.output];
    auto &driver = t.driver[t.input_base[wire.target] + wire.input];
    if (consumer != no_wire || driver != no_wire)
      return CUDAQ_EDEM_INVALID_CONTENT;
    cudaq_edem_code_presentation left, right;
    EDEM_TRY(boundary_code(diagram.nodes[wire.source], CUDAQ_EDEM_OUTPUT,
                           wire.output, left));
    EDEM_TRY(boundary_code(diagram.nodes[wire.target], CUDAQ_EDEM_INPUT,
                           wire.input, right));
    if (!same_code(left, right))
      return CUDAQ_EDEM_INVALID_CONTENT;
    consumer = driver = i;
  }
  if (select) {
    std::fill(t.position.begin(), t.position.end(), unselected);
    for (std::uint32_t k = 0; k < count; ++k) {
      t.selected[k] = nodes ? nodes[k] : k;
      t.position[t.selected[k]] = k;
    }
  }
  return CUDAQ_EDEM_OK;
}

// No path leaves the selection and returns. Nodes are in topological order,
// so one pass marks the unselected nodes that a selected node reaches.
bool convex(const cudaq_edem_diagram &diagram, const tables &t) {
  std::fill(t.reached.begin(), t.reached.end(), std::uint8_t{0});
  for (std::uint32_t n = 0; n < diagram.node_count; ++n) {
    const bool inside = t.position[n] != unselected;
    for (auto b = t.input_base[n]; b < t.input_base[n + 1]; ++b) {
      if (t.driver[b] == no_wire)
        continue;
      const auto source = diagram.wires[t.driver[b]].source;
      if (inside && t.reached[source])
        return false;
      if (!inside && (t.position[source] != unselected || t.reached[source]))
        t.reached[n] = 1;
    }
  }
  return true;
}

// The selected node that drives input bundle p of selected node k, if any.
bool driven_inside(const cudaq_edem_diagram &diagram, const tables &t,
                   std::uint32_t k, std::uint32_t p,
                   const cudaq_edem_diagram_wire *&wire) {
  const auto index = t.driver[t.input_base[t.selected[k]] + p];
  if (index == no_wire)
    return false;
  wire = &diagram.wires[index];
  return t.position[wire->source] != unselected;
}

bool consumed_inside(const cudaq_edem_diagram &diagram, const tables &t,
                     std::uint32_t k, std::uint32_t p) {
  const auto index = t.consumer[t.output_base[t.selected[k]] + p];
  return index != no_wire &&
         t.position[diagram.wires[index].target] != unselected;
}

// Inject one basis bit at its source node and carry it along the stitched
// wires. A node whose inputs are all zero is skipped, since the map is
// linear. Outputs of every evaluated node are kept, because a later node may
// read any earlier one.
cudaq_edem_status evaluate_column(
    const cudaq_edem_diagram &diagram, const tables &t,
    const input_wire &source, std::uint32_t column,
    std::span<const output_wire> outputs,
    std::span<const std::uint64_t> node_outputs,
    std::span<const std::uint64_t> node_output_begin,
    std::span<const boundary_transfer> transfers,
    std::span<const std::uint64_t> output_start, std::span<std::uint8_t> input,
    std::span<std::uint8_t> output, std::span<std::uint8_t> live,
    std::span<std::uint8_t> response) {
  std::fill(response.begin(), response.end(), std::uint8_t{0});
  std::fill(live.begin(), live.end(), std::uint8_t{0});
  for (std::uint64_t k = source.occurrence; k < t.info.size(); ++k) {
    const auto &current = t.info[k];
    bool any = k == source.occurrence;
    std::fill_n(input.begin(), current.inputs, std::uint8_t{0});
    for (const auto &transfer :
         transfers.subspan(current.transfer_begin, current.transfer_count)) {
      if (!transfer.width || !live[transfer.source])
        continue;
      const auto *from = output.data() + transfer.output_offset;
      std::memcpy(input.data() + transfer.input_offset, from, transfer.width);
      any = any || std::memchr(from, 1, transfer.width);
    }
    if (!any)
      continue;
    if (k == source.occurrence)
      input[source.local_offset + column] = 1;
    auto *produced = output.data() + output_start[k];
    EDEM_TRY(cudaq_gf2_map_apply(&diagram.nodes[t.selected[k]].map,
                                 input.data(), current.inputs, produced,
                                 current.outputs));
    live[k] = 1;
    for (auto i = node_output_begin[k]; i < node_output_begin[k + 1]; ++i) {
      const auto &wire = outputs[node_outputs[i]];
      if (wire.width)
        std::memcpy(response.data() + wire.response_offset,
                    produced + wire.local_offset, wire.width);
    }
  }
  return CUDAQ_EDEM_OK;
}
} // namespace

cudaq_edem_status cudaq_edem_diagram_check(const cudaq_edem_diagram *diagram,
                                           const cudaq_gf2_memory *memory) {
  if (!valid_diagram(diagram) || !valid_allocator(scratch_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  allocation storage(scratch_allocator(memory));
  tables t;
  return prepare(*diagram, nullptr, 0, false, storage, t);
}

cudaq_edem_status
cudaq_edem_diagram_is_convex(const cudaq_edem_diagram *diagram,
                             const std::uint32_t *nodes, std::uint32_t count,
                             const cudaq_gf2_memory *memory,
                             std::uint32_t *result) {
  if (!valid_diagram(diagram) || !result || (count && !nodes) ||
      !valid_allocator(scratch_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  allocation storage(scratch_allocator(memory));
  tables t;
  if (!count) {
    // The empty set: check the diagram only.
    EDEM_TRY(prepare(*diagram, nullptr, 0, false, storage, t));
    *result = 1;
    return CUDAQ_EDEM_OK;
  }
  EDEM_TRY(prepare(*diagram, nodes, count, true, storage, t));
  *result = convex(*diagram, t);
  return CUDAQ_EDEM_OK;
}

cudaq_edem_status cudaq_edem_contract(const cudaq_edem_diagram *diagram,
                                      const std::uint32_t *nodes,
                                      std::uint32_t count,
                                      const cudaq_gf2_memory *memory,
                                      cudaq_gf2_owned_buffer *owner,
                                      cudaq_edem_view *result) {
  if (!valid_diagram(diagram) || !owner || !result || !empty_owner(*owner) ||
      !valid_allocator(scratch_allocator(memory)) ||
      !valid_allocator(result_allocator(memory)))
    return CUDAQ_EDEM_INVALID_ARGUMENT;
  allocation wiring(scratch_allocator(memory));
  tables t;
  EDEM_TRY(prepare(*diagram, nodes, count, true, wiring, t));
  if (!convex(*diagram, t))
    return CUDAQ_EDEM_INVALID_CONTENT;
  count = static_cast<std::uint32_t>(t.selected.size());
  const auto *values = diagram->nodes;

  std::uint64_t code_capacity = 0, faults = 0, groups = 0, detectors = 0,
                observables = 0, successes = 0, columns = 0, response_size = 0,
                max_input = 0, total_output = 0, transfer_count = 0,
                exposed_inputs = 0, exposed_outputs = 0;
  for (std::uint32_t k = 0; k < count; ++k) {
    auto &current = t.info[k];
    const auto &value = values[t.selected[k]];
    EDEM_TRY(describe(value, current));
    if (!add(code_capacity, current.code_count) ||
        !add(faults, current.shape.fault_ports_count) ||
        !add(detectors, current.shape.detector_ports_count) ||
        !add(observables, current.shape.observable_ports_count) ||
        !add(successes, current.shape.success_ports_count) ||
        !add(columns, current.faults) ||
        !add(response_size, current.free_outputs) ||
        !add(groups, current.groups) || !add(total_output, current.outputs))
      return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
    max_input = std::max(max_input, current.inputs);
    // An exposed bundle contributes its three wires as columns or rows.
    for (std::uint32_t p = 0; p < current.shape.input_code_count; ++p) {
      const cudaq_edem_diagram_wire *wire;
      if (driven_inside(*diagram, t, k, p, wire)) {
        if (!add(transfer_count, code_wire_count))
          return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
        continue;
      }
      ++exposed_inputs;
      for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
           ++kind) {
        std::uint32_t width;
        std::uint64_t offset;
        EDEM_TRY(location(value, CUDAQ_EDEM_INPUT, {kind, p}, width, offset));
        if (!add(columns, width))
          return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
      }
    }
    for (std::uint32_t p = 0; p < current.shape.output_code_count; ++p) {
      if (consumed_inside(*diagram, t, k, p))
        continue;
      ++exposed_outputs;
      for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
           ++kind) {
        std::uint32_t width;
        std::uint64_t offset;
        EDEM_TRY(location(value, CUDAQ_EDEM_OUTPUT, {kind, p}, width, offset));
        if (!add(response_size, width))
          return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
      }
    }
  }
  if (code_capacity > UINT32_MAX - free_type_count || faults > UINT32_MAX ||
      detectors > UINT32_MAX || observables > UINT32_MAX ||
      successes > UINT32_MAX ||
      detectors + observables + successes > UINT32_MAX ||
      exposed_inputs > UINT32_MAX / code_wire_count ||
      exposed_outputs > UINT32_MAX / code_wire_count)
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  std::uint64_t input_count = faults + code_wire_count * exposed_inputs;
  std::uint64_t output_count =
      detectors + observables + successes + code_wire_count * exposed_outputs;
  if (input_count > UINT32_MAX || output_count > UINT32_MAX ||
      (input_count && output_count > UINT32_MAX / input_count) ||
      columns > SIZE_MAX - input_count ||
      (columns + input_count &&
       output_count > SIZE_MAX / (columns + input_count)))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  // Like compose_chain, this reference path reserves one descriptor per
  // endpoint pair and evaluates each basis column twice: once to count
  // nonzeros, then to fill them.
  std::uint64_t block_count = input_count * output_count;
  std::uint64_t offset_count = output_count * (columns + input_count);
  std::uint64_t bytes = 0;
  if (!reserve_scratch<boundary_transfer>(bytes, transfer_count) ||
      !reserve_scratch<cudaq_edem_code_presentation>(bytes, code_capacity) ||
      !reserve_scratch<std::uint32_t>(bytes, exposed_inputs) ||
      !reserve_scratch<std::uint32_t>(bytes, exposed_outputs) ||
      !reserve_scratch<cudaq_edem_fault_distribution>(bytes, faults) ||
      !reserve_scratch<cudaq_edem_fault_group>(bytes, groups) ||
      !reserve_scratch<std::uint32_t>(bytes, detectors) ||
      !reserve_scratch<std::uint32_t>(bytes, observables) ||
      !reserve_scratch<std::uint32_t>(bytes, successes) ||
      !reserve_scratch<input_wire>(bytes, input_count) ||
      !reserve_scratch<output_wire>(bytes, output_count) ||
      !reserve_scratch<std::uint64_t>(bytes, output_count) ||
      !reserve_scratch<std::uint64_t>(bytes, std::uint64_t{count} + 1) ||
      !reserve_scratch<std::uint64_t>(bytes, count) ||
      !reserve_scratch<cudaq_edem_matrix_block>(bytes, block_count) ||
      !reserve_scratch<std::uint64_t>(bytes, offset_count) ||
      !reserve_scratch<std::uint8_t>(bytes, max_input) ||
      !reserve_scratch<std::uint8_t>(bytes, total_output) ||
      !reserve_scratch<std::uint8_t>(bytes, count) ||
      !reserve_scratch<std::uint8_t>(bytes, response_size))
    return CUDAQ_EDEM_INSUFFICIENT_CAPACITY;
  allocation workspace(scratch_allocator(memory));
  EDEM_TRY(workspace.reserve(bytes, CUDAQ_EDEM_PACKED_ALIGNMENT));
  arena a{static_cast<std::byte *>(workspace.data()), bytes};
  auto transfers = a.take<boundary_transfer>(transfer_count);
  auto codes = a.take<cudaq_edem_code_presentation>(code_capacity);
  auto input_codes = a.take<std::uint32_t>(exposed_inputs);
  auto output_codes = a.take<std::uint32_t>(exposed_outputs);
  auto distributions = a.take<cudaq_edem_fault_distribution>(faults);
  auto laws = a.take<cudaq_edem_fault_group>(groups);
  auto detector_ports_sizes = a.take<std::uint32_t>(detectors);
  auto observable_ports_sizes = a.take<std::uint32_t>(observables);
  auto success_ports_sizes = a.take<std::uint32_t>(successes);
  auto inputs = a.take<input_wire>(input_count);
  auto outputs = a.take<output_wire>(output_count);
  auto node_outputs = a.take<std::uint64_t>(output_count);
  auto node_output_begin = a.take<std::uint64_t>(std::uint64_t{count} + 1);
  auto output_start = a.take<std::uint64_t>(count);
  auto blocks = a.take<cudaq_edem_matrix_block>(block_count);
  auto offsets = a.take<std::uint64_t>(offset_count);
  auto input = a.take<std::uint8_t>(max_input);
  auto output = a.take<std::uint8_t>(total_output);
  auto live = a.take<std::uint8_t>(count);
  auto response = a.take<std::uint8_t>(response_size);

  auto code_index = [&](const cudaq_edem_code_presentation &code,
                        std::uint32_t code_count) {
    std::uint32_t i = 0;
    while (i < code_count && !same_name(codes[i], code))
      ++i;
    return i;
  };

  // Stitched wires, the code table and the fault laws of each occurrence.
  // Reusing a definition still creates distinct fault coordinates and laws.
  std::uint32_t code_count = 0;
  std::uint64_t fault_index = 0, group_index = 0, transfer_index = 0,
                output_offset = 0;
  for (std::uint32_t k = 0; k < count; ++k) {
    auto &current = t.info[k];
    const auto &value = values[t.selected[k]];
    output_start[k] = output_offset;
    output_offset += current.outputs;
    current.transfer_begin = transfer_index;
    for (std::uint32_t p = 0; p < current.shape.input_code_count; ++p) {
      const cudaq_edem_diagram_wire *wire;
      if (!driven_inside(*diagram, t, k, p, wire))
        continue;
      const auto from = t.position[wire->source];
      for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
           ++kind) {
        auto &transfer = transfers[transfer_index++];
        std::uint32_t output_width;
        EDEM_TRY(location(values[wire->source], CUDAQ_EDEM_OUTPUT,
                          {kind, wire->output}, output_width,
                          transfer.output_offset));
        EDEM_TRY(location(value, CUDAQ_EDEM_INPUT, {kind, p}, transfer.width,
                          transfer.input_offset));
        if (output_width != transfer.width)
          return CUDAQ_EDEM_INVALID_CONTENT;
        transfer.output_offset += output_start[from];
        transfer.source = from;
      }
    }
    current.transfer_count = transfer_index - current.transfer_begin;
    for (std::uint32_t p = 0; p < current.code_count; ++p) {
      cudaq_edem_code_presentation code;
      EDEM_TRY(cudaq_edem_get_code(&value, p, &code));
      const auto i = code_index(code, code_count);
      if (i == code_count)
        codes[code_count++] = code;
      else if (!same_code(codes[i], code))
        return CUDAQ_EDEM_INVALID_CONTENT;
    }
    const std::uint32_t input_bundles =
        current.shape.fault_ports_count + current.shape.input_code_count;
    for (std::uint32_t p = 0; p < input_bundles; ++p) {
      cudaq_gf2_bundle bundle;
      EDEM_TRY(
          cudaq_gf2_map_get_bundle(&value.map, CUDAQ_EDEM_INPUT, p, &bundle));
      if (bundle.type < current.code_count)
        continue;
      std::uint32_t width, law_count;
      EDEM_TRY(cudaq_edem_get_fault(&value, p, &width, &law_count));
      distributions[fault_index] = {
          width, law_count, law_count ? laws.data() + group_index : nullptr};
      for (std::uint32_t g = 0; g < law_count; ++g)
        EDEM_TRY(cudaq_edem_get_group(&value, p, g, &laws[group_index++]));
      auto &wire = inputs[fault_index];
      wire.endpoint = {CUDAQ_EDEM_FAULT,
                       static_cast<std::uint32_t>(fault_index)};
      wire.occurrence = k;
      EDEM_TRY(cudaq_gf2_map_get_wire(&value.map, CUDAQ_EDEM_INPUT, {p, 0},
                                      &wire.width, &wire.local_offset));
      ++fault_index;
    }
  }

  // Exposed input bundles, then the outputs: D, O and Success of every node,
  // then exposed output bundles.
  std::uint64_t in_index = faults;
  std::uint32_t exposed = 0;
  for (std::uint32_t k = 0; k < count; ++k) {
    const auto &value = values[t.selected[k]];
    for (std::uint32_t p = 0; p < t.info[k].shape.input_code_count; ++p) {
      const cudaq_edem_diagram_wire *wire;
      if (driven_inside(*diagram, t, k, p, wire))
        continue;
      cudaq_edem_code_presentation code;
      EDEM_TRY(boundary_code(value, CUDAQ_EDEM_INPUT, p, code));
      input_codes[exposed] = code_index(code, code_count);
      for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
           ++kind) {
        auto &wire_in = inputs[in_index++];
        wire_in.endpoint = {kind, exposed};
        wire_in.occurrence = k;
        EDEM_TRY(location(value, CUDAQ_EDEM_INPUT, {kind, p}, wire_in.width,
                          wire_in.local_offset));
      }
      ++exposed;
    }
  }
  std::uint64_t out_index = 0, response_offset = 0;
  for (std::uint32_t kind = CUDAQ_EDEM_DETECTOR; kind <= CUDAQ_EDEM_SUCCESS;
       ++kind) {
    auto sizes = kind == CUDAQ_EDEM_DETECTOR     ? detector_ports_sizes
                 : kind == CUDAQ_EDEM_OBSERVABLE ? observable_ports_sizes
                                                 : success_ports_sizes;
    std::uint32_t port = 0;
    for (std::uint32_t k = 0; k < count; ++k) {
      const auto &shape = t.info[k].shape;
      std::uint32_t n = kind == CUDAQ_EDEM_DETECTOR ? shape.detector_ports_count
                        : kind == CUDAQ_EDEM_OBSERVABLE
                            ? shape.observable_ports_count
                            : shape.success_ports_count;
      for (std::uint32_t p = 0; p < n; ++p) {
        auto &wire = outputs[out_index++];
        wire.endpoint = {kind, port};
        wire.occurrence = k;
        wire.response_offset = response_offset;
        EDEM_TRY(location(values[t.selected[k]], CUDAQ_EDEM_OUTPUT, {kind, p},
                          wire.width, wire.local_offset));
        sizes[port++] = wire.width;
        response_offset += wire.width;
      }
    }
  }
  exposed = 0;
  for (std::uint32_t k = 0; k < count; ++k) {
    const auto &value = values[t.selected[k]];
    for (std::uint32_t p = 0; p < t.info[k].shape.output_code_count; ++p) {
      if (consumed_inside(*diagram, t, k, p))
        continue;
      cudaq_edem_code_presentation code;
      EDEM_TRY(boundary_code(value, CUDAQ_EDEM_OUTPUT, p, code));
      output_codes[exposed] = code_index(code, code_count);
      for (std::uint32_t kind = CUDAQ_EDEM_VIRTUAL; kind <= CUDAQ_EDEM_LOGICAL;
           ++kind) {
        auto &wire = outputs[out_index++];
        wire.endpoint = {kind, exposed};
        wire.occurrence = k;
        wire.response_offset = response_offset;
        EDEM_TRY(location(value, CUDAQ_EDEM_OUTPUT, {kind, p}, wire.width,
                          wire.local_offset));
        response_offset += wire.width;
      }
      ++exposed;
    }
  }
  // The result's outputs grouped by the node that produces them.
  for (std::uint64_t o = 0; o < output_count; ++o)
    ++node_output_begin[outputs[o].occurrence + 1];
  for (std::uint32_t k = 0; k < count; ++k)
    node_output_begin[k + 1] += node_output_begin[k];
  for (std::uint64_t o = 0; o < output_count; ++o)
    node_outputs[node_output_begin[outputs[o].occurrence]++] = o;
  for (std::uint32_t k = count; k > 0; --k)
    node_output_begin[k] = node_output_begin[k - 1];
  node_output_begin[0] = 0;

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
      EDEM_TRY(evaluate_column(*diagram, t, inputs[i], column, outputs,
                               node_outputs, node_output_begin, transfers,
                               output_start, input, output, live, response));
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
      EDEM_TRY(evaluate_column(*diagram, t, inputs[i], column, outputs,
                               node_outputs, node_output_begin, transfers,
                               output_start, input, output, live, response));
      for (std::uint64_t o = 0; o < output_count; ++o) {
        auto &matrix = blocks[o * input_count + i].matrix;
        auto *indices = const_cast<std::uint32_t *>(matrix.row_indices);
        std::uint64_t position = matrix.column_offsets[column];
        for (std::uint32_t row = 0; row < outputs[o].width; ++row)
          if (response[outputs[o].response_offset + row])
            indices[position++] = row;
      }
    }
  cudaq_edem_description description{
      {static_cast<std::uint32_t>(exposed_inputs),
       static_cast<std::uint32_t>(exposed_outputs),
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
