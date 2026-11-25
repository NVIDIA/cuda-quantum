/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma GCC visibility push(default)
#include "cudaq/gf2/diagram.h"
#pragma GCC visibility pop
#include "allocation.h"
#include "csc_product.h"
#include "storage.h"
#include <cstdint>

using namespace cudaq_gf2_private;

#define GF2_TRY(expression)                                                    \
  do {                                                                         \
    auto status_ = (expression);                                               \
    if (status_ != CUDAQ_GF2_OK)                                               \
      return status_;                                                          \
  } while (false)

namespace {
constexpr std::uint64_t no_wire = UINT64_MAX;
constexpr std::uint32_t none = UINT32_MAX;

// Scratch whose size is not known up front: chunks from the scratch resource,
// handed out front to back and released together.
class pool {
  struct chunk {
    chunk *next;
    std::uint64_t bytes;
  };
  cudaq_gf2_allocator resource_;
  chunk *chunks_ = nullptr;
  std::byte *cursor_ = nullptr, *end_ = nullptr;
  std::uint64_t next_bytes_ = std::uint64_t{1} << 12;

  static std::uint64_t padded(std::uint64_t bytes) {
    return (bytes + scratch_alignment - 1) & ~(scratch_alignment - 1);
  }

public:
  explicit pool(cudaq_gf2_allocator resource) : resource_(resource) {}
  pool(const pool &) = delete;
  pool &operator=(const pool &) = delete;
  ~pool() {
    while (chunks_) {
      chunk *released = chunks_;
      chunks_ = released->next;
      resource_.deallocate(resource_.context, released, released->bytes,
                           scratch_alignment);
    }
  }
  // clear value-initializes the elements; otherwise the caller writes them.
  template <class T>
  cudaq_gf2_status take(std::uint64_t count, std::span<T> &out,
                        bool clear = true) {
    out = {};
    if (!count)
      return CUDAQ_GF2_OK;
    if (count > (SIZE_MAX - sizeof(chunk) - scratch_alignment) / sizeof(T))
      return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
    const std::uint64_t bytes = padded(count * sizeof(T));
    if (bytes > static_cast<std::uint64_t>(end_ - cursor_)) {
      const std::uint64_t size = std::max(next_bytes_, bytes + sizeof(chunk));
      void *data =
          resource_.allocate(resource_.context, size, scratch_alignment);
      if (!data)
        return CUDAQ_GF2_ALLOCATION_FAILED;
      if (reinterpret_cast<uintptr_t>(data) % scratch_alignment) {
        resource_.deallocate(resource_.context, data, size, scratch_alignment);
        return CUDAQ_GF2_INVALID_ARGUMENT;
      }
      chunks_ = ::new (data) chunk{chunks_, size};
      cursor_ = static_cast<std::byte *>(data) + sizeof(chunk);
      end_ = static_cast<std::byte *>(data) + size;
      if (next_bytes_ < (std::uint64_t{1} << 26))
        next_bytes_ *= 2;
    }
    auto *data = reinterpret_cast<T *>(cursor_);
    cursor_ += bytes;
    if (clear)
      for (std::uint64_t i = 0; i < count; ++i)
        ::new (static_cast<void *>(data + i)) T{};
    out = {data, static_cast<size_t>(count)};
    return CUDAQ_GF2_OK;
  }
  // Hand back the unused tail of the latest allocation.
  template <class T>
  void trim(std::span<T> latest, std::uint64_t used) {
    auto *begin = reinterpret_cast<std::byte *>(latest.data());
    if (begin && begin + padded(latest.size() * sizeof(T)) == cursor_)
      cursor_ = begin + padded(used * sizeof(T));
  }
};

// The wiring per bundle, and one selection of nodes. Bundles are numbered
// node by node; base[n] is the first bundle of node n.
struct tables {
  std::span<std::uint64_t> input_base, output_base;
  std::span<std::uint64_t> driver, consumer; // wire index, or no_wire
  std::span<std::uint32_t> position;         // node -> place in selected
  std::span<std::uint32_t> selected;         // increasing node indices
};

bool valid_diagram(const cudaq_gf2_diagram *diagram) {
  return diagram && array_ok(diagram->definitions, diagram->definition_count) &&
         array_ok(diagram->nodes, diagram->node_count) &&
         array_ok(diagram->wires, diagram->wire_count);
}

const cudaq_gf2_map_view &definition(const cudaq_gf2_diagram &diagram,
                                     std::uint32_t node) {
  return diagram.definitions[diagram.nodes[node]];
}

// Both ends are interface bundles of one type, with equal widths.
bool compatible(const cudaq_gf2_map_view &from, std::uint32_t output,
                const cudaq_gf2_map_view &to, std::uint32_t input) {
  cudaq_gf2_bundle a, b;
  cudaq_gf2_bundle_type s, t;
  if (cudaq_gf2_map_get_bundle(&from, CUDAQ_GF2_OUTPUT, output, &a) !=
          CUDAQ_GF2_OK ||
      cudaq_gf2_map_get_bundle(&to, CUDAQ_GF2_INPUT, input, &b) !=
          CUDAQ_GF2_OK ||
      cudaq_gf2_map_get_type(&from, a.type, &s) != CUDAQ_GF2_OK ||
      cudaq_gf2_map_get_type(&to, b.type, &t) != CUDAQ_GF2_OK)
    return false;
  return s.role == CUDAQ_GF2_INTERFACE && t.role == CUDAQ_GF2_INTERFACE &&
         s.wire_count == t.wire_count &&
         name_compare(s.name, s.name_size, t.name, t.name_size) == 0 &&
         (!s.wire_count ||
          !std::memcmp(a.widths, b.widths,
                       std::uint64_t{s.wire_count} * sizeof(*a.widths)));
}

// Fill in the wiring and check the diagram; with select, also the selection.
// nodes == NULL with a zero count selects every node.
cudaq_gf2_status prepare(const cudaq_gf2_diagram &diagram,
                         const std::uint32_t *nodes, std::uint32_t count,
                         bool select, pool &scratch, tables &t) {
  const std::uint32_t node_count = diagram.node_count;
  if (select) {
    if (!nodes && count)
      return CUDAQ_GF2_INVALID_ARGUMENT;
    if (!nodes)
      count = node_count;
    if (!count || count > node_count)
      return CUDAQ_GF2_INVALID_ARGUMENT;
    for (std::uint32_t k = 0; nodes && k < count; ++k)
      if (nodes[k] >= node_count || (k && nodes[k - 1] >= nodes[k]))
        return CUDAQ_GF2_INVALID_ARGUMENT;
  }
  GF2_TRY(scratch.take(std::uint64_t{node_count} + 1, t.input_base));
  GF2_TRY(scratch.take(std::uint64_t{node_count} + 1, t.output_base));
  std::uint64_t inputs = 0, outputs = 0;
  for (std::uint32_t n = 0; n < node_count; ++n) {
    if (diagram.nodes[n] >= diagram.definition_count)
      return CUDAQ_GF2_INVALID_CONTENT;
    cudaq_gf2_map_shape shape;
    GF2_TRY(cudaq_gf2_map_get_shape(&definition(diagram, n), &shape));
    t.input_base[n] = inputs;
    t.output_base[n] = outputs;
    inputs += shape.input_bundle_count;
    outputs += shape.output_bundle_count;
  }
  t.input_base[node_count] = inputs;
  t.output_base[node_count] = outputs;
  GF2_TRY(scratch.take(inputs, t.driver, false));
  GF2_TRY(scratch.take(outputs, t.consumer, false));
  std::fill(t.driver.begin(), t.driver.end(), no_wire);
  std::fill(t.consumer.begin(), t.consumer.end(), no_wire);
  for (std::uint64_t i = 0; i < diagram.wire_count; ++i) {
    const auto &wire = diagram.wires[i];
    if (wire.source.node >= wire.target.node ||
        wire.target.node >= node_count ||
        wire.source.bundle >= t.output_base[wire.source.node + 1] -
                                  t.output_base[wire.source.node] ||
        wire.target.bundle >=
            t.input_base[wire.target.node + 1] - t.input_base[wire.target.node])
      return CUDAQ_GF2_INVALID_CONTENT;
    auto &consumer =
        t.consumer[t.output_base[wire.source.node] + wire.source.bundle];
    auto &driver =
        t.driver[t.input_base[wire.target.node] + wire.target.bundle];
    if (consumer != no_wire || driver != no_wire ||
        !compatible(definition(diagram, wire.source.node), wire.source.bundle,
                    definition(diagram, wire.target.node), wire.target.bundle))
      return CUDAQ_GF2_INVALID_CONTENT;
    consumer = driver = i;
  }
  if (select) {
    GF2_TRY(scratch.take(node_count, t.position, false));
    GF2_TRY(scratch.take(count, t.selected, false));
    std::fill(t.position.begin(), t.position.end(), none);
    for (std::uint32_t k = 0; k < count; ++k) {
      t.selected[k] = nodes ? nodes[k] : k;
      t.position[t.selected[k]] = k;
    }
  }
  return CUDAQ_GF2_OK;
}

// No path leaves the selection and returns. Nodes are in topological order,
// so one pass marks the unselected nodes that a selected node reaches.
cudaq_gf2_status convex(const cudaq_gf2_diagram &diagram, const tables &t,
                        pool &scratch, bool &result) {
  std::span<std::uint8_t> reached;
  GF2_TRY(scratch.take(diagram.node_count, reached));
  result = false;
  for (std::uint32_t n = 0; n < diagram.node_count; ++n) {
    const bool inside = t.position[n] != none;
    for (auto b = t.input_base[n]; b < t.input_base[n + 1]; ++b) {
      if (t.driver[b] == no_wire)
        continue;
      const auto source = diagram.wires[t.driver[b]].source.node;
      if (inside && reached[source])
        return CUDAQ_GF2_OK;
      if (!inside && (t.position[source] != none || reached[source]))
        reached[n] = 1;
    }
  }
  result = true;
  return CUDAQ_GF2_OK;
}

// The node of the selection that drives an input bundle or consumes an output
// bundle, if there is one.
bool bound_inside(const cudaq_gf2_diagram &diagram, const tables &t, bool input,
                  std::uint64_t bundle) {
  const auto index = input ? t.driver[bundle] : t.consumer[bundle];
  if (index == no_wire)
    return false;
  const auto &wire = diagram.wires[index];
  return t.position[input ? wire.source.node : wire.target.node] != none;
}

// The bundles of the selection that no node of it drives (or consumes), in
// node order, then bundle order. A null list is counted only.
std::uint64_t exposed(const cudaq_gf2_diagram &diagram, const tables &t,
                      bool input, cudaq_gf2_diagram_port *list) {
  const auto &base = input ? t.input_base : t.output_base;
  std::uint64_t count = 0;
  for (const std::uint32_t n : t.selected)
    for (auto b = base[n]; b < base[n + 1]; ++b)
      if (!bound_inside(diagram, t, input, b)) {
        if (list)
          list[count] = {n, static_cast<std::uint32_t>(b - base[n])};
        ++count;
      }
  return count;
}

bool is_identity(const cudaq_gf2_csc_view &m) {
  if (m.rows != m.columns || m.nonzeros != m.columns)
    return false;
  for (std::uint64_t c = 0; c < m.columns; ++c)
    if (m.column_offsets[c] != c || m.row_indices[c] != c)
      return false;
  return true;
}

// The value on one wire as a sparse row of blocks: for each wire of a
// boundary input that reaches it, the matrix from that wire.
struct cell {
  cudaq_gf2_csc_view matrix;
  std::uint32_t column; // wire of a boundary input, numbered over all of them
  std::uint32_t identity;
};
struct signal {
  const cell *cells = nullptr;
  std::uint64_t count = 0;
};
// One product to add into an output wire: a block of the node times a cell
// of one of its input wires.
struct term {
  cudaq_gf2_csc_view block;
  const cell *source;
  std::uint32_t column, identity;
};

// One forward pass over the selected nodes. Every wire holds a signal; a node
// multiplies its blocks into the signals on its input wires. An identity
// factor passes the other factor on by reference.
struct contraction {
  const cudaq_gf2_diagram &diagram;
  const tables &t;
  pool &scratch;
  std::span<const cudaq_gf2_diagram_port> inputs, outputs;
  std::span<std::uint32_t> input_slot;   // input bundle -> place in inputs
  std::span<std::uint8_t> needed;        // output bundle is listed or consumed
  std::span<std::uint64_t> column_base;  // boundary input -> its first column
  std::span<cudaq_gf2_wire> column_wire; // column -> (boundary input, wire)
  std::span<cell> entry;                 // the identity on each column
  std::span<std::uint64_t> first_signal; // output bundle -> its first signal
  std::span<signal> signals;
  std::span<std::span<std::uint8_t>> identity; // definition -> flag per block
  std::span<std::uint8_t> flagged;             // definition has its flags
  std::span<std::uint8_t> marks;
  std::span<term> terms;

  cudaq_gf2_status index_boundary();
  cudaq_gf2_status index_wires();
  signal input_signal(std::uint32_t node, cudaq_gf2_wire wire) const;
  cudaq_gf2_status multiply(const term &factor, cudaq_gf2_csc_view &product,
                            std::uint32_t &identity_product);
  cudaq_gf2_status add(cudaq_gf2_csc_view &total,
                       const cudaq_gf2_csc_view &next);
  cudaq_gf2_status evaluate(std::uint32_t node);
  cudaq_gf2_status assemble(const cudaq_gf2_memory *memory,
                            cudaq_gf2_owned_buffer *owner,
                            cudaq_gf2_map_view *result);
};

// Check the boundary against the selection and record where each listed
// bundle sits in it.
cudaq_gf2_status contraction::index_boundary() {
  if (inputs.size() > UINT32_MAX || outputs.size() > UINT32_MAX ||
      inputs.size() + outputs.size() > UINT32_MAX)
    return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
  GF2_TRY(scratch.take(t.driver.size(), input_slot, false));
  GF2_TRY(scratch.take(t.consumer.size(), needed));
  std::fill(input_slot.begin(), input_slot.end(), none);
  for (std::uint32_t j = 0; j < inputs.size(); ++j) {
    const auto port = inputs[j];
    if (port.node >= diagram.node_count || t.position[port.node] == none ||
        port.bundle >= t.input_base[port.node + 1] - t.input_base[port.node])
      return CUDAQ_GF2_INVALID_CONTENT;
    const auto bundle = t.input_base[port.node] + port.bundle;
    if (input_slot[bundle] != none || bound_inside(diagram, t, true, bundle))
      return CUDAQ_GF2_INVALID_CONTENT;
    input_slot[bundle] = j;
  }
  for (const auto port : outputs) {
    if (port.node >= diagram.node_count || t.position[port.node] == none ||
        port.bundle >= t.output_base[port.node + 1] - t.output_base[port.node])
      return CUDAQ_GF2_INVALID_CONTENT;
    auto &listed = needed[t.output_base[port.node] + port.bundle];
    if (listed)
      return CUDAQ_GF2_INVALID_CONTENT;
    listed = 1;
  }
  for (const std::uint32_t n : t.selected)
    for (auto b = t.output_base[n]; b < t.output_base[n + 1]; ++b)
      if (bound_inside(diagram, t, false, b))
        needed[b] = 1;
  return CUDAQ_GF2_OK;
}

// Number the wires of the boundary inputs (the result's columns) and the
// output wires of the selected nodes, and size the shared scratch.
cudaq_gf2_status contraction::index_wires() {
  GF2_TRY(scratch.take(inputs.size() + 1, column_base, false));
  std::uint64_t columns = 0;
  for (std::uint64_t j = 0; j < inputs.size(); ++j) {
    cudaq_gf2_bundle bundle;
    cudaq_gf2_bundle_type type;
    const auto &value = definition(diagram, inputs[j].node);
    GF2_TRY(cudaq_gf2_map_get_bundle(&value, CUDAQ_GF2_INPUT, inputs[j].bundle,
                                     &bundle));
    GF2_TRY(cudaq_gf2_map_get_type(&value, bundle.type, &type));
    column_base[j] = columns;
    columns += type.wire_count;
  }
  column_base[inputs.size()] = columns;
  if (columns > UINT32_MAX)
    return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
  GF2_TRY(scratch.take(columns, column_wire, false));
  GF2_TRY(scratch.take(columns, entry, false));
  std::uint32_t widest = 0;
  for (std::uint32_t j = 0; j < inputs.size(); ++j) {
    cudaq_gf2_bundle bundle;
    GF2_TRY(cudaq_gf2_map_get_bundle(&definition(diagram, inputs[j].node),
                                     CUDAQ_GF2_INPUT, inputs[j].bundle,
                                     &bundle));
    for (auto c = column_base[j]; c < column_base[j + 1]; ++c) {
      const auto wire = static_cast<std::uint32_t>(c - column_base[j]);
      column_wire[c] = {j, wire};
      entry[c] = {{bundle.widths[wire], bundle.widths[wire],
                   bundle.widths[wire], nullptr, nullptr},
                  static_cast<std::uint32_t>(c),
                  1};
      widest = std::max(widest, bundle.widths[wire]);
    }
  }
  // Every identity is a prefix of the widest one.
  std::span<std::uint64_t> offsets;
  std::span<std::uint32_t> indices;
  GF2_TRY(scratch.take(std::uint64_t{widest} + 1, offsets, false));
  GF2_TRY(scratch.take(widest, indices, false));
  for (std::uint64_t i = 0; i <= widest; ++i)
    offsets[i] = i;
  for (std::uint32_t i = 0; i < widest; ++i)
    indices[i] = i;
  for (auto &identity_cell : entry) {
    identity_cell.matrix.column_offsets = offsets.data();
    identity_cell.matrix.row_indices = indices.data();
  }

  GF2_TRY(scratch.take(t.consumer.size(), first_signal, false));
  std::uint64_t wires = 0;
  std::uint32_t tallest = 0;
  for (const std::uint32_t n : t.selected) {
    const auto &value = definition(diagram, n);
    for (auto b = t.output_base[n]; b < t.output_base[n + 1]; ++b) {
      cudaq_gf2_bundle bundle;
      cudaq_gf2_bundle_type type;
      GF2_TRY(cudaq_gf2_map_get_bundle(
          &value, CUDAQ_GF2_OUTPUT,
          static_cast<std::uint32_t>(b - t.output_base[n]), &bundle));
      GF2_TRY(cudaq_gf2_map_get_type(&value, bundle.type, &type));
      first_signal[b] = wires;
      wires += type.wire_count;
      for (std::uint32_t w = 0; needed[b] && w < type.wire_count; ++w)
        tallest = std::max(tallest, bundle.widths[w]);
    }
  }
  GF2_TRY(scratch.take(wires, signals));
  GF2_TRY(scratch.take(tallest, marks));
  GF2_TRY(scratch.take(diagram.definition_count, identity));
  GF2_TRY(scratch.take(diagram.definition_count, flagged));
  return CUDAQ_GF2_OK;
}

signal contraction::input_signal(std::uint32_t node,
                                 cudaq_gf2_wire wire) const {
  const auto bundle = t.input_base[node] + wire.bundle;
  if (input_slot[bundle] != none)
    return {&entry[column_base[input_slot[bundle]] + wire.wire], 1};
  if (!bound_inside(diagram, t, true, bundle))
    return {};
  const auto source = diagram.wires[t.driver[bundle]].source;
  return signals[first_signal[t.output_base[source.node] + source.bundle] +
                 wire.wire];
}

cudaq_gf2_status contraction::multiply(const term &factor,
                                       cudaq_gf2_csc_view &product,
                                       std::uint32_t &identity_product) {
  identity_product = factor.identity && factor.source->identity;
  if (factor.source->identity) {
    product = factor.block;
    return CUDAQ_GF2_OK;
  }
  const auto &right = factor.source->matrix;
  if (factor.identity) {
    product = right;
    return CUDAQ_GF2_OK;
  }
  std::uint64_t bound;
  if (!product_bound(factor.block, right, bound))
    return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
  std::span<std::uint64_t> offsets;
  std::span<std::uint32_t> indices;
  GF2_TRY(scratch.take(std::uint64_t{right.columns} + 1, offsets, false));
  GF2_TRY(scratch.take(bound, indices, false));
  const auto nonzeros = cudaq_gf2_private::product(
      factor.block, right, offsets.data(), indices.data(), marks.data());
  scratch.trim(indices, nonzeros);
  product = {factor.block.rows, right.columns, nonzeros, offsets.data(),
             indices.data()};
  return CUDAQ_GF2_OK;
}

cudaq_gf2_status contraction::add(cudaq_gf2_csc_view &total,
                                  const cudaq_gf2_csc_view &next) {
  if (total.nonzeros > SIZE_MAX - next.nonzeros)
    return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
  std::span<std::uint64_t> offsets;
  std::span<std::uint32_t> indices;
  GF2_TRY(scratch.take(std::uint64_t{total.columns} + 1, offsets, false));
  GF2_TRY(scratch.take(total.nonzeros + next.nonzeros, indices, false));
  const auto nonzeros = sum(total, next, offsets.data(), indices.data());
  scratch.trim(indices, nonzeros);
  total = {total.rows, total.columns, nonzeros, offsets.data(), indices.data()};
  return CUDAQ_GF2_OK;
}

cudaq_gf2_status contraction::evaluate(std::uint32_t node) {
  const auto &value = definition(diagram, node);
  const std::uint32_t which = diagram.nodes[node];
  cudaq_gf2_map_shape shape;
  GF2_TRY(cudaq_gf2_map_get_shape(&value, &shape));
  if (!flagged[which]) {
    GF2_TRY(scratch.take(shape.block_count, identity[which], false));
    for (std::uint64_t i = 0; i < shape.block_count; ++i) {
      cudaq_gf2_map_matrix_block block;
      GF2_TRY(cudaq_gf2_map_get_matrix_block(&value, i, &block));
      identity[which][i] = is_identity(block.matrix);
    }
    flagged[which] = 1;
  }
  // Packed blocks are sorted by output wire, so the blocks into one output
  // wire are adjacent.
  for (std::uint64_t begin = 0, end; begin < shape.block_count; begin = end) {
    cudaq_gf2_map_matrix_block block;
    GF2_TRY(cudaq_gf2_map_get_matrix_block(&value, begin, &block));
    const cudaq_gf2_wire output = block.output;
    std::uint64_t count = 0;
    for (end = begin; end < shape.block_count; ++end) {
      GF2_TRY(cudaq_gf2_map_get_matrix_block(&value, end, &block));
      if (block.output.bundle != output.bundle ||
          block.output.wire != output.wire)
        break;
      count += input_signal(node, block.input).count;
    }
    const auto bundle = t.output_base[node] + output.bundle;
    if (!needed[bundle] || !count)
      continue;
    if (count > terms.size())
      GF2_TRY(scratch.take(std::max<std::uint64_t>(count, 2 * terms.size()),
                           terms, false));
    count = 0;
    for (auto i = begin; i < end; ++i) {
      GF2_TRY(cudaq_gf2_map_get_matrix_block(&value, i, &block));
      const auto source = input_signal(node, block.input);
      for (std::uint64_t c = 0; c < source.count; ++c)
        terms[count++] = {block.matrix, &source.cells[c],
                          source.cells[c].column, identity[which][i]};
    }
    std::sort(terms.begin(), terms.begin() + count,
              [](const term &a, const term &b) { return a.column < b.column; });
    std::uint64_t distinct = 1;
    for (std::uint64_t i = 1; i < count; ++i)
      distinct += terms[i].column != terms[i - 1].column;
    std::span<cell> cells;
    GF2_TRY(scratch.take(distinct, cells, false));
    std::uint64_t kept = 0;
    for (std::uint64_t i = 0; i < count;) {
      cudaq_gf2_csc_view total;
      std::uint32_t identity_total;
      GF2_TRY(multiply(terms[i], total, identity_total));
      const std::uint32_t column = terms[i].column;
      for (++i; i < count && terms[i].column == column; ++i) {
        cudaq_gf2_csc_view next;
        std::uint32_t ignored;
        GF2_TRY(multiply(terms[i], next, ignored));
        GF2_TRY(add(total, next));
        identity_total = 0;
      }
      if (total.nonzeros)
        cells[kept++] = {total, column, identity_total};
    }
    signals[first_signal[bundle] + output.wire] = {cells.data(), kept};
  }
  return CUDAQ_GF2_OK;
}

// The result's description: the boundary's bundles with their types, and one
// block per cell of a listed output wire.
cudaq_gf2_status contraction::assemble(const cudaq_gf2_memory *memory,
                                       cudaq_gf2_owned_buffer *owner,
                                       cudaq_gf2_map_view *result) {
  const std::uint64_t total = inputs.size() + outputs.size();
  std::span<cudaq_gf2_bundle_type> found, types;
  std::span<cudaq_gf2_bundle> bundles;
  std::span<std::uint32_t> order;
  GF2_TRY(scratch.take(total, found, false));
  GF2_TRY(scratch.take(total, types, false));
  GF2_TRY(scratch.take(total, bundles, false));
  GF2_TRY(scratch.take(total, order, false));
  for (std::uint64_t i = 0; i < total; ++i) {
    const bool input = i < inputs.size();
    const auto port = input ? inputs[i] : outputs[i - inputs.size()];
    const auto &value = definition(diagram, port.node);
    GF2_TRY(cudaq_gf2_map_get_bundle(&value,
                                     input ? CUDAQ_GF2_INPUT : CUDAQ_GF2_OUTPUT,
                                     port.bundle, &bundles[i]));
    GF2_TRY(cudaq_gf2_map_get_type(&value, bundles[i].type, &found[i]));
  }
  // One type per name. Equal names from different definitions must agree.
  sort_indices(order, [&](std::uint32_t a, std::uint32_t b) {
    return name_compare(found[a].name, found[a].name_size, found[b].name,
                        found[b].name_size) < 0;
  });
  std::uint32_t type_count = 0;
  for (const std::uint32_t i : order) {
    const auto &type = found[i];
    if (type_count && name_compare(types[type_count - 1].name,
                                   types[type_count - 1].name_size, type.name,
                                   type.name_size) == 0) {
      if (types[type_count - 1].role != type.role ||
          types[type_count - 1].wire_count != type.wire_count)
        return CUDAQ_GF2_INVALID_CONTENT;
    } else {
      types[type_count++] = type;
    }
    bundles[i].type = type_count - 1;
  }

  std::uint64_t block_count = 0;
  for (std::uint64_t pass = 0; pass < 2; ++pass) {
    std::span<cudaq_gf2_map_matrix_block> blocks;
    if (pass) {
      if (block_count > UINT32_MAX)
        return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
      GF2_TRY(scratch.take(block_count, blocks, false));
      block_count = 0;
    }
    for (std::uint32_t i = 0; i < outputs.size(); ++i) {
      const auto bundle = t.output_base[outputs[i].node] + outputs[i].bundle;
      const std::uint32_t wires = found[inputs.size() + i].wire_count;
      for (std::uint32_t w = 0; w < wires; ++w) {
        const auto &wire = signals[first_signal[bundle] + w];
        if (pass)
          for (std::uint64_t c = 0; c < wire.count; ++c)
            blocks[block_count + c] = {{i, w},
                                       column_wire[wire.cells[c].column],
                                       wire.cells[c].matrix};
        block_count += wire.count;
      }
    }
    if (pass) {
      const cudaq_gf2_map_description description{
          type_count,
          static_cast<std::uint32_t>(inputs.size()),
          static_cast<std::uint32_t>(outputs.size()),
          0,
          block_count,
          types.data(),
          bundles.data(),
          bundles.data() + inputs.size(),
          blocks.data(),
          nullptr};
      return cudaq_gf2_map_construct(&description, memory, owner, result);
    }
  }
  return CUDAQ_GF2_OK;
}
} // namespace

cudaq_gf2_status cudaq_gf2_diagram_validate(const cudaq_gf2_diagram *diagram,
                                            const cudaq_gf2_memory *memory) {
  if (!valid_diagram(diagram) || !valid_allocator(scratch_allocator(memory)))
    return CUDAQ_GF2_INVALID_ARGUMENT;
  pool scratch(scratch_allocator(memory));
  tables t;
  return prepare(*diagram, nullptr, 0, false, scratch, t);
}

cudaq_gf2_status cudaq_gf2_diagram_is_convex(const cudaq_gf2_diagram *diagram,
                                             const std::uint32_t *nodes,
                                             std::uint32_t count,
                                             const cudaq_gf2_memory *memory,
                                             std::uint32_t *result) {
  if (!valid_diagram(diagram) || !result || (count && !nodes) ||
      !valid_allocator(scratch_allocator(memory)))
    return CUDAQ_GF2_INVALID_ARGUMENT;
  pool scratch(scratch_allocator(memory));
  tables t;
  bool found = true;
  GF2_TRY(prepare(*diagram, nodes, count, count != 0, scratch, t));
  if (count)
    GF2_TRY(convex(*diagram, t, scratch, found));
  *result = found;
  return CUDAQ_GF2_OK;
}

cudaq_gf2_status cudaq_gf2_diagram_boundary(
    const cudaq_gf2_diagram *diagram, const std::uint32_t *nodes,
    std::uint32_t count, const cudaq_gf2_memory *memory,
    cudaq_gf2_diagram_port *inputs, std::uint64_t input_capacity,
    cudaq_gf2_diagram_port *outputs, std::uint64_t output_capacity,
    cudaq_gf2_boundary *result) {
  if (!valid_diagram(diagram) || !result ||
      !valid_allocator(scratch_allocator(memory)))
    return CUDAQ_GF2_INVALID_ARGUMENT;
  pool scratch(scratch_allocator(memory));
  tables t;
  GF2_TRY(prepare(*diagram, nodes, count, true, scratch, t));
  const auto input_count = exposed(*diagram, t, true, nullptr),
             output_count = exposed(*diagram, t, false, nullptr);
  if ((inputs && input_capacity < input_count) ||
      (outputs && output_capacity < output_count))
    return CUDAQ_GF2_INSUFFICIENT_CAPACITY;
  if (inputs)
    exposed(*diagram, t, true, inputs);
  if (outputs)
    exposed(*diagram, t, false, outputs);
  *result = {input_count, output_count, inputs, outputs};
  return CUDAQ_GF2_OK;
}

cudaq_gf2_status cudaq_gf2_diagram_contract(const cudaq_gf2_diagram *diagram,
                                            const std::uint32_t *nodes,
                                            std::uint32_t count,
                                            const cudaq_gf2_boundary *boundary,
                                            const cudaq_gf2_memory *memory,
                                            cudaq_gf2_owned_buffer *owner,
                                            cudaq_gf2_map_view *result) {
  if (!valid_diagram(diagram) || !owner || !result || !empty_owner(*owner) ||
      !valid_allocator(scratch_allocator(memory)) ||
      !valid_allocator(result_allocator(memory)) ||
      (boundary && (!array_ok(boundary->inputs, boundary->input_count) ||
                    !array_ok(boundary->outputs, boundary->output_count))))
    return CUDAQ_GF2_INVALID_ARGUMENT;
  pool scratch(scratch_allocator(memory));
  tables t;
  bool is_convex;
  GF2_TRY(prepare(*diagram, nodes, count, true, scratch, t));
  GF2_TRY(convex(*diagram, t, scratch, is_convex));
  if (!is_convex)
    return CUDAQ_GF2_INVALID_CONTENT;
  contraction work{*diagram, t, scratch};
  if (boundary) {
    work.inputs = {boundary->inputs,
                   static_cast<size_t>(boundary->input_count)};
    work.outputs = {boundary->outputs,
                    static_cast<size_t>(boundary->output_count)};
  } else {
    std::span<cudaq_gf2_diagram_port> inputs, outputs;
    GF2_TRY(scratch.take(exposed(*diagram, t, true, nullptr), inputs, false));
    GF2_TRY(scratch.take(exposed(*diagram, t, false, nullptr), outputs, false));
    exposed(*diagram, t, true, inputs.data());
    exposed(*diagram, t, false, outputs.data());
    work.inputs = inputs;
    work.outputs = outputs;
  }
  GF2_TRY(work.index_boundary());
  GF2_TRY(work.index_wires());
  for (const std::uint32_t node : t.selected)
    GF2_TRY(work.evaluate(node));
  return work.assemble(memory, owner, result);
}
