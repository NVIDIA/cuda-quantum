/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

/* This executable deliberately links GF2 alone. Contractions of random
 * diagrams are compared with a reference that carries one basis vector at a
 * time through the nodes with the typed-map apply. */
#include "cudaq/gf2/diagram.h"
#include "test_allocator.h"

#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c);                  \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(c) CHECK((c) == CUDAQ_GF2_OK)

enum {
  DEFINITIONS = 5,
  MAX_NODES = 6,
  MAX_BUNDLES = 3,
  MAX_WIRES = 2,
  MAX_WIDTH = 3,
  MAX_VECTOR = MAX_BUNDLES * MAX_WIDTH,
  MAX_PORTS = MAX_NODES * MAX_BUNDLES,
  MAX_BLOCKS = MAX_BUNDLES * MAX_WIRES * MAX_BUNDLES * MAX_WIRES,
  NONE = -1
};

/* A free type and two interface types; the widths of an interface type are
 * fixed, so that any two bundles of it can be wired. */
static const cudaq_gf2_bundle_type types[] = {
    {"free/x", 6, CUDAQ_GF2_FREE, 1},
    {"wire/a", 6, CUDAQ_GF2_INTERFACE, 2},
    {"wire/b", 6, CUDAQ_GF2_INTERFACE, 1}};
static const uint32_t free_widths[] = {1, 2, 3}, a_widths[] = {2, 1},
                      b_widths[] = {3};

typedef struct definition {
  uint32_t input_count, output_count;
  cudaq_gf2_bundle inputs[MAX_BUNDLES], outputs[MAX_BUNDLES];
  cudaq_gf2_owned_buffer owner;
  cudaq_gf2_map_view view;
} definition;

static uint32_t next(uint32_t *state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}

static cudaq_gf2_bundle random_bundle(uint32_t *state) {
  const uint32_t type = next(state) % 3;
  return (cudaq_gf2_bundle){type, 0,
                            type == 0   ? &free_widths[next(state) % 3]
                            : type == 1 ? a_widths
                                        : b_widths};
}

static void make_definition(definition *d, uint32_t *state) {
  static uint64_t offsets[MAX_BLOCKS][MAX_WIDTH + 1];
  static uint32_t indices[MAX_BLOCKS][MAX_WIDTH * MAX_WIDTH];
  cudaq_gf2_map_matrix_block blocks[MAX_BLOCKS];
  cudaq_gf2_entry entries[MAX_WIDTH * MAX_WIDTH],
      scratch[MAX_WIDTH * MAX_WIDTH];
  uint64_t block_count = 0;
  memset(d, 0, sizeof(*d));
  d->input_count = 1 + next(state) % MAX_BUNDLES;
  d->output_count = 1 + next(state) % MAX_BUNDLES;
  for (uint32_t i = 0; i < d->input_count; ++i)
    d->inputs[i] = random_bundle(state);
  for (uint32_t o = 0; o < d->output_count; ++o)
    d->outputs[o] = random_bundle(state);
  for (uint32_t o = 0; o < d->output_count; ++o)
    for (uint32_t ow = 0; ow < types[d->outputs[o].type].wire_count; ++ow)
      for (uint32_t i = 0; i < d->input_count; ++i)
        for (uint32_t iw = 0; iw < types[d->inputs[i].type].wire_count; ++iw) {
          if (next(state) % 3 == 0)
            continue;
          const uint32_t rows = d->outputs[o].widths[ow],
                         columns = d->inputs[i].widths[iw];
          uint64_t count = 0;
          for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < columns; ++c)
              if (next(state) % 8 < 3)
                entries[count++] = (cudaq_gf2_entry){r, c};
          blocks[block_count].output = (cudaq_gf2_wire){o, ow};
          blocks[block_count].input = (cudaq_gf2_wire){i, iw};
          OK(cudaq_gf2_csc_construct(
              rows, columns, entries, count, offsets[block_count],
              MAX_WIDTH + 1, indices[block_count], MAX_WIDTH * MAX_WIDTH,
              scratch, sizeof(scratch), &blocks[block_count].matrix));
          ++block_count;
        }
  const cudaq_gf2_map_description description = {
      3,     d->input_count, d->output_count, 0,      block_count,
      types, d->inputs,      d->outputs,      blocks, NULL};
  OK(cudaq_gf2_map_construct(&description, NULL, &d->owner, &d->view));
}

/* Where a bundle sits in its side's vector, and how many bits it has. */
static void extent(const cudaq_gf2_map_view *value,
                   cudaq_gf2_wire_direction direction, uint32_t bundle,
                   uint64_t *offset, uint32_t *size) {
  cudaq_gf2_bundle b;
  cudaq_gf2_bundle_type type;
  uint32_t width;
  uint64_t ignored;
  OK(cudaq_gf2_map_get_bundle(value, direction, bundle, &b));
  OK(cudaq_gf2_map_get_type(value, b.type, &type));
  OK(cudaq_gf2_map_get_wire(value, direction, (cudaq_gf2_wire){bundle, 0},
                            &width, offset));
  *size = 0;
  for (uint32_t w = 0; w < type.wire_count; ++w) {
    OK(cudaq_gf2_map_get_wire(value, direction, (cudaq_gf2_wire){bundle, w},
                              &width, &ignored));
    *size += width;
  }
}

typedef struct fixture {
  definition definitions[DEFINITIONS];
  cudaq_gf2_map_view views[DEFINITIONS];
  uint32_t nodes[MAX_NODES];
  cudaq_gf2_diagram_wire wires[MAX_PORTS];
  cudaq_gf2_diagram diagram;
  /* Per input bundle, the wire that drives it; per output bundle, the wire
   * that consumes it. */
  int driver[MAX_NODES][MAX_BUNDLES], consumer[MAX_NODES][MAX_BUNDLES];
} fixture;

static const definition *of(const fixture *f, uint32_t node) {
  return &f->definitions[f->nodes[node]];
}

static void make_diagram(fixture *f, uint32_t *state) {
  f->diagram = (cudaq_gf2_diagram){DEFINITIONS, 1 + next(state) % MAX_NODES,
                                   f->views,    f->nodes,
                                   0,           f->wires};
  memset(f->driver, 0xff, sizeof(f->driver));
  memset(f->consumer, 0xff, sizeof(f->consumer));
  for (uint32_t n = 0; n < f->diagram.node_count; ++n) {
    f->nodes[n] = next(state) % DEFINITIONS;
    for (uint32_t b = 0; n && b < of(f, n)->input_count; ++b) {
      const uint32_t type = of(f, n)->inputs[b].type;
      if (!type || next(state) % 4 == 0)
        continue;
      /* The first free output bundle of this type, from a random node on. */
      const uint32_t first = next(state) % n;
      for (uint32_t k = 0; k < n && f->driver[n][b] == NONE; ++k) {
        const uint32_t m = (first + k) % n;
        for (uint32_t o = 0; o < of(f, m)->output_count; ++o)
          if (of(f, m)->outputs[o].type == type && f->consumer[m][o] == NONE) {
            f->driver[n][b] = f->consumer[m][o] = (int)f->diagram.wire_count;
            f->wires[f->diagram.wire_count++] =
                (cudaq_gf2_diagram_wire){{m, o}, {n, b}};
            break;
          }
      }
    }
  }
  OK(cudaq_gf2_diagram_validate(&f->diagram, NULL));
}

static int selected(uint32_t mask, uint32_t node) { return (mask >> node) & 1; }

static int reference_convex(const fixture *f, uint32_t mask) {
  int reach[MAX_NODES][MAX_NODES] = {{0}};
  const uint32_t n = f->diagram.node_count;
  for (uint64_t w = 0; w < f->diagram.wire_count; ++w)
    reach[f->wires[w].source.node][f->wires[w].target.node] = 1;
  for (uint32_t k = 0; k < n; ++k)
    for (uint32_t i = 0; i < n; ++i)
      for (uint32_t j = 0; j < n; ++j)
        reach[i][j] |= reach[i][k] && reach[k][j];
  for (uint32_t i = 0; i < n; ++i)
    for (uint32_t k = 0; k < n; ++k)
      for (uint32_t j = 0; j < n; ++j)
        if (selected(mask, i) && !selected(mask, k) && selected(mask, j) &&
            reach[i][k] && reach[k][j])
          return 0;
  return 1;
}

static int bound_inside(const fixture *f, uint32_t mask, int input,
                        uint32_t node, uint32_t bundle) {
  const int wire = input ? f->driver[node][bundle] : f->consumer[node][bundle];
  return wire != NONE && selected(mask, input ? f->wires[wire].source.node
                                              : f->wires[wire].target.node);
}

/* Compare the contracted map with the nodes evaluated one by one, for every
 * basis vector of the boundary's inputs. */
static void check_contraction(const fixture *f, uint32_t mask,
                              const cudaq_gf2_boundary *boundary,
                              const cudaq_gf2_map_view *result) {
  cudaq_gf2_map_shape shape;
  uint64_t input_size, output_size;
  OK(cudaq_gf2_map_get_shape(result, &shape));
  CHECK(shape.input_bundle_count == boundary->input_count &&
        shape.output_bundle_count == boundary->output_count &&
        shape.section_count == 0);
  OK(cudaq_gf2_map_vector_sizes(result, &input_size, &output_size));
  CHECK(input_size <= MAX_PORTS * MAX_WIDTH &&
        output_size <= MAX_PORTS * MAX_WIDTH);
  for (uint32_t side = 0; side < 2; ++side)
    for (uint64_t j = 0;
         j < (side ? boundary->output_count : boundary->input_count); ++j) {
      const cudaq_gf2_diagram_port port =
          side ? boundary->outputs[j] : boundary->inputs[j];
      const definition *d = of(f, port.node);
      const cudaq_gf2_bundle source =
          side ? d->outputs[port.bundle] : d->inputs[port.bundle];
      cudaq_gf2_bundle bundle;
      cudaq_gf2_bundle_type type;
      OK(cudaq_gf2_map_get_bundle(result, side, (uint32_t)j, &bundle));
      OK(cudaq_gf2_map_get_type(result, bundle.type, &type));
      CHECK(type.name_size == types[source.type].name_size &&
            !memcmp(type.name, types[source.type].name, type.name_size) &&
            type.role == types[source.type].role &&
            !memcmp(bundle.widths, source.widths,
                    type.wire_count * sizeof(uint32_t)));
    }
  uint8_t x[MAX_PORTS * MAX_WIDTH], y[MAX_PORTS * MAX_WIDTH],
      expected[MAX_PORTS * MAX_WIDTH], in[MAX_VECTOR],
      out[MAX_NODES][MAX_VECTOR];
  for (uint64_t bit = 0; bit < input_size; ++bit) {
    memset(x, 0, sizeof(x));
    x[bit] = 1;
    OK(cudaq_gf2_map_apply(result, x, input_size, y, output_size));
    for (uint32_t n = 0; n < f->diagram.node_count; ++n) {
      if (!selected(mask, n))
        continue;
      const definition *d = of(f, n);
      uint64_t inputs, outputs, offset, from;
      uint32_t size;
      OK(cudaq_gf2_map_vector_sizes(&d->view, &inputs, &outputs));
      memset(in, 0, sizeof(in));
      for (uint32_t b = 0; b < d->input_count; ++b) {
        extent(&d->view, CUDAQ_GF2_INPUT, b, &offset, &size);
        if (bound_inside(f, mask, 1, n, b)) {
          const cudaq_gf2_diagram_port source =
              f->wires[f->driver[n][b]].source;
          extent(&of(f, source.node)->view, CUDAQ_GF2_OUTPUT, source.bundle,
                 &from, &size);
          memcpy(in + offset, out[source.node] + from, size);
          continue;
        }
        for (uint64_t j = 0; j < boundary->input_count; ++j)
          if (boundary->inputs[j].node == n &&
              boundary->inputs[j].bundle == b) {
            extent(result, CUDAQ_GF2_INPUT, (uint32_t)j, &from, &size);
            memcpy(in + offset, x + from, size);
          }
      }
      OK(cudaq_gf2_map_apply(&d->view, in, inputs, out[n], outputs));
    }
    memset(expected, 0, sizeof(expected));
    for (uint64_t j = 0; j < boundary->output_count; ++j) {
      uint64_t offset, from;
      uint32_t size;
      extent(result, CUDAQ_GF2_OUTPUT, (uint32_t)j, &offset, &size);
      extent(&of(f, boundary->outputs[j].node)->view, CUDAQ_GF2_OUTPUT,
             boundary->outputs[j].bundle, &from, &size);
      memcpy(expected + offset, out[boundary->outputs[j].node] + from, size);
    }
    CHECK(!memcmp(y, expected, output_size));
  }
}

static void shuffle(cudaq_gf2_diagram_port *ports, uint64_t count,
                    uint32_t *state) {
  for (uint64_t i = count; i > 1; --i) {
    const uint64_t j = next(state) % i;
    const cudaq_gf2_diagram_port swapped = ports[i - 1];
    ports[i - 1] = ports[j];
    ports[j] = swapped;
  }
}

static void test_random(void) {
  static fixture f;
  uint32_t state = 11;
  uint64_t contracted = 0, rejected = 0;
  for (uint32_t i = 0; i < DEFINITIONS; ++i) {
    make_definition(&f.definitions[i], &state);
    f.views[i] = f.definitions[i].view;
  }
  for (uint32_t round = 0; round < 300; ++round) {
    make_diagram(&f, &state);
    const uint32_t node_count = f.diagram.node_count;
    for (uint32_t mask = 1; mask < 1u << node_count; ++mask) {
      uint32_t nodes[MAX_NODES], count = 0, convex;
      for (uint32_t n = 0; n < node_count; ++n)
        if (selected(mask, n))
          nodes[count++] = n;
      OK(cudaq_gf2_diagram_is_convex(&f.diagram, nodes, count, NULL, &convex));
      CHECK((int)convex == reference_convex(&f, mask));
      cudaq_gf2_owned_buffer owner = {0};
      cudaq_gf2_map_view result;
      if (!convex) {
        CHECK(cudaq_gf2_diagram_contract(&f.diagram, nodes, count, NULL, NULL,
                                         &owner,
                                         &result) == CUDAQ_GF2_INVALID_CONTENT);
        CHECK(!owner.data);
        ++rejected;
        continue;
      }
      /* The boundary that keeps everything, against the fixture's wiring. */
      cudaq_gf2_diagram_port inputs[MAX_PORTS], outputs[MAX_PORTS];
      cudaq_gf2_boundary all, counted;
      OK(cudaq_gf2_diagram_boundary(&f.diagram, nodes, count, NULL, NULL, 0,
                                    NULL, 0, &counted));
      CHECK(!counted.inputs && !counted.outputs);
      if (counted.input_count)
        CHECK(cudaq_gf2_diagram_boundary(&f.diagram, nodes, count, NULL, inputs,
                                         counted.input_count - 1, NULL, 0,
                                         &all) ==
              CUDAQ_GF2_INSUFFICIENT_CAPACITY);
      OK(cudaq_gf2_diagram_boundary(&f.diagram, nodes, count, NULL, inputs,
                                    MAX_PORTS, outputs, MAX_PORTS, &all));
      CHECK(all.input_count == counted.input_count &&
            all.output_count == counted.output_count);
      uint64_t in = 0, out = 0;
      for (uint32_t k = 0; k < count; ++k) {
        for (uint32_t b = 0; b < of(&f, nodes[k])->input_count; ++b)
          if (!bound_inside(&f, mask, 1, nodes[k], b)) {
            CHECK(in < all.input_count && inputs[in].node == nodes[k] &&
                  inputs[in].bundle == b);
            ++in;
          }
        for (uint32_t b = 0; b < of(&f, nodes[k])->output_count; ++b)
          if (!bound_inside(&f, mask, 0, nodes[k], b)) {
            CHECK(out < all.output_count && outputs[out].node == nodes[k] &&
                  outputs[out].bundle == b);
            ++out;
          }
      }
      CHECK(in == all.input_count && out == all.output_count);
      OK(cudaq_gf2_diagram_contract(&f.diagram, nodes, count, NULL, NULL,
                                    &owner, &result));
      check_contraction(&f, mask, &all, &result);
      cudaq_gf2_owned_buffer explicit_owner = {0};
      cudaq_gf2_map_view explicit_result;
      OK(cudaq_gf2_diagram_contract(&f.diagram, nodes, count, &all, NULL,
                                    &explicit_owner, &explicit_result));
      CHECK(explicit_result.size == result.size &&
            !memcmp(explicit_result.data, result.data, result.size));
      cudaq_gf2_owned_buffer_release(&explicit_owner);
      cudaq_gf2_owned_buffer_release(&owner);

      /* Some of the inputs, in another order; any outputs of the set,
       * including ones a node of the set consumes. */
      cudaq_gf2_boundary some = {0, 0, inputs, outputs};
      shuffle(inputs, all.input_count, &state);
      some.input_count =
          all.input_count ? next(&state) % (all.input_count + 1) : 0;
      for (uint32_t k = 0; k < count; ++k)
        for (uint32_t b = 0; b < of(&f, nodes[k])->output_count; ++b)
          if (next(&state) % 3)
            outputs[some.output_count++] =
                (cudaq_gf2_diagram_port){nodes[k], b};
      shuffle(outputs, some.output_count, &state);
      OK(cudaq_gf2_diagram_contract(&f.diagram, nodes, count, &some, NULL,
                                    &owner, &result));
      check_contraction(&f, mask, &some, &result);
      OK(cudaq_gf2_map_read(result.data, result.size, NULL, NULL, &result));
      cudaq_gf2_owned_buffer_release(&owner);
      ++contracted;
    }
  }
  CHECK(contracted > 2000 && rejected > 50);
  for (uint32_t i = 0; i < DEFINITIONS; ++i)
    cudaq_gf2_owned_buffer_release(&f.definitions[i].owner);
}

/* A step with one wire in, one wire out, a free input and a free output:
 *   wire_out = wire_in + shift * free_in,  free_out = sum * wire_in.
 * A chain of them is checked by hand, with its rejections. */
static void test_chain(void) {
  enum { STEPS = 5 };
  static const uint32_t one = 1;
  uint64_t identity_offsets[] = {0, 1, 2, 3}, shift_offsets[] = {0, 1},
           sum_offsets[] = {0, 1, 2, 3};
  uint32_t identity_rows[] = {0, 1, 2}, shift_rows[] = {1},
           sum_rows[] = {0, 0, 0};
  const cudaq_gf2_bundle inputs[] = {{0, 0, &one}, {2, 0, b_widths}},
                         outputs[] = {{0, 0, &one}, {2, 0, b_widths}};
  const cudaq_gf2_map_matrix_block blocks[] = {
      {{1, 0}, {1, 0}, {3, 3, 3, identity_offsets, identity_rows}},
      {{1, 0}, {0, 0}, {3, 1, 1, shift_offsets, shift_rows}},
      {{0, 0}, {1, 0}, {1, 3, 3, sum_offsets, sum_rows}}};
  const cudaq_gf2_map_description description = {
      3, 2, 2, 0, 3, types, inputs, outputs, blocks, NULL};
  cudaq_gf2_owned_buffer step_owner = {0}, owner = {0};
  cudaq_gf2_map_view step, result;
  OK(cudaq_gf2_map_construct(&description, NULL, &step_owner, &step));

  uint32_t nodes[STEPS] = {0};
  cudaq_gf2_diagram_wire wires[STEPS];
  for (uint32_t n = 0; n + 1 < STEPS; ++n)
    wires[n] = (cudaq_gf2_diagram_wire){{n, 1}, {n + 1, 1}};
  cudaq_gf2_diagram diagram = {1, STEPS, &step, nodes, STEPS - 1, wires};
  OK(cudaq_gf2_diagram_validate(&diagram, NULL));

  /* Columns: the free input of every step, then the first wire. Rows: the
   * free output of the last step, then the last wire. */
  cudaq_gf2_diagram_port in[STEPS + 1],
      out[] = {{STEPS - 1, 0}, {STEPS - 1, 1}};
  for (uint32_t n = 0; n < STEPS; ++n)
    in[n] = (cudaq_gf2_diagram_port){n, 0};
  in[STEPS] = (cudaq_gf2_diagram_port){0, 1};
  cudaq_gf2_boundary boundary = {STEPS + 1, 2, in, out};
  OK(cudaq_gf2_diagram_contract(&diagram, NULL, 0, &boundary, NULL, &owner,
                                &result));
  cudaq_gf2_map_shape shape;
  OK(cudaq_gf2_map_get_shape(&result, &shape));
  /* The last step's fault does not reach its own free output; the identity
   * and the shift are each stored once. */
  CHECK(shape.block_count == 2 * (STEPS + 1) - 1 && shape.matrix_count == 4);
  for (unsigned bits = 0; bits < 1u << (STEPS + 3); ++bits) {
    uint8_t x[STEPS + 3], y[4], wire[3];
    for (unsigned j = 0; j < STEPS + 3; ++j)
      x[j] = (bits >> j) & 1;
    memcpy(wire, x + STEPS, 3);
    uint8_t seen = 0;
    for (unsigned n = 0; n < STEPS; ++n) {
      seen = wire[0] ^ wire[1] ^ wire[2];
      wire[1] ^= x[n];
    }
    OK(cudaq_gf2_map_apply(&result, x, STEPS + 3, y, 4));
    CHECK(y[0] == seen && !memcmp(y + 1, wire, 3));
  }
  cudaq_gf2_owned_buffer_release(&owner);

  /* Unlisted inputs are zero and unlisted outputs are dropped. */
  cudaq_gf2_boundary closed = {1, 1, &in[2], &out[1]};
  OK(cudaq_gf2_diagram_contract(&diagram, NULL, 0, &closed, NULL, &owner,
                                &result));
  OK(cudaq_gf2_map_get_shape(&result, &shape));
  CHECK(shape.block_count == 1 && shape.input_bundle_count == 1 &&
        shape.output_bundle_count == 1);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_boundary nothing = {0, 0, NULL, NULL};
  OK(cudaq_gf2_diagram_contract(&diagram, NULL, 0, &nothing, NULL, &owner,
                                &result));
  CHECK(owner.size == 64 + 5 * 32);
  cudaq_gf2_owned_buffer_release(&owner);

  /* Rejected boundaries: a driven input, a repeated port, an unselected
   * node, a missing bundle. */
  uint32_t tail[] = {3, 4};
  cudaq_gf2_diagram_port bad[2] = {{1, 1}, {1, 1}};
  cudaq_gf2_boundary wrong = {1, 0, bad, NULL};
  CHECK(cudaq_gf2_diagram_contract(&diagram, NULL, 0, &wrong, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_CONTENT);
  bad[0] = bad[1] = (cudaq_gf2_diagram_port){3, 1};
  OK(cudaq_gf2_diagram_contract(&diagram, tail, 2, &wrong, NULL, &owner,
                                &result));
  cudaq_gf2_owned_buffer_release(&owner);
  wrong.input_count = 2;
  CHECK(cudaq_gf2_diagram_contract(&diagram, tail, 2, &wrong, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_CONTENT);
  wrong = (cudaq_gf2_boundary){0, 2, NULL, bad};
  CHECK(cudaq_gf2_diagram_contract(&diagram, tail, 2, &wrong, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_CONTENT);
  bad[0] = (cudaq_gf2_diagram_port){2, 1};
  wrong.output_count = 1;
  CHECK(cudaq_gf2_diagram_contract(&diagram, tail, 2, &wrong, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_CONTENT);
  bad[0] = (cudaq_gf2_diagram_port){3, 2};
  CHECK(cudaq_gf2_diagram_contract(&diagram, tail, 2, &wrong, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_CONTENT);
  CHECK(!owner.data);

  /* Rejected selections and arguments. */
  uint32_t unsorted[] = {2, 1}, missing[] = {STEPS}, gap[] = {0, 2}, convex;
  CHECK(cudaq_gf2_diagram_contract(&diagram, unsorted, 2, NULL, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_ARGUMENT);
  CHECK(cudaq_gf2_diagram_contract(&diagram, missing, 1, NULL, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_ARGUMENT);
  CHECK(cudaq_gf2_diagram_contract(&diagram, gap, 2, NULL, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_CONTENT);
  OK(cudaq_gf2_diagram_is_convex(&diagram, gap, 2, NULL, &convex));
  CHECK(!convex);
  OK(cudaq_gf2_diagram_is_convex(&diagram, NULL, 0, NULL, &convex));
  CHECK(convex);
  owner.size = 1;
  CHECK(cudaq_gf2_diagram_contract(&diagram, NULL, 0, NULL, NULL, &owner,
                                   &result) == CUDAQ_GF2_INVALID_ARGUMENT);
  owner.size = 0;

  /* Rejected diagrams: a wire backwards, to a free bundle, to a driven
   * bundle or from a consumed one, and a node without a definition. */
  wires[0] = (cudaq_gf2_diagram_wire){{1, 1}, {1, 1}};
  CHECK(cudaq_gf2_diagram_validate(&diagram, NULL) ==
        CUDAQ_GF2_INVALID_CONTENT);
  wires[0] = (cudaq_gf2_diagram_wire){{0, 0}, {1, 1}};
  CHECK(cudaq_gf2_diagram_validate(&diagram, NULL) ==
        CUDAQ_GF2_INVALID_CONTENT);
  wires[0] = (cudaq_gf2_diagram_wire){{0, 1}, {2, 1}};
  CHECK(cudaq_gf2_diagram_validate(&diagram, NULL) ==
        CUDAQ_GF2_INVALID_CONTENT);
  wires[0] = (cudaq_gf2_diagram_wire){{1, 1}, {4, 1}};
  diagram.wire_count = 2;
  CHECK(cudaq_gf2_diagram_validate(&diagram, NULL) ==
        CUDAQ_GF2_INVALID_CONTENT);
  wires[0] = (cudaq_gf2_diagram_wire){{0, 1}, {1, 1}};
  diagram.wire_count = STEPS - 1;
  nodes[2] = 1;
  CHECK(cudaq_gf2_diagram_validate(&diagram, NULL) ==
        CUDAQ_GF2_INVALID_CONTENT);
  nodes[2] = 0;

  /* Every allocation failure is reported, releases what it took and leaves
   * the outputs alone. */
  for (uint64_t attempt = 1;; ++attempt) {
    test_resource scratch, storage;
    test_resource_init(&scratch);
    test_resource_init(&storage);
    scratch.fail_on_attempt = attempt;
    cudaq_gf2_memory memory = test_memory(&scratch, &storage);
    cudaq_gf2_status status = cudaq_gf2_diagram_contract(
        &diagram, NULL, 0, &boundary, &memory, &owner, &result);
    test_resource_balanced(&scratch);
    if (status == CUDAQ_GF2_OK) {
      CHECK(attempt > 2 && storage.allocations == 1);
      cudaq_gf2_owned_buffer_release(&owner);
      test_resource_balanced(&storage);
      break;
    }
    CHECK(status == CUDAQ_GF2_ALLOCATION_FAILED && !owner.data);
    test_resource_balanced(&storage);
  }
  cudaq_gf2_owned_buffer_release(&step_owner);
}

int main(void) {
  test_random();
  test_chain();
  return 0;
}
