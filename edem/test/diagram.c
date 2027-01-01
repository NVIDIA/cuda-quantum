/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/edem/diagram.h"
#include "../../math/gf2/test/test_allocator.h"
#include "cudaq/edem/composition.h"
#include "cudaq/edem/format.h"
#include "cudaq/edem/noise.h"

/* Small gadgets on one code with V, S and L widths 1, 1 and 2. */
enum { PREP, ROUND, MEASURE, GATE, OTHER_ROUND, KINDS };

static const uint64_t one_offsets[] = {0, 1}, two_offsets[] = {0, 1, 2},
                      first_offsets[] = {0, 1, 1}, second_offsets[] = {0, 0, 1};
static const uint32_t zero[] = {0}, both[] = {0, 0}, identity_rows[] = {0, 1},
                      second_row[] = {1};
#define ONE {1, 1, 1, one_offsets, zero}
#define IDENTITY {2, 2, 2, two_offsets, identity_rows}

static void make(unsigned kind, cudaq_gf2_owned_buffer *owner,
                 cudaq_edem_view *view) {
  const cudaq_edem_code_presentation test = {"test", 4, 1, 1, 1},
                                     other = {"other", 5, 1, 1, 1};
  const uint32_t codes[] = {0, 0}, one = 1;
  const uint32_t ids[] = {0, 1};
  const double probabilities[] = {0.1, 0.2};
  const cudaq_edem_fault_group pair = {CUDAQ_EDEM_INDEPENDENT, 2, ids,
                                       probabilities},
                               single = {CUDAQ_EDEM_INDEPENDENT, 1, ids,
                                         probabilities};
  const cudaq_edem_fault_distribution two_faults = {2, 1, &pair},
                                      one_fault = {1, 1, &single};
  /* A fault row vector hitting both indicators, the first, or the second. */
  const cudaq_gf2_csc_view row_both = {1, 2, 2, two_offsets, both},
                           row_first = {1, 2, 1, first_offsets, zero},
                           into_second = {2, 2, 1, second_offsets, second_row},
                           column_first = {2, 1, 1, one_offsets, zero},
                           read_first = {1, 2, 1, first_offsets, zero};
  const cudaq_edem_endpoint F = {CUDAQ_EDEM_FAULT, 0},
                            D = {CUDAQ_EDEM_DETECTOR, 0},
                            O = {CUDAQ_EDEM_OBSERVABLE, 0},
                            V0 = {CUDAQ_EDEM_VIRTUAL, 0},
                            S0 = {CUDAQ_EDEM_SYNDROME, 0},
                            L0 = {CUDAQ_EDEM_LOGICAL, 0},
                            V1 = {CUDAQ_EDEM_VIRTUAL, 1},
                            S1 = {CUDAQ_EDEM_SYNDROME, 1},
                            L1 = {CUDAQ_EDEM_LOGICAL, 1};
  const cudaq_edem_matrix_block prep[] = {{V0, F, ONE}, {L0, F, column_first}};
  const cudaq_edem_matrix_block round[] = {
      {V0, V0, ONE},        {S0, F, row_first}, {L0, L0, IDENTITY},
      {L0, F, into_second}, {D, S0, ONE},       {D, V0, ONE},
      {D, F, row_both}};
  const cudaq_edem_matrix_block measure[] = {
      {D, S0, ONE}, {D, F, ONE}, {O, L0, read_first}};
  /* The second block's syndrome and the first block's frame pick up the
   * other block's: a stand-in for a transversal gate. */
  const cudaq_edem_matrix_block gate[] = {
      {V0, V0, ONE}, {S0, S0, ONE}, {L0, L0, IDENTITY}, {L0, L1, IDENTITY},
      {V1, V1, ONE}, {S1, S1, ONE}, {S1, S0, ONE},      {L1, L1, IDENTITY}};
  cudaq_edem_description d = {0};
  d.code_table =
      (cudaq_edem_code_table){1, kind == OTHER_ROUND ? &other : &test};
  d.input_code_indices = d.output_code_indices = codes;
  d.detector_ports_sizes = d.observable_ports_sizes = &one;
  switch (kind) {
  case PREP:
    d.shape = (cudaq_edem_shape){0, 1, 1, 0, 0, 0};
    d.fault_ports_distributions = &one_fault;
    d.block_count = 2;
    d.blocks = prep;
    break;
  case ROUND:
  case OTHER_ROUND:
    d.shape = (cudaq_edem_shape){1, 1, 1, 1, 0, 0};
    d.fault_ports_distributions = &two_faults;
    d.block_count = 7;
    d.blocks = round;
    break;
  case MEASURE:
    d.shape = (cudaq_edem_shape){1, 0, 1, 1, 1, 0};
    d.fault_ports_distributions = &one_fault;
    d.block_count = 3;
    d.blocks = measure;
    break;
  default:
    d.shape = (cudaq_edem_shape){2, 2, 0, 0, 0, 0};
    d.block_count = 8;
    d.blocks = gate;
  }
  TA_CHECK(cudaq_edem_construct(&d, 0, owner, view) == CUDAQ_EDEM_OK);
}

static void same_value(const cudaq_edem_view *a, const cudaq_edem_view *b) {
  TA_CHECK(a->map.size == b->map.size &&
           memcmp(a->map.data, b->map.data, (size_t)a->map.size) == 0);
}

static cudaq_edem_view contracted(const cudaq_edem_diagram *diagram,
                                  const uint32_t *nodes, uint32_t count,
                                  cudaq_gf2_owned_buffer *owner) {
  cudaq_edem_view result;
  TA_CHECK(cudaq_edem_contract(diagram, nodes, count, 0, 0, owner, &result) ==
           CUDAQ_EDEM_OK);
  return result;
}

/* The tests name a wire by code-bundle ordinals: {source, output, target,
 * input}. A diagram names it by bundles of the definitions' maps. An ordinal
 * or node that does not exist becomes a bundle that does not exist. */
typedef uint32_t code_wire[4];
enum { MISSING = 99 };

static uint32_t code_bundle(const cudaq_edem_view *gadgets,
                            const uint32_t *nodes, uint32_t node_count,
                            uint32_t node,
                            cudaq_edem_endpoint_direction direction,
                            uint32_t ordinal) {
  cudaq_gf2_wire wire;
  if (node >= node_count ||
      cudaq_edem_resolve_endpoint(
          &gadgets[nodes[node]], direction,
          (cudaq_edem_endpoint){CUDAQ_EDEM_VIRTUAL, ordinal},
          &wire) != CUDAQ_EDEM_OK)
    return MISSING;
  return wire.bundle;
}

static void connect(const cudaq_edem_view *gadgets, const uint32_t *nodes,
                    uint32_t node_count, const code_wire *codes, size_t count,
                    cudaq_gf2_diagram_wire *wires) {
  for (size_t i = 0; i < count; ++i)
    wires[i] = (cudaq_gf2_diagram_wire){
        {codes[i][0], code_bundle(gadgets, nodes, node_count, codes[i][0],
                                  CUDAQ_EDEM_OUTPUT, codes[i][1])},
        {codes[i][2], code_bundle(gadgets, nodes, node_count, codes[i][2],
                                  CUDAQ_EDEM_INPUT, codes[i][3])}};
}

static uint32_t free_bundle(const cudaq_edem_view *value,
                            cudaq_edem_endpoint_direction direction,
                            cudaq_edem_port_kind kind, uint32_t ordinal) {
  cudaq_gf2_wire wire;
  TA_CHECK(cudaq_edem_resolve_endpoint(value, direction,
                                       (cudaq_edem_endpoint){kind, ordinal},
                                       &wire) == CUDAQ_EDEM_OK);
  return wire.bundle;
}

/* A chain wired bundle by bundle is what compose_chain composes. */
static void chain(const cudaq_edem_view *gadgets) {
  const cudaq_edem_view occurrences[] = {gadgets[PREP], gadgets[ROUND],
                                         gadgets[ROUND], gadgets[MEASURE]};
  const uint32_t nodes[] = {PREP, ROUND, ROUND, MEASURE};
  /* Wires may come in any order. */
  const code_wire codes[] = {{2, 0, 3, 0}, {0, 0, 1, 0}, {1, 0, 2, 0}};
  cudaq_gf2_diagram_wire wires[3];
  connect(gadgets, nodes, 4, codes, 3, wires);
  const cudaq_edem_diagram diagram = {KINDS, 4, gadgets, nodes, 3, wires};
  TA_CHECK(cudaq_edem_diagram_validate(&diagram, 0) == CUDAQ_EDEM_OK);
  cudaq_gf2_owned_buffer expected_owner = {0}, owner = {0};
  cudaq_edem_view expected, result;
  TA_CHECK(cudaq_edem_compose_chain(occurrences, 4, 0, &expected_owner,
                                    &expected) == CUDAQ_EDEM_OK);
  result = contracted(&diagram, 0, 0, &owner);
  same_value(&expected, &result);
  uint32_t closed = 0;
  TA_CHECK(cudaq_edem_is_dem(&result, &closed) == CUDAQ_EDEM_OK && closed);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&expected_owner);

  /* A window of the chain keeps its crossing wires as boundaries. */
  const uint32_t middle[] = {1, 2}, last[] = {3};
  TA_CHECK(cudaq_edem_compose_chain(occurrences + 1, 2, 0, &expected_owner,
                                    &expected) == CUDAQ_EDEM_OK);
  result = contracted(&diagram, middle, 2, &owner);
  same_value(&expected, &result);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&expected_owner);
  TA_CHECK(cudaq_edem_compose_chain(occurrences + 3, 1, 0, &expected_owner,
                                    &expected) == CUDAQ_EDEM_OK);
  result = contracted(&diagram, last, 1, &owner);
  same_value(&expected, &result);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&expected_owner);
}

/* Two blocks that meet in a gate:
 *   0 prep -- 2 round --+        +-- 5 round -- 7 measure
 *                       4 gate --+
 *   1 prep -- 3 round --+        +-- 6 round -- 8 measure */
static const code_wire two_block_codes[] = {
    {0, 0, 2, 0}, {1, 0, 3, 0}, {2, 0, 4, 0}, {3, 0, 4, 1},
    {4, 0, 5, 0}, {4, 1, 6, 0}, {5, 0, 7, 0}, {6, 0, 8, 0}};
static const uint32_t two_block_nodes[] = {PREP,  PREP,  ROUND,   ROUND,  GATE,
                                           ROUND, ROUND, MEASURE, MEASURE};
enum { TWO_BLOCK_NODES = 9, TWO_BLOCK_WIRES = 8 };

static cudaq_edem_diagram two_block_diagram(const cudaq_edem_view *gadgets,
                                            cudaq_gf2_diagram_wire *wires) {
  connect(gadgets, two_block_nodes, TWO_BLOCK_NODES, two_block_codes,
          TWO_BLOCK_WIRES, wires);
  return (cudaq_edem_diagram){KINDS,           TWO_BLOCK_NODES, gadgets,
                              two_block_nodes, TWO_BLOCK_WIRES, wires};
}

static void two_blocks(const cudaq_edem_view *gadgets) {
  cudaq_gf2_diagram_wire wires[TWO_BLOCK_WIRES];
  const cudaq_edem_diagram diagram = two_block_diagram(gadgets, wires);
  cudaq_gf2_owned_buffer whole_owner = {0}, left_owner = {0}, right_owner = {0},
                         owner = {0};
  cudaq_edem_view whole = contracted(&diagram, 0, 0, &whole_owner);
  cudaq_edem_shape shape;
  TA_CHECK(cudaq_edem_get_shape(&whole, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.input_code_count == 0 && shape.output_code_count == 0 &&
           shape.fault_ports_count == 8 && shape.detector_ports_count == 6 &&
           shape.observable_ports_count == 2);

  /* Contraction is associative: the two halves, wired by the bundles that
   * crossed the cut, contract to the whole. */
  const uint32_t before[] = {0, 1, 2, 3}, after[] = {4, 5, 6, 7, 8};
  cudaq_edem_view halves[2];
  halves[0] = contracted(&diagram, before, 4, &left_owner);
  halves[1] = contracted(&diagram, after, 5, &right_owner);
  TA_CHECK(cudaq_edem_get_shape(&halves[0], &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.input_code_count == 0 && shape.output_code_count == 2);
  TA_CHECK(cudaq_edem_get_shape(&halves[1], &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.input_code_count == 2 && shape.output_code_count == 0);
  const uint32_t both_halves[] = {0, 1};
  const code_wire cut_codes[] = {{0, 0, 1, 0}, {0, 1, 1, 1}};
  cudaq_gf2_diagram_wire cut[2];
  connect(halves, both_halves, 2, cut_codes, 2, cut);
  const cudaq_edem_diagram stitched = {2, 2, halves, both_halves, 2, cut};
  cudaq_edem_view result = contracted(&stitched, 0, 0, &owner);
  same_value(&whole, &result);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&left_owner);
  cudaq_gf2_owned_buffer_release(&right_owner);

  /* A set that a path leaves and re-enters is not a window. */
  const uint32_t around[] = {2, 5}, side_by_side[] = {2, 3},
                 one_block[] = {0, 2, 4};
  uint32_t convex = 7;
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, around, 2, 0, &convex) ==
               CUDAQ_EDEM_OK &&
           !convex);
  result = whole;
  TA_CHECK(cudaq_edem_contract(&diagram, around, 2, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_CONTENT);
  TA_CHECK(!owner.data && result.map.data == whole.map.data);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, side_by_side, 2, 0,
                                        &convex) == CUDAQ_EDEM_OK &&
           convex);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, one_block, 3, 0, &convex) ==
               CUDAQ_EDEM_OK &&
           convex);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, 0, 0, 0, &convex) ==
               CUDAQ_EDEM_OK &&
           convex);

  /* Unwired neighbours contract side by side; a wire from outside stays an
   * input. */
  result = contracted(&diagram, side_by_side, 2, &owner);
  TA_CHECK(cudaq_edem_get_shape(&result, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.input_code_count == 2 && shape.output_code_count == 2 &&
           shape.fault_ports_count == 2 && shape.detector_ports_count == 2);
  cudaq_gf2_owned_buffer_release(&owner);
  result = contracted(&diagram, one_block, 3, &owner);
  TA_CHECK(cudaq_edem_get_shape(&result, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.input_code_count == 1 && shape.output_code_count == 2 &&
           shape.fault_ports_count == 2 && shape.detector_ports_count == 1);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&whole_owner);
}

static void rejected(const cudaq_edem_view *gadgets) {
  const uint32_t nodes[] = {PREP, ROUND, ROUND, OTHER_ROUND, GATE};
  const code_wire bad[][2] = {
      {{1, 0, 1, 0}, {0, 0, 1, 0}}, /* not from an earlier node */
      {{2, 0, 1, 0}, {0, 0, 1, 0}}, /* backwards */
      {{0, 0, 5, 0}, {0, 0, 1, 0}}, /* no such node */
      {{0, 1, 1, 0}, {0, 0, 1, 0}}, /* no such output bundle */
      {{0, 0, 1, 1}, {0, 0, 1, 0}}, /* no such input bundle */
      {{0, 0, 1, 0}, {0, 0, 2, 0}}, /* two consumers */
      {{0, 0, 2, 0}, {1, 0, 2, 0}}, /* two drivers */
      {{0, 0, 3, 0}, {1, 0, 2, 0}}, /* another code */
  };
  for (size_t i = 0; i <= sizeof(bad) / sizeof(*bad); ++i) {
    cudaq_gf2_diagram_wire wires[2];
    if (i < sizeof(bad) / sizeof(*bad)) {
      connect(gadgets, nodes, 5, bad[i], 2, wires);
    } else {
      /* A fault port and a detector port are not wired. */
      connect(gadgets, nodes, 5, bad[0] + 1, 1, wires);
      wires[1] = (cudaq_gf2_diagram_wire){
          {1, free_bundle(&gadgets[ROUND], CUDAQ_EDEM_OUTPUT,
                          CUDAQ_EDEM_DETECTOR, 0)},
          {2, free_bundle(&gadgets[ROUND], CUDAQ_EDEM_INPUT, CUDAQ_EDEM_FAULT,
                          0)}};
    }
    const cudaq_edem_diagram diagram = {KINDS, 5, gadgets, nodes, 2, wires};
    TA_CHECK(cudaq_edem_diagram_validate(&diagram, 0) ==
             CUDAQ_EDEM_INVALID_CONTENT);
    cudaq_gf2_owned_buffer owner = {0};
    cudaq_edem_view result = gadgets[0];
    uint32_t convex = 7;
    const uint32_t first = 0;
    TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, 0, &owner, &result) ==
             CUDAQ_EDEM_INVALID_CONTENT);
    TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, &first, 1, 0, &convex) ==
             CUDAQ_EDEM_INVALID_CONTENT);
    TA_CHECK(!owner.data && result.map.data == gadgets[0].map.data &&
             convex == 7);
  }

  const code_wire code = {0, 0, 1, 0};
  const uint32_t no_definition[] = {PREP, KINDS, ROUND};
  cudaq_gf2_diagram_wire wire;
  connect(gadgets, nodes, 3, &code, 1, &wire);
  const cudaq_edem_diagram diagram = {KINDS, 3, gadgets, nodes, 1, &wire},
                           empty = {0, 0, 0, 0, 0, 0},
                           no_nodes = {KINDS, 3, gadgets, 0, 0, 0},
                           no_definitions = {KINDS, 3, 0, nodes, 0, 0},
                           no_wires = {KINDS, 3, gadgets, nodes, 1, 0},
                           undefined = {KINDS, 3, gadgets, no_definition, 0, 0};
  cudaq_gf2_owned_buffer owner = {0};
  cudaq_edem_view result = gadgets[0];
  uint32_t convex = 7;
  const uint32_t unordered[] = {1, 0}, repeated[] = {1, 1}, beyond[] = {3},
                 first = 0;
  TA_CHECK(cudaq_edem_diagram_validate(&empty, 0) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_diagram_validate(0, 0) == CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_validate(&no_nodes, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_validate(&no_definitions, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_validate(&no_wires, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_validate(&undefined, 0) ==
           CUDAQ_EDEM_INVALID_CONTENT);
  TA_CHECK(cudaq_edem_contract(&empty, 0, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(0, 0, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, 0, 0, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, 0, &owner, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 1, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, &first, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, unordered, 2, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, repeated, 2, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, beyond, 1, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, &first, 1, 0, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, 0, 1, 0, &convex) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, unordered, 2, 0, &convex) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  owner.data = &owner;
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  owner.data = 0;
  TA_CHECK(!owner.data && result.map.data == gadgets[0].map.data &&
           convex == 7);
}

/* Every allocation may fail; nothing leaks and the outputs are untouched. */
static void failure_sites(const cudaq_edem_view *gadgets) {
  cudaq_gf2_diagram_wire wires[TWO_BLOCK_WIRES];
  const cudaq_edem_diagram diagram = two_block_diagram(gadgets, wires);
  const uint32_t window[] = {2, 3, 4};
  test_resource resource;
  test_resource_init(&resource);
  cudaq_gf2_memory memory = test_memory(&resource, &resource);
  cudaq_gf2_owned_buffer owner = {0};
  cudaq_edem_view view = gadgets[0];
  uint32_t convex = 7;
  TA_CHECK(cudaq_edem_contract(&diagram, window, 3, 0, &memory, &owner,
                               &view) == CUDAQ_EDEM_OK);
  uint64_t attempts = resource.attempts;
  TA_CHECK(attempts > 2 && owner.data != gadgets[0].map.data);
  cudaq_gf2_owned_buffer_release(&owner);
  test_resource_balanced(&resource);
  for (uint64_t fail = 1; fail <= attempts; ++fail) {
    test_resource_init(&resource);
    resource.fail_on_attempt = fail;
    memory = test_memory(&resource, &resource);
    view = gadgets[0];
    TA_CHECK(cudaq_edem_contract(&diagram, window, 3, 0, &memory, &owner,
                                 &view) == CUDAQ_EDEM_ALLOCATION_FAILED);
    TA_CHECK(test_same_owner(owner, (cudaq_gf2_owned_buffer){0}));
    TA_CHECK(view.map.data == gadgets[0].map.data &&
             view.map.size == gadgets[0].map.size);
    test_resource_balanced(&resource);
  }
  test_resource_init(&resource);
  resource.fail_on_attempt = 1;
  memory = test_memory(&resource, &resource);
  TA_CHECK(cudaq_edem_diagram_validate(&diagram, &memory) ==
           CUDAQ_EDEM_ALLOCATION_FAILED);
  test_resource_init(&resource);
  resource.fail_on_attempt = 1;
  memory = test_memory(&resource, &resource);
  TA_CHECK(
      cudaq_edem_diagram_is_convex(&diagram, window, 3, &memory, &convex) ==
          CUDAQ_EDEM_ALLOCATION_FAILED &&
      convex == 7);
  test_resource_balanced(&resource);
}

static cudaq_gf2_csc_view block(const cudaq_edem_view *value,
                                cudaq_edem_endpoint output,
                                cudaq_edem_endpoint input) {
  cudaq_gf2_wire out, in;
  cudaq_gf2_map_shape shape;
  TA_CHECK(cudaq_edem_resolve_endpoint(value, CUDAQ_EDEM_OUTPUT, output,
                                       &out) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_resolve_endpoint(value, CUDAQ_EDEM_INPUT, input, &in) ==
           CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_gf2_map_get_shape(&value->map, &shape) == CUDAQ_GF2_OK);
  for (uint64_t i = 0; i < shape.block_count; ++i) {
    cudaq_gf2_map_matrix_block found;
    TA_CHECK(cudaq_gf2_map_get_matrix_block(&value->map, i, &found) ==
             CUDAQ_GF2_OK);
    if (found.output.bundle == out.bundle && found.output.wire == out.wire &&
        found.input.bundle == in.bundle && found.input.wire == in.wire)
      return found.matrix;
  }
  return (cudaq_gf2_csc_view){0};
}

static void same_block(cudaq_gf2_csc_view a, cudaq_gf2_csc_view b) {
  TA_CHECK(a.rows == b.rows && a.columns == b.columns &&
           a.nonzeros == b.nonzeros);
  if (!a.nonzeros)
    return;
  TA_CHECK(
      !memcmp(a.column_offsets, b.column_offsets,
              (a.columns + 1) * sizeof(uint64_t)) &&
      !memcmp(a.row_indices, b.row_indices, a.nonzeros * sizeof(uint32_t)));
}

/* The boundary says, port by port, what a contraction keeps. */
static void boundaries(const cudaq_edem_view *gadgets) {
  cudaq_gf2_diagram_wire wires[TWO_BLOCK_WIRES];
  const cudaq_edem_diagram diagram = two_block_diagram(gadgets, wires);
  cudaq_gf2_owned_buffer whole_owner = {0}, owner = {0};
  cudaq_edem_view whole = contracted(&diagram, 0, 0, &whole_owner), result;
  cudaq_edem_shape shape;

  /* The boundary that keeps everything is the order of the result: the
   * fault ports of every node, then nothing open; detectors, observables. */
  cudaq_gf2_diagram_port inputs[16], outputs[16];
  cudaq_gf2_boundary all, counted;
  TA_CHECK(cudaq_edem_diagram_boundary(&diagram, 0, 0, 0, 0, 0, 0, 0,
                                       &counted) == CUDAQ_EDEM_OK);
  TA_CHECK(counted.input_count == 8 && counted.output_count == 8);
  TA_CHECK(cudaq_edem_diagram_boundary(&diagram, 0, 0, 0, inputs, 7, outputs,
                                       16, &all) ==
           CUDAQ_EDEM_INSUFFICIENT_CAPACITY);
  TA_CHECK(cudaq_edem_diagram_boundary(&diagram, 0, 0, 0, inputs, 16, outputs,
                                       16, &all) == CUDAQ_EDEM_OK);
  const uint32_t fault_nodes[] = {0, 1, 2, 3, 5, 6, 7, 8},
                 output_nodes[] = {2, 3, 5, 6, 7, 8, 7, 8};
  for (unsigned i = 0; i < 8; ++i)
    TA_CHECK(inputs[i].node == fault_nodes[i] && inputs[i].bundle == 0 &&
             outputs[i].node == output_nodes[i] &&
             outputs[i].bundle == (i < 6 ? 0u : 1u));
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, &all, 0, &owner, &result) ==
           CUDAQ_EDEM_OK);
  same_value(&whole, &result);
  cudaq_gf2_owned_buffer_release(&owner);

  /* Kinds are grouped whatever the order given; within a kind the given
   * order stays. Faults that are not listed are left out, and outputs that
   * are not listed are dropped. */
  const cudaq_gf2_diagram_port some_inputs[] = {{6, 0}, {2, 0}},
                               some_outputs[] = {
                                   {8, 1}, {6, 0}, {7, 1}, {5, 0}};
  const cudaq_gf2_boundary some = {2, 4, some_inputs, some_outputs};
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, &some, 0, &owner, &result) ==
           CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_get_shape(&result, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.fault_ports_count == 2 && shape.detector_ports_count == 2 &&
           shape.observable_ports_count == 2 && !shape.input_code_count &&
           !shape.output_code_count);
  /* Whole: faults of nodes 0 1 2 3 5 6 7 8, detectors of 2 3 5 6 7 8,
   * observables of 7 8. Kept: faults of 6 and 2; detectors of 6 and 5;
   * observables of 8 and 7. */
  const uint32_t kept_faults[] = {5, 2}, kept_detectors[] = {3, 2},
                 kept_observables[] = {1, 0};
  for (uint32_t f = 0; f < 2; ++f) {
    const cudaq_edem_endpoint from = {CUDAQ_EDEM_FAULT, f},
                              source = {CUDAQ_EDEM_FAULT, kept_faults[f]};
    for (uint32_t r = 0; r < 2; ++r) {
      same_block(
          block(&result, (cudaq_edem_endpoint){CUDAQ_EDEM_DETECTOR, r}, from),
          block(&whole,
                (cudaq_edem_endpoint){CUDAQ_EDEM_DETECTOR, kept_detectors[r]},
                source));
      same_block(
          block(&result, (cudaq_edem_endpoint){CUDAQ_EDEM_OBSERVABLE, r}, from),
          block(
              &whole,
              (cudaq_edem_endpoint){CUDAQ_EDEM_OBSERVABLE, kept_observables[r]},
              source));
    }
    uint32_t size, groups;
    cudaq_edem_fault_group group;
    TA_CHECK(cudaq_edem_get_fault(&result, f, &size, &groups) == CUDAQ_EDEM_OK);
    TA_CHECK(size == 2 && groups == 1);
    TA_CHECK(cudaq_edem_get_group(&result, f, 0, &group) == CUDAQ_EDEM_OK);
    TA_CHECK(group.probabilities[0] == 0.1 && group.probabilities[1] == 0.2);
  }
  cudaq_gf2_owned_buffer_release(&owner);

  /* A window: an input bundle that is not listed is closed with zero, and a
   * bundle consumed inside the set can still be listed as an output. */
  const uint32_t window[] = {2, 4, 5};
  const uint32_t code_in = code_bundle(gadgets, two_block_nodes, 9, 4,
                                       CUDAQ_EDEM_INPUT, 1),
                 code_out = code_bundle(gadgets, two_block_nodes, 9, 4,
                                        CUDAQ_EDEM_OUTPUT, 0),
                 round_out = code_bundle(gadgets, two_block_nodes, 9, 5,
                                         CUDAQ_EDEM_OUTPUT, 0);
  const cudaq_gf2_diagram_port window_inputs[] = {{2, 0}, {4, code_in}},
                               window_outputs[] = {
                                   {5, round_out}, {4, code_out}, {5, 0}};
  const cudaq_gf2_boundary cut = {2, 3, window_inputs, window_outputs};
  TA_CHECK(cudaq_edem_contract(&diagram, window, 3, &cut, 0, &owner, &result) ==
           CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_get_shape(&result, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.fault_ports_count == 1 && shape.input_code_count == 1 &&
           shape.detector_ports_count == 1 && shape.output_code_count == 2);
  /* The gate adds the second block's frame to the first; the round passes
   * it on. So does the listed wire between them. */
  const cudaq_edem_endpoint L_in = {CUDAQ_EDEM_LOGICAL, 0},
                            L_after = {CUDAQ_EDEM_LOGICAL, 0},
                            L_between = {CUDAQ_EDEM_LOGICAL, 1};
  TA_CHECK(block(&result, L_after, L_in).nonzeros == 2 &&
           block(&result, L_between, L_in).nonzeros == 2);
  cudaq_gf2_owned_buffer_release(&owner);

  /* Rejected: an input that a node of the set drives, a port twice, a port
   * of a node outside the set, a bundle that does not exist. */
  const uint32_t driven =
      code_bundle(gadgets, two_block_nodes, 9, 4, CUDAQ_EDEM_INPUT, 0);
  const cudaq_gf2_diagram_port wrong[][2] = {{{4, driven}, {2, 0}},
                                             {{2, 0}, {2, 0}},
                                             {{3, 0}, {2, 0}},
                                             {{2, MISSING}, {2, 0}},
                                             {{MISSING, 0}, {2, 0}}};
  for (size_t i = 0; i < sizeof(wrong) / sizeof(*wrong); ++i) {
    const cudaq_gf2_boundary bad = {2, 0, wrong[i], 0};
    result = whole;
    TA_CHECK(cudaq_edem_contract(&diagram, window, 3, &bad, 0, &owner,
                                 &result) == CUDAQ_EDEM_INVALID_CONTENT);
    TA_CHECK(!owner.data && result.map.data == whole.map.data);
  }
  const cudaq_gf2_boundary twice = {0, 2, 0, wrong[1]}, no_list = {1, 0, 0, 0};
  TA_CHECK(cudaq_edem_contract(&diagram, window, 3, &twice, 0, &owner,
                               &result) == CUDAQ_EDEM_INVALID_CONTENT);
  TA_CHECK(cudaq_edem_contract(&diagram, window, 3, &no_list, 0, &owner,
                               &result) == CUDAQ_EDEM_INVALID_ARGUMENT);
  cudaq_gf2_owned_buffer_release(&whole_owner);
}

/* Opening an input bundle turns its coordinates into faults with a prior. */
static void openings(const cudaq_edem_view *gadgets) {
  cudaq_gf2_owned_buffer owner = {0}, dem_owner = {0}, next_owner = {0},
                         mapping = {0};
  cudaq_edem_view opened;
  cudaq_edem_shape shape;
  const cudaq_edem_opening first = {0, 0, 0.5};
  TA_CHECK(cudaq_edem_open_inputs(&gadgets[ROUND], &first, 1, 0, &owner,
                                  &opened) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_get_shape(&opened, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.fault_ports_count == 2 && shape.input_code_count == 0 &&
           shape.output_code_count == 1 && shape.detector_ports_count == 1);
  uint32_t size, groups;
  cudaq_edem_fault_group group;
  TA_CHECK(cudaq_edem_get_fault(&opened, 1, &size, &groups) == CUDAQ_EDEM_OK);
  TA_CHECK(size == 4 && groups == 1);
  TA_CHECK(cudaq_edem_get_group(&opened, 1, 0, &group) == CUDAQ_EDEM_OK);
  TA_CHECK(group.kind == CUDAQ_EDEM_INDEPENDENT && group.size == 4);
  for (unsigned i = 0; i < 4; ++i)
    TA_CHECK(group.fault_ids[i] == i && group.probabilities[i] == 0.5);
  TA_CHECK(cudaq_edem_get_fault(&opened, 0, &size, &groups) == CUDAQ_EDEM_OK);
  TA_CHECK(size == 2 && groups == 1);
  /* With one input bundle the vector layout is unchanged: F, then V, S, L. */
  for (unsigned bits = 0; bits < 64; ++bits) {
    uint8_t x[6], before[5], after[5];
    for (unsigned j = 0; j < 6; ++j)
      x[j] = (bits >> j) & 1;
    TA_CHECK(cudaq_gf2_map_apply(&gadgets[ROUND].map, x, 6, before, 5) ==
             CUDAQ_GF2_OK);
    TA_CHECK(cudaq_gf2_map_apply(&opened.map, x, 6, after, 5) == CUDAQ_GF2_OK);
    TA_CHECK(!memcmp(before, after, 5));
  }
  cudaq_gf2_owned_buffer_release(&owner);

  /* The second bundle of the gate: its coordinates move in front of the
   * first bundle's. Nothing to open is a copy. */
  const cudaq_edem_opening second = {1, 0, 0.25};
  TA_CHECK(cudaq_edem_open_inputs(&gadgets[GATE], &second, 1, 0, &owner,
                                  &opened) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_get_shape(&opened, &shape) == CUDAQ_EDEM_OK);
  TA_CHECK(shape.fault_ports_count == 1 && shape.input_code_count == 1 &&
           shape.output_code_count == 2);
  for (unsigned bits = 0; bits < 256; ++bits) {
    uint8_t x[8], moved[8], before[8], after[8];
    for (unsigned j = 0; j < 8; ++j)
      x[j] = (bits >> j) & 1;
    memcpy(moved, x + 4, 4);
    memcpy(moved + 4, x, 4);
    TA_CHECK(cudaq_gf2_map_apply(&gadgets[GATE].map, x, 8, before, 8) ==
             CUDAQ_GF2_OK);
    TA_CHECK(cudaq_gf2_map_apply(&opened.map, moved, 8, after, 8) ==
             CUDAQ_GF2_OK);
    TA_CHECK(!memcmp(before, after, 8));
  }
  cudaq_gf2_owned_buffer_release(&owner);
  TA_CHECK(cudaq_edem_open_inputs(&gadgets[GATE], 0, 0, 0, &owner, &opened) ==
           CUDAQ_EDEM_OK);
  same_value(&gadgets[GATE], &opened);
  cudaq_gf2_owned_buffer_release(&owner);
  const cudaq_edem_opening both_bundles[] = {{1, 0, 0.25}, {0, 0, 1.0}};
  TA_CHECK(cudaq_edem_open_inputs(&gadgets[GATE], both_bundles, 2, 0, &owner,
                                  &opened) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_get_group(&opened, 0, 0, &group) == CUDAQ_EDEM_OK);
  TA_CHECK(group.probabilities[3] == 0.25);
  TA_CHECK(cudaq_edem_get_group(&opened, 1, 0, &group) == CUDAQ_EDEM_OK);
  TA_CHECK(group.probabilities[0] == 1.0);
  cudaq_gf2_owned_buffer_release(&owner);

  /* A window of the chain goes from its diagram to a decoder-facing model:
   * contract, open what enters, project, factor, coalesce. */
  const uint32_t nodes[] = {PREP, ROUND, ROUND, MEASURE}, window[] = {2, 3};
  const code_wire codes[] = {{0, 0, 1, 0}, {1, 0, 2, 0}, {2, 0, 3, 0}};
  cudaq_gf2_diagram_wire wires[3];
  connect(gadgets, nodes, 4, codes, 3, wires);
  const cudaq_edem_diagram diagram = {KINDS, 4, gadgets, nodes, 3, wires};
  cudaq_edem_view contracted_window = contracted(&diagram, window, 2, &owner);
  cudaq_edem_dem_view dem, independent, merged;
  uint32_t closed = 1;
  TA_CHECK(cudaq_edem_is_dem(&contracted_window, &closed) == CUDAQ_EDEM_OK &&
           !closed);
  TA_CHECK(cudaq_edem_project_dem(&contracted_window, 0, &dem_owner, &dem) ==
           CUDAQ_EDEM_INVALID_CONTENT);
  TA_CHECK(cudaq_edem_open_inputs(&contracted_window, &first, 1, 0, &next_owner,
                                  &opened) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_project_dem(&opened, 0, &dem_owner, &dem) ==
           CUDAQ_EDEM_OK);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&next_owner);
  TA_CHECK(cudaq_edem_into_independent_faults_dem(
               &dem, 0, &owner, &independent) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_coalesce_dem_columns(&independent, 0, &next_owner,
                                           &merged, &mapping) == CUDAQ_EDEM_OK);
  /* Faults of two nodes and four opened coordinates; the opened frame bits
   * and the second node's frame fault flip nothing here. */
  TA_CHECK(mapping.size == 7 * sizeof(uint64_t));
  cudaq_gf2_owned_buffer_release(&mapping);
  cudaq_gf2_owned_buffer_release(&next_owner);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&dem_owner);

  /* Rejected: no such bundle, a bundle twice, a prior outside [0, 1], a
   * reserved field, a missing list. */
  const cudaq_edem_opening bad[][2] = {{{2, 0, 0.5}, {0, 0, 0.5}},
                                       {{1, 0, 0.5}, {1, 0, 0.5}},
                                       {{1, 0, 1.5}, {0, 0, 0.5}},
                                       {{1, 0, -0.5}, {0, 0, 0.5}},
                                       {{1, 1, 0.5}, {0, 0, 0.5}}};
  opened = gadgets[0];
  for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i)
    TA_CHECK(cudaq_edem_open_inputs(&gadgets[GATE], bad[i], 2, 0, &owner,
                                    &opened) == CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_open_inputs(&gadgets[GATE], 0, 1, 0, &owner, &opened) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_open_inputs(&gadgets[PREP], &first, 1, 0, &owner,
                                  &opened) == CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(!owner.data && opened.map.data == gadgets[0].map.data);
  for (uint64_t fail = 1;; ++fail) {
    test_resource resource;
    test_resource_init(&resource);
    resource.fail_on_attempt = fail;
    cudaq_gf2_memory memory = test_memory(&resource, &resource);
    const cudaq_edem_status status = cudaq_edem_open_inputs(
        &gadgets[GATE], both_bundles, 2, &memory, &owner, &opened);
    if (status == CUDAQ_EDEM_OK) {
      cudaq_gf2_owned_buffer_release(&owner);
      test_resource_balanced(&resource);
      TA_CHECK(fail > 2);
      break;
    }
    TA_CHECK(status == CUDAQ_EDEM_ALLOCATION_FAILED && !owner.data);
    test_resource_balanced(&resource);
  }
}

/* A packed diagram holds nodes, wires and the fingerprint of its registry. */
static void packed(const cudaq_edem_view *gadgets) {
  cudaq_gf2_diagram_wire wires[TWO_BLOCK_WIRES], reversed[TWO_BLOCK_WIRES];
  const cudaq_edem_diagram diagram = two_block_diagram(gadgets, wires);
  cudaq_edem_diagram shuffled = diagram, read;
  for (unsigned i = 0; i < TWO_BLOCK_WIRES; ++i)
    reversed[i] = wires[TWO_BLOCK_WIRES - 1 - i];
  shuffled.wires = reversed;
  cudaq_gf2_owned_buffer bytes = {0}, again = {0}, owner = {0},
                         expected_owner = {0};
  TA_CHECK(cudaq_edem_diagram_pack(&diagram, 0, &bytes) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_diagram_pack(&shuffled, 0, &again) == CUDAQ_EDEM_OK);
  TA_CHECK(bytes.size == again.size &&
           !memcmp(bytes.data, again.data, (size_t)bytes.size));
  cudaq_gf2_owned_buffer_release(&again);
  TA_CHECK(bytes.size == 64 + 8 + 40 + TWO_BLOCK_WIRES * 16 + 3 * 32);

  TA_CHECK(cudaq_edem_diagram_read(bytes.data, bytes.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_OK);
  TA_CHECK(read.definition_count == KINDS && read.definitions == gadgets &&
           read.node_count == TWO_BLOCK_NODES &&
           read.wire_count == TWO_BLOCK_WIRES &&
           !memcmp(read.nodes, two_block_nodes, sizeof(two_block_nodes)));
  TA_CHECK((const uint8_t *)read.nodes > (const uint8_t *)bytes.data &&
           (const uint8_t *)read.wires > (const uint8_t *)read.nodes);
  cudaq_edem_view expected = contracted(&diagram, 0, 0, &expected_owner),
                  result = contracted(&read, 0, 0, &owner);
  same_value(&expected, &result);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&expected_owner);

  /* A registry is identified by its fingerprint: the same definitions in
   * another order, or fewer of them, are another registry. */
  cudaq_edem_view other[KINDS];
  uint64_t fingerprint, other_fingerprint;
  memcpy(other, gadgets, sizeof(other));
  other[PREP] = gadgets[MEASURE];
  other[MEASURE] = gadgets[PREP];
  TA_CHECK(cudaq_edem_registry_fingerprint(gadgets, KINDS, &fingerprint) ==
           CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_registry_fingerprint(other, KINDS, &other_fingerprint) ==
               CUDAQ_EDEM_OK &&
           fingerprint != other_fingerprint);
  TA_CHECK(cudaq_edem_registry_fingerprint(
               gadgets, KINDS - 1, &other_fingerprint) == CUDAQ_EDEM_OK &&
           fingerprint != other_fingerprint);
  read.node_count = 77;
  TA_CHECK(cudaq_edem_diagram_read(bytes.data, bytes.size, other, KINDS, 0,
                                   &read) == CUDAQ_EDEM_INVALID_CONTENT);
  TA_CHECK(cudaq_edem_diagram_read(bytes.data, bytes.size, gadgets, KINDS - 1,
                                   0, &read) == CUDAQ_EDEM_INVALID_CONTENT);

  /* Neither value reads as the other. */
  cudaq_edem_view not_an_edem;
  TA_CHECK(cudaq_edem_read(bytes.data, bytes.size, 0, &not_an_edem) ==
           CUDAQ_EDEM_UNSUPPORTED_VERSION);
  TA_CHECK(cudaq_edem_diagram_read(gadgets[ROUND].map.data,
                                   gadgets[ROUND].map.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_UNSUPPORTED_VERSION);

  /* Damaged bytes: a wrong size, unsorted wires, a wire that is not valid,
   * nonzero padding, a wrong count. */
  uint8_t *copy = malloc((size_t)bytes.size);
  TA_CHECK(copy && (uintptr_t)copy % 8 == 0);
  const cudaq_gf2_packed_header *header = bytes.data;
  const cudaq_gf2_packed_section *sections =
      (const cudaq_gf2_packed_section *)((const uint8_t *)bytes.data +
                                         header->directory_offset);
  TA_CHECK(cudaq_edem_diagram_read(bytes.data, bytes.size - 8, gadgets, KINDS,
                                   0, &read) == CUDAQ_EDEM_INVALID_CONTENT);
  memcpy(copy, bytes.data, (size_t)bytes.size);
  cudaq_gf2_diagram_wire *stored =
      (cudaq_gf2_diagram_wire *)(copy + sections[2].offset);
  const cudaq_gf2_diagram_wire swapped = stored[0];
  stored[0] = stored[1];
  stored[1] = swapped;
  TA_CHECK(cudaq_edem_diagram_read(copy, bytes.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_INVALID_CONTENT);
  memcpy(copy, bytes.data, (size_t)bytes.size);
  stored[0].source.node = 8;
  TA_CHECK(cudaq_edem_diagram_read(copy, bytes.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_INVALID_CONTENT);
  memcpy(copy, bytes.data, (size_t)bytes.size);
  copy[sections[1].offset + sizeof(two_block_nodes)] = 1;
  TA_CHECK(cudaq_edem_diagram_read(copy, bytes.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_INVALID_CONTENT);
  memcpy(copy, bytes.data, (size_t)bytes.size);
  ((cudaq_gf2_packed_section *)(copy + header->directory_offset))[1].count = 8;
  TA_CHECK(cudaq_edem_diagram_read(copy, bytes.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_INVALID_CONTENT);
  TA_CHECK(read.node_count == 77);
  free(copy);
  cudaq_gf2_owned_buffer_release(&bytes);

  /* An empty diagram packs, and a diagram that is not valid does not. */
  const cudaq_edem_diagram empty = {KINDS, 0, gadgets, 0, 0, 0};
  TA_CHECK(cudaq_edem_diagram_pack(&empty, 0, &bytes) == CUDAQ_EDEM_OK);
  TA_CHECK(bytes.size == 64 + 8 + 3 * 32);
  TA_CHECK(cudaq_edem_diagram_read(bytes.data, bytes.size, gadgets, KINDS, 0,
                                   &read) == CUDAQ_EDEM_OK &&
           !read.node_count && !read.wire_count);
  cudaq_gf2_owned_buffer_release(&bytes);
  reversed[0].source.node = 8;
  TA_CHECK(cudaq_edem_diagram_pack(&shuffled, 0, &bytes) ==
               CUDAQ_EDEM_INVALID_CONTENT &&
           !bytes.data);
}

int main(void) {
  cudaq_gf2_owned_buffer owners[KINDS] = {{0}};
  cudaq_edem_view gadgets[KINDS];
  for (unsigned kind = 0; kind < KINDS; ++kind)
    make(kind, &owners[kind], &gadgets[kind]);
  chain(gadgets);
  two_blocks(gadgets);
  rejected(gadgets);
  failure_sites(gadgets);
  boundaries(gadgets);
  openings(gadgets);
  packed(gadgets);
  for (unsigned kind = 0; kind < KINDS; ++kind)
    cudaq_gf2_owned_buffer_release(&owners[kind]);
  return 0;
}
