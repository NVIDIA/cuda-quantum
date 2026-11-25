/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "../../math/gf2/test/test_allocator.h"
#include "cudaq/edem/composition.h"
#include "cudaq/edem/diagram.h"

/* Small gadgets on one code with V, S and L widths 1, 1 and 2. */
enum { PREP, ROUND, MEASURE, GATE, OTHER_ROUND, KINDS };

static const uint64_t one_offsets[] = {0, 1}, two_offsets[] = {0, 1, 2},
                      first_offsets[] = {0, 1, 1}, second_offsets[] = {0, 0, 1};
static const uint32_t zero[] = {0}, both[] = {0, 0}, identity_rows[] = {0, 1},
                      second_row[] = {1};
#define ONE                                                                    \
  { 1, 1, 1, one_offsets, zero }
#define IDENTITY                                                               \
  { 2, 2, 2, two_offsets, identity_rows }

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
      {V0, V0, ONE},      {S0, F, row_first}, {L0, L0, IDENTITY},
      {L0, F, into_second}, {D, S0, ONE},     {D, V0, ONE},
      {D, F, row_both}};
  const cudaq_edem_matrix_block measure[] = {
      {D, S0, ONE}, {D, F, ONE}, {O, L0, read_first}};
  /* The second block's syndrome and the first block's frame pick up the
   * other block's: a stand-in for a transversal gate. */
  const cudaq_edem_matrix_block gate[] = {
      {V0, V0, ONE}, {S0, S0, ONE}, {L0, L0, IDENTITY}, {L0, L1, IDENTITY},
      {V1, V1, ONE}, {S1, S1, ONE}, {S1, S0, ONE},      {L1, L1, IDENTITY}};
  cudaq_edem_description d = {0};
  d.code_table = (cudaq_edem_code_table){1, kind == OTHER_ROUND ? &other : &test};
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
  TA_CHECK(cudaq_edem_contract(diagram, nodes, count, 0, owner, &result) ==
           CUDAQ_EDEM_OK);
  return result;
}

/* A chain wired bundle by bundle is what compose_chain composes. */
static void chain(const cudaq_edem_view *gadgets) {
  const cudaq_edem_view nodes[] = {gadgets[PREP], gadgets[ROUND],
                                   gadgets[ROUND], gadgets[MEASURE]};
  /* Wires may come in any order. */
  const cudaq_edem_diagram_wire wires[] = {
      {2, 0, 3, 0}, {0, 0, 1, 0}, {1, 0, 2, 0}};
  const cudaq_edem_diagram diagram = {4, 0, nodes, 3, wires};
  TA_CHECK(cudaq_edem_diagram_check(&diagram, 0) == CUDAQ_EDEM_OK);
  cudaq_gf2_owned_buffer expected_owner = {0}, owner = {0};
  cudaq_edem_view expected, result;
  TA_CHECK(cudaq_edem_compose_chain(nodes, 4, 0, &expected_owner, &expected) ==
           CUDAQ_EDEM_OK);
  result = contracted(&diagram, 0, 0, &owner);
  same_value(&expected, &result);
  uint32_t closed = 0;
  TA_CHECK(cudaq_edem_is_dem(&result, &closed) == CUDAQ_EDEM_OK && closed);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&expected_owner);

  /* A window of the chain keeps its crossing wires as boundaries. */
  const uint32_t middle[] = {1, 2}, last[] = {3};
  TA_CHECK(cudaq_edem_compose_chain(nodes + 1, 2, 0, &expected_owner,
                                    &expected) == CUDAQ_EDEM_OK);
  result = contracted(&diagram, middle, 2, &owner);
  same_value(&expected, &result);
  cudaq_gf2_owned_buffer_release(&owner);
  cudaq_gf2_owned_buffer_release(&expected_owner);
  TA_CHECK(cudaq_edem_compose_chain(nodes + 3, 1, 0, &expected_owner,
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
static const cudaq_edem_diagram_wire two_block_wires[] = {
    {0, 0, 2, 0}, {1, 0, 3, 0}, {2, 0, 4, 0}, {3, 0, 4, 1},
    {4, 0, 5, 0}, {4, 1, 6, 0}, {5, 0, 7, 0}, {6, 0, 8, 0}};

static void two_blocks(const cudaq_edem_view *gadgets) {
  const cudaq_edem_view nodes[] = {
      gadgets[PREP],  gadgets[PREP],  gadgets[ROUND],
      gadgets[ROUND], gadgets[GATE],  gadgets[ROUND],
      gadgets[ROUND], gadgets[MEASURE], gadgets[MEASURE]};
  const cudaq_edem_diagram diagram = {9, 0, nodes, 8, two_block_wires};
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
  const cudaq_edem_diagram_wire cut[] = {{0, 0, 1, 0}, {0, 1, 1, 1}};
  const cudaq_edem_diagram stitched = {2, 0, halves, 2, cut};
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
  TA_CHECK(cudaq_edem_contract(&diagram, around, 2, 0, &owner, &result) ==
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
  const cudaq_edem_view nodes[] = {gadgets[PREP], gadgets[ROUND],
                                   gadgets[ROUND], gadgets[OTHER_ROUND],
                                   gadgets[GATE]};
  const cudaq_edem_diagram_wire bad[][2] = {
      {{1, 0, 1, 0}, {0, 0, 1, 0}}, /* not from an earlier node */
      {{2, 0, 1, 0}, {0, 0, 1, 0}}, /* backwards */
      {{0, 0, 5, 0}, {0, 0, 1, 0}}, /* no such node */
      {{0, 1, 1, 0}, {0, 0, 1, 0}}, /* no such output bundle */
      {{0, 0, 1, 1}, {0, 0, 1, 0}}, /* no such input bundle */
      {{0, 0, 1, 0}, {0, 0, 2, 0}}, /* two consumers */
      {{0, 0, 2, 0}, {1, 0, 2, 0}}, /* two drivers */
      {{0, 0, 3, 0}, {1, 0, 2, 0}}, /* another code */
  };
  for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
    const cudaq_edem_diagram diagram = {5, 0, nodes, 2, bad[i]};
    TA_CHECK(cudaq_edem_diagram_check(&diagram, 0) ==
             CUDAQ_EDEM_INVALID_CONTENT);
    cudaq_gf2_owned_buffer owner = {0};
    cudaq_edem_view result = nodes[0];
    uint32_t convex = 7;
    const uint32_t first = 0;
    TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, &owner, &result) ==
             CUDAQ_EDEM_INVALID_CONTENT);
    TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, &first, 1, 0, &convex) ==
             CUDAQ_EDEM_INVALID_CONTENT);
    TA_CHECK(!owner.data && result.map.data == nodes[0].map.data &&
             convex == 7);
  }

  const cudaq_edem_diagram_wire wire = {0, 0, 1, 0};
  const cudaq_edem_diagram diagram = {3, 0, nodes, 1, &wire},
                           empty = {0, 0, 0, 0, 0},
                           no_nodes = {3, 0, 0, 0, 0},
                           no_wires = {3, 0, nodes, 1, 0};
  cudaq_gf2_owned_buffer owner = {0};
  cudaq_edem_view result = nodes[0];
  uint32_t convex = 7;
  const uint32_t unordered[] = {1, 0}, repeated[] = {1, 1}, beyond[] = {3},
                 first = 0;
  TA_CHECK(cudaq_edem_diagram_check(&empty, 0) == CUDAQ_EDEM_OK);
  TA_CHECK(cudaq_edem_diagram_check(0, 0) == CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_check(&no_nodes, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_check(&no_wires, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&empty, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(0, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, 0, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, &owner, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 1, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, &first, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, unordered, 2, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, repeated, 2, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_contract(&diagram, beyond, 1, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, &first, 1, 0, 0) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, 0, 1, 0, &convex) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, unordered, 2, 0, &convex) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  owner.data = &owner;
  TA_CHECK(cudaq_edem_contract(&diagram, 0, 0, 0, &owner, &result) ==
           CUDAQ_EDEM_INVALID_ARGUMENT);
  owner.data = 0;
  TA_CHECK(!owner.data && result.map.data == nodes[0].map.data && convex == 7);
}

/* Every allocation may fail; nothing leaks and the outputs are untouched. */
static void failure_sites(const cudaq_edem_view *gadgets) {
  const cudaq_edem_view nodes[] = {
      gadgets[PREP],  gadgets[PREP],  gadgets[ROUND],
      gadgets[ROUND], gadgets[GATE],  gadgets[ROUND],
      gadgets[ROUND], gadgets[MEASURE], gadgets[MEASURE]};
  const cudaq_edem_diagram diagram = {9, 0, nodes, 8, two_block_wires};
  const uint32_t window[] = {2, 3, 4};
  test_resource resource;
  test_resource_init(&resource);
  cudaq_gf2_memory memory = test_memory(&resource, &resource);
  cudaq_gf2_owned_buffer owner = {0};
  cudaq_edem_view view = nodes[0];
  uint32_t convex = 7;
  TA_CHECK(cudaq_edem_contract(&diagram, window, 3, &memory, &owner, &view) ==
           CUDAQ_EDEM_OK);
  uint64_t attempts = resource.attempts;
  TA_CHECK(attempts > 2 && owner.data != nodes[0].map.data);
  cudaq_gf2_owned_buffer_release(&owner);
  test_resource_balanced(&resource);
  for (uint64_t fail = 1; fail <= attempts; ++fail) {
    test_resource_init(&resource);
    resource.fail_on_attempt = fail;
    memory = test_memory(&resource, &resource);
    view = nodes[0];
    TA_CHECK(cudaq_edem_contract(&diagram, window, 3, &memory, &owner, &view) ==
             CUDAQ_EDEM_ALLOCATION_FAILED);
    TA_CHECK(test_same_owner(owner, (cudaq_gf2_owned_buffer){0}));
    TA_CHECK(view.map.data == nodes[0].map.data &&
             view.map.size == nodes[0].map.size);
    test_resource_balanced(&resource);
  }
  test_resource_init(&resource);
  resource.fail_on_attempt = 1;
  memory = test_memory(&resource, &resource);
  TA_CHECK(cudaq_edem_diagram_check(&diagram, &memory) ==
           CUDAQ_EDEM_ALLOCATION_FAILED);
  test_resource_init(&resource);
  resource.fail_on_attempt = 1;
  memory = test_memory(&resource, &resource);
  TA_CHECK(cudaq_edem_diagram_is_convex(&diagram, window, 3, &memory,
                                        &convex) ==
               CUDAQ_EDEM_ALLOCATION_FAILED &&
           convex == 7);
  test_resource_balanced(&resource);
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
  for (unsigned kind = 0; kind < KINDS; ++kind)
    cudaq_gf2_owned_buffer_release(&owners[kind]);
  return 0;
}
