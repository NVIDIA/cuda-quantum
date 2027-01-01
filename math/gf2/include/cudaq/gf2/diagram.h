/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#pragma once

#include "cudaq/gf2/map.h"
#ifdef __cplusplus
extern "C" {
#endif

/* One bundle of one node. Whether it is an input or an output bundle follows
 * from where the port is used. */
typedef struct cudaq_gf2_diagram_port {
  uint32_t node, bundle;
} cudaq_gf2_diagram_port;

/* An output bundle of one node carried to an input bundle of a later node.
 * Wire i of the source bundle feeds wire i of the target bundle. */
typedef struct cudaq_gf2_diagram_wire {
  cudaq_gf2_diagram_port source, target;
} cudaq_gf2_diagram_wire;

/* A borrowed diagram of typed maps. definitions is a table of checked maps.
 * Node i is one occurrence of definitions[nodes[i]]; a definition may occur
 * at any number of nodes. Node indices are a topological order: every wire
 * has source.node < target.node, so the diagram is acyclic. Both ends of a
 * wire are interface bundles of one type (name, role and wire count) with
 * equal widths. An input bundle has at most one driver and an output bundle
 * at most one consumer. Wires may be given in any order. */
typedef struct cudaq_gf2_diagram {
  uint32_t definition_count, node_count;
  const cudaq_gf2_map_view *definitions;
  const uint32_t *nodes;
  uint64_t wire_count;
  const cudaq_gf2_diagram_wire *wires;
} cudaq_gf2_diagram;

/* The inputs and outputs of the map that a set of nodes contracts to. inputs
 * names input bundles of nodes in the set that no node of the set drives; in
 * this order they are the result's input bundles. outputs names output
 * bundles of nodes in the set; in this order they are the result's output
 * bundles. Free and interface bundles are named alike. A port occurs at most
 * once in each list.
 *
 * An input bundle that no node of the set drives and that is not listed
 * carries zero. An output bundle that is not listed is dropped. An output
 * bundle may be listed although a node of the set consumes it; the result
 * then also reports the value on that wire. */
typedef struct cudaq_gf2_boundary {
  uint64_t input_count, output_count;
  const cudaq_gf2_diagram_port *inputs, *outputs;
} cudaq_gf2_boundary;

/* Check the rules of cudaq_gf2_diagram. Scratch only; NULL memory selects the
 * heap. */
cudaq_gf2_status cudaq_gf2_diagram_validate(const cudaq_gf2_diagram *diagram,
                                            const cudaq_gf2_memory *memory);

/* Whether no path leaves the node set and comes back to it. nodes holds
 * strictly increasing node indices; the empty set is convex. The diagram is
 * validated first. On error, result is unchanged. */
cudaq_gf2_status cudaq_gf2_diagram_is_convex(const cudaq_gf2_diagram *diagram,
                                             const uint32_t *nodes,
                                             uint32_t count,
                                             const cudaq_gf2_memory *memory,
                                             uint32_t *result);

/* The boundary that keeps everything: every input bundle that no node of the
 * set drives, and every output bundle that no node of the set consumes, each
 * in node order, then bundle order. nodes holds strictly increasing node
 * indices; NULL with a zero count selects every node.
 *
 * A list is written to its caller array when that array is not NULL, and its
 * capacity must then hold the list. With a NULL array the list is counted
 * only. The returned boundary borrows the caller arrays. On error, result is
 * unchanged; the arrays may be modified. */
cudaq_gf2_status cudaq_gf2_diagram_boundary(
    const cudaq_gf2_diagram *diagram, const uint32_t *nodes, uint32_t count,
    const cudaq_gf2_memory *memory, cudaq_gf2_diagram_port *inputs,
    uint64_t input_capacity, cudaq_gf2_diagram_port *outputs,
    uint64_t output_capacity, cudaq_gf2_boundary *result);

/* Contract a convex, nonempty node set into one map with the stated boundary.
 * nodes holds strictly increasing node indices; NULL with a zero count
 * selects every node. A NULL boundary is the one cudaq_gf2_diagram_boundary
 * returns. A set that is not convex, or a boundary that breaks the rules of
 * cudaq_gf2_boundary, is rejected as invalid content.
 *
 * The result's bundles are the boundary's, in its order, with their types and
 * widths. Its blocks are sums of products of the definitions' blocks along
 * the wires between nodes of the set. Extension sections of the definitions
 * are not carried over.
 *
 * Blocks are computed as sparse products in one pass over the set. Work and
 * scratch grow with the nonzeros of the intermediate blocks, and with the
 * size of the diagram for its validation; a caller that contracts many small
 * sets of a large diagram can pass each set as a diagram of its own.
 * Temporary storage uses memory->scratch; result storage uses memory->result.
 * No source or scratch pointer survives. NULL memory selects heap resources.
 * Owner must be empty; failure preserves owner and result, but need not roll
 * back arena consumption. */
cudaq_gf2_status cudaq_gf2_diagram_contract(
    const cudaq_gf2_diagram *diagram, const uint32_t *nodes, uint32_t count,
    const cudaq_gf2_boundary *boundary, const cudaq_gf2_memory *memory,
    cudaq_gf2_owned_buffer *owner, cudaq_gf2_map_view *result);
#ifdef __cplusplus
}
#endif
