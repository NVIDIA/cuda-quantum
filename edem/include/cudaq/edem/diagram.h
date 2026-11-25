/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#ifndef CUDAQ_EDEM_DIAGRAM_H
#define CUDAQ_EDEM_DIAGRAM_H
#include "cudaq/edem/core.h"
#ifdef __cplusplus
extern "C" {
#endif

/* One code bundle carried from an output of one node to an input of a later
 * node. The indices are code-bundle ordinals on that side of each node, as in
 * a VIRTUAL, SYNDROME or LOGICAL endpoint; a wire connects all three ports. */
typedef struct cudaq_edem_diagram_wire {
  uint32_t source;
  uint32_t output;
  uint32_t target;
  uint32_t input;
} cudaq_edem_diagram_wire;

/* A borrowed diagram of EDEM occurrences. A node is one occurrence of a
 * checked EDEM; the same definition view may occur at several nodes, and each
 * occurrence keeps its own fault indicators and laws. Node indices are a
 * topological order: every wire has source < target, so the diagram is
 * acyclic. An output bundle has at most one consumer and an input bundle at
 * most one driver. Wired bundles have equal code presentations. Fault,
 * detector, observable and success ports are never wired. Wires may be given
 * in any order. */
typedef struct cudaq_edem_diagram {
  uint32_t node_count;
  uint32_t reserved;
  const cudaq_edem_view *nodes;
  uint64_t wire_count;
  const cudaq_edem_diagram_wire *wires;
} cudaq_edem_diagram;

/* Check the rules above. Scratch only; NULL memory selects the heap. */
cudaq_edem_status cudaq_edem_diagram_check(const cudaq_edem_diagram *diagram,
                                           const cudaq_gf2_memory *memory);

/* Whether no path leaves the node set and comes back to it. nodes holds
 * strictly increasing node indices. The diagram is checked first. On error,
 * the output is unchanged. */
cudaq_edem_status
cudaq_edem_diagram_is_convex(const cudaq_edem_diagram *diagram,
                             const uint32_t *nodes, uint32_t count,
                             const cudaq_gf2_memory *memory, uint32_t *result);

/* Contract a convex, nonempty node set into one EDEM. nodes holds strictly
 * increasing node indices; NULL with a zero count selects every node. Wires
 * between selected nodes are stitched. A bundle whose wire crosses the
 * selection, or that has no wire, stays exposed: there are no implicit
 * closures or zeros. A selection that is not convex is rejected as invalid
 * content.
 *
 * Fault, detector, observable and success ports follow selected-node order,
 * then local port order. Exposed input bundles follow selected-node order,
 * then local input-bundle order; exposed output bundles likewise. This
 * ordering supplies occurrence coordinates, as in compose_chain: a chain
 * wired bundle by bundle contracts to the bytes compose_chain produces.
 *
 * This first implementation evaluates basis columns through the typed-map
 * apply operation, like compose_chain. It is a reference operation, not an
 * incremental or symbolic one. Temporary storage uses memory->scratch; result
 * storage uses memory->result. No source or scratch pointer survives. NULL
 * memory selects heap resources. Owner must be empty; failure preserves
 * owner/view outputs, but need not roll back arena consumption. */
cudaq_edem_status cudaq_edem_contract(const cudaq_edem_diagram *diagram,
                                      const uint32_t *nodes, uint32_t count,
                                      const cudaq_gf2_memory *memory,
                                      cudaq_gf2_owned_buffer *owner,
                                      cudaq_edem_view *result);

#ifdef __cplusplus
}
#endif
#endif
