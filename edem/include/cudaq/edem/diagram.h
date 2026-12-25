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
#include "cudaq/gf2/diagram.h"
#ifdef __cplusplus
extern "C" {
#endif

/* A borrowed diagram of EDEM occurrences: a cudaq_gf2_diagram whose
 * definitions are checked EDEMs. definitions is the registry; node i is one
 * occurrence of definitions[nodes[i]], and each occurrence keeps its own
 * fault indicators and laws. Ports and wires use the GF2 coordinates of the
 * definitions' maps: a port is (node, bundle), with the bundle index that
 * cudaq_edem_resolve_endpoint returns for a fault, detector, observable or
 * success port, or for any of the three ports of a code bundle. Only code
 * bundles can be wired, and a wire connects all three of their ports. The
 * rules of cudaq_gf2_diagram apply: node indices are a topological order, a
 * wire joins code bundles of one presentation, and a bundle takes one wire. */
typedef struct cudaq_edem_diagram {
  uint32_t definition_count, node_count;
  const cudaq_edem_view *definitions;
  const uint32_t *nodes;
  uint64_t wire_count;
  const cudaq_gf2_diagram_wire *wires;
} cudaq_edem_diagram;

/* cudaq_gf2_diagram_validate and cudaq_gf2_diagram_is_convex on the
 * definitions' maps. */
cudaq_edem_status cudaq_edem_diagram_validate(const cudaq_edem_diagram *diagram,
                                              const cudaq_gf2_memory *memory);
cudaq_edem_status
cudaq_edem_diagram_is_convex(const cudaq_edem_diagram *diagram,
                             const uint32_t *nodes, uint32_t count,
                             const cudaq_gf2_memory *memory, uint32_t *result);

/* The boundary that keeps everything, in the order of the EDEM it contracts
 * to. Inputs: every fault port of the set, then every input code bundle that
 * no node of the set drives. Outputs: every detector port, every observable
 * port, every success port, then every output code bundle that no node of
 * the set consumes. Each group is in node order, then bundle order. nodes,
 * the caller arrays and failure follow cudaq_gf2_diagram_boundary. */
cudaq_edem_status cudaq_edem_diagram_boundary(
    const cudaq_edem_diagram *diagram, const uint32_t *nodes, uint32_t count,
    const cudaq_gf2_memory *memory, cudaq_gf2_diagram_port *inputs,
    uint64_t input_capacity, cudaq_gf2_diagram_port *outputs,
    uint64_t output_capacity, cudaq_gf2_boundary *result);

/* Contract a convex, nonempty node set into one EDEM with the stated
 * boundary. nodes holds strictly increasing node indices; NULL with a zero
 * count selects every node. A NULL boundary is the one
 * cudaq_edem_diagram_boundary returns; with it, a chain wired bundle by
 * bundle contracts to the bytes cudaq_edem_compose_chain produces.
 *
 * The boundary follows cudaq_gf2_boundary and chooses, port by port, what the
 * result keeps. A listed fault port keeps its indicators and its exact law; a
 * fault port that is not listed is left out, which fixes its faults to not
 * occur. A listed input code bundle stays open; one that no node of the set
 * drives and that is not listed is closed with zero. A listed detector,
 * observable or success port or output code bundle is kept; others are
 * dropped. An output code bundle may be listed although a node of the set
 * consumes it.
 *
 * The result is an ordinary EDEM. Its ports are the boundary's, grouped by
 * kind: fault ports, then input code bundles; detector, observable and
 * success ports, then output code bundles. Within a kind they keep the
 * boundary's order. Code presentations with equal names must be equal.
 *
 * This is cudaq_gf2_diagram_contract on the definitions' maps, with the
 * presentations and fault laws of the listed ports attached; cost and memory
 * are as described there. Owner must be empty; failure preserves owner and
 * result. */
cudaq_edem_status cudaq_edem_contract(const cudaq_edem_diagram *diagram,
                                      const uint32_t *nodes, uint32_t count,
                                      const cudaq_gf2_boundary *boundary,
                                      const cudaq_gf2_memory *memory,
                                      cudaq_gf2_owned_buffer *owner,
                                      cudaq_edem_view *result);

/* A fingerprint of a registry: of the number of definitions and of the packed
 * bytes of each, in order. Packed bytes are canonical, so equal registries
 * have equal fingerprints. It tells registries apart when a packed diagram is
 * read or a cached result is looked up; it is not a cryptographic digest. */
cudaq_edem_status
cudaq_edem_registry_fingerprint(const cudaq_edem_view *definitions,
                                uint32_t definition_count,
                                uint64_t *fingerprint);

/* Pack a diagram's nodes and wires with the fingerprint of its registry. The
 * definitions themselves are not packed. The diagram is validated first; its
 * wires are stored sorted by target. Scratch and result storage, the empty
 * owner and failure follow construction. */
cudaq_edem_status cudaq_edem_diagram_pack(const cudaq_edem_diagram *diagram,
                                          const cudaq_gf2_memory *memory,
                                          cudaq_gf2_owned_buffer *owner);

/* Read a packed diagram against its registry. The exact-sized, eight-byte
 * aligned buffer stays borrowed: the returned diagram's nodes and wires
 * point into it, and its definitions are the caller's. A registry of another
 * size or fingerprint, and a diagram that is not valid on this registry, are
 * invalid content. Scratch only. Failure preserves result. */
cudaq_edem_status cudaq_edem_diagram_read(const void *buffer, uint64_t bytes,
                                          const cudaq_edem_view *definitions,
                                          uint32_t definition_count,
                                          const cudaq_gf2_memory *memory,
                                          cudaq_edem_diagram *result);

#ifdef __cplusplus
}
#endif
#endif
