/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#pragma once

#include <stdint.h>
/* EDEM is a GF2 linear map with these two required sections. All references
 * inside a section are relative to that section. Probabilities are IEEE
 * binary64. These schemas belong to EDEM; GF2 does not interpret them. */
#define CUDAQ_EDEM_SECTION_PRESENTATIONS UINT32_C(0x00010000)
#define CUDAQ_EDEM_SECTION_DISTRIBUTIONS UINT32_C(0x00010001)
typedef struct cudaq_edem_packed_code {
  uint32_t type, syndrome_count, virtual_outcome_count, logical_qubit_count;
} cudaq_edem_packed_code;
typedef struct cudaq_edem_packed_fault {
  uint32_t bundle, size, group_count, reserved;
  uint64_t groups;
} cudaq_edem_packed_fault;
typedef struct cudaq_edem_packed_group {
  uint32_t kind, size;
  uint64_t fault_ids, probabilities;
} cudaq_edem_packed_group;

/* A packed diagram of EDEM occurrences. It uses the GF2 header and trailing
 * directory with its own kind and exactly these three required sections, in
 * this order. The registry section's count is the number of definitions and
 * its payload is one record. The nodes section holds one 32-bit definition
 * index per node. The wires section holds one record per wire, sorted by
 * target node, then target bundle. The definitions are not part of the value.
 */
#define CUDAQ_EDEM_KIND_DIAGRAM UINT32_C(0x00010000)
#define CUDAQ_EDEM_SECTION_REGISTRY UINT32_C(0x00010002)
#define CUDAQ_EDEM_SECTION_NODES UINT32_C(0x00010003)
#define CUDAQ_EDEM_SECTION_WIRES UINT32_C(0x00010004)
typedef struct cudaq_edem_packed_registry {
  uint64_t fingerprint;
} cudaq_edem_packed_registry;
typedef struct cudaq_edem_packed_wire {
  uint32_t source_node, source_bundle, target_node, target_bundle;
} cudaq_edem_packed_wire;
