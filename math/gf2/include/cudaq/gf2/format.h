/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#pragma once

#include <stdint.h>

/* Concrete v0.x development revision. All multibyte fields are little-endian.
 * Base, payloads and trailing directory are 8-byte aligned. All padding is
 * zero. References inside a section are relative to that section's start. */
#define CUDAQ_GF2_FORMAT_VERSION 1
#define CUDAQ_GF2_PACKED_ALIGNMENT 8
#define CUDAQ_GF2_OPTIONAL_SECTION_MIN UINT32_C(0x80000000)
#define CUDAQ_GF2_EXTENSION_SECTION_MIN UINT32_C(0x00010000)

/* Enumerated types are fixed-width so the format and ABI do not depend on the
 * compiler's enum size. Section IDs also include extension IDs. */
/* Kinds from CUDAQ_GF2_EXTENSION_KIND_MIN on belong to extensions; GF2 reads
 * linear maps only. */
#define CUDAQ_GF2_EXTENSION_KIND_MIN UINT32_C(0x00010000)
typedef uint32_t cudaq_gf2_kind;
enum { CUDAQ_GF2_KIND_LINEAR_MAP = 1 };
typedef uint32_t cudaq_gf2_section_flags;
enum { CUDAQ_GF2_SECTION_OPTIONAL = 0, CUDAQ_GF2_SECTION_REQUIRED = 1 };
typedef uint32_t cudaq_gf2_section_id;
enum {
  CUDAQ_GF2_SECTION_TYPES = 1,
  CUDAQ_GF2_SECTION_INPUTS = 2,
  CUDAQ_GF2_SECTION_OUTPUTS = 3,
  CUDAQ_GF2_SECTION_BLOCKS = 4,
  CUDAQ_GF2_SECTION_MATRICES = 5
};
typedef uint32_t cudaq_gf2_bundle_role;
enum { CUDAQ_GF2_FREE = 0, CUDAQ_GF2_INTERFACE = 1 };

typedef struct cudaq_gf2_packed_header {
  uint8_t magic[8];
  uint32_t version;
  cudaq_gf2_kind kind;
  uint64_t size;
  uint32_t alignment, index_bits;
  uint64_t directory_offset, directory_count, directory_bytes, reserved;
} cudaq_gf2_packed_header;
typedef struct cudaq_gf2_packed_section {
  cudaq_gf2_section_id id;
  cudaq_gf2_section_flags flags;
  uint64_t count, bytes, offset;
} cudaq_gf2_packed_section;
typedef struct cudaq_gf2_packed_type {
  uint64_t name, name_size;
  cudaq_gf2_bundle_role role;
  uint32_t wire_count;
} cudaq_gf2_packed_type;
typedef struct cudaq_gf2_packed_bundle {
  uint32_t type, reserved;
  uint64_t widths, offsets;
} cudaq_gf2_packed_bundle;
typedef struct cudaq_gf2_packed_matrix_block {
  uint32_t output_bundle, output_wire, input_bundle, input_wire;
  uint32_t matrix, reserved;
} cudaq_gf2_packed_matrix_block;
typedef struct cudaq_gf2_packed_matrix {
  uint32_t rows, columns;
  uint64_t nonzeros, column_offsets, row_indices;
} cudaq_gf2_packed_matrix;
