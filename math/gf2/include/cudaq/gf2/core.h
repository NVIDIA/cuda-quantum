/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Numeric compatibility revision for v0.x development, not a major release. */
#define CUDAQ_GF2_ABI_VERSION 1

/* Statuses are returned by value only, so they stay a distinct enum type.
 * MAX_ENUM forces a 32-bit enum, including under `-fshort-enums`; it is never
 * returned. Values stored in structs or the packed format are uint32_t. */
typedef enum cudaq_gf2_status {
  CUDAQ_GF2_OK = 0,
  CUDAQ_GF2_INVALID_ARGUMENT = 1,
  CUDAQ_GF2_INVALID_CONTENT = 2,
  CUDAQ_GF2_INSUFFICIENT_CAPACITY = 3,
  CUDAQ_GF2_UNSUPPORTED_VERSION = 4,
  CUDAQ_GF2_ALLOCATION_FAILED = 5,
  CUDAQ_GF2_STATUS_MAX_ENUM = 0x7FFFFFFF
} cudaq_gf2_status;

/* Canonical compressed sparse columns: sorted, duplicate-free row indices in
 * each column. All entries are one. Empty shapes and empty columns are valid.
 * Offsets has columns + 1 elements, including the terminal nonzero count.
 * Views borrow all arrays; no library function retains them or allocates. */
typedef struct cudaq_gf2_csc_view {
  uint32_t rows;
  uint32_t columns;
  uint64_t nonzeros;
  const uint64_t *column_offsets;
  const uint32_t *row_indices;
} cudaq_gf2_csc_view;

typedef struct cudaq_gf2_entry {
  uint32_t row;
  uint32_t column;
} cudaq_gf2_entry;

uint32_t cudaq_gf2_abi_version(void);
const char *cudaq_gf2_status_string(cudaq_gf2_status status);
cudaq_gf2_status cudaq_gf2_csc_validate(const cudaq_gf2_csc_view *matrix);

/* Construct from unordered entries; repeated entries cancel modulo two.
 * Caller capacities: columns + 1 offsets, entry_count row indices, and
 * entry_count * sizeof(cudaq_gf2_entry) scratch bytes aligned for that type.
 * All buffers must be disjoint. The returned view borrows the output arrays.
 * On failure, result is unchanged. Scratch may be modified. */
cudaq_gf2_status cudaq_gf2_csc_construct(
    uint32_t rows, uint32_t columns, const cudaq_gf2_entry *entries,
    uint64_t entry_count, uint64_t *column_offsets, uint64_t offsets_capacity,
    uint32_t *row_indices, uint64_t indices_capacity, void *scratch,
    uint64_t scratch_bytes, cudaq_gf2_csc_view *result);

/* Evaluate a validated matrix. Vectors contain one byte per bit, must be
 * disjoint, and must have the exact shape.
 * offset may be NULL (zero). Content validation is a separate setup operation.
 */
cudaq_gf2_status cudaq_gf2_csc_apply(const cudaq_gf2_csc_view *matrix,
                                     const uint8_t *input, uint64_t input_size,
                                     const uint8_t *offset, uint8_t *output,
                                     uint64_t output_size);

/* Sparse arithmetic on validated matrices; content validation is a separate
 * setup operation. Results are canonical and written to caller arrays, which
 * must be disjoint from each other and from the operands. The returned view
 * borrows them. On failure, result is unchanged; the arrays may be modified.
 *
 * The product left * right has left->rows rows and right->columns columns,
 * and needs left->columns == right->rows. Caller capacities: right->columns +
 * 1 offsets, the row indices that cudaq_gf2_csc_multiply_bound returns, and
 * left->rows scratch bytes. The bound counts, per result column, the nonzeros
 * of the left columns that the right column selects, capped by the row count;
 * the product may have fewer nonzeros. */
cudaq_gf2_status cudaq_gf2_csc_multiply_bound(const cudaq_gf2_csc_view *left,
                                              const cudaq_gf2_csc_view *right,
                                              uint64_t *nonzeros);
cudaq_gf2_status cudaq_gf2_csc_multiply(
    const cudaq_gf2_csc_view *left, const cudaq_gf2_csc_view *right,
    uint64_t *column_offsets, uint64_t offsets_capacity, uint32_t *row_indices,
    uint64_t indices_capacity, void *scratch, uint64_t scratch_bytes,
    cudaq_gf2_csc_view *result);

/* The sum left + right of two matrices of one shape: entries in both cancel.
 * Caller capacities: columns + 1 offsets and left->nonzeros + right->nonzeros
 * row indices. */
cudaq_gf2_status
cudaq_gf2_csc_add(const cudaq_gf2_csc_view *left,
                  const cudaq_gf2_csc_view *right, uint64_t *column_offsets,
                  uint64_t offsets_capacity, uint32_t *row_indices,
                  uint64_t indices_capacity, cudaq_gf2_csc_view *result);

#ifdef __cplusplus
}
#endif
