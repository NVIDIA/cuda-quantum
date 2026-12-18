/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gf2/core.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define OK(call) CHECK((int)(call) == 0)

static void test_gf2(void) {
  /* Unordered input, with a cancelling pair and a tripled entry. */
  cudaq_gf2_entry entries[] = {{1, 2}, {0, 0}, {2, 0}, {0, 0},
                               {1, 2}, {1, 2}, {1, 1}};
  uint64_t offsets[4];
  uint32_t indices[7];
  cudaq_gf2_entry scratch[7];
  cudaq_gf2_csc_view m;
  CHECK(cudaq_gf2_abi_version() == CUDAQ_GF2_ABI_VERSION);
  CHECK(cudaq_gf2_csc_construct(3, 3, entries, 7, offsets, 4, indices, 7,
                                scratch, sizeof(scratch), &m) == CUDAQ_GF2_OK);
  CHECK(m.nonzeros == 3 && indices[0] == 2 && indices[1] == 1 &&
        indices[2] == 1);
  CHECK(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 2 &&
        offsets[3] == 3);
  CHECK(cudaq_gf2_csc_validate(&m) == CUDAQ_GF2_OK);
  uint8_t x[] = {1, 1, 1}, y[3], shift[] = {1, 1, 0};
  CHECK(cudaq_gf2_csc_apply(&m, x, 3, shift, y, 3) == CUDAQ_GF2_OK);
  CHECK(y[0] == 1 && y[1] == 1 && y[2] == 1);
  x[0] = 2;
  CHECK(cudaq_gf2_csc_apply(&m, x, 3, NULL, y, 3) ==
        CUDAQ_GF2_INVALID_ARGUMENT);
  CHECK(cudaq_gf2_csc_construct(3, 3, entries, 7, offsets, 4, indices, 7,
                                scratch, 0,
                                &m) == CUDAQ_GF2_INSUFFICIENT_CAPACITY);
  entries[0].row = 3;
  CHECK(cudaq_gf2_csc_construct(3, 3, entries, 7, offsets, 4, indices, 7,
                                scratch, sizeof(scratch),
                                &m) == CUDAQ_GF2_INVALID_CONTENT);
  offsets[2] = 8;
  CHECK(cudaq_gf2_csc_validate(&m) == CUDAQ_GF2_INVALID_CONTENT);
  uint64_t empty_offsets = 0;
  CHECK(cudaq_gf2_csc_construct(0, 0, NULL, 0, &empty_offsets, 1, NULL, 0, NULL,
                                0, &m) == CUDAQ_GF2_OK);
  CHECK(cudaq_gf2_csc_apply(&m, NULL, 0, NULL, NULL, 0) == CUDAQ_GF2_OK);
}

/* A random matrix of at most 8 x 8, as dense bits and as CSC. */
enum { MAX_SIDE = 8, MAX_ENTRIES = MAX_SIDE * MAX_SIDE };
typedef struct matrix {
  uint8_t dense[MAX_SIDE][MAX_SIDE];
  uint64_t offsets[MAX_SIDE + 1];
  uint32_t indices[MAX_ENTRIES];
  cudaq_gf2_csc_view view;
} matrix;

static uint32_t next(uint32_t *state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}

static void pack(matrix *m, uint32_t rows, uint32_t columns) {
  uint64_t nonzeros = 0;
  for (uint32_t c = 0; c < columns; ++c) {
    m->offsets[c] = nonzeros;
    for (uint32_t r = 0; r < rows; ++r)
      if (m->dense[r][c])
        m->indices[nonzeros++] = r;
  }
  m->offsets[columns] = nonzeros;
  m->view =
      (cudaq_gf2_csc_view){rows, columns, nonzeros, m->offsets, m->indices};
  OK(cudaq_gf2_csc_validate(&m->view));
}

static void random_matrix(matrix *m, uint32_t rows, uint32_t columns,
                          uint32_t density, uint32_t *state) {
  for (uint32_t r = 0; r < MAX_SIDE; ++r)
    for (uint32_t c = 0; c < MAX_SIDE; ++c)
      m->dense[r][c] = r < rows && c < columns && next(state) % 8 < density;
  pack(m, rows, columns);
}

static void same(const cudaq_gf2_csc_view *found, const matrix *expected) {
  OK(cudaq_gf2_csc_validate(found));
  CHECK(found->rows == expected->view.rows &&
        found->columns == expected->view.columns &&
        found->nonzeros == expected->view.nonzeros);
  for (uint32_t c = 0; c <= found->columns; ++c)
    CHECK(found->column_offsets[c] == expected->offsets[c]);
  for (uint64_t p = 0; p < found->nonzeros; ++p)
    CHECK(found->row_indices[p] == expected->indices[p]);
}

static void test_arithmetic(void) {
  uint32_t state = 7;
  static matrix a, b, c, expected;
  uint64_t offsets[MAX_SIDE + 1], bound;
  uint32_t indices[2 * MAX_ENTRIES];
  uint8_t marks[MAX_SIDE];
  cudaq_gf2_csc_view result;
  for (uint32_t round = 0; round < 4000; ++round) {
    const uint32_t rows = next(&state) % (MAX_SIDE + 1),
                   inner = next(&state) % (MAX_SIDE + 1),
                   columns = next(&state) % (MAX_SIDE + 1),
                   density = 1 + next(&state) % 6;
    random_matrix(&a, rows, inner, density, &state);
    random_matrix(&b, inner, columns, density, &state);
    for (uint32_t r = 0; r < MAX_SIDE; ++r)
      for (uint32_t k = 0; k < MAX_SIDE; ++k) {
        uint8_t bit = 0;
        for (uint32_t i = 0; i < inner; ++i)
          bit ^= a.dense[r][i] & b.dense[i][k];
        expected.dense[r][k] = bit;
      }
    pack(&expected, rows, columns);
    OK(cudaq_gf2_csc_multiply_bound(&a.view, &b.view, &bound));
    CHECK(bound >= expected.view.nonzeros && bound <= (uint64_t)rows * columns);
    OK(cudaq_gf2_csc_multiply(&a.view, &b.view, offsets, columns + 1, indices,
                              bound, marks, rows, &result));
    same(&result, &expected);
    for (uint32_t r = 0; r < rows; ++r)
      CHECK(marks[r] == 0);
    if (bound)
      CHECK(cudaq_gf2_csc_multiply(&a.view, &b.view, offsets, columns + 1,
                                   indices, bound - 1, marks, rows,
                                   &result) == CUDAQ_GF2_INSUFFICIENT_CAPACITY);

    random_matrix(&c, rows, inner, density, &state);
    for (uint32_t r = 0; r < MAX_SIDE; ++r)
      for (uint32_t k = 0; k < MAX_SIDE; ++k)
        expected.dense[r][k] = a.dense[r][k] ^ c.dense[r][k];
    pack(&expected, rows, inner);
    OK(cudaq_gf2_csc_add(&a.view, &c.view, offsets, inner + 1, indices,
                         a.view.nonzeros + c.view.nonzeros, &result));
    same(&result, &expected);
    OK(cudaq_gf2_csc_add(&a.view, &a.view, offsets, inner + 1, indices,
                         2 * a.view.nonzeros, &result));
    CHECK(result.nonzeros == 0);
  }
  random_matrix(&a, 3, 4, 4, &state);
  random_matrix(&b, 5, 2, 4, &state);
  CHECK(cudaq_gf2_csc_multiply_bound(&a.view, &b.view, &bound) ==
        CUDAQ_GF2_INVALID_ARGUMENT);
  CHECK(cudaq_gf2_csc_add(&a.view, &b.view, offsets, MAX_SIDE + 1, indices,
                          2 * MAX_ENTRIES,
                          &result) == CUDAQ_GF2_INVALID_ARGUMENT);
  random_matrix(&b, 4, 2, 4, &state);
  CHECK(cudaq_gf2_csc_multiply(&a.view, &b.view, offsets, 2, indices,
                               2 * MAX_ENTRIES, marks, 3,
                               &result) == CUDAQ_GF2_INSUFFICIENT_CAPACITY);
  CHECK(cudaq_gf2_csc_multiply(&a.view, &b.view, offsets, 3, indices,
                               2 * MAX_ENTRIES, marks, 2,
                               &result) == CUDAQ_GF2_INSUFFICIENT_CAPACITY);
}

int main(void) {
  test_gf2();
  test_arithmetic();
  return 0;
}
