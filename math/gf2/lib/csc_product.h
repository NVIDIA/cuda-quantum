/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#pragma once

#include "cudaq/gf2/core.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

// Sparse products and sums of validated CSC matrices. The kernels check
// nothing and allocate nothing; callers size the output arrays.
namespace cudaq_gf2_private {
// Row indices the product can write, at most: per result column, the nonzeros
// of the left columns that the right column selects, capped by the row count.
inline bool product_bound(const cudaq_gf2_csc_view &left,
                          const cudaq_gf2_csc_view &right,
                          std::uint64_t &bound) {
  bound = 0;
  for (std::uint64_t c = 0; c < right.columns; ++c) {
    std::uint64_t touched = 0;
    for (std::uint64_t p = right.column_offsets[c];
         p < right.column_offsets[c + 1] && touched < left.rows; ++p) {
      const std::uint32_t selected = right.row_indices[p];
      touched +=
          left.column_offsets[selected + 1] - left.column_offsets[selected];
    }
    touched = std::min<std::uint64_t>(touched, left.rows);
    if (touched > UINT64_MAX - bound)
      return false;
    bound += touched;
  }
  return true;
}

// left * right. Column c of the product is the sum of the left columns named
// by column c of right. marks holds one byte per left row, zero on entry and
// on return: 1 marks a row hit an odd number of times, 2 an even number.
// indices has product_bound elements; offsets has right.columns + 1.
inline std::uint64_t product(const cudaq_gf2_csc_view &left,
                             const cudaq_gf2_csc_view &right,
                             std::uint64_t *offsets, std::uint32_t *indices,
                             std::uint8_t *marks) {
  std::uint64_t nonzeros = 0;
  for (std::uint64_t c = 0; c < right.columns; ++c) {
    offsets[c] = nonzeros;
    const std::uint64_t begin = right.column_offsets[c],
                        end = right.column_offsets[c + 1];
    if (end - begin == 1) {
      // One selected column is copied; it is sorted already.
      const std::uint32_t selected = right.row_indices[begin];
      const std::uint64_t from = left.column_offsets[selected],
                          size = left.column_offsets[selected + 1] - from;
      if (size)
        std::memcpy(indices + nonzeros, left.row_indices + from,
                    size * sizeof(*indices));
      nonzeros += size;
      continue;
    }
    std::uint64_t touched = nonzeros;
    for (std::uint64_t p = begin; p < end; ++p) {
      const std::uint32_t selected = right.row_indices[p];
      for (std::uint64_t q = left.column_offsets[selected];
           q < left.column_offsets[selected + 1]; ++q) {
        const std::uint32_t row = left.row_indices[q];
        if (marks[row])
          marks[row] ^= 3;
        else {
          marks[row] = 1;
          indices[touched++] = row;
        }
      }
    }
    // A comparator of our own: libc++ exports its sort of plain integers,
    // which would make the library depend on the C++ runtime.
    std::sort(indices + nonzeros, indices + touched,
              [](std::uint32_t a, std::uint32_t b) { return a < b; });
    std::uint64_t kept = nonzeros;
    for (std::uint64_t p = nonzeros; p < touched; ++p) {
      const std::uint32_t row = indices[p];
      if (marks[row] == 1)
        indices[kept++] = row;
      marks[row] = 0;
    }
    nonzeros = kept;
  }
  offsets[right.columns] = nonzeros;
  return nonzeros;
}

// left + right for equal shapes: the symmetric difference of each column.
// indices has left.nonzeros + right.nonzeros elements; offsets has columns + 1.
inline std::uint64_t sum(const cudaq_gf2_csc_view &left,
                         const cudaq_gf2_csc_view &right,
                         std::uint64_t *offsets, std::uint32_t *indices) {
  std::uint64_t nonzeros = 0;
  for (std::uint64_t c = 0; c < left.columns; ++c) {
    offsets[c] = nonzeros;
    std::uint64_t a = left.column_offsets[c], b = right.column_offsets[c];
    const std::uint64_t a_end = left.column_offsets[c + 1],
                        b_end = right.column_offsets[c + 1];
    while (a < a_end && b < b_end) {
      const std::uint32_t x = left.row_indices[a], y = right.row_indices[b];
      if (x == y) {
        ++a;
        ++b;
      } else if (x < y) {
        indices[nonzeros++] = x;
        ++a;
      } else {
        indices[nonzeros++] = y;
        ++b;
      }
    }
    while (a < a_end)
      indices[nonzeros++] = left.row_indices[a++];
    while (b < b_end)
      indices[nonzeros++] = right.row_indices[b++];
  }
  offsets[left.columns] = nonzeros;
  return nonzeros;
}
} // namespace cudaq_gf2_private
