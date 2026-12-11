/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/utils.h"
#include "internal.h"
#include <atomic>
#include <limits>
#include <stdexcept>

namespace cudaq::gadgets {
inline namespace v0 {

/// n such that size == 2^(bits * n); throws std::invalid_argument otherwise.
static std::size_t count_qubits(std::size_t size, std::size_t bits) {
  std::size_t n = 0;
  while ((std::size_t{1} << (bits * n)) < size)
    ++n;
  if ((std::size_t{1} << (bits * n)) != size)
    throw std::invalid_argument("unitary size does not fit whole qubits");
  return n;
}

diagonal_unitary::diagonal_unitary(
    const std::vector<std::complex<double>> &diagonal)
    : diagonal(diagonal), num_qubits(count_qubits(this->diagonal.size(), 1)) {}

unitary::unitary(const std::vector<std::complex<double>> &matrix)
    : matrix(matrix), num_qubits(count_qubits(this->matrix.size(), 2)) {}

// Both checks allow one rounding error per term summed.
static constexpr double eps = std::numeric_limits<double>::epsilon();

clifford_images::clifford_images(const std::vector<dense_pauli_string> &x,
                                 const std::vector<dense_pauli_string> &z)
    : x(x), z(z) {
  bool square = this->z.size() == get_num_qubits();
  for (auto *side : {&this->x, &this->z})
    for (auto &image : *side)
      square = square && image.size() == get_num_qubits();
  if (!square)
    throw std::invalid_argument("Clifford images are not n x n");
}

bool clifford_images::check_legal() const {
  // X images, then Z images: image i pairs with image i + n.
  std::vector<std::vector<bool>> images;
  for (auto *side : {&x, &z})
    for (auto &image : *side)
      images.push_back(image.to_symplectic());
  return commute_except_pairs(images, get_num_qubits());
}

bool diagonal_unitary::check_legal() const {
  for (auto &entry : diagonal)
    if (std::abs(std::norm(entry) - 1) > 2 * eps)
      return false;
  return true;
}

bool unitary::check_legal() const {
  std::size_t dim = std::size_t{1} << num_qubits;
  for (std::size_t i = 0; i < dim; ++i)
    for (std::size_t j = 0; j < dim; ++j) {
      std::complex<double> sum = 0;
      for (std::size_t k = 0; k < dim; ++k)
        sum += std::conj(matrix[k * dim + i]) * matrix[k * dim + j];
      if (std::abs(sum - (i == j ? 1.0 : 0.0)) > dim * eps)
        return false;
    }
  return true;
}

std::size_t gf2_rank(std::vector<std::vector<bool>> rows) {
  std::size_t rank = 0;
  for (std::size_t column = 0; !rows.empty() && column < rows[0].size();
       ++column) {
    std::size_t pivot = rank;
    while (pivot < rows.size() && !rows[pivot][column])
      ++pivot;
    if (pivot == rows.size())
      continue;
    std::swap(rows[rank], rows[pivot]);
    for (std::size_t r = 0; r < rows.size(); ++r)
      if (r != rank && rows[r][column])
        for (std::size_t c = column; c < rows[r].size(); ++c)
          rows[r][c] = rows[r][c] != rows[rank][c];
    ++rank;
  }
  return rank;
}

wire_id get_unique_wire() {
  static std::atomic<std::uint64_t> next{0};
  return wire_id(next++);
}

std::string to_string(wire_id wire) {
  return "w" + std::to_string(wire.get_value());
}

} // namespace v0
} // namespace cudaq::gadgets
