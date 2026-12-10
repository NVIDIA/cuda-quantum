/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/gadgets/codes/subsystem_code.h"
#include <cstdio>
#include <stdexcept>

using namespace cudaq::gadgets;
using S = sparse_pauli_string;

namespace {
int failures = 0;

template <typename F>
void expect_throw(const char *name, F f) {
  try {
    f();
  } catch (std::invalid_argument &) {
    return;
  }
  std::printf("FAIL: %s did not throw\n", name);
  ++failures;
}

} // namespace

int main() {
  // Sparse Pauli strings parse from a sign and Pauli-index terms.
  S parsed("-X0  Z15");
  if (!parsed.negative ||
      parsed.ops !=
          std::vector<std::pair<pauli, std::size_t>>{{pauli::X, 0},
                                                     {pauli::Z, 15}} ||
      !S("").ops.empty() || S("+Y2").negative) {
    std::printf("FAIL: sparse Pauli parse\n");
    ++failures;
  }
  for (const char *bad : {"X", "I3", "Q1", "X1a", "X-1", "XZ1"})
    expect_throw(bad, [bad] { S{std::string_view(bad)}; });

  // Repetition code: generators Z0Z1, Z1Z2, and the redundant Z0Z2.
  subsystem_code rep3("rep3", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")}, {0, 1},
                      {{S("X0 X1 X2"), S("Z0")}}, {});
  if (rep3.get_name() != "rep3" || rep3.get_num_qubits() != 3 ||
      rep3.get_generators().size() != 3 || rep3.get_logicals().size() != 1 ||
      !rep3.get_gauges().empty()) {
    std::printf("FAIL: repetition code\n");
    ++failures;
  }

  // The same code from just its independent generators.
  subsystem_code rep3_independent("rep3", 3, {S("Z0 Z1"), S("Z1 Z2")},
                                  {{S("X0 X1 X2"), S("Z0")}}, {});
  if (rep3_independent.get_independent() != std::vector<std::size_t>{0, 1}) {
    std::printf("FAIL: independent generators\n");
    ++failures;
  }
  expect_throw("independent generators do not add up", [] {
    subsystem_code("bad", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")},
                   {{S("X0 X1 X2"), S("Z0")}}, {});
  });

  // Toy code: stabilizer Z0Z1 and one gauge qubit on two physical qubits.
  subsystem_code gauge("gauge", 2, {S("Z0 Z1")}, {0}, {},
                       {{S("X0 X1"), S("Z0")}});
  if (gauge.get_gauges().size() != 1) {
    std::printf("FAIL: gauge code\n");
    ++failures;
  }

  expect_throw("independent index out of range",
               [] { subsystem_code("bad", 2, {S("Z0 Z1")}, {0, 1}, {}, {}); });
  expect_throw("independent index repeated", [] {
    subsystem_code("bad", 3, {S("Z0 Z1"), S("Z1 Z2")}, {0, 0},
                   {{S("X0 X1 X2"), S("Z0")}}, {});
  });
  expect_throw("qubit outside the code", [] {
    subsystem_code("bad", 2, {S("Z0 Z2")}, {0}, {{S("X0"), S("X1")}}, {});
  });
  expect_throw("counts do not add up", [] {
    subsystem_code("bad", 3, {S("Z0 Z1")}, {0}, {{S("X0"), S("X1")}}, {});
  });

  return failures;
}
