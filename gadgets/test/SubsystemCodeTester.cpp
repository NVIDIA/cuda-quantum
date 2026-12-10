/******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        *
 * All rights reserved.                                                       *
 *                                                                            *
 * This source code and the accompanying materials are made available under   *
 * the terms of the Apache License 2.0 which accompanies this distribution.   *
 *****************************************************************************/

#include "cudaq/gadgets/codes/SubsystemCode.h"
#include <cstdio>
#include <stdexcept>

using namespace cudaq::gadgets;
using S = SparsePauliString;

namespace {
int failures = 0;

template <typename F>
void expectThrow(const char *name, F f) {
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
          std::vector<std::pair<Pauli, std::size_t>>{{Pauli::X, 0},
                                                     {Pauli::Z, 15}} ||
      !S("").ops.empty() || S("+Y2").negative) {
    std::printf("FAIL: sparse Pauli parse\n");
    ++failures;
  }
  for (const char *bad : {"X", "I3", "Q1", "X1a", "X-1", "XZ1"})
    expectThrow(bad, [bad] { S{std::string_view(bad)}; });

  // Repetition code: generators Z0Z1, Z1Z2, and the redundant Z0Z2.
  SubsystemCode rep3("rep3", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")}, {0, 1},
                     {{S("X0 X1 X2"), S("Z0")}}, {});
  if (rep3.getName() != "rep3" || rep3.getNumQubits() != 3 ||
      rep3.getGenerators().size() != 3 || rep3.getLogicals().size() != 1 ||
      !rep3.getGauges().empty()) {
    std::printf("FAIL: repetition code\n");
    ++failures;
  }

  // The same code from just its independent generators.
  SubsystemCode rep3Independent("rep3", 3, {S("Z0 Z1"), S("Z1 Z2")},
                                {{S("X0 X1 X2"), S("Z0")}}, {});
  if (rep3Independent.getIndependent() != std::vector<std::size_t>{0, 1}) {
    std::printf("FAIL: independent generators\n");
    ++failures;
  }
  expectThrow("independent generators do not add up", [] {
    SubsystemCode("bad", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")},
                  {{S("X0 X1 X2"), S("Z0")}}, {});
  });

  // Toy code: stabilizer Z0Z1 and one gauge qubit on two physical qubits.
  SubsystemCode gauge("gauge", 2, {S("Z0 Z1")}, {0}, {},
                      {{S("X0 X1"), S("Z0")}});
  if (gauge.getGauges().size() != 1) {
    std::printf("FAIL: gauge code\n");
    ++failures;
  }

  expectThrow("independent index out of range",
              [] { SubsystemCode("bad", 2, {S("Z0 Z1")}, {0, 1}, {}, {}); });
  expectThrow("independent index repeated", [] {
    SubsystemCode("bad", 3, {S("Z0 Z1"), S("Z1 Z2")}, {0, 0},
                  {{S("X0 X1 X2"), S("Z0")}}, {});
  });
  expectThrow("qubit outside the code", [] {
    SubsystemCode("bad", 2, {S("Z0 Z2")}, {0}, {{S("X0"), S("X1")}}, {});
  });
  expectThrow("counts do not add up", [] {
    SubsystemCode("bad", 3, {S("Z0 Z1")}, {0}, {{S("X0"), S("X1")}}, {});
  });

  return failures;
}
