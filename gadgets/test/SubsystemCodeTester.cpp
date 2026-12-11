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
#include <type_traits>

using namespace cudaq::gadgets;
using S = sparse_pauli_string;

// A shared code can't be replaced in place.
static_assert(!std::is_copy_assignable_v<subsystem_code> &&
              !std::is_move_assignable_v<subsystem_code>);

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
  if (!parsed.is_negative() ||
      parsed.get_ops() !=
          std::vector<std::pair<pauli, std::size_t>>{{pauli::X, 0},
                                                     {pauli::Z, 15}} ||
      !S("").get_ops().empty() || S("+Y2").is_negative()) {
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

  // Content checks.
  auto expect_legal = [](const char *name, bool legal,
                         const subsystem_code &code) {
    if (code.check_legal() != legal) {
      std::printf("FAIL: %s\n", name);
      ++failures;
    }
  };
  expect_legal("repetition code", true, rep3);
  expect_legal("gauge code", true, gauge);
  // [[4,2,2]]: XXXX, ZZZZ; logicals X0X1/Z1Z3 and X0X2/Z2Z3.
  expect_legal(
      "[[4,2,2]]", true,
      subsystem_code("422", 4, {S("X0 X1 X2 X3"), S("Z0 Z1 Z2 Z3")},
                     {{S("X0 X1"), S("Z1 Z3")}, {S("X0 X2"), S("Z2 Z3")}}, {}));
  expect_legal("generators anti-commute", false,
               subsystem_code("bad", 2, {S("X0"), S("Z0")}, {}, {}));
  expect_legal(
      "generator anti-commutes with a logical", false,
      subsystem_code("bad", 2, {S("Z0")}, {{S("X0 X1"), S("Z1")}}, {}));
  expect_legal("pair commutes within itself", false,
               subsystem_code("bad", 1, {}, {{S("X0"), S("X0")}}, {}));
  expect_legal("pairs do not commute", false,
               subsystem_code("bad", 2, {},
                              {{S("X0"), S("Z0")}, {S("X1"), S("Z0 Z1")}}, {}));
  expect_legal(
      "independent generators are dependent", false,
      subsystem_code("bad", 3, {S("Z0 Z1"), S("Z1 Z2"), S("Z0 Z2")}, {}, {}));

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
