/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: nvq++ %s -o %t && %t | FileCheck %s

// An algorithm launches exactly one kernel. Check that every algorithm rejects
// a second launch made while it is running, instead of silently ignoring it,
// and that there is a warning if it launches none.

#include <cstdio>
#include <cudaq.h>
#include <cudaq/algorithms/dem.h>
#include <cudaq/algorithms/draw.h>
#include <cudaq/algorithms/resource_estimation.h>
#include <exception>
#include <functional>
#include <stdexcept>

struct A {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
    mz(q);
  }
};

struct B {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  }
};

struct Outer {
  void operator()() __qpu__ {
    A{}();
    B{}();
  }
};

// `observe` does not support kernels with measurements.
struct UnmeasuredA {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
  }
};

struct UnmeasuredB {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
  }
};

struct UnmeasuredOuter {
  void operator()() __qpu__ {
    UnmeasuredA{}();
    UnmeasuredB{}();
  }
};

struct Branching {
  void operator()() __qpu__ {
    cudaq::qubit q;
    h(q);
    if (mz(q))
      x(q);
  }
};

template <typename F>
void expect(const char *what, F &&f) {
  try {
    f();
    printf("  %s: ok\n", what);
  } catch (const std::exception &e) {
    printf("  %s: rejected with \"%s\"\n", what, e.what());
  }
}

template <typename A, typename B, typename Outer, typename Algorithm>
void check(const char *name, Algorithm algorithm) {
  printf("%s\n", name);
  expect("two kernels", [&] {
    algorithm([] {
      A{}();
      B{}();
    });
  });
  expect("nested algorithm", [&] {
    algorithm([] {
      A{}();
      cudaq::sample(10, ::B{});
    });
  });
  expect("kernel calling kernels", [&] { algorithm(Outer{}); });
  expect("sequential", [&] {
    algorithm(A{});
    algorithm(B{});
  });
}

int main() {
  // Do not lose output if a launch crashes.
  setvbuf(stdout, nullptr, _IONBF, 0);

  check<A, B, Outer>("sample", [](auto k) { cudaq::sample(10, k); });
  check<UnmeasuredA, UnmeasuredB, UnmeasuredOuter>(
      "observe", [](auto k) { cudaq::observe(k, cudaq::spin_op::z(0)); });
  check<A, B, Outer>("run", [](auto k) {
    cudaq::detail::launchRun(k, cudaq::get_platform(), "k", /*shots=*/3,
                             /*qpu_id=*/0);
  });
  check<A, B, Outer>("estimate", [](auto k) { cudaq::estimate(k); });
  check<A, B, Outer>("dem", [](auto k) { cudaq::dem_from_kernel(k); });
  check<A, B, Outer>("draw", [](auto k) { cudaq::contrib::draw(k); });

  // The choice function runs while its kernel is being launched.
  printf("choice\n");
  expect("launches a kernel", [] {
    // A measurement would call the choice function again.
    std::function<bool()> choice = [] {
      UnmeasuredA{}();
      return true;
    };
    cudaq::estimate(choice, Branching{});
  });

  try {
    cudaq::contrib::draw([] {
      A{}();
      B{}();
    });
  } catch (const std::exception &e) {
    printf("%s\n", e.what());
  }

  // An algorithm without kernel emits a warning.
  printf("no kernel\n");
  expect("launches nothing", [] { cudaq::contrib::draw([] {}); });
  // The warning is suppressed if an exception interrupted the execution.
  expect("throws before launch", [] {
    cudaq::contrib::draw([] { throw std::runtime_error("no launch"); });
  });
  return 0;
}

// CHECK-LABEL: sample
// CHECK-NEXT: two kernels: rejected
// CHECK-SAME: An algorithm must launch exactly one kernel
// CHECK-NEXT: nested algorithm: rejected
// CHECK-SAME: Nested kernel launch
// CHECK-NEXT: kernel calling kernels: ok
// CHECK-NEXT: sequential: ok

// CHECK-LABEL: observe
// CHECK-NEXT: two kernels: rejected
// CHECK-SAME: An algorithm must launch exactly one kernel
// CHECK-NEXT: nested algorithm: rejected
// CHECK-SAME: Nested kernel launch
// CHECK-NEXT: kernel calling kernels: ok
// CHECK-NEXT: sequential: ok

// CHECK-LABEL: {{^run$}}
// CHECK-NEXT: two kernels: rejected
// CHECK-SAME: An algorithm must launch exactly one kernel
// CHECK-NEXT: nested algorithm: rejected
// CHECK-SAME: Nested kernel launch
// CHECK-NEXT: kernel calling kernels: ok
// CHECK-NEXT: sequential: ok

// CHECK-LABEL: estimate
// CHECK-NEXT: two kernels: rejected
// CHECK-SAME: An algorithm must launch exactly one kernel
// CHECK-NEXT: nested algorithm: rejected
// CHECK-SAME: Nested kernel launch
// CHECK-NEXT: kernel calling kernels: ok
// CHECK-NEXT: sequential: ok

// CHECK-LABEL: dem
// CHECK-NEXT: two kernels: rejected
// CHECK-SAME: An algorithm must launch exactly one kernel
// CHECK-NEXT: nested algorithm: rejected
// CHECK-SAME: Nested kernel launch
// CHECK-NEXT: kernel calling kernels: ok
// CHECK-NEXT: sequential: ok

// CHECK-LABEL: draw
// CHECK-NEXT: two kernels: rejected
// CHECK-SAME: An algorithm must launch exactly one kernel
// CHECK-NEXT: nested algorithm: rejected
// CHECK-SAME: Nested kernel launch
// CHECK-NEXT: kernel calling kernels: ok
// CHECK-NEXT: sequential: ok

// CHECK-LABEL: choice
// CHECK-NEXT: launches a kernel: rejected
// CHECK: An algorithm must launch exactly one kernel
// CHECK-LABEL: no kernel
// CHECK-NEXT: {{.*}}[warning] {{.*}}Unclaimed context: no kernel was launched
// CHECK-NEXT: launches nothing: ok
// CHECK-NEXT: throws before launch: rejected
