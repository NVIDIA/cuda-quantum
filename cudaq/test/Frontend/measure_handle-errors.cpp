/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake --Xcudaq=-ferror-limit=0 -verify %s

#include "cudaq/qis/qubit_qis.h"
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

// expected-note@* 0+ {{}}

struct BoundaryDirectParam {
  // clang-format off
  // expected-error@+1{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  void operator()(cudaq::measure_handle h) __qpu__ { (void)h; }
  // clang-format on
};

struct BoundaryDirectReturn {
  // clang-format off
  // expected-error@+2{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  // clang-format on
  cudaq::measure_handle operator()() __qpu__ {
    cudaq::qubit q;
    return mz(q);
  }
};

struct BoundaryVectorParam {
  // clang-format off
  // expected-error@+1{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  void operator()(std::vector<cudaq::measure_handle> h) __qpu__ { (void)h; }
  // clang-format on
};

struct BoundaryTupleParam {
  // clang-format off
  // expected-error@+2{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  // clang-format on
  void operator()(std::tuple<int, cudaq::measure_handle> h) __qpu__ { (void)h; }
};

struct BoundaryPairParam {
  // clang-format off
  // expected-error@+2{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  // clang-format on
  void operator()(std::pair<bool, cudaq::measure_handle> h) __qpu__ { (void)h; }
};

struct BoundaryPointerParam {
  // clang-format off
  // expected-error@+1{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  void operator()(cudaq::measure_handle *h) __qpu__ { (void)h; }
  // clang-format on
};

struct BoundaryReferenceParam {
  // clang-format off
  // expected-error@+1{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  void operator()(cudaq::measure_handle &h) __qpu__ { (void)h; }
  // clang-format on
};

struct MeasureHandleHolder {
  cudaq::measure_handle h;
};

struct BoundaryAggregateParam {
  // clang-format off
  // expected-error@+1{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  void operator()(MeasureHandleHolder s) __qpu__ { (void)s; }
  // clang-format on
};

struct BoundaryPairOfVectorParam {
  // clang-format off
  // expected-error@+2{{measurement handle cannot cross the host-device boundary; entry-point kernels must discriminate first}}
  // clang-format on
  void
  operator()(std::pair<int, std::vector<cudaq::measure_handle>> p) __qpu__ {
    (void)p;
  }
};

void sink(std::int64_t);

struct ToIntegerDirectRejected {
  void operator()() __qpu__ {
    cudaq::qvector q(8);
    // clang-format off
    // expected-error@+1{{`cudaq::to_integer` accepts `std::vector<bool>`; wrap measurement results with `cudaq::to_bools(...)` first}}
    sink(cudaq::to_integer(mz(q)));
    // clang-format on
  }
};

struct DirectUnbound {
  void operator()() __qpu__ {
    cudaq::measure_handle h;
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = h;
    (void)b;
  }
};

struct CopyConstructedUnbound {
  void operator()() __qpu__ {
    cudaq::measure_handle h;
    cudaq::measure_handle h2 = h;
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = h2;
    (void)b;
  }
};

struct CopyAssignedUnbound {
  void operator()() __qpu__ {
    cudaq::measure_handle h;
    cudaq::measure_handle h2;
    h2 = h;
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = h2;
    (void)b;
  }
};

struct ChainedAssignedUnbound {
  void operator()() __qpu__ {
    cudaq::measure_handle h1;
    cudaq::measure_handle h2;
    cudaq::measure_handle h3;
    h3 = h2 = h1;
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = h3;
    (void)b;
  }
};

struct ArrayElementUnbound {
  void operator()() __qpu__ {
    cudaq::measure_handle hs[2];
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = hs[1];
    (void)b;
  }
};

struct Holder {
  cudaq::measure_handle h;
};

struct AggregateMemberUnbound {
  void operator()() __qpu__ {
    Holder holder;
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = holder.h;
    (void)b;
  }
};

struct ConditionalStoreUnbound {
  bool operator()(bool cond) __qpu__ {
    cudaq::qubit q;
    cudaq::measure_handle h;
    if (cond)
      h = mz(q);
    // expected-error@+1{{discriminating an unbound measure_handle}}
    bool b = h;
    return b;
  }
};

struct RangeForUnboundVector {
  void operator()() __qpu__ {
    std::vector<cudaq::measure_handle> handles(2);
    // expected-error@+1{{discriminating an unbound measure_handle}}
    for (bool b : handles)
      (void)b;
  }
};

// clang-format off
struct Pair {
  int a;
  double b;
};

__qpu__ void record_qubit() {
  cudaq::qubit q;
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{cannot record a qubit; measure it and record the result}}
  cudaq::record(q);
}

__qpu__ void record_qvector() {
  cudaq::qvector qs(2);
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{cannot record a qubit; measure it and record the result}}
  cudaq::record(qs, "qs");
}

__qpu__ void record_struct() {
  Pair p{1, 2.0};
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{this type cannot be recorded}}
  cudaq::record(p);
}

__qpu__ void record_computed_label(bool c) {
  // expected-error@+2{{statement not supported in qpu kernel}}
  // expected-error@+1{{the label of cudaq::record must be a string literal}}
  cudaq::record(1, c ? "a" : "b");
}
// clang-format on
