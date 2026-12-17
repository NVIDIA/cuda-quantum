/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// The batch is run by the simulator, and by the loop that `decompose-batch`
// replaces it with. Both give the same shots.

// clang-format off
// RUN: nvq++ %s -o %t && %t
// RUN: nvq++ --opt-pass decompose-batch %s -o %t && %t
// clang-format on

#include <cassert>
#include <cudaq.h>
#include <iostream>

// What each shot records.
__qpu__ void experiment(int n) {
  cudaq::qubit q;
  x(q);
  bool m = mz(q);
  cudaq::record(m, "m");
  cudaq::record(n, "n");
}

__qpu__ void entry(int n, std::size_t shots) {
  cudaq::record(n, "before");
  cudaq::batch(experiment, shots, n);
  cudaq::record(n, "after");
}

struct Functor {
  void operator()(int n) __qpu__ { cudaq::record(n + 1, "functor"); }
};

__qpu__ void functorEntry(std::size_t shots) {
  cudaq::batch(Functor{}, shots, 41);
}

// The shots of the outer batch each run a batch.
__qpu__ void inner(std::size_t shots) { cudaq::batch(experiment, shots, 7); }
__qpu__ void outer(std::size_t outerShots, std::size_t innerShots) {
  cudaq::batch(inner, outerShots, innerShots);
}

// The kernel throws after its first record, as 70 qubits are more than a
// simulator holds.
__qpu__ void fails(int n) {
  cudaq::record(n, "first");
  for (int i = 0; i < n; ++i) {
    cudaq::qvector big(70);
    h(big);
    auto m = mz(big);
  }
  cudaq::record(n, "second");
}

__qpu__ void failingEntry(std::size_t shots) { cudaq::batch(fails, shots, 5); }

using Shot = cudaq::records::Shot;

// Print what a launch returned, for debugging. It goes to stderr, so it is not
// lost when an assertion aborts the program.
static void print(const cudaq::records::Value &value, int depth);

static void print(const std::vector<cudaq::records::Record> &records,
                  int depth) {
  for (auto &record : records) {
    std::cerr << std::string(2 * depth, ' ');
    if (record.value.kind != cudaq::records::Value::Kind::Batch)
      std::cerr << "record " << record.label.value_or("(no label)") << " = ";
    print(record.value, depth);
  }
}

static void print(const cudaq::records::Value &value, int depth) {
  using Kind = cudaq::records::Value::Kind;
  switch (value.kind) {
  case Kind::Bool:
    std::cerr << (value.b ? "true" : "false") << '\n';
    break;
  case Kind::Int:
    std::cerr << value.i << '\n';
    break;
  case Kind::Float:
    std::cerr << value.d << '\n';
    break;
  case Kind::Tuple:
  case Kind::Array:
    std::cerr << (value.kind == Kind::Tuple ? "tuple(" : "array(");
    for (auto &item : value.items) {
      print(item, depth);
      std::cerr << ' ';
    }
    std::cerr << ")\n";
    break;
  case Kind::Batch:
    std::cerr << "batch: " << value.i << " requested, " << value.shots.size()
              << " ran\n";
    for (auto &shot : value.shots) {
      std::cerr << std::string(2 * (depth + 1), ' ') << "shot " << shot.index
                << (shot.succeeded ? " succeeded" : " failed") << '\n';
      print(shot.records, depth + 2);
    }
    break;
  }
}

static void print(const char *test, const cudaq::launch_result &result) {
  std::cerr << "--- " << test << ": "
            << (result.succeeded() ? "succeeded" : "failed");
  if (result.error)
    std::cerr << " (" << *result.error << ')';
  std::cerr << '\n';
  print(result.records, 0);
}

static const cudaq::records::Value &batchAt(const cudaq::launch_result &result,
                                            std::size_t position) {
  assert(result.records.size() > position);
  auto &value = result.records[position].value;
  assert(value.kind == cudaq::records::Value::Kind::Batch);
  return value;
}

// The shot ran `experiment(n)` and succeeded.
static void checkExperiment(const Shot &shot, std::size_t index, int n) {
  assert(shot.index == index && shot.succeeded);
  assert(shot.records.size() == 2);
  assert(shot.records[0].label == "m" && shot.records[0].as<bool>());
  assert(shot.records[1].label == "n" && shot.records[1].as<int>() == n);
}

static void testShots() {
  for (std::size_t shots : {0, 1, 3}) {
    auto result = cudaq::launch(entry, 9, shots).get();
    print("testShots", result);
    result.throw_if_failed();
    // The records around the batch keep their place.
    assert(result.records.size() == 3);
    assert(result.records[0].label == "before");
    assert(result.records[2].label == "after");
    auto &batch = batchAt(result, 1);
    assert(batch.i == static_cast<std::int64_t>(shots));
    assert(batch.shots.size() == shots);
    for (std::size_t i = 0; i < shots; ++i)
      checkExperiment(batch.shots[i], i, 9);
  }
}

static void testFunctor() {
  auto result = cudaq::launch(functorEntry, std::size_t{2}).get();
  print("testFunctor", result);
  result.throw_if_failed();
  auto &batch = batchAt(result, 0);
  assert(batch.shots.size() == 2);
  for (auto &shot : batch.shots) {
    assert(shot.succeeded && shot.records.size() == 1);
    assert(shot.records[0].as<int>() == 42);
  }
}

static void testNested() {
  auto result = cudaq::launch(outer, std::size_t{2}, std::size_t{3}).get();
  print("testNested", result);
  result.throw_if_failed();
  auto &batch = batchAt(result, 0);
  assert(batch.shots.size() == 2);
  for (std::size_t i = 0; i < 2; ++i) {
    auto &shot = batch.shots[i];
    assert(shot.index == i && shot.succeeded && shot.records.size() == 1);
    auto &innerBatch = shot.records[0].value;
    assert(innerBatch.kind == cudaq::records::Value::Kind::Batch);
    assert(innerBatch.shots.size() == 3);
    for (std::size_t j = 0; j < 3; ++j)
      checkExperiment(innerBatch.shots[j], j, 7);
  }
}

// An error that the kernel throws ends the program. The shot has no end, so it
// failed, and the shots after it did not run. An error that a simulator defers
// is local to its shot; the unit tests of the simulator cover it, as a C++
// kernel cannot cause one in the same way on every simulator.
static void testFailure() {
  auto result = cudaq::launch(failingEntry, std::size_t{3}).get();
  print("testFailure", result);
  assert(!result.succeeded());
  auto &batch = batchAt(result, 0);
  assert(batch.i == 3);
  assert(batch.shots.size() == 1);
  assert(!batch.shots[0].succeeded);
  assert(batch.shots[0].records.size() == 1);
  assert(batch.shots[0].records[0].label == "first");
  // The next launch is independent of the failure.
  testShots();
}

int main() {
  testShots();
  testFunctor();
  testNested();
  testFailure();
  return 0;
}
