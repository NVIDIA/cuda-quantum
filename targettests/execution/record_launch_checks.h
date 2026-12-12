/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "record_rejection_checks.h"
#include <cassert>
#include <cudaq.h>
#include <limits>
#include <string>
#include <vector>

__qpu__ void plain() {
  cudaq::qubit q;
  h(q);
}

__qpu__ void records() {
  cudaq::qubit q;
  h(q);
  recordFromHelper();
}

__qpu__ void helper(unsigned char u) { cudaq::record(u, "helper"); }

__qpu__ void experiment(double theta, std::vector<double> values) {
  cudaq::qubit q;
  x(q);
  bool bit = mz(q);
  cudaq::record(bit, "readout");
  cudaq::record(theta, "theta");
  cudaq::record(values);
  for (int i = 0; i < 3; ++i)
    cudaq::record(i);
  if (bit)
    helper(200);
  else
    cudaq::record(-1, "not taken");
}

__qpu__ void nothing(int) { cudaq::qubit q; }

__qpu__ void single(int n) { cudaq::record(n, "n"); }

void testLaunch() {
  std::vector<double> values{1.0, 2.0, 3.0};
  auto handle = cudaq::launch(experiment, 0.5, values);
  // The arguments were copied by `launch`.
  values.assign({9.0, 9.0});
  auto result = handle.get();
  result.throw_if_failed();
  assert(result.succeeded());

  // One record per execution of a `record` call, in program order; a branch
  // that does not execute a record produces none.
  assert(result.records.size() == 7);
  for (std::size_t i = 0; i < result.records.size(); ++i)
    assert(result.records[i].ordinal == i);
  assert(result.records[0].label == "readout");
  assert(result.records[0].as<bool>());
  assert(result.records[1].as<double>() == 0.5);
  assert(!result.records[1].label.has_value() ||
         *result.records[1].label == "theta");
  assert((result.records[2].as<std::vector<double>>() ==
          std::vector<double>{1.0, 2.0, 3.0}));
  assert(!result.records[3].label.has_value());
  assert(result.records[3].as<int>() == 0);
  assert(result.records[5].as<long>() == 2);
  // An unsigned value reads back as its source type.
  assert(result.records[6].label == "helper");
  assert(result.records[6].as<unsigned char>() == 200);

  // Success with no records.
  auto empty = cudaq::launch(nothing, 1).get();
  assert(empty.succeeded() && empty.records.empty());

  // Each launch uses its own decoded record budget.
  auto limited = cudaq::launch(
      cudaq::launch_options{.decoded_record_budget_bytes = 0}, single, 1);
  auto allowed = cudaq::launch(
      cudaq::launch_options{.decoded_record_budget_bytes = 4096}, single, 2);
  auto limitedResult = limited.get();
  assert(limitedResult.status == cudaq::launch_status::failed);
  assert(limitedResult.records.empty());
  assert(limitedResult.error &&
         limitedResult.error->find("allocation budget") != std::string::npos);
  auto allowedResult = allowed.get();
  assert(allowedResult.succeeded() && allowedResult.records.size() == 1);
  assert(allowedResult.records[0].as<int>() == 2);

  // Launches in flight keep their records separate, in submission order.
  auto first = cudaq::launch(single, 3);
  auto second = cudaq::launch(single, 4);
  auto firstResult = first.get();
  auto secondResult = second.get();
  assert(firstResult.succeeded() && firstResult.records.size() == 1);
  assert(secondResult.succeeded() && secondResult.records.size() == 1);
  assert(firstResult.records[0].as<int>() == 3);
  assert(secondResult.records[0].as<int>() == 4);

  // A dropped handle leaves no state behind.
  {
    auto dropped = cudaq::launch(single, 1);
  }
  assert(cudaq::launch(single, 2).get().records[0].as<int>() == 2);

  // Reading a record as the wrong type is an error.
  bool threw = false;
  try {
    (void)result.records[0].as<double>();
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);
}

// Sequences whose length is known only at run time.
__qpu__ void dynamic(int n, std::vector<bool> flags, std::vector<float> fs) {
  std::vector<int> ints(n);
  for (int i = 0; i < n; ++i)
    ints[i] = i * i;
  cudaq::record(ints, "ints");
  // The recorded values are copied at the call: later changes do not alter
  // them.
  if (n > 0)
    ints[0] = 100;
  cudaq::record(ints, "mutated");
  cudaq::record(flags, "flags");
  cudaq::record(fs, "floats");
  std::vector<unsigned char> bytes(n);
  for (int i = 0; i < n; ++i)
    bytes[i] = 250 + i;
  cudaq::record(bytes, "bytes");
}

// A sequence recorded from a scope that has ended by the time the kernel
// returns, and one measured in the kernel.
__qpu__ void scoped(int n) {
  {
    std::vector<double> inner(n);
    for (int i = 0; i < n; ++i)
      inner[i] = 1.5;
    cudaq::record(inner, "inner");
  }
  cudaq::qvector q(2);
  x(q);
  std::vector<bool> bits(n);
  for (int i = 0; i < n; ++i)
    bits[i] = mz(q[i % 2]);
  cudaq::record(bits, "bits");
  cudaq::record(mz(q));
}

void testSequences() {
  {
    std::vector<bool> flags{true, false, true};
    std::vector<float> fs{0.1f, 0.25f};
    auto handle = cudaq::launch(dynamic, 4, flags, fs);
    flags.assign(10, false);
    fs.clear();
    auto result = handle.get();
    result.throw_if_failed();
    assert(result.records.size() == 5);
    assert((result.records[0].as<std::vector<int>>() ==
            std::vector<int>{0, 1, 4, 9}));
    assert((result.records[1].as<std::vector<int>>() ==
            std::vector<int>{100, 1, 4, 9}));
    assert((result.records[2].as<std::vector<bool>>() ==
            std::vector<bool>{true, false, true}));
    auto f = result.records[3].as<std::vector<float>>();
    assert(f.size() == 2 && f[0] == 0.1f && f[1] == 0.25f);
    assert((result.records[4].as<std::vector<unsigned char>>() ==
            std::vector<unsigned char>{250, 251, 252, 253}));
  }

  {
    // Empty sequences.
    auto result =
        cudaq::launch(dynamic, 0, std::vector<bool>{}, std::vector<float>{})
            .get();
    result.throw_if_failed();
    assert(result.records.size() == 5);
    assert(result.records[0].as<std::vector<int>>().empty());
    assert(result.records[1].as<std::vector<int>>().empty());
    assert(result.records[2].as<std::vector<bool>>().empty());
    assert(result.records[3].as<std::vector<float>>().empty());
    assert(result.records[4].as<std::vector<unsigned char>>().empty());
  }

  {
    // The result owns its values after the handle and the compiled module are
    // gone.
    cudaq::launch_result kept;
    {
      auto handle = cudaq::launch(scoped, 3);
      kept = handle.get();
    }
    kept.throw_if_failed();
    assert(kept.records.size() == 3);
    assert((kept.records[0].as<std::vector<double>>() ==
            std::vector<double>{1.5, 1.5, 1.5}));
    assert((kept.records[1].as<std::vector<bool>>() ==
            std::vector<bool>{true, true, true}));
    assert((kept.records[2].as<std::vector<bool>>() ==
            std::vector<bool>{true, true}));
  }
}

// The first two records are complete before the failure, which is the
// simulator running out of memory.
__qpu__ void fails_after_records(int n) {
  cudaq::qvector a(2);
  h(a);
  bool first = mz(a[0]);
  cudaq::record(first, "first");
  cudaq::record(1, "second");
  for (int i = 0; i < n; ++i) {
    cudaq::qvector b(70);
    h(b);
    auto m = mz(b);
  }
  cudaq::record(2, "third");
}

__qpu__ void fine(int n) {
  cudaq::qvector q(3);
  h(q);
  auto m = mz(q);
  cudaq::record(n, "n");
}

void testExecutionFailure() {
  auto failed = cudaq::launch(fails_after_records, 1).get();
  assert(failed.status == cudaq::launch_status::failed);
  assert(failed.error.has_value());
  // The complete records before the failure are kept, and the failure is not
  // mistaken for success.
  assert(failed.records.size() == 2);
  assert(failed.records[1].label == "second");
  bool threw = false;
  try {
    failed.throw_if_failed();
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);

  // The next launch is independent of the failure.
  auto next = cudaq::launch(fine, 7).get();
  assert(next.succeeded() && next.records.size() == 1);
  assert(next.records[0].as<int>() == 7);
}

// A record copies its value at the call, so later changes do not alter it.
__qpu__ void mutation(int n) {
  int x = n;
  cudaq::record(x, "before");
  x = x + 1;
  cudaq::record(x, "after");
  x *= 10;
  cudaq::record(x, "last");

  std::vector<double> v(3);
  v[0] = 1.0;
  v[1] = 2.0;
  v[2] = 3.0;
  cudaq::record(v, "v0");
  v[0] = -1.0;
  cudaq::record(v, "v1");
  for (int i = 0; i < 3; ++i)
    v[i] = 0.0;
  cudaq::record(v, "v2");
}

// Records between measurements and gates preserve the correlation.
__qpu__ void bell(int shots) {
  cudaq::qvector q(2);
  for (int shot = 0; shot < shots; ++shot) {
    h(q[0]);
    cx(q[0], q[1]);
    bool a = mz(q[0]);
    cudaq::record(a, "a");
    x(q[1]);
    bool b = mz(q[1]);
    cudaq::record(b, "b");
    cudaq::record(mz(q[0]), "a again");
    reset(q[0]);
    reset(q[1]);
  }
}

__qpu__ __disable_quantum_optimization__ void bellUnoptimized(int shots) {
  bell(shots);
}

__qpu__ void recordIteration(int i, bool flag) {
  if (flag)
    cudaq::record(i, "flagged");
  cudaq::record(i * i, "square");
}

// A helper called from loops and branches records once per call.
__qpu__ void callers(int n) {
  cudaq::qubit q;
  for (int i = 0; i < n; ++i) {
    x(q);
    bool m = mz(q);
    recordIteration(i, m);
  }
  recordIteration(100, true);
}

// A record under a condition that depends on a measurement.
__qpu__ void conditional() {
  cudaq::qubit q;
  x(q);
  if (mz(q)) {
    cudaq::record(1, "taken");
    x(q);
  } else {
    cudaq::record(0, "not taken");
  }
  cudaq::record(mz(q), "final");
}

// Reuse the Quake registered by nvq++ so each level exercises the local JIT
// without another host compilation and link.
template <typename Kernel, typename... Args>
cudaq::launch_result launchAtOptimizationLevel(cudaq::OptimizationLevel level,
                                               Kernel kernel, Args... args) {
  constexpr std::size_t qpuId = 0;
  auto &platform = cudaq::get_platform();
  auto target = platform.getCompileTarget(qpuId);
  target.overrideAOTCompilation = true;
  target.fullySpecialize = true;
  auto options = platform.getCompileOptions(cudaq::other_policies{},
                                            cudaq::get_random_seed(), qpuId);
  options.explicitOutput = true;
  options.emitJit = true;
  options.emitTargetCode = false;
  options.optimizationLevel = level;
  cudaq::CompiledModule compiled;
  cudaq::ExecutionContext ctx("launch");
  ctx.qpuId = qpuId;
  ctx.executeKernelApi = [&](const cudaq::AnyModule &module,
                             const cudaq::KernelArgs &kernelArgs) {
    compiled = cudaq_internal::compiler::compileModule(
        target, options, std::get<cudaq::SourceModule>(module), kernelArgs,
        /*isEntryPoint=*/true);
  };
  cudaq::detail::with_policy_and_ctx(cudaq::other_policies{}, ctx, kernel,
                                     args...);
  assert(compiled.isFullySpecialized());
  assert(compiled.getMetadata().optimizationLevel == level);
  cudaq::detail::OwnedKernelArgs ownedArgs;
  return cudaq::detail::launchLocal(compiled, ownedArgs, qpuId,
                                    cudaq::records::defaultAllocationBudget);
}

void testPositions(cudaq::OptimizationLevel level) {
  {
    auto r = launchAtOptimizationLevel(level, mutation, 5);
    r.throw_if_failed();
    assert(r.records.size() == 6);
    assert(r.records[0].as<int>() == 5);
    assert(r.records[1].as<int>() == 6);
    assert(r.records[2].as<int>() == 60);
    using D = std::vector<double>;
    assert((r.records[3].as<D>() == D{1.0, 2.0, 3.0}));
    assert((r.records[4].as<D>() == D{-1.0, 2.0, 3.0}));
    assert((r.records[5].as<D>() == D{0.0, 0.0, 0.0}));
  }

  {
    // The qubit alternates 1, 0, 1, ... between the measurements.
    auto r = launchAtOptimizationLevel(level, callers, 4);
    r.throw_if_failed();
    std::vector<int> flagged, squares;
    for (auto &rec : r.records) {
      if (rec.label == "flagged")
        flagged.push_back(rec.as<int>());
      else
        squares.push_back(rec.as<int>());
    }
    assert((flagged == std::vector<int>{0, 2, 100}));
    assert((squares == std::vector<int>{0, 1, 4, 9, 10000}));
    assert(r.records.size() == 8);
    assert(r.records.back().as<int>() == 10000);
    for (std::size_t i = 0; i < r.records.size(); ++i)
      assert(r.records[i].ordinal == i);
  }

  {
    auto r = launchAtOptimizationLevel(level, conditional);
    r.throw_if_failed();
    assert(r.records.size() == 2);
    assert(r.records[0].label == "taken");
    // The branch flipped the qubit back.
    assert(!r.records[1].as<bool>());
  }
}

void testBell(void (*kernel)(int)) {
  constexpr int shots = 40;
  auto r = cudaq::launch(kernel, shots).get();
  r.throw_if_failed();
  assert(r.records.size() == 3 * shots);
  int ones = 0;
  for (int shot = 0; shot < shots; ++shot) {
    const auto &a = r.records[3 * shot];
    const auto &b = r.records[3 * shot + 1];
    const auto &again = r.records[3 * shot + 2];
    assert(a.label == "a" && b.label == "b" && again.label == "a again");
    // The partner was flipped between the first two measurements.
    assert(a.as<bool>() != b.as<bool>());
    assert(again.as<bool>() == a.as<bool>());
    ones += a.as<bool>();
  }
  assert(ones > 0 && ones < shots);
}

__qpu__ double double_test(double x) { return x; }

__qpu__ float float_test(float x) { return x; }

__qpu__ std::vector<double> vector_double_test(double x) {
  std::vector<double> result(2);
  result[0] = x;
  result[1] = -x;
  return result;
}

// The legacy run path preserves floating-point precision, including subnormals.
void testRunFloatPrecision() {
  const double d = 0.123456789;
  const double third = 1.0 / 3.0;
  const float f = 0.1f;
  assert(cudaq::run(1, double_test, d) == std::vector<double>{d});
  assert(cudaq::run(1, float_test, f) == std::vector<float>{f});
  assert((cudaq::run(1, vector_double_test, third) ==
          std::vector<std::vector<double>>{{third, -third}}));

  const double tiny = std::numeric_limits<double>::denorm_min();
  const float tinyFloat = std::numeric_limits<float>::denorm_min();
  assert(cudaq::run(1, double_test, tiny) == std::vector<double>{tiny});
  assert(cudaq::run(1, float_test, tinyFloat) == std::vector<float>{tinyFloat});
}

inline void testRecordLaunch() {
  assert(cudaq::sample(10, plain).size() > 0);
  assert(rejectsRecord([] { cudaq::sample(10, records); }));
  testRunRejectsRecord();
  // The local simulator is still usable after rejecting a legacy launch.
  assert(cudaq::launch(records).get().records.size() == 1);
  testLaunch();
  testSequences();
  testExecutionFailure();
  using Level = cudaq::OptimizationLevel;
  for (auto level : {Level::O0, Level::O1, Level::O2, Level::O3})
    testPositions(level);
  testBell(bell);
  testBell(bellUnoptimized);
  testRunFloatPrecision();
}
