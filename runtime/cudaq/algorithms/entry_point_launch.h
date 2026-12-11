/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file Launchers for kernels that declare an output.
///
/// A launchable kernel derives from `cudaq::EntryPoint<Output>`. It logs one
/// record of type `Output` for each execution with `log_output`, and it is
/// called like any C++ function. The launcher does not need a clone of the
/// kernel: it calls the kernel as its signature declares, and reads the
/// records the kernel logged. The return value of the kernel is a functional
/// result, orthogonal to the output, and no launcher collects it.
///
/// A policy says what to do with the records. `launch<Policy>(kernel, args...)`
/// is constrained on `EntryPointFor<Kernel, Policy::output_type>`, so a kernel
/// whose output does not suit the policy is an error where it is launched:
///
/// \code
///   struct Coin : cudaq::EntryPoint<bool> { ... };
///   std::vector<bool> flips = cudaq::launch<cudaq::policy::run<bool>>(
///       cudaq::policy::run<bool>{100}, Coin{});
///   cudaq::launch(cudaq::policy::sample{1000}, Coin{});  // error: not bits
/// \endcode

#include "common/SampleResult.h"
#include "cudaq/algorithms/broadcast.h"
#include "cudaq/algorithms/run.h"
#include "cudaq/algorithms/sample.h"
#include "cudaq/algorithms/sample/options.h"
#include "cudaq/qis/qubit_qis.h"
#include <concepts>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudaq {

namespace policy {

/// Execute the kernel `shots` times and collect its records. The launch is a
/// property of the policy, not of the kernel: the QPU that runs it and the
/// noise model it runs under are set here.
template <typename Output>
struct run {
  using output_type = Output;
  using result_type = std::vector<Output>;
  std::size_t shots = 1;
  std::size_t qpu_id = 0;
  noise_model *noise = nullptr;

  run() = default;
  /// Any integer counts the shots, as an argument of `cudaq::run` did, and a
  /// count that is a variable of another integer type is not a narrowing error
  /// in `run<T>{count}`.
  template <std::integral I>
  run(I count) : shots(static_cast<std::size_t>(count)) {}

  /// Run on QPU \p id.
  run &on_qpu(std::size_t id) {
    qpu_id = id;
    return *this;
  }
  /// Run under \p model, which has to outlive the launch.
  run &with_noise(noise_model &model) {
    noise = &model;
    return *this;
  }
};

/// Execute the kernel `shots` times and count the bit strings it logs. The
/// output of the kernel must be bits.
struct sample {
  using output_type = std::vector<bool>;
  using result_type = sample_result;
  std::size_t shots = 1000;
  std::size_t qpu_id = 0;
  noise_model *noise = nullptr;

  sample() = default;
  template <std::integral I>
  sample(I count) : shots(static_cast<std::size_t>(count)) {}

  /// Sample on QPU \p id.
  sample &on_qpu(std::size_t id) {
    qpu_id = id;
    return *this;
  }
  /// Sample under \p model, which has to outlive the launch.
  sample &with_noise(noise_model &model) {
    noise = &model;
    return *this;
  }
};

} // namespace policy

namespace detail {

/// What a shot may log: a scalar, a vector of scalars, or a struct of scalars.
/// The value of a record is converted to the type of one value of the output,
/// and the output is constructed from the values of the shot, in the order they
/// were logged.
template <typename T>
inline constexpr bool is_output_scalar_v = is_loggable_scalar_v<T>;

template <typename T>
struct is_supported_output
    : std::bool_constant<is_output_scalar_v<T> || is_struct_output<T>::value> {
};
template <typename T>
struct is_supported_output<std::vector<T>>
    : std::bool_constant<is_output_scalar_v<T>> {};

/// The number of scalar records in a shot of a struct output.
template <typename T>
inline constexpr std::size_t struct_records_v =
    std::tuple_size_v<typename output_members<T>::type>;

/// One value of the output, read from a record.
template <typename T>
T scalarValue(const LogScalar &record) {
  const auto &[type, value] = record;
  if constexpr (std::is_same_v<T, bool>) {
    if (type == "BOOL")
      return value == "true" || value == "1";
    if (type == "INT")
      return std::stoll(value) != 0;
  } else if constexpr (std::is_integral_v<T>) {
    if (type == "BOOL")
      return static_cast<T>(value == "true" || value == "1");
    if (type == "INT")
      return static_cast<T>(std::stoll(value));
  } else {
    if (type == "DOUBLE")
      return static_cast<T>(std::stod(value));
    if (type == "INT")
      return static_cast<T>(std::stoll(value));
  }
  throw std::runtime_error("a value of type " + type +
                           " does not convert to the output type");
}

/// Construct a struct output from the values of its members, in order.
template <typename Output, typename Members, std::size_t... I>
Output constructStruct(const std::vector<LogScalar> &values,
                       std::index_sequence<I...>) {
  return Output{scalarValue<std::tuple_element_t<I, Members>>(values[I])...};
}

/// Construct the output of one shot from the values it logged: the one value of
/// a scalar output, one value for each member of a struct, or all of them for a
/// vector.
template <typename Output>
Output constructOutput(const std::vector<LogScalar> &values) {
  if constexpr (is_output_scalar_v<Output>) {
    if (values.size() != 1)
      throw std::runtime_error("a shot logged " +
                               std::to_string(values.size()) +
                               " values, and its output takes one");
    return scalarValue<Output>(values.front());
  } else if constexpr (is_struct_output<Output>::value) {
    constexpr std::size_t n = struct_records_v<Output>;
    if (values.size() != n)
      throw std::runtime_error(
          "a shot logged " + std::to_string(values.size()) +
          " values, and its output takes " + std::to_string(n));
    using Members = typename output_members<Output>::type;
    if constexpr (std::is_aggregate_v<Output>)
      return constructStruct<Output, Members>(values,
                                              std::make_index_sequence<n>{});
    else
      return std::make_from_tuple<Output>(constructStruct<Members, Members>(
          values, std::make_index_sequence<n>{}));
  } else {
    Output output;
    output.reserve(values.size());
    for (const auto &value : values)
      output.push_back(scalarValue<typename Output::value_type>(value));
    return output;
  }
}

/// Launch \p kernel \p shots times on QPU \p qpu_id, under \p noise if it is
/// not null, and construct the output of each shot from the values it logs.
template <typename Output, typename Kernel, typename... Args>
std::vector<Output> collectRecords(std::size_t shots, std::size_t qpu_id,
                                   noise_model *noise, Kernel &&kernel,
                                   Args &&...args) {
  static_assert(is_supported_output<Output>::value,
                "an output is a scalar, a vector of scalars, or a struct of "
                "scalars");
  std::vector<Output> outputs;
  if (shots == 0)
    return outputs;
#ifdef CUDAQ_LIBRARY_MODE
  throw std::runtime_error("log_output has no output channel in library mode");
#else
  auto &platform = get_platform();
  if (qpu_id >= platform.num_qpus())
    throw std::invalid_argument(
        "Provided qpu_id is invalid (must be < platform.num_qpus()).");
  if (noise && platform.is_remote())
    throw std::runtime_error(
        "Noise model is not supported on remote platforms.");
  std::string kernelName{getKernelName(kernel)};
  auto launchAll = [&] {
    // The lambda runs once per shot, so the arguments are passed as lvalues: a
    // forwarded rvalue would be moved from by a by-value parameter in the first
    // shot, and the later shots would see it empty.
    return launchRun([&]() mutable { kernel(args...); }, platform, kernelName,
                     shots, qpu_id);
  };
  run_result log;
  if (noise) {
    platform.set_noise(noise, qpu_id);
    log = try_finally(launchAll, [&] { platform.reset_noise(qpu_id); });
  } else {
    log = launchAll();
  }
  constexpr auto shape =
      is_output_scalar_v<Output>
          ? OutputShape::Scalar
          : (is_struct_output<Output>::value ? OutputShape::Fixed
                                             : OutputShape::Vector);
  std::size_t records = 0;
  if constexpr (is_struct_output<Output>::value)
    records = struct_records_v<Output>;
  for (const auto &values : shotRecords(log, shape, records))
    outputs.push_back(constructOutput<Output>(values));
  return outputs;
#endif
}

/// Count the bit strings in \p records, in the order they were logged.
inline sample_result
countBitRecords(const std::vector<std::vector<bool>> &records) {
  CountsDictionary counts;
  ExecutionResult result;
  for (const auto &record : records) {
    std::string bits;
    bits.reserve(record.size());
    for (bool b : record)
      bits.push_back(b ? '1' : '0');
    ++counts[bits];
    result.sequentialData.push_back(std::move(bits));
  }
  result.counts = std::move(counts);
  return sample_result{std::move(result)};
}

/// Sample the entry-point kernel \p kernel as \p policy says. A `sample`
/// context has an output channel that discards what the kernel logs, so the
/// kernel is sampled as any kernel is: the simulator defers its measurements to
/// the end, runs it once, and samples the final state, whatever the number of
/// shots. The bits are the ones the kernel logs, in the order it logs them. A
/// kernel whose logged measurements cannot be deferred (a qubit used after its
/// measurement, a bit that is not a measurement) and a target that cannot
/// sample that way get the kernel run shot by shot, and its log counted.
template <typename Kernel, typename... Args>
sample_result sampleKernel(const policy::sample &policy, Kernel &&kernel,
                           Args &&...args) {
#ifndef CUDAQ_LIBRARY_MODE
  auto &platform = get_platform();
  // A remote target and an emulator of one run the kernel as `sample` always
  // has run one there: the target measures the qubits the kernel records, which
  // the compiler arranged to be the ones it logs, in the order it logs them. A
  // local simulator needs to support the deferral of the measurements.
  const bool reportsResults = policy.qpu_id < platform.num_qpus() &&
                              (platform.is_remote(policy.qpu_id) ||
                               platform.is_emulated(policy.qpu_id));
  if (policy.shots > 0 && policy.qpu_id < platform.num_qpus() &&
      (reportsResults || platform.supports_explicit_measurements()) &&
      !kernelHasConditionalFeedback(std::string{getKernelName(kernel)})) {
    std::string kernelName{getKernelName(kernel)};
    auto sampleOnce = [&] {
      // Lvalues: this may be followed by the per-shot launch below, which
      // needs the arguments intact (see `collectRecords`).
      return runSampling([&]() mutable { kernel(args...); }, platform,
                         kernelName, static_cast<int>(policy.shots),
                         /*explicitMeasurements=*/false, policy.qpu_id);
    };
    // A logged measurement that cannot be deferred: run each shot.
    auto attempt = [&]() -> std::optional<sample_result> {
      try {
        return sampleOnce();
      } catch (const OutputNotSampleable &) {
        return std::nullopt;
      }
    };
    std::optional<sample_result> counted;
    if (!policy.noise) {
      counted = attempt();
    } else {
      platform.set_noise(policy.noise, policy.qpu_id);
      counted =
          try_finally(attempt, [&] { platform.reset_noise(policy.qpu_id); });
    }
    if (counted)
      return std::move(*counted);
  }
#else
  // Library mode has no compiler and no log to read: the kernel runs on the
  // host, `log_output` prints, and the sample is what it always was there, the
  // results of the measurements the kernel makes.
  {
    auto &platform = get_platform();
    std::string kernelName{getKernelName(kernel)};
    auto sampleOnce = [&] {
      return runSampling([&]() mutable { kernel(args...); }, platform,
                         kernelName, static_cast<int>(policy.shots),
                         /*explicitMeasurements=*/false, policy.qpu_id);
    };
    if (!policy.noise)
      return sampleOnce();
    platform.set_noise(policy.noise, policy.qpu_id);
    return try_finally(sampleOnce,
                       [&] { platform.reset_noise(policy.qpu_id); });
  }
#endif
  return countBitRecords(collectRecords<std::vector<bool>>(
      policy.shots, policy.qpu_id, policy.noise, std::forward<Kernel>(kernel),
      std::forward<Args>(args)...));
}

} // namespace detail

/// Launch the entry-point kernel \p kernel with \p policy. The kernel's output
/// type must be the one the policy collects.
template <typename Output, typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, Output>
std::vector<Output> launch(const policy::run<Output> &policy, Kernel &&kernel,
                           Args &&...args) {
  return detail::collectRecords<Output>(
      policy.shots, policy.qpu_id, policy.noise, std::forward<Kernel>(kernel),
      std::forward<Args>(args)...);
}

template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
sample_result launch(const policy::sample &policy, Kernel &&kernel,
                     Args &&...args) {
  return detail::sampleKernel(policy, std::forward<Kernel>(kernel),
                              std::forward<Args>(args)...);
}

namespace detail {
/// Queue \p work on QPU \p qpu_id and return a future of what it returns. An
/// error in the work is raised when the future is read.
template <typename Result, typename Work>
std::future<Result> enqueueAsync(std::size_t qpu_id, Work &&work) {
  auto &platform = get_platform();
  if (qpu_id >= platform.num_qpus())
    throw std::invalid_argument(
        "Provided qpu_id is invalid (must be < platform.num_qpus()).");
  std::promise<Result> promise;
  auto future = promise.get_future();
  QuantumTask task = make_copyable_function(
      [p = std::move(promise), w = std::forward<Work>(work)]() mutable {
        try {
          p.set_value(w());
        } catch (...) {
          p.set_exception(std::current_exception());
        }
      });
  platform.enqueueAsyncTask(qpu_id, task);
  return future;
}

/// On a remote target, sample as `sample` always has asynchronously: submit the
/// job now and return an `async_sample_result` that can be persisted and read
/// again later. Otherwise return nothing.
template <typename Kernel, typename... Args>
std::optional<async_sample_result>
remoteSampleAsync(const policy::sample &policy, Kernel &kernel,
                  Args &...args) {
#ifndef CUDAQ_LIBRARY_MODE
  auto &platform = get_platform();
  if (policy.shots == 0 || policy.qpu_id >= platform.num_qpus() ||
      !platform.is_remote(policy.qpu_id))
    return std::nullopt;
  std::string kernelName{getKernelName(kernel)};
  if (kernelHasConditionalFeedback(kernelName))
    return std::nullopt;
  std::optional<noise_model> noise;
  if (policy.noise)
    noise = *policy.noise;
  auto wrapped = [&]() mutable { kernel(args...); };
  return runSamplingAsync(wrapped, platform, kernelName,
                          static_cast<int>(policy.shots),
                          /*explicitMeasurements=*/false, policy.qpu_id, noise);
#else
  return std::nullopt;
#endif
}

/// The result of a local sample that is read with `get()`.
inline async_sample_result asyncResult(std::future<sample_result> &&f) {
  return async_sample_result(detail::future(std::move(f)));
}
} // namespace detail

/// Launch the entry-point kernel \p kernel with \p policy on the QPU the policy
/// names, without waiting. The kernel and its arguments are copied into the
/// task, so they need not outlive the call. An error in the launch is raised
/// when the future is read.
template <typename Output, typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, Output>
std::future<std::vector<Output>> launch_async(const policy::run<Output> &policy,
                                              Kernel &&kernel, Args &&...args) {
  return detail::enqueueAsync<std::vector<Output>>(
      policy.qpu_id,
      [policy, k = std::decay_t<Kernel>(std::forward<Kernel>(kernel)),
       ... captured = std::forward<Args>(args)]() mutable {
        return detail::collectRecords<Output>(policy.shots, policy.qpu_id,
                                              policy.noise, k, captured...);
      });
}

/// Sample the entry-point kernel \p kernel on the QPU the policy names, without
/// waiting. The future gives the `sample_result`, as `launch` does; it is a
/// `std::future` as the future of `launch_async` for `run` is.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
std::future<sample_result> launch_async(const policy::sample &policy,
                                        Kernel &&kernel, Args &&...args) {
  return detail::enqueueAsync<sample_result>(
      policy.qpu_id,
      [policy, k = std::decay_t<Kernel>(std::forward<Kernel>(kernel)),
       ... captured = std::forward<Args>(args)]() mutable {
        return detail::sampleKernel(policy, k, captured...);
      });
}

namespace detail {
template <typename T>
inline constexpr bool always_false_v = false;
} // namespace detail

/// Run the entry-point kernel \p kernel \p shots times and return the output of
/// each shot. This is `launch` with `policy::run`, for a kernel that declares
/// the type of its output.
template <typename Kernel, typename... Args>
  requires EntryPointKernel<Kernel>
std::vector<typename std::remove_cvref_t<Kernel>::output_type>
run(std::size_t shots, Kernel &&kernel, Args &&...args) {
  using Output = typename std::remove_cvref_t<Kernel>::output_type;
  return launch(policy::run<Output>{shots}, std::forward<Kernel>(kernel),
                std::forward<Args>(args)...);
}

/// Run \p kernel \p shots times under the noise model \p noise.
template <typename Kernel, typename... Args>
  requires EntryPointKernel<Kernel>
std::vector<typename std::remove_cvref_t<Kernel>::output_type>
run(std::size_t shots, noise_model &noise, Kernel &&kernel, Args &&...args) {
  using Output = typename std::remove_cvref_t<Kernel>::output_type;
  return launch(policy::run<Output>{shots}.with_noise(noise),
                std::forward<Kernel>(kernel), std::forward<Args>(args)...);
}

/// Run \p kernel \p shots times on QPU \p qpu_id without waiting.
template <typename Kernel, typename... Args>
  requires EntryPointKernel<Kernel>
std::future<std::vector<typename std::remove_cvref_t<Kernel>::output_type>>
run_async(std::size_t qpu_id, std::size_t shots, Kernel &&kernel,
          Args &&...args) {
  using Output = typename std::remove_cvref_t<Kernel>::output_type;
  return launch_async(policy::run<Output>{shots}.on_qpu(qpu_id),
                      std::forward<Kernel>(kernel),
                      std::forward<Args>(args)...);
}

/// Run \p kernel \p shots times on QPU \p qpu_id under \p noise, without
/// waiting.
template <typename Kernel, typename... Args>
  requires EntryPointKernel<Kernel>
std::future<std::vector<typename std::remove_cvref_t<Kernel>::output_type>>
run_async(std::size_t qpu_id, std::size_t shots, noise_model &noise,
          Kernel &&kernel, Args &&...args) {
  using Output = typename std::remove_cvref_t<Kernel>::output_type;
  return launch_async(
      policy::run<Output>{shots}.on_qpu(qpu_id).with_noise(noise),
      std::forward<Kernel>(kernel), std::forward<Args>(args)...);
}

/// Sample the entry-point kernel \p kernel and count the bit strings it logs.
/// The kernel declares its output as bits and logs them itself, after it
/// measures, so there is no implicit register and nothing to say about the
/// order of the measurements: the order of the bits is the order of the
/// `log_output` calls. This is `launch` with `policy::sample`.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
sample_result sample(Kernel &&kernel, Args &&...args) {
  return launch(policy::sample{}, std::forward<Kernel>(kernel),
                std::forward<Args>(args)...);
}

/// Sample \p kernel \p shots times.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
sample_result sample(std::size_t shots, Kernel &&kernel, Args &&...args) {
  return launch(policy::sample{shots}, std::forward<Kernel>(kernel),
                std::forward<Args>(args)...);
}

/// Sample \p kernel on QPU \p policy.qpu_id without waiting. The result is an
/// `async_sample_result`, as it is for a kernel that declares no output: read
/// it with `get()`, and, for a remote target, persist it to read it later.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
async_sample_result sampleAsync(const policy::sample &policy, Kernel &&kernel,
                                Args &&...args) {
  if (auto remote = detail::remoteSampleAsync(policy, kernel, args...))
    return std::move(*remote);
  return detail::asyncResult(launch_async(policy, std::forward<Kernel>(kernel),
                                          std::forward<Args>(args)...));
}

/// Sample \p kernel on the first QPU without waiting.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
async_sample_result sample_async(Kernel &&kernel, Args &&...args) {
  return sampleAsync(policy::sample{}, std::forward<Kernel>(kernel),
                     std::forward<Args>(args)...);
}

/// Sample \p kernel over a set of N argument packs: the vectors of \p params
/// have the same length, and element `i` of each is the arguments of sample
/// `i`. The sets are spread over the QPUs, and the results are returned in
/// order.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
std::vector<sample_result> sample(std::size_t shots, Kernel &&kernel,
                                  ArgumentSet<Args...> &&params) {
  auto &platform = get_platform();
  detail::BroadcastFunctorType<sample_result, Args...> functor =
      [&](std::size_t qpuId, std::size_t, std::size_t,
          Args &...arguments) -> sample_result {
    return launch(policy::sample{shots}.on_qpu(qpuId), kernel, arguments...);
  };
  return detail::broadcastFunctionOverArguments<sample_result, Args...>(
      platform.num_qpus(), platform, functor, params);
}

template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
std::vector<sample_result> sample(Kernel &&kernel,
                                  ArgumentSet<Args...> &&params) {
  return sample(static_cast<std::size_t>(DEFAULT_NUM_SHOTS),
                std::forward<Kernel>(kernel), std::move(params));
}

/// The noise model of \p options applies to each sample of the broadcast.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
std::vector<sample_result> sample(const sample_options &options,
                                  Kernel &&kernel,
                                  ArgumentSet<Args...> &&params) {
  if (options.explicit_measurements)
    throw std::invalid_argument(
        "explicit_measurements does not apply to a kernel that declares its "
        "output: the bits it logs are the sample, in the order it logs them");
  auto &platform = get_platform();
  noise_model noise = options.noise;
  detail::BroadcastFunctorType<sample_result, Args...> functor =
      [&](std::size_t qpuId, std::size_t, std::size_t,
          Args &...arguments) -> sample_result {
    policy::sample policy{options.shots};
    policy.on_qpu(qpuId);
    if (!noise.empty())
      policy.with_noise(noise);
    return launch(policy, kernel, arguments...);
  };
  return detail::broadcastFunctionOverArguments<sample_result, Args...>(
      platform.num_qpus(), platform, functor, params);
}

/// Sample \p kernel on QPU \p qpu_id without waiting.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
async_sample_result sample_async(std::size_t qpu_id, Kernel &&kernel,
                                 Args &&...args) {
  return sampleAsync(policy::sample{}.on_qpu(qpu_id),
                     std::forward<Kernel>(kernel), std::forward<Args>(args)...);
}

/// Sample \p kernel \p shots times on QPU \p qpu_id without waiting.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
async_sample_result sample_async(std::size_t shots, std::size_t qpu_id,
                                 Kernel &&kernel, Args &&...args) {
  return sampleAsync(policy::sample{shots}.on_qpu(qpu_id),
                     std::forward<Kernel>(kernel), std::forward<Args>(args)...);
}

/// Sample \p kernel as \p options say, on QPU \p qpu_id, without waiting. The
/// noise model is copied into the task.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
async_sample_result sample_async(const sample_options &options,
                                 std::size_t qpu_id, Kernel &&kernel,
                                 Args &&...args) {
  if (options.explicit_measurements)
    throw std::invalid_argument(
        "explicit_measurements does not apply to a kernel that declares its "
        "output: the bits it logs are the sample, in the order it logs them");
  if (!options.noise.empty() && get_platform().is_remote())
    throw std::runtime_error(
        "Noise model is not supported on remote platforms.");
  auto noise = std::make_shared<noise_model>(options.noise);
  policy::sample policy{options.shots};
  policy.on_qpu(qpu_id);
  if (!noise->empty())
    policy.with_noise(*noise);
  if (auto remote = detail::remoteSampleAsync(policy, kernel, args...))
    return std::move(*remote);
  // The task holds the noise model, and the policy points to it.
  return detail::asyncResult(detail::enqueueAsync<sample_result>(
      qpu_id,
      [policy, noise, k = std::decay_t<Kernel>(std::forward<Kernel>(kernel)),
       ... captured = std::forward<Args>(args)]() mutable {
        return detail::sampleKernel(policy, k, captured...);
      }));
}

/// Sample \p kernel as \p options say. `explicit_measurements` has no meaning
/// for a kernel that logs its own bits, and asking for it is an error.
template <typename Kernel, typename... Args>
  requires EntryPointFor<Kernel, std::vector<bool>>
sample_result sample(const sample_options &options, Kernel &&kernel,
                     Args &&...args) {
  if (options.explicit_measurements)
    throw std::invalid_argument(
        "explicit_measurements does not apply to a kernel that declares its "
        "output: the bits it logs are the sample, in the order it logs them");
  noise_model noise = options.noise;
  policy::sample policy{options.shots};
  if (!noise.empty())
    policy.with_noise(noise);
  return launch(policy, std::forward<Kernel>(kernel),
                std::forward<Args>(args)...);
}

/// A kernel that is run declares the type of its output. The return value of a
/// kernel is its own, and is never what a run collects.
#define CUDAQ_RUN_NEEDS_OUTPUT_TYPE                                            \
  "a kernel that is run declares the type of its output: derive it from "      \
  "cudaq::EntryPoint<Output> (or wrap a function or lambda with "              \
  "cudaq::make_entry_point<Output>) and log the output with log_output; its "  \
  "return value is not the output"

template <typename Kernel, typename... Args>
  requires(!EntryPointKernel<Kernel>)
void run(std::size_t, Kernel &&, Args &&...) {
  static_assert(detail::always_false_v<Kernel>, CUDAQ_RUN_NEEDS_OUTPUT_TYPE);
}

template <typename Kernel, typename... Args>
  requires(!EntryPointKernel<Kernel>)
void run_async(std::size_t, std::size_t, Kernel &&, Args &&...) {
  static_assert(detail::always_false_v<Kernel>, CUDAQ_RUN_NEEDS_OUTPUT_TYPE);
}

} // namespace cudaq
