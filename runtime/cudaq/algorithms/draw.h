/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "common/ExecutionContext.h"
#include "common/Trace.h"
#include "cudaq/algorithms/launch.h"
#include "cudaq/algorithms/tracer/policy.h"
#include "cudaq/platform.h"
#include <concepts>
#include <iostream>

namespace cudaq {

namespace detail {

std::string draw(const Trace &trace);

std::string getLaTeXString(const Trace &trace);

} // namespace detail

namespace contrib {

/// @brief execute the kernel functor (with optional arguments) and return the
/// trace of the execution path.
template <typename KernelFunctor, typename... Args>
cudaq::Trace traceFromKernel(KernelFunctor &&kernel, quantum_platform &platform,
                             Args &&...args) {
  // This is not supported on hardware backends, but we don't want callers to
  // crash on unhandled exceptions.
  if (!platform.is_simulator()) {
    std::cerr << "Warning: `draw` can only be used with a simulator platform. "
              << "Returning an empty trace." << std::endl;
    return Trace();
  }

  // Passing the noise makes no difference to the output of draw (apply_noise is
  // never printed anyway), but suppresses an otherwise misleading warning.
  tracer_policy policy;
  policy.noiseModel = platform.get_noise(/*qpu_id=*/0);

  return detail::launch(std::move(policy), /*qpu_id=*/0, platform,
                        std::forward<KernelFunctor>(kernel),
                        std::forward<Args>(args)...)
      .trace;
}

/// @brief Execute the given kernel functor and extract the
/// state representation.
template <typename KernelFunctor>
std::string extractTrace(KernelFunctor &&kernel) {
  return detail::draw(traceFromKernel(kernel, get_platform()));
}

/// @brief Execute the given kernel functor and extract the
/// state representation as LaTeX.
template <typename KernelFunctor>
std::string extractTraceLatex(KernelFunctor &&kernel) {
  return detail::getLaTeXString(traceFromKernel(kernel, get_platform()));
}

// clang-format off
///
/// @brief Returns a drawing of the execution path, i.e., the trace, of the
/// kernel. The drawing is a UTF-8 encoded string.
///
/// \param kernel The quantum callable with non-trivial function signature.
/// \param args The arguments required for evaluation of the quantum kernel.
/// \returns The UTF-8 encoded string of the circuit, without measurement operations.
///
/// Usage:
/// \code{.cpp}
/// #include <cudaq.h>
/// #include <cudaq/algorithms/draw.h>
/// #include <iostream>
///
/// auto bell_pair = []() __qpu__ {
///     cudaq::qvector q(2);
///     h(q[0]);
///     x<cudaq::ctrl>(q[0], q[1]);
///     mz(q);
/// };
/// ...
/// std::cout << cudaq::contrib::draw(bell_pair);
/// /* Output:
///      ╭───╮
/// q0 : ┤ h ├──●──
///      ╰───╯╭─┴─╮
/// q1 : ─────┤ x ├
///           ╰───╯
/// */
///
/// auto kernel = [](float angle) __qpu__ {
///   cudaq::qvector q(1);
///   h(q[0]);
///   ry(angle, q[0]);
/// };
/// ...
/// std::cout << cudaq::contrib::draw(kernel, 0.59);
/// /* Output:
///      ╭───╮╭──────────╮
/// q0 : ┤ h ├┤ ry(0.59) ├
///      ╰───╯╰──────────╯
/// */
/// \endcode
///
/// @note This function is only available when using simulator backends.
// clang-format on

template <typename QuantumKernel, typename... Args>
  requires std::invocable<QuantumKernel &, Args...>
std::string draw(QuantumKernel &&kernel, Args &&...args) {
  return detail::draw(contrib::traceFromKernel(kernel, get_platform(),
                                               std::forward<Args>(args)...));
}

template <typename QuantumKernel, typename... Args>
  requires std::invocable<QuantumKernel &, Args...>
std::string draw(std::string format, QuantumKernel &&kernel, Args &&...args) {
  if (format == "ascii") {
    return draw(kernel, std::forward<Args>(args)...);
  } else if (format == "latex") {
    return detail::getLaTeXString(contrib::traceFromKernel(
        kernel, get_platform(), std::forward<Args>(args)...));
  } else {
    throw std::runtime_error(
        "Invalid format. Supported formats are 'ascii' and 'latex'.");
  }
}

/// @brief Outputs the drawing of a circuit to an output stream.
template <typename QuantumKernel, typename... Args>
void draw(std::ostream &os, QuantumKernel &&kernel, Args &&...args) {
  auto drawing = draw(kernel, std::forward<Args>(args)...);
  os << drawing;
}

} // namespace contrib

namespace detail {
/// @brief execute the kernel functor (with optional arguments) and return the
/// trace of the execution path.
template <typename KernelFunctor, typename... Args>
[[deprecated("cudaq::detail::traceFromKernel is deprecated - please use "
             "cudaq::contrib::traceFromKernel instead.")]] cudaq::Trace
traceFromKernel(KernelFunctor &&kernel, Args &&...args) {
  return contrib::traceFromKernel(kernel, get_platform(),
                                  std::forward<Args>(args)...);
}

/// @brief Execute the given kernel functor and extract the
/// state representation.
template <typename KernelFunctor>
[[deprecated("cudaq::detail::extractTrace is deprecated - please use "
             "cudaq::contrib::extractTrace instead.")]] std::string
extractTrace(KernelFunctor &&kernel) {
  return detail::draw(traceFromKernel(kernel, get_platform()));
}

/// @brief Execute the given kernel functor and extract the
/// state representation as LaTeX.
template <typename KernelFunctor>
[[deprecated("cudaq::detail::extractTraceLatex is deprecated - please use "
             "cudaq::contrib::extractTraceLatex instead.")]] std::string
extractTraceLatex(KernelFunctor &&kernel) {
  return detail::getLaTeXString(traceFromKernel(kernel, get_platform()));
}

} // namespace detail

template <typename QuantumKernel, typename... Args>
  requires std::invocable<QuantumKernel &, Args...>
[[deprecated("cudaq::draw is deprecated - please use "
             "cudaq::contrib::draw instead.")]] std::string
draw(QuantumKernel &&kernel, Args &&...args) {
  return detail::draw(contrib::traceFromKernel(kernel, get_platform(),
                                               std::forward<Args>(args)...));
}

template <typename QuantumKernel, typename... Args>
  requires std::invocable<QuantumKernel &, Args...>
[[deprecated("cudaq::draw is deprecated - please use "
             "cudaq::contrib::draw instead.")]] std::string
draw(std::string format, QuantumKernel &&kernel, Args &&...args) {
  return contrib::draw(format, kernel, std::forward<Args>(args)...);
}

/// @brief Outputs the drawing of a circuit to an output stream.
template <typename QuantumKernel, typename... Args>
[[deprecated("cudaq::draw is deprecated - please use "
             "cudaq::contrib::draw instead.")]] void
draw(std::ostream &os, QuantumKernel &&kernel, Args &&...args) {
  contrib::draw(os, kernel, std::forward<Args>(args)...);
}

} // namespace cudaq
