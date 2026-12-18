/****************************************************************-*- C++ -*-****
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <complex>
#include <tuple>

#define CUDAQ_APPLE_CLANG (defined(__apple_build_version__))

namespace cudaq {

/// @brief Define an enumeration of possible simulation
/// floating point precision types.
enum class simulation_precision { fp32, fp64 };

#if defined(CUDAQ_SIMULATION_SCALAR_FP64) &&                                   \
    defined(CUDAQ_SIMULATION_SCALAR_FP32)
#error "Simulation precision cannot be both double and float"
#elif defined(CUDAQ_SIMULATION_SCALAR_FP32)
using real = float;
#elif defined(CUDAQ_SIMULATION_SCALAR_FP64)
using real = double;
#else
// If neither precision is specified, assume double.
using real = double;
#endif

using complex = std::complex<real>;

namespace detail {
// Test std::tuple layout. The bridge reads `TupleIsReverse` to lay out tuple
// kernel arguments, so it lives here where every kernel translation unit sees
// it.
constexpr bool isTupleRecursivelyDefined() {
  std::tuple<double, int, char> t;
  return static_cast<void *>(&std::get<double>(t)) != static_cast<void *>(&t);
}
[[maybe_unused]] static bool TupleIsReverse = isTupleRecursivelyDefined();

/// Reject unprocessed YAML target configurations at runtime.
class YamlTargetConfigDisabler {
public:
  YamlTargetConfigDisabler();
};

#ifdef CUDAQ_DISABLE_YAML_TARGET_CONFIG
inline YamlTargetConfigDisabler yamlTargetConfigDisabler;
#endif

/// @brief Static initializer that wires up the runtime target backend on
/// program startup. `nvq++` defines `NVQPP_TARGET_BACKEND_CONFIG` for
/// `gen-target-backend: true` targets so that including any public CUDA-Q
/// header instantiates the inline global below, which calls
/// `quantum_platform::setTargetBackend(...)` from a static constructor.
///
/// The class is a forward declaration so this block has no JIT-compiler
/// dependency; the constructor body lives in `cudaq.cpp`.
class TargetSetter {
public:
  TargetSetter(const char *backend);
};

#ifdef NVQPP_TARGET_BACKEND_CONFIG
inline TargetSetter targetSetter(NVQPP_TARGET_BACKEND_CONFIG);
#endif

/// @brief Hands the options that `nvq++` was given to the runtime at program
/// startup. See `common/CommandLineOptions.h` for the codes.
class CommandLineOptionsSetter {
public:
  CommandLineOptionsSetter(const int *table, unsigned long numEntries,
                           const char *strings, unsigned long stringsSize);
};

#ifdef NVQPP_COMMAND_LINE_OPTIONS
/// The (code, value) pairs, flattened. Read only data.
inline constexpr int commandLineOptionTable[] = {NVQPP_COMMAND_LINE_OPTIONS};
/// The strings that values may refer to, each ended by a zero. One zero if
/// there are none, because an array cannot be empty.
#ifdef NVQPP_COMMAND_LINE_STRINGS
inline constexpr char commandLineOptionStrings[] = {NVQPP_COMMAND_LINE_STRINGS};
#else
inline constexpr char commandLineOptionStrings[] = {0};
#endif
inline CommandLineOptionsSetter commandLineOptionsSetter(
    commandLineOptionTable, sizeof(commandLineOptionTable) / (2 * sizeof(int)),
    commandLineOptionStrings, sizeof(commandLineOptionStrings));
#endif
} // namespace detail

} // namespace cudaq
