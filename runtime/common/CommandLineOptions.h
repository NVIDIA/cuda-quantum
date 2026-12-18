/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

namespace cudaq {

/// The compiler options that `nvq++` records in the executable, so that the
/// runtime (for instance the JIT compiler) can honor them.
///
/// `nvq++` writes these codes as numbers, in the table that it defines through
/// `NVQPP_COMMAND_LINE_OPTIONS`. The numbers are therefore part of the
/// interface with `nvq++`: never renumber a code. Add new codes at the end.
///
/// The table holds (code, value) pairs. What the value means depends on the
/// code: an integer, a boolean (0 or 1) or an offset into the string block.
enum class CommandLineOption : int {
  /// Value: the classical optimization level, `-O<n>`. 0-3, 4 for `-Os` and 5
  /// for `-Oz`.
  OptLevel = 1,
  /// Value: the quantum optimization level, `-fquantum-opt-level=<n>`.
  QuantumOptLevel = 2,
  /// Value: 1 if `-fno-inlining` was given, else 0.
  NoInlining = 3,
};

/// Record the table that the program was compiled with. The pointers must stay
/// valid for the life of the process; the table is a program constant.
/// \p table holds \p numEntries pairs. \p strings holds \p stringsSize bytes of
/// zero terminated strings.
void registerCommandLineOptions(const int *table, std::size_t numEntries,
                                const char *strings, std::size_t stringsSize);

/// Set \p option to \p value, replacing what the program was compiled with.
/// A program that `nvq++` built records its options at startup. A Python
/// program has no such record, so it sets them here, before it compiles.
/// Compilation reads the options when it builds its pass pipeline, so this
/// does not change a kernel that has already been compiled.
void setCommandLineOption(CommandLineOption option, int value);

/// The value for \p option, if the program was compiled with it or has set it.
std::optional<int> getCommandLineOption(CommandLineOption option);

/// The string at \p offset in the string block, for an option whose value is
/// an offset. Empty if \p offset is not inside the block.
std::string_view getCommandLineOptionString(int offset);

/// True if the program was compiled without inlining calls between kernels.
bool isInliningDisabled();

/// The LLVM optimization levels that `-O` asks for.
struct LLVMOptimizationLevels {
  /// The optimization level, 0-3.
  unsigned optLevel;
  /// The size level, 0 for none, 1 for `-Os` and 2 for `-Oz`. The size levels
  /// go with an optimization level of 2.
  unsigned sizeLevel;
};

/// The LLVM IR optimization levels for the `-O` that the program was compiled
/// with, or that it has set. Empty if there is none, in which case the caller
/// keeps its own default.
std::optional<LLVMOptimizationLevels> getLLVMOptimizationLevels();

/// The level for the final code generation (machine code) for the `-O` that
/// the program was compiled with, or that it has set, as 0-3. `-Os` and `-Oz`
/// give 2, as code generation has no size levels. Empty if there is none, in
/// which case the caller keeps its own default.
std::optional<unsigned> getCodeGenOptLevel();

} // namespace cudaq
