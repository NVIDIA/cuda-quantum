/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "common/CommandLineOptions.h"
#include <cstring>
#include <mutex>
#include <vector>

namespace {
struct Registered {
  const int *table = nullptr;
  std::size_t numEntries = 0;
  const char *strings = nullptr;
  std::size_t stringsSize = 0;
};
Registered registered;
// Options set while the program runs. They win over the recorded table.
std::mutex overridesMutex;
std::vector<std::pair<int, int>> overrides;
} // namespace

void cudaq::setCommandLineOption(CommandLineOption option, int value) {
  const int code = static_cast<int>(option);
  std::lock_guard<std::mutex> lock(overridesMutex);
  for (auto &entry : overrides)
    if (entry.first == code) {
      entry.second = value;
      return;
    }
  overrides.emplace_back(code, value);
}

void cudaq::registerCommandLineOptions(const int *table, std::size_t numEntries,
                                       const char *strings,
                                       std::size_t stringsSize) {
  registered = {table, numEntries, strings, stringsSize};
}

std::optional<int> cudaq::getCommandLineOption(CommandLineOption option) {
  const int code = static_cast<int>(option);
  {
    std::lock_guard<std::mutex> lock(overridesMutex);
    for (const auto &entry : overrides)
      if (entry.first == code)
        return entry.second;
  }
  for (std::size_t i = 0; i < registered.numEntries; ++i)
    if (registered.table[2 * i] == code)
      return registered.table[2 * i + 1];
  return std::nullopt;
}

std::string_view cudaq::getCommandLineOptionString(int offset) {
  if (offset < 0 || static_cast<std::size_t>(offset) >= registered.stringsSize)
    return {};
  // Never read past the block, even if the last string is not terminated.
  const char *begin = registered.strings + offset;
  const std::size_t room = registered.stringsSize - offset;
  return std::string_view(begin, strnlen(begin, room));
}

bool cudaq::isInliningDisabled() {
  auto value = getCommandLineOption(CommandLineOption::NoInlining);
  return value && *value != 0;
}

std::optional<cudaq::LLVMOptimizationLevels>
cudaq::getLLVMOptimizationLevels() {
  auto level = getCommandLineOption(CommandLineOption::OptLevel);
  if (!level)
    return std::nullopt;
  switch (*level) {
  case 0:
  case 1:
  case 2:
  case 3:
    return LLVMOptimizationLevels{static_cast<unsigned>(*level), 0};
  case 4: // -Os
    return LLVMOptimizationLevels{2, 1};
  case 5: // -Oz
    return LLVMOptimizationLevels{2, 2};
  }
  return std::nullopt;
}

std::optional<unsigned> cudaq::getCodeGenOptLevel() {
  auto levels = getLLVMOptimizationLevels();
  if (!levels)
    return std::nullopt;
  return levels->optLevel;
}
