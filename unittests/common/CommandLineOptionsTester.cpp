/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// This file is compiled with the defines that `nvq++` generates:
//   NVQPP_COMMAND_LINE_OPTIONS=3,1,1,2
//   NVQPP_COMMAND_LINE_STRINGS=104,105,0,111,107,0
// that is, no inlining and -O2, and the strings "hi" and "ok".

#include "common/CommandLineOptions.h"
#include "cudaq/host_config.h"
#include <gtest/gtest.h>

// The static initializer from host_config.h ran before main().
TEST(CommandLineOptions, programRecordsWhatNvqppDefined) {
  EXPECT_TRUE(cudaq::isInliningDisabled());
  EXPECT_EQ(cudaq::getCommandLineOption(cudaq::CommandLineOption::NoInlining),
            std::optional<int>(1));
  EXPECT_EQ(cudaq::getCommandLineOption(cudaq::CommandLineOption::OptLevel),
            std::optional<int>(2));
  // Not given, so not in the table.
  EXPECT_EQ(
      cudaq::getCommandLineOption(cudaq::CommandLineOption::QuantumOptLevel),
      std::nullopt);
}

TEST(CommandLineOptions, stringBlockIsAvailable) {
  EXPECT_EQ(cudaq::getCommandLineOptionString(0), "hi");
  EXPECT_EQ(cudaq::getCommandLineOptionString(3), "ok");
  // An offset into the middle of a string reads the rest of it.
  EXPECT_EQ(cudaq::getCommandLineOptionString(4), "k");
  // Outside the block.
  EXPECT_TRUE(cudaq::getCommandLineOptionString(6).empty());
  EXPECT_TRUE(cudaq::getCommandLineOptionString(-1).empty());
}

TEST(CommandLineOptions, valueMeansWhatTheCodeSays) {
  // A boolean, an integer and an offset into the string block.
  static constexpr int table[] = {3, 0, 1, 5, 2, 4};
  static constexpr char strings[] = {'a', 0, 'b', 'c', 0};
  cudaq::registerCommandLineOptions(table, 3, strings, sizeof(strings));
  EXPECT_FALSE(cudaq::isInliningDisabled());
  EXPECT_EQ(cudaq::getCommandLineOption(cudaq::CommandLineOption::OptLevel),
            std::optional<int>(5));
  auto offset =
      cudaq::getCommandLineOption(cudaq::CommandLineOption::QuantumOptLevel);
  ASSERT_TRUE(offset.has_value());
  // Here the (made up) value 4 is past the end of the 5 byte block's strings.
  EXPECT_EQ(cudaq::getCommandLineOptionString(2), "bc");
  EXPECT_TRUE(cudaq::getCommandLineOptionString(*offset + 1).empty());
}

TEST(CommandLineOptions, noTableMeansNothingIsSet) {
  cudaq::registerCommandLineOptions(nullptr, 0, nullptr, 0);
  EXPECT_FALSE(cudaq::isInliningDisabled());
  EXPECT_EQ(cudaq::getCommandLineOption(cudaq::CommandLineOption::OptLevel),
            std::nullopt);
  EXPECT_TRUE(cudaq::getCommandLineOptionString(0).empty());
  // No -O means no level, so the code that optimizes keeps its own default.
  EXPECT_FALSE(cudaq::getLLVMOptimizationLevels().has_value());
  EXPECT_FALSE(cudaq::getCodeGenOptLevel().has_value());
}

TEST(CommandLineOptions, aSetOptionWinsOverTheRecordedTable) {
  static constexpr int table[] = {3, 1, 1, 2};
  cudaq::registerCommandLineOptions(table, 2, nullptr, 0);
  EXPECT_TRUE(cudaq::isInliningDisabled());
  // A program with no record, such as a Python program, sets the option.
  cudaq::setCommandLineOption(cudaq::CommandLineOption::NoInlining, 0);
  EXPECT_FALSE(cudaq::isInliningDisabled());
  cudaq::setCommandLineOption(cudaq::CommandLineOption::NoInlining, 1);
  EXPECT_TRUE(cudaq::isInliningDisabled());
  // The options that were not set keep their recorded values.
  EXPECT_EQ(cudaq::getCommandLineOption(cudaq::CommandLineOption::OptLevel),
            std::optional<int>(2));
  // Setting an option that the table lacks adds it.
  cudaq::setCommandLineOption(cudaq::CommandLineOption::QuantumOptLevel, 3);
  EXPECT_EQ(
      cudaq::getCommandLineOption(cudaq::CommandLineOption::QuantumOptLevel),
      std::optional<int>(3));
  cudaq::setCommandLineOption(cudaq::CommandLineOption::NoInlining, 0);
}

// This test sets the optimization level, which the other tests do not, and
// there is no way to unset an option. Keep it last.
TEST(CommandLineOptions, optimizationLevelsFollowTheOptLevelOption) {
  struct Case {
    int option;
    unsigned optLevel, sizeLevel, codeGenLevel;
  };
  // -O0 to -O3 map to themselves. -Os and -Oz (4 and 5) are level 2 with a
  // size level, and code generation, which has no size levels, uses level 2.
  const Case cases[] = {{0, 0, 0, 0}, {1, 1, 0, 1}, {2, 2, 0, 2},
                        {3, 3, 0, 3}, {4, 2, 1, 2}, {5, 2, 2, 2}};
  for (const auto &c : cases) {
    cudaq::setCommandLineOption(cudaq::CommandLineOption::OptLevel, c.option);
    auto levels = cudaq::getLLVMOptimizationLevels();
    ASSERT_TRUE(levels.has_value()) << "option " << c.option;
    EXPECT_EQ(levels->optLevel, c.optLevel) << "option " << c.option;
    EXPECT_EQ(levels->sizeLevel, c.sizeLevel) << "option " << c.option;
    EXPECT_EQ(cudaq::getCodeGenOptLevel(),
              std::optional<unsigned>(c.codeGenLevel))
        << "option " << c.option;
  }
  // A value that is not a level means no level.
  cudaq::setCommandLineOption(cudaq::CommandLineOption::OptLevel, 9);
  EXPECT_FALSE(cudaq::getLLVMOptimizationLevels().has_value());
  EXPECT_FALSE(cudaq::getCodeGenOptLevel().has_value());
}
