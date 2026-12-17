/*******************************************************************************
 * Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                  *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "common/RecordLogParser.h"
#include "cudaq/qis/qubit_qis.h"
#include <array>
#include <cmath>
#include <limits>

//===----------------------------------------------------------------------===//
// Scalar output
//===----------------------------------------------------------------------===//

CUDAQ_TEST(ParserTester, checkSingleBoolean) {
  {
    const std::string log = "OUTPUT\tBOOL\ttrue\ti1\n";
    cudaq::RecordLogParser parser;
    parser.parse(log);
    auto *origBuffer = parser.getBufferPtr();
    bool value;
    std::memcpy(&value, origBuffer, sizeof(bool));
    EXPECT_EQ(true, value);
    origBuffer = nullptr;
  }
  { // no label
    const std::string log = "OUTPUT\tBOOL\tfalse\n";
    cudaq::RecordLogParser parser;
    parser.parse(log);
    auto *origBuffer = parser.getBufferPtr();
    bool value;
    std::memcpy(&value, origBuffer, sizeof(bool));
    EXPECT_EQ(false, value);
    origBuffer = nullptr;
  }
}

CUDAQ_TEST(ParserTester, checkMoreBoolean) {
  const std::string log = "OUTPUT\tBOOL\t1\ti1\n"
                          "OUTPUT\tBOOL\t0\ti1\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  EXPECT_EQ(2, bufferSize / sizeof(char));
  EXPECT_EQ(2, parser.getResultCount());
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  EXPECT_EQ(true, buffer[0]);
  EXPECT_EQ(false, buffer[1]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkOwningResultVectors) {
  const auto parseResults = [](const std::string &log) {
    cudaq::RecordLogParser parser;
    return parser.parseResults(log);
  };

  EXPECT_TRUE(parseResults("").empty());
  {
    const std::string log = "START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
                            "OUTPUT\tRESULT\t1\tr00000\nEND\t0\n";
    const auto results = parseResults(log);
    ASSERT_EQ(1, results.size());
    EXPECT_EQ(std::vector<bool>({true}), results[0]);
  }
  {
    const std::string log =
        "START\nOUTPUT\tARRAY\t3\tarray<i1 x 3>\nOUTPUT\tRESULT\t1\tr00000\n"
        "OUTPUT\tRESULT\t0\tr00001\nOUTPUT\tRESULT\t1\tr00002\nEND\t0\n"
        "START\nOUTPUT\tARRAY\t3\tarray<i1 x 3>\nOUTPUT\tRESULT\t0\tr00000\n"
        "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t0\tr00002\nEND\t0\n";
    const auto results = parseResults(log);
    ASSERT_EQ(2, results.size());
    EXPECT_EQ(std::vector<bool>({true, false, true}), results[0]);
    EXPECT_EQ(std::vector<bool>({false, true, false}), results[1]);
  }
  {
    const std::string log =
        "HEADER\tschema_id\tlabeled\n"
        "START\nOUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
        "OUTPUT\tRESULT\t1\t[0]\nOUTPUT\tRESULT\t0\t[1]\nEND\t0\n"
        "START\nOUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
        "OUTPUT\tRESULT\t0\t[0]\nOUTPUT\tRESULT\t1\t[1]\nEND\t0\n";
    const auto results = parseResults(log);
    ASSERT_EQ(2, results.size());
    EXPECT_EQ(std::vector<bool>({true, false}), results[0]);
    EXPECT_EQ(std::vector<bool>({false, true}), results[1]);
  }

  // A shot with an empty array still gets its row.
  EXPECT_EQ((std::vector<std::vector<bool>>{{}, {true}}),
            parseResults("START\nOUTPUT\tARRAY\t0\tarray<i1 x 0>\nEND\t0\n"
                         "START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
                         "OUTPUT\tRESULT\t1\tr00000\nEND\t0\n"));

  // A shot cannot carry more results than its array declares.
  EXPECT_ANY_THROW(parseResults("START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
                                "OUTPUT\tRESULT\t1\tr00000\n"
                                "OUTPUT\tRESULT\t0\tr00000\nEND\t0\n"));
}

CUDAQ_TEST(ParserTester, checkParseAfterParsingResults) {
  const std::string log = "START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
                          "OUTPUT\tRESULT\t1\tr00000\nEND\t0\n";
  cudaq::RecordLogParser parser;
  parser.parseResults(log);
  parser.parse(log);
  EXPECT_EQ(sizeof(std::vector<bool>), parser.getBufferSize());
}

CUDAQ_TEST(ParserTester, checkIntegers) {
  {
    const std::string log = "OUTPUT\tINT\t0\ti32\n"
                            "OUTPUT\tINT\t1\ti32\n"
                            "OUTPUT\tINT\t2\ti32\n";
    cudaq::RecordLogParser parser;
    parser.parse(log);
    auto *origBuffer = parser.getBufferPtr();
    std::size_t bufferSize = parser.getBufferSize();
    EXPECT_EQ(3, bufferSize / sizeof(int));
    int *buffer = static_cast<int *>(malloc(bufferSize));
    std::memcpy(buffer, origBuffer, bufferSize);
    for (int i = 0; i < 3; ++i)
      EXPECT_EQ(i, buffer[i]);
    free(buffer);
    buffer = nullptr;
    origBuffer = nullptr;
  }
  { // no label
    const std::string log = "OUTPUT\tINT\t2147483647\n";
    cudaq::RecordLogParser parser;
    parser.parse(log);
    auto *origBuffer = parser.getBufferPtr();
    std::int32_t value;
    std::memcpy(&value, origBuffer, sizeof(std::int32_t));
    EXPECT_EQ(2147483647, value);
    origBuffer = nullptr;
  }
  {
    const std::string log = "OUTPUT\tINT\t127\ti8\n";
    cudaq::RecordLogParser parser;
    parser.parse(log);
    auto *origBuffer = parser.getBufferPtr();
    std::int8_t value;
    std::memcpy(&value, origBuffer, sizeof(std::int8_t));
    EXPECT_EQ(127, value);
    origBuffer = nullptr;
  }
}

CUDAQ_TEST(ParserTester, checkDoubles) {
  const std::string log = "START\n"
                          "OUTPUT\tDOUBLE\t3.14\tf64\n"
                          "OUTPUT\tDOUBLE\t2.717\tf64\n"
                          "END\t0";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  EXPECT_EQ(2, bufferSize / sizeof(double));
  double *buffer = static_cast<double *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  EXPECT_EQ(3.14, buffer[0]);
  EXPECT_EQ(2.717, buffer[1]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkFloatingPointValueParsing) {
  const std::string log = "OUTPUT\tDOUBLE\t1e+3\tf64\n"
                          "OUTPUT\tDOUBLE\t2.5e-2\tf64\n"
                          "OUTPUT\tDOUBLE\t-3.5\tf64\n"
                          "OUTPUT\tDOUBLE\tINF\tf64\n"
                          "OUTPUT\tDOUBLE\t-INFINITY\tf64\n"
                          "OUTPUT\tDOUBLE\t+NAN\tf64\n"
                          "OUTPUT\tDOUBLE\tinf\tf64\n"
                          "OUTPUT\tDOUBLE\t-InFiNiTy\tf64\n"
                          "OUTPUT\tDOUBLE\tnan\tf64\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  ASSERT_EQ(parser.getBufferSize(), 9 * sizeof(double));
  std::array<double, 9> values{};
  std::memcpy(values.data(), parser.getBufferPtr(), sizeof(values));
  EXPECT_DOUBLE_EQ(values[0], 1e3);
  EXPECT_DOUBLE_EQ(values[1], 2.5e-2);
  EXPECT_DOUBLE_EQ(values[2], -3.5);
  EXPECT_TRUE(std::isinf(values[3]));
  EXPECT_FALSE(std::signbit(values[3]));
  EXPECT_TRUE(std::isinf(values[4]));
  EXPECT_TRUE(std::signbit(values[4]));
  EXPECT_TRUE(std::isnan(values[5]));
  EXPECT_TRUE(std::isinf(values[6]));
  EXPECT_FALSE(std::signbit(values[6]));
  EXPECT_TRUE(std::isinf(values[7]));
  EXPECT_TRUE(std::signbit(values[7]));
  EXPECT_TRUE(std::isnan(values[8]));
}

CUDAQ_TEST(ParserTester, checkSubnormalValueParsing) {
  // Subnormal values read back exactly; only overflow is an error.
  {
    cudaq::RecordLogParser parser;
    parser.parse("OUTPUT\tDOUBLE\t5e-324\tf64\n"
                 "OUTPUT\tDOUBLE\t-1e-310\tf64\n");
    ASSERT_EQ(parser.getBufferSize(), 2 * sizeof(double));
    std::array<double, 2> values{};
    std::memcpy(values.data(), parser.getBufferPtr(), sizeof(values));
    EXPECT_EQ(values[0], std::numeric_limits<double>::denorm_min());
    EXPECT_EQ(values[1], -1e-310);
  }
  {
    cudaq::RecordLogParser parser;
    parser.parse("OUTPUT\tDOUBLE\t1e-45\tf32\n");
    ASSERT_EQ(parser.getBufferSize(), sizeof(float));
    float value = 0;
    std::memcpy(&value, parser.getBufferPtr(), sizeof(value));
    EXPECT_EQ(value, std::numeric_limits<float>::denorm_min());
  }
}

//===----------------------------------------------------------------------===//
// Ordered and labeled containers
//===----------------------------------------------------------------------===//

CUDAQ_TEST(ParserTester, checkArrayOrdered) {
  const std::string log = "OUTPUT\tARRAY\t2\n"
                          "OUTPUT\tINT\t13\ti32\n"
                          "OUTPUT\tINT\t71\ti32\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  EXPECT_EQ(2, bufferSize / sizeof(int));
  int *buffer = static_cast<int *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  EXPECT_EQ(13, buffer[0]);
  EXPECT_EQ(71, buffer[1]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkArrayLabeled) {
  const std::string log = "OUTPUT\tARRAY\t3\tarray<i32 x 3>\n"
                          "OUTPUT\tINT\t5\t[0]\n"
                          "OUTPUT\tINT\t6\t[1]\n"
                          "OUTPUT\tINT\t7\t[2]\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  std::vector<std::vector<int>> results = {
      reinterpret_cast<std::vector<int> *>(span.data),
      reinterpret_cast<std::vector<int> *>(span.data + span.lengthInBytes)};
  EXPECT_EQ(1, results.size());
  EXPECT_EQ(3, results[0].size());
  EXPECT_EQ(5, results[0][0]);
  EXPECT_EQ(6, results[0][1]);
  EXPECT_EQ(7, results[0][2]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkArrayIntMultiShot) {
  const std::string log = "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
                          "OUTPUT\tINT\t42\t[0]\n"
                          "OUTPUT\tINT\t-13\t[1]\n"
                          "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
                          "OUTPUT\tINT\t42\t[0]\n"
                          "OUTPUT\tINT\t-13\t[1]\n"
                          "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
                          "OUTPUT\tINT\t42\t[0]\n"
                          "OUTPUT\tINT\t-13\t[1]\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  std::vector<std::vector<int>> results = {
      reinterpret_cast<std::vector<int> *>(span.data),
      reinterpret_cast<std::vector<int> *>(span.data + span.lengthInBytes)};
  EXPECT_EQ(3, results.size());
  EXPECT_EQ(2, results[0].size());
  EXPECT_EQ(2, results[1].size());
  EXPECT_EQ(2, results[2].size());
  EXPECT_EQ(42, results[0][0]);
  EXPECT_EQ(-13, results[0][1]);
  EXPECT_EQ(42, results[1][0]);
  EXPECT_EQ(-13, results[1][1]);
  EXPECT_EQ(42, results[2][0]);
  EXPECT_EQ(-13, results[2][1]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkArrayDoubleMultiShot) {
  const std::string log = "OUTPUT\tARRAY\t3\tarray<f64 x 3>\n"
                          "OUTPUT\tDOUBLE\t3.14159\t[0]\n"
                          "OUTPUT\tDOUBLE\t2.71828\t[1]\n"
                          "OUTPUT\tDOUBLE\t6.62607\t[2]\n"
                          "OUTPUT\tARRAY\t3\tarray<f64 x 3>\n"
                          "OUTPUT\tDOUBLE\t3.14159\t[0]\n"
                          "OUTPUT\tDOUBLE\t2.71828\t[1]\n"
                          "OUTPUT\tDOUBLE\t6.62607\t[2]\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  std::vector<std::vector<double>> results = {
      reinterpret_cast<std::vector<double> *>(span.data),
      reinterpret_cast<std::vector<double> *>(span.data + span.lengthInBytes)};
  EXPECT_EQ(2, results.size());
  EXPECT_EQ(3, results[0].size());
  EXPECT_EQ(3, results[1].size());
  double tol = 1e-3;
  EXPECT_NEAR(3.14159, results[0][0], tol);
  EXPECT_NEAR(2.71828, results[0][1], tol);
  EXPECT_NEAR(6.62607, results[0][2], tol);
  EXPECT_NEAR(3.14159, results[1][0], tol);
  EXPECT_NEAR(2.71828, results[1][1], tol);
  EXPECT_NEAR(6.62607, results[1][2], tol);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkTupleOrdered) {
  const std::string log = "OUTPUT\tTUPLE\t2\n"
                          "OUTPUT\tINT\t561\ti32\n"
                          "OUTPUT\tBOOL\tfalse\ti1\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  int tuple_0;
  bool tuple_1;
  EXPECT_EQ(bufferSize, sizeof(tuple_0) + sizeof(tuple_1));
  std::memcpy(&tuple_0, buffer, sizeof(tuple_0));
  std::memcpy(&tuple_1, buffer + sizeof(tuple_0), sizeof(tuple_1));
  EXPECT_EQ(561, tuple_0);
  EXPECT_EQ(false, tuple_1);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkMultipleShots) {
  const std::string log = "HEADER\tschema_id\tlabeled\n"
                          "START\n"
                          "METADATA\tqir_profiles\tbase_profile\n"
                          "OUTPUT\tARRAY\t2\tarray<i16 x 2>\n"
                          "OUTPUT\tINT\t2345\t[0]\n"
                          "OUTPUT\tINT\t4567\t[1]\n"
                          "END\t0\n"
                          "START\n"
                          "METADATA\tqir_profiles\tbase_profile\n"
                          "OUTPUT\tARRAY\t2\tarray<i16 x 2>\n"
                          "OUTPUT\tINT\t7890\t[1]\n"
                          "OUTPUT\tINT\t5678\t[0]\n"
                          "END\t0\n"
                          "START\n"
                          "METADATA\tqir_profiles\tbase_profile\n"
                          "OUTPUT\tARRAY\t2\tarray<i16 x 2>\n"
                          "OUTPUT\tINT\t1234\t[1]\n"
                          "OUTPUT\tINT\t6789\t[0]\n"
                          "END\t0";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  std::vector<std::vector<std::int16_t>> results = {
      reinterpret_cast<std::vector<std::int16_t> *>(span.data),
      reinterpret_cast<std::vector<std::int16_t> *>(span.data +
                                                    span.lengthInBytes)};
  EXPECT_EQ(3, results.size());
  EXPECT_EQ(2, results[0].size());
  EXPECT_EQ(2, results[1].size());
  EXPECT_EQ(2, results[2].size());
  EXPECT_EQ(2345, results[0][0]);
  EXPECT_EQ(4567, results[0][1]);
  EXPECT_EQ(5678, results[1][0]);
  EXPECT_EQ(7890, results[1][1]);
  EXPECT_EQ(6789, results[2][0]);
  EXPECT_EQ(1234, results[2][1]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkTupleWithLayoutWithoutBool) {
  const std::string log = "OUTPUT\tTUPLE\t2\ttuple<i64, f64>\n"
                          "OUTPUT\tINT\t37\t.0\n"
                          "OUTPUT\tDOUBLE\t3.1416\t.1\n";
  std::pair<std::size_t, std::vector<std::size_t>> layout;
  layout.first = 16;
  layout.second = {0, 8};
  cudaq::RecordLogParser parser(layout);
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  EXPECT_EQ(16, bufferSize);
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  struct MyTuple {
    std::int64_t i64Val;
    double f64Val;
  };
  MyTuple *tuplePtr = reinterpret_cast<MyTuple *>(buffer);
  EXPECT_EQ(37, tuplePtr->i64Val);
  EXPECT_EQ(3.1416, tuplePtr->f64Val);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;

  // incorrect layout
  layout.first = 24;
  layout.second = {0, 4, 8};
  cudaq::RecordLogParser parser2(layout);
  EXPECT_ANY_THROW(parser2.parse(log));
}

CUDAQ_TEST(ParserTester, checkTupleWithLayoutAndBool) {
  const std::string log = "OUTPUT\tTUPLE\t3\ttuple<i1, i64, f64>\n"
                          "OUTPUT\tBOOL\ttrue\t.0\n"
                          "OUTPUT\tINT\t37\t.1\n"
                          "OUTPUT\tDOUBLE\t3.1416\t.2\n"
                          "OUTPUT\tTUPLE\t3\ttuple<i1, i64, f64>\n"
                          "OUTPUT\tBOOL\tfalse\t.0\n"
                          "OUTPUT\tINT\t42\t.1\n"
                          "OUTPUT\tDOUBLE\t4.14\t.2\n";
  std::pair<std::size_t, std::vector<std::size_t>> layout;
  layout.first = 24;
  layout.second = {0, 8, 16};
  cudaq::RecordLogParser parser(layout);
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  EXPECT_EQ(24 * 2, bufferSize);
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  struct MyTuple {
    bool boolVal;
    std::int64_t i64Val;
    double f64Val;
  };
  std::vector<MyTuple> results = {
      reinterpret_cast<MyTuple *>(span.data),
      reinterpret_cast<MyTuple *>(span.data + span.lengthInBytes)};
  EXPECT_EQ(2, results.size());
  EXPECT_EQ(true, results[0].boolVal);
  EXPECT_EQ(37, results[0].i64Val);
  EXPECT_EQ(3.1416, results[0].f64Val);
  EXPECT_EQ(false, results[1].boolVal);
  EXPECT_EQ(42, results[1].i64Val);
  EXPECT_EQ(4.14, results[1].f64Val);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

//===----------------------------------------------------------------------===//
// Grammar, value, and aggregate validation
//===----------------------------------------------------------------------===//

CUDAQ_TEST(ParserTester, checkFailureCases) {
  cudaq::RecordLogParser parser;
  {
    const std::string emptyLog = "";
    cudaq::RecordLogParser parser;
    parser.parse(emptyLog);
    EXPECT_EQ(nullptr, parser.getBufferPtr());
  }
  {
    const std::string invalidLog = "INVALID\tLOG\n";
    EXPECT_ANY_THROW(parser.parse(invalidLog));
  }
  {
    const std::string invalidLog = "OUTPUT\n";
    EXPECT_ANY_THROW(parser.parse(invalidLog));
  }
  {
    const std::string invalidBool = "OUTPUT\tBOOL\t1.0\ti1\n";
    EXPECT_ANY_THROW(parser.parse(invalidBool));
  }
  {
    const std::string invalidSchema =
        "HEADER\tschema_id\tordered_and_labeled\n";
    EXPECT_ANY_THROW(parser.parse(invalidSchema));
  }
  {
    const std::string missingShotStatus = "START\n"
                                          "OUTPUT\tDOUBLE\t3.14\tf64\n"
                                          "END\n";
    EXPECT_ANY_THROW(parser.parse(missingShotStatus));
  }
  {
    const std::string insufficientData = "OUTPUT\tDOUBLE\n";
    EXPECT_ANY_THROW(parser.parse(insufficientData));
  }
  {
    const std::string missingLabel = "OUTPUT\tARRAY\t3\tarray<i32 x 2>\n"
                                     "OUTPUT\tINT\t5\n"
                                     "OUTPUT\tINT\t6\n";
    EXPECT_ANY_THROW(parser.parse(missingLabel));
  }
  {
    const std::string resultLog = "OUTPUT\tRESULT\t1\ti32\n";
    EXPECT_ANY_THROW(parser.parse(resultLog));
  }
  {
    const std::string invalidType = "OUTPUT\tFOO\t123456\ti32\n";
    EXPECT_ANY_THROW(parser.parse(invalidType));
  }
  {
    const std::string invalidType = "OUTPUT\tINT\t123456\ti128\n";
    EXPECT_ANY_THROW(parser.parse(invalidType));
  }
  {
    const std::string sizeMismatch = "OUTPUT\tARRAY\t3\tarray<i32 x 2>\n";
    EXPECT_ANY_THROW(parser.parse(sizeMismatch));
  }
  {
    const std::string invalidArrLabel = "OUTPUT\tARRAY\t3\tarray<3>\n";
    EXPECT_ANY_THROW(parser.parse(invalidArrLabel));
  }
  {
    const std::string invalidIndex = "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
                                     "OUTPUT\tINT\t5\t[0]\n"
                                     "OUTPUT\tINT\t6\t[3]\n";
    EXPECT_ANY_THROW(parser.parse(invalidIndex));
  }
  {
    const std::string invalidTupleLabel = "OUTPUT\tTUPLE\t3\ttuple\n";
    EXPECT_ANY_THROW(parser.parse(invalidTupleLabel));
  }
  {
    const std::string sizeMismatch = "OUTPUT\tTUPLE\t3\ttuple<i32, f64>\n";
    EXPECT_ANY_THROW(parser.parse(sizeMismatch));
  }
  {
    const std::string invalidLabel = "OUTPUT\tTUPLE\t2\ttuple<i32, f64>\n"
                                     "OUTPUT\tINT\t5\t.0\n"
                                     "OUTPUT\tDOUBLE\t6.0\t[1]\n";
    EXPECT_ANY_THROW(parser.parse(invalidLabel));
  }
  {
    const std::string missingIndex = "OUTPUT\tTUPLE\t2\ttuple<i32, f64>\n"
                                     "OUTPUT\tINT\t5\n";
    EXPECT_ANY_THROW(parser.parse(missingIndex));
  }
}

CUDAQ_TEST(ParserTester, checkMetadataValidation) {
  cudaq::RecordLogParser validParser;
  EXPECT_NO_THROW(validParser.parse("METADATA\tentry_point\n"));

  for (const auto &log : {"METADATA\n", "METADATA\tkey\tvalue\textra\n"}) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }
}

CUDAQ_TEST(ParserTester, checkNumericValidation) {
  const std::vector<std::string> invalidLogs = {
      "OUTPUT\tARRAY\t1\tarray<i32 x 1>\n"
      "OUTPUT\tINT\t0\t[99999999999]\n",
      "OUTPUT\tARRAY\t1\tarray<i32 x 1>\n"
      "OUTPUT\tINT\t0\t[abc]\n",
      "OUTPUT\tARRAY\t1\tarray<i32 x 1>\n"
      "OUTPUT\tINT\t0\t[]\n"};
  for (const auto &log : invalidLogs) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }
}

CUDAQ_TEST(ParserTester, checkStrictValueValidation) {
  const std::string sizeOverflow =
      std::to_string(std::numeric_limits<std::size_t>::max()) + "0";
  const std::vector<std::string> invalidLogs = {
      "OUTPUT\tINT\t1junk\ti32\n",
      "OUTPUT\tINT\t128\ti8\n",
      "OUTPUT\tINT\t-129\ti8\n",
      "OUTPUT\tINT\t+-1\ti32\n",
      "OUTPUT\tDOUBLE\t1junk\tf64\n",
      "OUTPUT\tDOUBLE\t+-1\tf64\n",
      "OUTPUT\tDOUBLE\t1e99999\tf64\n",
      "OUTPUT\tDOUBLE\t 1\tf64\n",
      "OUTPUT\tARRAY\t1junk\tarray<i32 x 1>\n",
      "OUTPUT\tARRAY\t1\tarray<i32 x 1junk>\n",
      "OUTPUT\tARRAY\t" + sizeOverflow + "\tarray<i32 x 1>\n",
      "START\nOUTPUT\tINT\t7\ti32\nEND\t1junk\n"};
  for (const auto &log : invalidLogs) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }

  cudaq::RecordLogParser zeroStatusParser;
  EXPECT_NO_THROW(
      zeroStatusParser.parse("START\nOUTPUT\tINT\t7\ti32\nEND\t00\n"));
  ASSERT_EQ(zeroStatusParser.getBufferSize(), sizeof(std::int32_t));
  std::int32_t value = 0;
  std::memcpy(&value, zeroStatusParser.getBufferPtr(), sizeof(value));
  EXPECT_EQ(value, 7);
}

CUDAQ_TEST(ParserTester, checkRecordGrammarValidation) {
  const std::vector<std::string> invalidLogs = {
      "HEADER\tschema_id\tlabeled\textra\n",
      "START\textra\nEND\t0\n",
      "END\t0\n",
      "START\nEND\t0\textra\n",
      "START\nSTART\nEND\t0\n",
      "START\nOUTPUT\tINT\t1\ti32\n",
      "OUTPUT\tINT\t1\ti32\nSTART\nEND\t0\n",
      "START\nOUTPUT\tINT\t1\ti32\nEND\t0\nOUTPUT\tINT\t1\ti32\n",
      "HEADER\tschema_id\tlabeled\nOUTPUT\tINT\t1\n",
      "HEADER\tschema_id\tordered\nOUTPUT\tINT\t1\ti32\n",
      "OUTPUT\tINT\t1\ti32\textra\n",
      "HEADER\tschema_id\tlabeled\nSTART\nOUTPUT\tINT\t1\nEND\t1\n",
      "HEADER\tschema_id\tlabeled\nHEADER\tschema_id\tordered\n",
      "OUTPUT\tINT\t1\ti32\nHEADER\tschema_id\tordered\n"};
  for (const auto &log : invalidLogs) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }

  cudaq::RecordLogParser orderedParser;
  EXPECT_NO_THROW(
      orderedParser.parse("HEADER\tschema_id\tordered\nOUTPUT\tINT\t1\n"));
  cudaq::RecordLogParser labeledParser;
  EXPECT_NO_THROW(
      labeledParser.parse("HEADER\tschema_id\tlabeled\nOUTPUT\tINT\t1\ti32\n"));
}

CUDAQ_TEST(ParserTester, checkContainerValidation) {
  const std::vector<std::string> invalidLogs = {
      // A RESULT record cannot appear outside an array.
      "START\nOUTPUT\tRESULT\t0\tr00000\nEND\t0\n",
      // A scalar root cannot be followed by an explicit array.
      "OUTPUT\tINT\t1\n"
      "OUTPUT\tARRAY\t1\tarray<i32 x 1>\n"
      "OUTPUT\tINT\t9\t[0]\n",
      // Flat and preallocated array representations cannot be mixed.
      "OUTPUT\tARRAY\t1\n"
      "OUTPUT\tINT\t7\ti32\n"
      "OUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
      "OUTPUT\tBOOL\t1\t[0]\n"};
  for (const auto &log : invalidLogs) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }
}

CUDAQ_TEST(ParserTester, checkTupleLayoutValidation) {
  const std::pair<std::size_t, std::vector<std::size_t>> layout{2, {0, 1}};
  cudaq::RecordLogParser parser(layout);
  const std::string log = "OUTPUT\tTUPLE\t2\ttuple<i8, i32>\n"
                          "OUTPUT\tINT\t1\t.0\n"
                          "OUTPUT\tINT\t9\t.1\n";
  EXPECT_ANY_THROW(parser.parse(log));

  cudaq::detail::BufferHandler buffer;
  buffer.resizeBuffer(2);
  EXPECT_ANY_THROW(buffer.insertIntoTuple<std::int32_t>(1, 9));
}

//===----------------------------------------------------------------------===//
// RESULT normalization and shot filtering
//===----------------------------------------------------------------------===//

CUDAQ_TEST(ParserTester, checkResultType) {
  const std::string log =
      "HEADER\tschema_id\tlabeled\nHEADER\tschema_version\t1.0\nSTART\n"
      "METADATA\tentry_point\nMETADATA\tqir_profiles\tadaptive_profile\n"
      "METADATA\trequired_num_qubits\t10\nMETADATA\trequired_num_results\t10\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nOUTPUT\tRESULT\t0\tr00002\n"
      "OUTPUT\tRESULT\t0\tr00003\nOUTPUT\tRESULT\t0\tr00004\n"
      "OUTPUT\tRESULT\t0\tr00005\nOUTPUT\tRESULT\t0\tr00006\n"
      "OUTPUT\tRESULT\t0\tr00007\nOUTPUT\tRESULT\t0\tr00008\n"
      "OUTPUT\tRESULT\t0\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t1\tr00002\n"
      "OUTPUT\tRESULT\t1\tr00003\nOUTPUT\tRESULT\t1\tr00004\n"
      "OUTPUT\tRESULT\t1\tr00005\nOUTPUT\tRESULT\t1\tr00006\n"
      "OUTPUT\tRESULT\t1\tr00007\nOUTPUT\tRESULT\t1\tr00008\n"
      "OUTPUT\tRESULT\t1\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t1\tr00002\n"
      "OUTPUT\tRESULT\t1\tr00003\nOUTPUT\tRESULT\t1\tr00004\n"
      "OUTPUT\tRESULT\t1\tr00005\nOUTPUT\tRESULT\t1\tr00006\n"
      "OUTPUT\tRESULT\t1\tr00007\nOUTPUT\tRESULT\t1\tr00008\n"
      "OUTPUT\tRESULT\t1\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t1\tr00002\n"
      "OUTPUT\tRESULT\t1\tr00003\nOUTPUT\tRESULT\t1\tr00004\n"
      "OUTPUT\tRESULT\t1\tr00005\nOUTPUT\tRESULT\t1\tr00006\n"
      "OUTPUT\tRESULT\t1\tr00007\nOUTPUT\tRESULT\t1\tr00008\n"
      "OUTPUT\tRESULT\t1\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nOUTPUT\tRESULT\t0\tr00002\n"
      "OUTPUT\tRESULT\t0\tr00003\nOUTPUT\tRESULT\t0\tr00004\n"
      "OUTPUT\tRESULT\t0\tr00005\nOUTPUT\tRESULT\t0\tr00006\n"
      "OUTPUT\tRESULT\t0\tr00007\nOUTPUT\tRESULT\t0\tr00008\n"
      "OUTPUT\tRESULT\t0\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t1\tr00002\n"
      "OUTPUT\tRESULT\t1\tr00003\nOUTPUT\tRESULT\t1\tr00004\n"
      "OUTPUT\tRESULT\t1\tr00005\nOUTPUT\tRESULT\t1\tr00006\n"
      "OUTPUT\tRESULT\t1\tr00007\nOUTPUT\tRESULT\t1\tr00008\n"
      "OUTPUT\tRESULT\t1\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nOUTPUT\tRESULT\t0\tr00002\n"
      "OUTPUT\tRESULT\t0\tr00003\nOUTPUT\tRESULT\t0\tr00004\n"
      "OUTPUT\tRESULT\t0\tr00005\nOUTPUT\tRESULT\t0\tr00006\n"
      "OUTPUT\tRESULT\t0\tr00007\nOUTPUT\tRESULT\t0\tr00008\n"
      "OUTPUT\tRESULT\t0\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t1\tr00002\n"
      "OUTPUT\tRESULT\t1\tr00003\nOUTPUT\tRESULT\t1\tr00004\n"
      "OUTPUT\tRESULT\t1\tr00005\nOUTPUT\tRESULT\t1\tr00006\n"
      "OUTPUT\tRESULT\t1\tr00007\nOUTPUT\tRESULT\t1\tr00008\n"
      "OUTPUT\tRESULT\t1\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nOUTPUT\tRESULT\t0\tr00002\n"
      "OUTPUT\tRESULT\t0\tr00003\nOUTPUT\tRESULT\t0\tr00004\n"
      "OUTPUT\tRESULT\t0\tr00005\nOUTPUT\tRESULT\t0\tr00006\n"
      "OUTPUT\tRESULT\t0\tr00007\nOUTPUT\tRESULT\t0\tr00008\n"
      "OUTPUT\tRESULT\t0\tr00009\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t10\tarray<i1 x 10>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nOUTPUT\tRESULT\t1\tr00002\n"
      "OUTPUT\tRESULT\t1\tr00003\nOUTPUT\tRESULT\t1\tr00004\n"
      "OUTPUT\tRESULT\t1\tr00005\nOUTPUT\tRESULT\t1\tr00006\n"
      "OUTPUT\tRESULT\t1\tr00007\nOUTPUT\tRESULT\t1\tr00008\n"
      "OUTPUT\tRESULT\t1\tr00009\nEND\t0\n";

  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  // This is parsed as a vector of bool vectors
  std::vector<std::vector<bool>> results = {
      reinterpret_cast<std::vector<bool> *>(span.data),
      reinterpret_cast<std::vector<bool> *>(span.data + span.lengthInBytes)};
  // 10 shots
  EXPECT_EQ(10, results.size());
  for (const auto &result : results) {
    // 10 measured bits each
    EXPECT_EQ(10, result.size());
    // This is GHZ result, all bits should be equal
    EXPECT_TRUE(std::all_of(result.begin(), result.end(),
                            [&result](bool bit) { return bit == result[0]; }));
  }
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkResultTypeWithRegisterName) {
  const std::string log =
      "HEADER\tschema_id\tlabeled\nHEADER\tschema_version\t1.0\nSTART\n"
      "METADATA\tentry_point\nMETADATA\tqir_profiles\tadaptive_profile\n"
      "METADATA\trequired_num_qubits\t1\nMETADATA\trequired_num_results\t1\n"
      "OUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\nEND\t0\n"
      "START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\n"
      "END\t0\nSTART\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
      "OUTPUT\tRESULT\t1\tresult\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\nEND\t0\n"
      "START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\n"
      "END\t0\nSTART\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
      "OUTPUT\tRESULT\t1\tresult\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\nEND\t0\n"
      "START\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\n"
      "END\t0\nSTART\nOUTPUT\tARRAY\t1\tarray<i1 x 1>\n"
      "OUTPUT\tRESULT\t1\tresult\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t1\tarray<i1 x 1>\nOUTPUT\tRESULT\t1\tresult\nEND\t0\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  // This is parsed as a vector of bool vectors
  std::vector<std::vector<bool>> results = {
      reinterpret_cast<std::vector<bool> *>(span.data),
      reinterpret_cast<std::vector<bool> *>(span.data + span.lengthInBytes)};
  // 10 shots
  EXPECT_EQ(10, results.size());
  for (const auto &result : results) {
    // 1 measured bits each
    EXPECT_EQ(1, result.size());
    EXPECT_TRUE(result[0]); // all should be 1
  }
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkFailedShotProducesNoResult) {
  const std::string log = "START\n"
                          "OUTPUT\tDOUBLE\t0.00\tf64\n"
                          "END\t1\n";
  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  // No data should be recorded for a failed shot
  EXPECT_EQ(0, bufferSize);
  EXPECT_EQ(nullptr, origBuffer);
}

CUDAQ_TEST(ParserTester, checkFailedArrayShotIsDiscarded) {
  const std::string log = "HEADER\tschema_id\tlabeled\n"
                          "START\n"
                          "OUTPUT\tARRAY\t2\tarray<i16 x 2>\n"
                          "OUTPUT\tINT\t2345\t[0]\n"
                          "OUTPUT\tINT\t4567\t[1]\n"
                          "END\t0\n"
                          "START\n"
                          "OUTPUT\tARRAY\t2\tarray<i16 x 2>\n"
                          "OUTPUT\tINT\t7890\t[1]\n"
                          "OUTPUT\tINT\t5678\t[0]\n"
                          "END\t255\n"
                          "START\n"
                          "OUTPUT\tARRAY\t2\tarray<i16 x 2>\n"
                          "OUTPUT\tINT\t1234\t[1]\n"
                          "OUTPUT\tINT\t6789\t[0]\n"
                          "END\t0";

  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  std::vector<std::vector<std::int16_t>> results = {
      reinterpret_cast<std::vector<std::int16_t> *>(span.data),
      reinterpret_cast<std::vector<std::int16_t> *>(span.data +
                                                    span.lengthInBytes)};
  EXPECT_EQ(2, results.size());
  EXPECT_EQ(2, results[0].size());
  EXPECT_EQ(2, results[1].size());
  EXPECT_EQ(2345, results[0][0]);
  EXPECT_EQ(4567, results[0][1]);
  EXPECT_EQ(6789, results[1][0]);
  EXPECT_EQ(1234, results[1][1]);
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkFailedResultShotIsDiscarded) {
  std::string log =
      "HEADER\tschema_id\tlabeled\nHEADER\tschema_version\t1.0\nSTART\n"
      "METADATA\tentry_point\nMETADATA\toutput_labeling_schema\tschema_id\n"
      "METADATA\tqir_profiles\tadaptive_profile\n"
      "METADATA\trequired_num_qubits\t2\nMETADATA\trequired_num_results\t2\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nEND\t2\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nEND\t3\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\nEND\t127\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nEND\t0\nSTART\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\nOUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\nEND\t64";

  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  std::vector<std::vector<bool>> results = {
      reinterpret_cast<std::vector<bool> *>(span.data),
      reinterpret_cast<std::vector<bool> *>(span.data + span.lengthInBytes)};
  // Only 6 successful shots
  EXPECT_EQ(6, results.size());
  for (const auto &result : results) {
    // Result should be either 00 or 11
    EXPECT_TRUE((result[0] == false && result[1] == false) ||
                (result[0] == true && result[1] == true));
  }
  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

CUDAQ_TEST(ParserTester, checkNamedResults) {
  // Quantinuum logs for `sample` on kernels with named measurements. A label
  // is a register name, so each result takes its index from its position.
  const auto parseResults = [](const std::string &log) {
    cudaq::RecordLogParser parser;
    return parser.parseResults(log);
  };
  const std::string header =
      "HEADER\tschema_id\tlabeled\nHEADER\tschema_version\t2.1\nSTART\n";
  // `x(q[0])`, `r1 = mz(q[0])`, then an unnamed `mz(q[1])`.
  EXPECT_EQ(std::vector<std::vector<bool>>({{true, false}}),
            parseResults(header + "OUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
                                  "OUTPUT\tRESULT\t1\tr1\n"
                                  "OUTPUT\tRESULT\t0\tr00000\nEND\t0\n"));
  // `x(a[0])`, `x(b[1])`, `ra = mz(a)`, and `rb = mz(b)` on two 2-qubit
  // vectors. Each register's `%` suffix starts at 0.
  EXPECT_EQ(std::vector<std::vector<bool>>({{true, false, false, true}}),
            parseResults(header + "OUTPUT\tARRAY\t4\tarray<i1 x 4>\n"
                                  "OUTPUT\tRESULT\t1\tra%0\n"
                                  "OUTPUT\tRESULT\t0\tra%1\n"
                                  "OUTPUT\tRESULT\t0\trb%0\n"
                                  "OUTPUT\tRESULT\t1\trb%1\nEND\t0\n"));
}

CUDAQ_TEST(ParserTester, checkResultTypeWithArray) {
  const std::string log =
      "HEADER\tschema_id\tlabeled\n"
      "HEADER\tschema_version\t1.0\n"
      "START\n"
      "METADATA\tentry_point\n"
      "METADATA\toutput_labeling_schema\tschema_id\n"
      "METADATA\toutput_names\t[[[0,[0,\"r00000\"]],[1,[1,\"r00001\"]]]]\n"
      "METADATA\tqir_profiles\tadaptive_profile\n"
      "METADATA\trequired_num_qubits\t2\n"
      "METADATA\trequired_num_results\t2\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
      "OUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\n"
      "END\t0\n"
      "START\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
      "OUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\n"
      "END\t0\n"
      "START\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
      "OUTPUT\tRESULT\t0\tr00000\n"
      "OUTPUT\tRESULT\t0\tr00001\n"
      "END\t0\n"
      "START\n"
      "OUTPUT\tARRAY\t2\tarray<i1 x 2>\n"
      "OUTPUT\tRESULT\t1\tr00000\n"
      "OUTPUT\tRESULT\t1\tr00001\n"
      "END\t0\n";

  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  cudaq::detail::RunResultSpan span = {buffer, bufferSize};
  // This is parsed as a vector of bool vectors
  std::vector<std::vector<bool>> results = {
      reinterpret_cast<std::vector<bool> *>(span.data),
      reinterpret_cast<std::vector<bool> *>(span.data + span.lengthInBytes)};

  // 4 shots
  EXPECT_EQ(4, results.size());
  for (const auto &result : results) {
    // 2 measured bits each
    EXPECT_EQ(2, result.size());
  }
  // 1st shot: 1, 1
  EXPECT_EQ(1, results[0][0]);
  EXPECT_EQ(1, results[0][1]);
  // 2nd shot: 1, 1
  EXPECT_EQ(1, results[1][0]);
  EXPECT_EQ(1, results[1][1]);
  // 3rd shot: 0, 0
  EXPECT_EQ(0, results[2][0]);
  EXPECT_EQ(0, results[2][1]);
  // 4th shot: 1, 1
  EXPECT_EQ(1, results[3][0]);
  EXPECT_EQ(1, results[3][1]);

  free(buffer);
  buffer = nullptr;
  origBuffer = nullptr;
}

//===----------------------------------------------------------------------===//
// Containment regressions
//===----------------------------------------------------------------------===//

CUDAQ_TEST(ParserTester, checkEmptySuccessfulShot) {
  cudaq::RecordLogParser parser;
  EXPECT_NO_THROW(parser.parse("START\nEND\t0"));
  EXPECT_EQ(nullptr, parser.getBufferPtr());
  EXPECT_EQ(0, parser.getBufferSize());
  EXPECT_EQ(0, parser.getResultCount());
}

CUDAQ_TEST(ParserTester, checkAggregateCompleteness) {
  const std::vector<std::string> invalidLogs = {
      // A duplicate array index must not count as a second element.
      "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
      "OUTPUT\tINT\t1\t[0]\n"
      "OUTPUT\tINT\t2\t[0]\n",
      // Labeled arrays must provide every declared element.
      "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
      "OUTPUT\tINT\t1\t[0]\n",
      // Labeled tuples must provide every declared member.
      "OUTPUT\tTUPLE\t2\ttuple<i32, f64>\n"
      "OUTPUT\tINT\t1\t.0\n",
      // Ordered containers must contain exactly the declared number of values.
      "OUTPUT\tARRAY\t2\n"
      "OUTPUT\tINT\t1\ti32\n",
      // A second result container cannot begin while the first is incomplete.
      "OUTPUT\tARRAY\t2\tarray<i32 x 2>\n"
      "OUTPUT\tINT\t1\t[0]\n"
      "OUTPUT\tARRAY\t1\tarray<i32 x 1>\n"
      "OUTPUT\tINT\t2\t[0]\n"};

  for (const auto &log : invalidLogs) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }
}

CUDAQ_TEST(ParserTester, checkAggregateAllocationBounds) {
  const std::vector<std::string> invalidLogs = {
      // The element-byte calculation must not wrap to a small allocation.
      "OUTPUT\tARRAY\t4611686018427387905\t"
      "array<i32 x 4611686018427387905>\n",
      // A small log must not request a disproportionately large array payload.
      "OUTPUT\tARRAY\t1000000\tarray<i8 x 1000000>\n",
      // Reject an oversized tracking vector before allocating it.
      "OUTPUT\tARRAY\t8000000000\tarray<i8 x 8000000000>\n"};

  for (const auto &log : invalidLogs) {
    cudaq::RecordLogParser parser;
    EXPECT_ANY_THROW(parser.parse(log));
  }
}

CUDAQ_TEST(ParserTester, checkFailedScalarShotsAndResultCount) {
  // Every nonzero END status marks a failed shot, regardless of its value.
  // Only the four successfully decoded results contribute to the count and
  // buffer.
  const std::string log =
      "HEADER\tschema_id\tlabeled\nHEADER\tschema_version\t1.0\n"
      "START\nOUTPUT\tINT\t0\ti64\nEND\t1\n"
      "START\nOUTPUT\tINT\t2\ti64\nEND\t0\n"
      "START\nOUTPUT\tINT\t4\ti64\nEND\t0\n"
      "START\nOUTPUT\tINT\t6\ti64\nEND\t5\n"
      "START\nOUTPUT\tINT\t8\ti64\nEND\t0\n"
      "START\nOUTPUT\tINT\t9\ti64\nEND\t127\n"
      "START\nOUTPUT\tINT\t10\ti64\nEND\t0\n";

  cudaq::RecordLogParser parser;
  parser.parse(log);
  auto *origBuffer = parser.getBufferPtr();
  std::size_t bufferSize = parser.getBufferSize();
  ASSERT_NE(origBuffer, nullptr);
  EXPECT_EQ(32, bufferSize);
  EXPECT_EQ(4, parser.getResultCount());

  // Verify we can read back the correct values
  char *buffer = static_cast<char *>(malloc(bufferSize));
  std::memcpy(buffer, origBuffer, bufferSize);
  std::vector<std::int64_t> results = {
      reinterpret_cast<std::int64_t *>(buffer),
      reinterpret_cast<std::int64_t *>(buffer + bufferSize)};
  EXPECT_EQ(4, results.size());
  EXPECT_EQ(2, results[0]);
  EXPECT_EQ(4, results[1]);
  EXPECT_EQ(8, results[2]);
  EXPECT_EQ(10, results[3]);
  free(buffer);
}

//===----------------------------------------------------------------------===//
// Ownership of the result storage
//===----------------------------------------------------------------------===//

/// `shots` shots that each return an `array<type x size>`, then a failed shot.
static std::string arrayResultLog(const std::string &type,
                                  const std::string &record, int size,
                                  int shots) {
  std::string log;
  for (int shot = 0; shot < shots; ++shot) {
    log += "START\nOUTPUT\tARRAY\t" + std::to_string(size) + "\tarray<" + type +
           " x " + std::to_string(size) + ">\n";
    for (int i = 0; i < size; ++i)
      log += "OUTPUT\t" + record + "\t" + std::to_string((shot + i) % 2) +
             "\t[" + std::to_string(i) + "]\n";
    log += "END\t0\n";
  }
  return log + "START\nOUTPUT\tINT\t7\ti32\nEND\t1\n";
}

CUDAQ_TEST(ParserTester, checkRunResultsAdoptParserStorage) {
  constexpr int shots = 64;
  const cudaq_internal::compiler::LayoutInfoType layout{0, {}};
  // The storage of each array becomes the storage of the result vectors, which
  // outlive the parser. The vector of results holds exactly the results, and
  // the failed shot adds none.
  auto span = cudaq::detail::convertToRunResultSpan(
      arrayResultLog("i32", "INT", 2, shots), layout,
      sizeof(std::vector<std::int32_t>));
  std::int32_t *firstArray = nullptr;
  std::memcpy(&firstArray, span.data, sizeof(firstArray));
  std::vector<std::vector<std::int32_t>> ints;
  cudaq::detail::resultSpanToVectorViaOwnership(ints, span);
  ASSERT_EQ(shots, ints.size());
  EXPECT_EQ(ints.size(), ints.capacity());
  EXPECT_EQ(firstArray, ints[0].data());
  for (int shot = 0; shot < shots; ++shot)
    EXPECT_EQ(std::vector<std::int32_t>({shot % 2, (shot + 1) % 2}),
              ints[shot]);

  // The `std::vector<bool>` results survive the buffer's growth and the copy.
  auto boolSpan = cudaq::detail::convertToRunResultSpan(
      arrayResultLog("i1", "BOOL", 3, shots), layout,
      sizeof(std::vector<bool>));
  std::vector<std::vector<bool>> bools;
  cudaq::detail::resultSpanToVectorViaOwnership(bools, boolSpan);
  ASSERT_EQ(shots, bools.size());
  for (int shot = 0; shot < shots; ++shot) {
    const bool odd = shot % 2 == 1;
    EXPECT_EQ(std::vector<bool>({odd, !odd, odd}), bools[shot]);
  }

  // Packed `bool` results hold only the successful shots.
  auto bitSpan = cudaq::detail::convertToRunResultSpan(
      "START\nOUTPUT\tBOOL\ttrue\ti1\nEND\t0\n"
      "START\nOUTPUT\tBOOL\ttrue\ti1\nEND\t1\n",
      layout, sizeof(bool));
  std::vector<bool> bits;
  cudaq::detail::resultSpanToVectorViaOwnership(bits, bitSpan);
  EXPECT_EQ(std::vector<bool>({true}), bits);

  // A log whose results are not `sizeof(std::int32_t)` bytes each is rejected,
  // whether its bytes hold too many results or not a whole number of them.
  EXPECT_ANY_THROW(cudaq::detail::convertToRunResultSpan(
      "OUTPUT\tINT\t1\ti64\n", layout, sizeof(std::int32_t)));
  EXPECT_ANY_THROW(cudaq::detail::convertToRunResultSpan(
      "OUTPUT\tINT\t1\ti64\nOUTPUT\tINT\t2\ti8\n", layout,
      sizeof(std::int32_t)));
}
