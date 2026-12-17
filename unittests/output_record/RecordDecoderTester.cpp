/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CUDAQTestUtils.h"
#include "common/RecordDecoder.h"
#include "nvqir/CircuitSimulator.h"
#include "cudaq/Optimizer/CodeGen/QIRAttributeNames.h"
#include <cmath>
#include <limits>

using namespace cudaq::records;
using Kind = Value::Kind;

namespace {
/// The envelope line of a record, with the label as it appears in the log.
std::string env(std::optional<std::string> encodedLabel = std::nullopt) {
  std::string label = "cudaq.record.v1";
  if (encodedLabel)
    label += ":" + *encodedLabel;
  return "OUTPUT\tTUPLE\t1\t" + label + "\n";
}

/// The lines that start a batch of \p requested shots, start shot \p index,
/// and end a shot with \p status.
std::string batchFrame(int requested) {
  return "OUTPUT\tTUPLE\t1\tcudaq.batch.v1\nOUTPUT\tINT\t" +
         std::to_string(requested) + "\n";
}
std::string shotBegin(int index) {
  return "OUTPUT\tTUPLE\t1\tcudaq.shot.v1\nOUTPUT\tINT\t" +
         std::to_string(index) + "\n";
}
std::string shotEnd(int status = 0) {
  return "OUTPUT\tTUPLE\t1\tcudaq.shot.end.v1\nOUTPUT\tINT\t" +
         std::to_string(status) + "\n";
}
/// A record of an integer.
std::string intRecord(int value, std::optional<std::string> label = {}) {
  return env(label) + "OUTPUT\tINT\t" + std::to_string(value) + "\n";
}
} // namespace

// The compiler writes these labels and the decoder reads them.
static_assert(std::string_view(cudaq::opt::RecordEnvelopeLabel) ==
              cudaq::records::envelopeLabel);
static_assert(std::string_view(cudaq::opt::BatchFrameLabel) ==
              cudaq::records::batchLabel);
static_assert(std::string_view(cudaq::opt::ShotBeginLabel) ==
              cudaq::records::shotLabel);
static_assert(std::string_view(cudaq::opt::ShotEndLabel) ==
              cudaq::records::shotEndLabel);

CUDAQ_TEST(RecordDecoder, scalars) {
  std::string log = env("flag") + "OUTPUT\tBOOL\ttrue\ti1\n" + env("n") +
                    "OUTPUT\tINT\t-7\ti32\n" + env() +
                    "OUTPUT\tDOUBLE\t0.5\tf64\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].label, "flag");
  EXPECT_EQ(r.records[0].value.kind, Kind::Bool);
  EXPECT_TRUE(r.records[0].value.b);
  EXPECT_EQ(r.records[1].value.kind, Kind::Int);
  EXPECT_EQ(r.records[1].value.i, -7);
  EXPECT_FALSE(r.records[2].label.has_value());
  EXPECT_EQ(r.records[2].value.kind, Kind::Float);
  EXPECT_EQ(r.records[2].value.d, 0.5);
}

CUDAQ_TEST(RecordDecoder, emptyLogHasNoRecords) {
  auto r = decode("");
  EXPECT_TRUE(r.ok());
  EXPECT_TRUE(r.records.empty());
}

CUDAQ_TEST(RecordDecoder, structuresAndNestedContainers) {
  // tuple<i32, array<array<f64 x 2> x 2>, bool>
  std::string log = env("nested") + "OUTPUT\tTUPLE\t3\ttuple\n"
                                    "OUTPUT\tINT\t1\t.0\n"
                                    "OUTPUT\tARRAY\t2\t.1\n"
                                    "OUTPUT\tARRAY\t2\n"
                                    "OUTPUT\tDOUBLE\t1.5\n"
                                    "OUTPUT\tDOUBLE\t2.5\n"
                                    "OUTPUT\tARRAY\t2\n"
                                    "OUTPUT\tDOUBLE\t3.5\n"
                                    "OUTPUT\tDOUBLE\t4.5\n"
                                    "OUTPUT\tBOOL\tfalse\t.2\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << *r.error;
  ASSERT_EQ(r.records.size(), 1u);
  auto &t = r.records[0].value;
  EXPECT_EQ(t.kind, Kind::Tuple);
  ASSERT_EQ(t.items.size(), 3u);
  EXPECT_EQ(t.items[0].i, 1);
  EXPECT_EQ(t.items[1].kind, Kind::Array);
  EXPECT_EQ(t.items[1].items[1].items[0].d, 3.5);
  EXPECT_FALSE(t.items[2].b);
}

CUDAQ_TEST(RecordDecoder, emptyValuesKeepTheirBoundary) {
  std::string log = env("empty tuple") + "OUTPUT\tTUPLE\t0\ttuple<>\n" +
                    env("empty array") + "OUTPUT\tARRAY\t0\tarray\n" +
                    env("after") + "OUTPUT\tBOOL\ttrue\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].value.kind, Kind::Tuple);
  EXPECT_TRUE(r.records[0].value.items.empty());
  EXPECT_EQ(r.records[1].value.kind, Kind::Array);
  EXPECT_TRUE(r.records[1].value.items.empty());
  EXPECT_TRUE(r.records[2].value.b);
}

CUDAQ_TEST(RecordDecoder, dynamicArrayLengths) {
  std::string log = env() +
                    "OUTPUT\tARRAY\t2\n"
                    "OUTPUT\tBOOL\ttrue\n"
                    "OUTPUT\tBOOL\tfalse\n" +
                    env() + "OUTPUT\tARRAY\t0\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 2u);
  EXPECT_EQ(r.records[0].value.items.size(), 2u);
  EXPECT_EQ(r.records[1].value.items.size(), 0u);
}

CUDAQ_TEST(RecordDecoder, repeatedLabelsAreSeparateRecordsInLogOrder) {
  std::string log = env("x") + "OUTPUT\tINT\t1\n" + env("x") +
                    "OUTPUT\tINT\t2\n" + env("x") + "OUTPUT\tINT\t3\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(r.records.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(r.records[i].label, "x");
    EXPECT_EQ(r.records[i].value.i, static_cast<std::int64_t>(i + 1));
  }
}

CUDAQ_TEST(RecordDecoder, labelsArePercentDecoded) {
  std::string log = env("a%09b%0Ac%25d") + "OUTPUT\tINT\t1\n" + env("") +
                    "OUTPUT\tINT\t2\n" + env() + "OUTPUT\tINT\t3\n" +
                    env("caf\xc3\xa9:x %7f") + "OUTPUT\tINT\t4\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << *r.error;
  ASSERT_EQ(r.records.size(), 4u);
  EXPECT_EQ(r.records[0].label, "a\tb\nc%d");
  // An empty label is kept, and is not the same as no label.
  EXPECT_EQ(r.records[1].label, "");
  EXPECT_FALSE(r.records[2].label.has_value());
  // Other bytes, including `:`, pass through; lowercase hex is accepted.
  EXPECT_EQ(r.records[3].label, "caf\xc3\xa9:x \x7f");
}

CUDAQ_TEST(RecordDecoder, integerBoundaries) {
  // The payload is the 64-bit sign-extended two's complement pattern.
  std::string log = env() + "OUTPUT\tINT\t-1\n" + env() +
                    "OUTPUT\tINT\t9223372036854775807\n" + env() +
                    "OUTPUT\tINT\t-9223372036854775808\n" + env() +
                    "OUTPUT\tINT\t-128\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << *r.error;
  ASSERT_EQ(r.records.size(), 4u);
  EXPECT_EQ(r.records[0].value.i, -1);
  EXPECT_EQ(r.records[1].value.i, std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(r.records[2].value.i, std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(r.records[3].value.i, -128);
}

CUDAQ_TEST(RecordDecoder, nonFiniteFloats) {
  std::string log = env() + "OUTPUT\tDOUBLE\tinf\n" + env() +
                    "OUTPUT\tDOUBLE\t-inf\n" + env() + "OUTPUT\tDOUBLE\tnan\n" +
                    env() + "OUTPUT\tDOUBLE\t-0\n" + env() +
                    "OUTPUT\tDOUBLE\t1e-300\n" + env() +
                    "OUTPUT\tDOUBLE\t4.9406564584124654e-324\n" + env() +
                    "OUTPUT\tDOUBLE\t-nan\n";
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 7u);
  EXPECT_TRUE(std::isinf(r.records[0].value.d) && r.records[0].value.d > 0);
  EXPECT_TRUE(std::isinf(r.records[1].value.d) && r.records[1].value.d < 0);
  EXPECT_TRUE(std::isnan(r.records[2].value.d));
  EXPECT_TRUE(std::signbit(r.records[3].value.d));
  EXPECT_EQ(r.records[3].value.d, 0.0);
  EXPECT_EQ(r.records[4].value.d, 1e-300);
  // A subnormal value is read exactly.
  EXPECT_EQ(r.records[5].value.d, std::numeric_limits<double>::denorm_min());
  EXPECT_TRUE(std::isnan(r.records[6].value.d));
}

CUDAQ_TEST(RecordDecoder, truncatedRecordIsNotReturned) {
  {
    // Envelope with no payload.
    auto r = decode(env() + "OUTPUT\tINT\t1\n" + env());
    EXPECT_TRUE(r.truncated);
    EXPECT_FALSE(r.error.has_value());
    ASSERT_EQ(r.records.size(), 1u);
  }
  {
    // A container cut off after its first element.
    auto r = decode(env() + "OUTPUT\tINT\t1\n" + env() +
                    "OUTPUT\tTUPLE\t2\n"
                    "OUTPUT\tBOOL\ttrue\n");
    EXPECT_TRUE(r.truncated);
    ASSERT_EQ(r.records.size(), 1u);
  }
  {
    // A line cut off mid-write has no terminator.
    auto r = decode(env() + "OUTPUT\tINT\t12");
    EXPECT_TRUE(r.truncated);
    EXPECT_TRUE(r.records.empty());
  }
  {
    // A partial line after a complete record.
    auto r = decode(env() + "OUTPUT\tINT\t1\nOUTPUT\tTUP");
    EXPECT_TRUE(r.truncated);
    ASSERT_EQ(r.records.size(), 1u);
  }
}

CUDAQ_TEST(RecordDecoder, malformedLogs) {
  auto bad = [&](const std::string &log) {
    auto r = decode(log);
    EXPECT_TRUE(r.error.has_value()) << log;
    EXPECT_FALSE(r.truncated) << log;
  };
  bad("OUTPUT\tINT\t1\n");                         // no envelope
  bad("OUTPUT\tTUPLE\t2\tcudaq.record.v1\n");      // envelope of wrong size
  bad("OUTPUT\tTUPLE\t1\tcudaq.record.v2\n");      // other encoding version
  bad("OUTPUT\tTUPLE\t1\tcudaq.record.v10\n");     // not the version's label
  bad("OUTPUT\tTUPLE\t1\tcudaq.record.v1.7\n");    // not the version's label
  bad(env("bad%2") + "OUTPUT\tINT\t1\n");          // truncated escape
  bad(env("bad%zz") + "OUTPUT\tINT\t1\n");         // not hex
  bad(env() + "OUTPUT\tINT\tabc\n");               // bad number
  bad(env() + "OUTPUT\tDOUBLE\t1.5x\n");           // bad number
  bad(env() + "OUTPUT\tDOUBLE\t 1.5\n");           // leading space
  bad(env() + "OUTPUT\tDOUBLE\t\n");               // no number
  bad(env() + "OUTPUT\tBOOL\tyes\n");              // bad Boolean
  bad(env() + "OUTPUT\tARRAY\t-1\n");              // bad count
  bad(env() + "OUTPUT\tRESULT\t0\tr0\n");          // not a record value
  bad("garbage\n");                                // not an output line
  bad(env() + "OUTPUT\tINT\t1\nOUTPUT\tINT\t2\n"); // value without envelope
}

CUDAQ_TEST(RecordDecoder, nestingIsLimited) {
  auto nested = [](std::size_t depth) {
    std::string log = env();
    for (std::size_t k = 1; k < depth; ++k)
      log += "OUTPUT\tTUPLE\t1\n";
    return log + "OUTPUT\tINT\t1\n";
  };
  // The envelope counts as one level.
  EXPECT_TRUE(decode(nested(maxNesting)).ok());
  auto r = decode(nested(maxNesting + 1));
  EXPECT_TRUE(r.error.has_value());
}

CUDAQ_TEST(RecordDecoder, batchesKeepTheirShotsAndPosition) {
  std::string log = intRecord(7, "before") + batchFrame(3) + shotBegin(0) +
                    intRecord(1, "m") + intRecord(2) + shotEnd() +
                    shotBegin(1) + shotEnd() + shotBegin(2) + intRecord(3) +
                    shotEnd(1) + intRecord(8, "after");
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].label, "before");
  EXPECT_EQ(r.records[2].label, "after");
  EXPECT_EQ(r.records[2].value.i, 8);

  auto &batch = r.records[1];
  EXPECT_FALSE(batch.label.has_value());
  EXPECT_EQ(batch.value.kind, Kind::Batch);
  EXPECT_EQ(batch.value.i, 3);
  ASSERT_EQ(batch.value.shots.size(), 3u);
  for (std::size_t k = 0; k < 3; ++k)
    EXPECT_EQ(batch.value.shots[k].index, k);
  EXPECT_TRUE(batch.value.shots[0].succeeded);
  ASSERT_EQ(batch.value.shots[0].records.size(), 2u);
  EXPECT_EQ(batch.value.shots[0].records[0].label, "m");
  EXPECT_EQ(batch.value.shots[0].records[1].value.i, 2);
  // The records of a shot read back as typed values, as the others do.
  EXPECT_EQ(batch.value.shots[0].records[1].as<int>(), 2);
  EXPECT_THROW(batch.value.shots[0].records[1].as<bool>(), std::runtime_error);
  // A batch is not a value of a type.
  EXPECT_THROW(batch.as<int>(), std::runtime_error);
  // A shot may publish nothing; a shot that failed keeps what it published.
  EXPECT_TRUE(batch.value.shots[1].succeeded);
  EXPECT_TRUE(batch.value.shots[1].records.empty());
  EXPECT_FALSE(batch.value.shots[2].succeeded);
  ASSERT_EQ(batch.value.shots[2].records.size(), 1u);
  EXPECT_EQ(batch.value.shots[2].records[0].value.i, 3);
}

CUDAQ_TEST(RecordDecoder, emptyBatchEndsAtItsFrame) {
  auto r = decode(batchFrame(0) + intRecord(1) + batchFrame(0));
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].value.kind, Kind::Batch);
  EXPECT_EQ(r.records[0].value.i, 0);
  EXPECT_TRUE(r.records[0].value.shots.empty());
  EXPECT_EQ(r.records[1].value.i, 1);
  EXPECT_EQ(r.records[2].value.kind, Kind::Batch);
}

CUDAQ_TEST(RecordDecoder, batchesNest) {
  // Two shots; the first runs a batch of two shots, the second of none.
  std::string log = batchFrame(2) + shotBegin(0) + intRecord(1) +
                    batchFrame(2) + shotBegin(0) + intRecord(10) + shotEnd() +
                    shotBegin(1) + shotEnd(1) + intRecord(2) + shotEnd() +
                    shotBegin(1) + batchFrame(0) + shotEnd();
  auto r = decode(log);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 1u);
  auto &shots = r.records[0].value.shots;
  ASSERT_EQ(shots.size(), 2u);
  ASSERT_EQ(shots[0].records.size(), 3u);
  EXPECT_EQ(shots[0].records[0].value.i, 1);
  EXPECT_EQ(shots[0].records[2].value.i, 2);
  auto &inner = shots[0].records[1].value;
  ASSERT_EQ(inner.kind, Kind::Batch);
  ASSERT_EQ(inner.shots.size(), 2u);
  EXPECT_TRUE(inner.shots[0].succeeded);
  EXPECT_FALSE(inner.shots[1].succeeded);
  ASSERT_EQ(shots[1].records.size(), 1u);
  EXPECT_EQ(shots[1].records[0].value.kind, Kind::Batch);
  EXPECT_TRUE(shots[1].records[0].value.shots.empty());
}

CUDAQ_TEST(RecordDecoder, batchTruncation) {
  const std::string head = intRecord(7) + batchFrame(3);
  auto expectTruncated = [&](const std::string &log) {
    auto r = decode(log);
    EXPECT_TRUE(r.truncated) << log;
    EXPECT_FALSE(r.error.has_value()) << log;
    return r;
  };
  // Right after the batch frame: no shot ran.
  auto r = expectTruncated(head);
  ASSERT_EQ(r.records.size(), 2u);
  EXPECT_EQ(r.records[1].value.i, 3);
  EXPECT_TRUE(r.records[1].value.shots.empty());

  // Between shots, the finished shot stays as it ended.
  r = expectTruncated(head + shotBegin(0) + intRecord(1) + shotEnd());
  ASSERT_EQ(r.records[1].value.shots.size(), 1u);
  EXPECT_TRUE(r.records[1].value.shots[0].succeeded);

  // Inside a shot, the shot keeps its complete records and did not succeed,
  // even when it published nothing.
  r = expectTruncated(head + shotBegin(0) + intRecord(1) + intRecord(2));
  ASSERT_EQ(r.records[1].value.shots.size(), 1u);
  EXPECT_FALSE(r.records[1].value.shots[0].succeeded);
  EXPECT_EQ(r.records[1].value.shots[0].records.size(), 2u);
  r = expectTruncated(head + shotBegin(0));
  ASSERT_EQ(r.records[1].value.shots.size(), 1u);
  EXPECT_FALSE(r.records[1].value.shots[0].succeeded);

  // A record cut in the middle is not included, and neither are the lines of
  // a marker.
  r = expectTruncated(head + shotBegin(0) + intRecord(1) + env());
  EXPECT_EQ(r.records[1].value.shots[0].records.size(), 1u);
  r = expectTruncated(head + shotBegin(0) + intRecord(1) +
                      "OUTPUT\tTUPLE\t1\tcudaq.shot.end.v1\n");
  EXPECT_FALSE(r.records[1].value.shots[0].succeeded);
  expectTruncated("OUTPUT\tTUPLE\t1\tcudaq.batch.v1\n");

  // Inside a nested batch.
  r = expectTruncated(head + shotBegin(0) + batchFrame(2) + shotBegin(0) +
                      intRecord(1));
  auto &inner = r.records[1].value.shots[0].records[0].value;
  ASSERT_EQ(inner.shots.size(), 1u);
  EXPECT_FALSE(inner.shots[0].succeeded);
  EXPECT_EQ(inner.shots[0].records.size(), 1u);

  // The last requested shot ends the batch.
  r = decode(head + shotBegin(0) + shotEnd() + shotBegin(1) + shotEnd() +
             shotBegin(2) + shotEnd());
  EXPECT_TRUE(r.ok());
}

CUDAQ_TEST(RecordDecoder, malformedBatches) {
  auto bad = [&](const std::string &log) {
    auto r = decode(log);
    EXPECT_TRUE(r.error.has_value()) << log;
    EXPECT_FALSE(r.truncated) << log;
  };
  bad("OUTPUT\tTUPLE\t2\tcudaq.batch.v1\nOUTPUT\tINT\t1\n"); // wrong size
  bad("OUTPUT\tTUPLE\t1\tcudaq.batch.v1:x\nOUTPUT\tINT\t0\n");
  bad(batchFrame(-1));
  bad("OUTPUT\tTUPLE\t1\tcudaq.batch.v1\nOUTPUT\tBOOL\ttrue\n");
  bad("OUTPUT\tTUPLE\t1\tcudaq.batch.v1\nOUTPUT\tINT\tabc\n");
  bad(batchFrame(1) + intRecord(1));             // record, not a shot
  bad(batchFrame(1) + shotBegin(1) + shotEnd()); // index is out of order
  bad(batchFrame(2) + shotBegin(0) + shotEnd() + shotBegin(0));
  bad(batchFrame(1) + shotBegin(0) + shotBegin(0)); // shot inside a shot
  bad(batchFrame(1) + shotBegin(0) + shotEnd() + shotBegin(1)); // too many
  bad(shotBegin(0)); // outside a batch
  bad(shotEnd());
  bad(batchFrame(1) + shotBegin(0) + "OUTPUT\tINT\t1\n");
  bad(batchFrame(1) + shotBegin(0) +
      "OUTPUT\tTUPLE\t1\tcudaq.shot.end.v1\nOUTPUT\tBOOL\ttrue\n");
  // The markers cannot appear inside a value.
  for (const std::string &marker : {batchFrame(0), shotBegin(0), shotEnd()}) {
    auto r = decode(intRecord(1) + env() + "OUTPUT\tTUPLE\t1\n" + marker);
    ASSERT_TRUE(r.error.has_value()) << marker;
    EXPECT_EQ(r.records.size(), 1u);
  }
  // A failure keeps the earlier records and shots.
  auto r = decode(batchFrame(2) + shotBegin(0) + intRecord(1) + shotEnd() +
                  shotBegin(2));
  ASSERT_TRUE(r.error.has_value());
  ASSERT_EQ(r.records.size(), 1u);
  EXPECT_EQ(r.records[0].value.shots.size(), 1u);
}

CUDAQ_TEST(RecordDecoder, batchNestingIsLimited) {
  auto nested = [](std::size_t levels) {
    std::string log;
    for (std::size_t k = 0; k < levels; ++k)
      log += batchFrame(1) + shotBegin(0);
    log += batchFrame(0);
    for (std::size_t k = 0; k < levels; ++k)
      log += shotEnd();
    return log;
  };
  // The innermost batch is at level `levels`, counting from zero.
  EXPECT_TRUE(decode(nested(maxNesting - 1)).ok());
  EXPECT_TRUE(decode(nested(maxNesting)).error.has_value());
}

CUDAQ_TEST(RecordDecoder, errorKeepsEarlierRecords) {
  auto r = decode(env() + "OUTPUT\tINT\t1\n" + "OUTPUT\tTUPLE\t1\tother\n");
  ASSERT_TRUE(r.error.has_value());
  EXPECT_EQ(r.records.size(), 1u);
}

CUDAQ_TEST(RecordDecoder, envelopeInsidePayloadIsMalformed) {
  const std::string complete = env() + "OUTPUT\tINT\t1\n";
  for (const std::string_view payload : {"", "OUTPUT\tARRAY\t1\n"}) {
    auto r = decode(complete + env() + std::string(payload) + env("next") +
                    "OUTPUT\tINT\t2\n");
    EXPECT_FALSE(r.truncated);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->find("unexpected record envelope"), std::string::npos);
    ASSERT_EQ(r.records.size(), 1u);
    EXPECT_EQ(r.records.front().value.i, 1);
  }
}

CUDAQ_TEST(RecordDecoder, lineLengthIsLimited) {
  const std::string prefix = "OUTPUT\tINT\t1\t";
  const std::string line =
      prefix + std::string(maxLineBytes - prefix.size(), 'x');
  const std::string complete = env() + line + "\n";
  EXPECT_TRUE(decode(complete).ok());
  for (const std::string_view suffix : {"x", "x\n"}) {
    auto r = decode(complete + env() + line + std::string(suffix));
    EXPECT_FALSE(r.truncated);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->find("size limit"), std::string::npos);
    EXPECT_EQ(r.records.size(), 1u);
  }
}

CUDAQ_TEST(RecordDecoder, malformedFieldsHaveBoundedDiagnostics) {
  const std::string complete = env() + "OUTPUT\tINT\t1\n";
  const std::string excessiveFields =
      "OUTPUT\tINT\t1\t" + std::string(4096, '\t');
  const std::string invalidInteger = "OUTPUT\tINT\t" + std::string(4096, 'x');
  for (const auto &line : {excessiveFields, invalidInteger}) {
    auto r = decode(complete + env() + line + "\n");
    ASSERT_TRUE(r.error.has_value());
    EXPECT_LT(r.error->size(), 128u);
    EXPECT_TRUE(r.error->ends_with("at line 4"));
    EXPECT_EQ(r.records.size(), 1u);
  }
}

CUDAQ_TEST(RecordDecoder, allocationBudgetKeepsEarlierRecords) {
  const std::string complete = env() + "OUTPUT\tINT\t1\n";
  auto expectLimit = [&](const std::string &next, std::size_t budget) {
    auto r = decode(complete + next, budget);
    ASSERT_TRUE(r.error.has_value());
    EXPECT_NE(r.error->find("allocation budget"), std::string::npos);
    EXPECT_FALSE(r.truncated);
    ASSERT_EQ(r.records.size(), 1u);
    EXPECT_EQ(r.records.front().value.i, 1);
  };
  EXPECT_TRUE(decode(complete, sizeof(Record)).ok());
  expectLimit(complete, 2 * sizeof(Record));
  EXPECT_TRUE(decode(complete + complete, 3 * sizeof(Record)).ok());
  expectLimit(env() + "OUTPUT\tARRAY\t2\n"
                      "OUTPUT\tINT\t2\n"
                      "OUTPUT\tINT\t3\n",
              sizeof(Record) + 2 * sizeof(Value));
  expectLimit(env(std::string(1024, 'x')) + "OUTPUT\tINT\t2\n",
              3 * sizeof(Record));
}

CUDAQ_TEST(RecordDecoder, declaredCountDoesNotAllocateStorage) {
  auto r = decode(env() + "OUTPUT\tARRAY\t18446744073709551615\n",
                  /*allocationBudget=*/0);
  EXPECT_TRUE(r.truncated);
  EXPECT_FALSE(r.error.has_value());
  EXPECT_TRUE(r.records.empty());
}

//===----------------------------------------------------------------------===//
// What NVQIR writes
//===----------------------------------------------------------------------===//

extern "C" {
void __quantum__rt__tuple_record_output(std::uint64_t, const char *);
void __quantum__rt__array_record_output(std::uint64_t, const char *);
void __quantum__rt__double_record_output(double, const char *);
void __quantum__rt__int_record_output(std::int64_t, const char *);
void __quantum__rt__batch(void (*)(void *), void *, std::int64_t);
}

namespace nvqir {
CircuitSimulator *getCircuitSimulatorInternal();
}
extern "C" void __nvqir__setCircuitSimulator(nvqir::CircuitSimulator *);
extern "C" nvqir::CircuitSimulator *getCircuitSimulator_qpp();

CUDAQ_TEST(RecordDecoder, nvqirDoublesRoundTrip) {
  __nvqir__setCircuitSimulator(getCircuitSimulator_qpp());
  auto *sim = nvqir::getCircuitSimulatorInternal();
  sim->outputLog.clear();
  // Doubles are written with the fewest digits that read back exactly, inside
  // a record or not.
  __quantum__rt__double_record_output(0.1, "f64");
  __quantum__rt__double_record_output(3.14159265358979, "f64");
  __quantum__rt__double_record_output(1.0 / 3.0, "f64");
  EXPECT_EQ(sim->outputLog, "OUTPUT\tDOUBLE\t0.1\tf64\n"
                            "OUTPUT\tDOUBLE\t3.14159265358979\tf64\n"
                            "OUTPUT\tDOUBLE\t0.3333333333333333\tf64\n");
  sim->outputLog.clear();

  const double values[] = {0.1,
                           3.14159265358979,
                           1.0 / 3.0,
                           -0.0,
                           1e-300,
                           std::numeric_limits<double>::denorm_min(),
                           std::numeric_limits<double>::max(),
                           std::numeric_limits<double>::lowest(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
  __quantum__rt__tuple_record_output(1, "cudaq.record.v1:values");
  __quantum__rt__array_record_output(std::size(values), "array");
  for (double v : values)
    __quantum__rt__double_record_output(v, "f64");

  auto r = decode(sim->outputLog);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 1u);
  EXPECT_EQ(r.records[0].label, "values");
  auto &items = r.records[0].value.items;
  ASSERT_EQ(items.size(), std::size(values));
  for (std::size_t i = 0; i < items.size(); ++i) {
    EXPECT_EQ(items[i].d, values[i]) << i;
    EXPECT_EQ(std::signbit(items[i].d), std::signbit(values[i])) << i;
  }
  sim->outputLog.clear();
}

//===----------------------------------------------------------------------===//
// Batches run by the simulator
//===----------------------------------------------------------------------===//

namespace {
/// The state of the kernel frame a launch runs its kernel in. Errors that the
/// simulator defers are kept here.
struct KernelFrame {
  cudaq::ExecutionContext ctx{"launch"};
  KernelFrame() {
    ctx.inKernelLaunch = true;
    cudaq::detail::setExecutionContext(&ctx);
  }
  ~KernelFrame() { cudaq::detail::resetExecutionContext(); }
  void deferError() {
    ctx.deferredKernelException =
        std::make_exception_ptr(std::runtime_error("kernel error"));
  }
  bool deferred() const { return !!ctx.deferredKernelException; }
};

nvqir::CircuitSimulator *freshSimulator() {
  __nvqir__setCircuitSimulator(getCircuitSimulator_qpp());
  auto *sim = nvqir::getCircuitSimulatorInternal();
  sim->outputLog.clear();
  return sim;
}

void recordInt(const char *label, int value) {
  __quantum__rt__tuple_record_output(
      1, (std::string("cudaq.record.v1:") + label).c_str());
  __quantum__rt__int_record_output(value, "i32");
}
} // namespace

CUDAQ_TEST(RecordDecoder, simulatorBatchRunsShotsInOrder) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  struct Counter {
    int next = 0;
  } counter;
  recordInt("before", -1);
  __quantum__rt__batch(
      [](void *args) {
        auto *c = static_cast<Counter *>(args);
        recordInt("shot", c->next++);
        recordInt("again", 10);
      },
      &counter, 3);
  recordInt("after", -2);
  EXPECT_EQ(counter.next, 3);
  EXPECT_FALSE(frame.deferred());

  auto r = decode(sim->outputLog);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 3u);
  EXPECT_EQ(r.records[0].value.i, -1);
  EXPECT_EQ(r.records[2].value.i, -2);
  auto &batch = r.records[1].value;
  ASSERT_EQ(batch.kind, Kind::Batch);
  EXPECT_EQ(batch.i, 3);
  ASSERT_EQ(batch.shots.size(), 3u);
  for (std::size_t k = 0; k < 3; ++k) {
    EXPECT_EQ(batch.shots[k].index, k);
    EXPECT_TRUE(batch.shots[k].succeeded);
    ASSERT_EQ(batch.shots[k].records.size(), 2u);
    EXPECT_EQ(batch.shots[k].records[0].label, "shot");
    EXPECT_EQ(batch.shots[k].records[0].value.i, static_cast<std::int64_t>(k));
    EXPECT_EQ(batch.shots[k].records[1].value.i, 10);
  }
  sim->outputLog.clear();
}

CUDAQ_TEST(RecordDecoder, simulatorBatchesNestAndAnEmptyBatchRunsNothing) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  int innerRuns = 0;
  __quantum__rt__batch(
      [](void *args) {
        auto *runs = static_cast<int *>(args);
        recordInt("outer", 1);
        __quantum__rt__batch(
            [](void *a) {
              ++*static_cast<int *>(a);
              recordInt("inner", 2);
            },
            args, 2);
        // A batch of no executions runs nothing.
        __quantum__rt__batch([](void *) { FAIL(); }, nullptr, 0);
        (void)runs;
      },
      &innerRuns, 2);
  EXPECT_EQ(innerRuns, 4);

  auto r = decode(sim->outputLog);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 1u);
  auto &shots = r.records[0].value.shots;
  ASSERT_EQ(shots.size(), 2u);
  for (auto &shot : shots) {
    EXPECT_TRUE(shot.succeeded);
    ASSERT_EQ(shot.records.size(), 3u);
    EXPECT_EQ(shot.records[0].label, "outer");
    EXPECT_EQ(shot.records[1].value.kind, Kind::Batch);
    EXPECT_EQ(shot.records[1].value.shots.size(), 2u);
    EXPECT_EQ(shot.records[2].value.kind, Kind::Batch);
    EXPECT_EQ(shot.records[2].value.i, 0);
    EXPECT_TRUE(shot.records[2].value.shots.empty());
  }
  sim->outputLog.clear();
}

CUDAQ_TEST(RecordDecoder, simulatorBatchFailureIsLocalToItsShot) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  struct Shots {
    int run = 0;
    KernelFrame *frame;
  } shots{0, &frame};
  __quantum__rt__batch(
      [](void *args) {
        auto *s = static_cast<Shots *>(args);
        recordInt("before", s->run);
        if (s->run++ == 1)
          s->frame->deferError();
        // The kernel keeps running after the error, but has no effect.
        recordInt("after", s->run);
      },
      &shots, 3);
  recordInt("outside", 7);
  // The error belonged to the shot and is gone.
  EXPECT_FALSE(frame.deferred());

  auto r = decode(sim->outputLog);
  ASSERT_TRUE(r.ok()) << r.error.value_or("");
  ASSERT_EQ(r.records.size(), 2u);
  EXPECT_EQ(r.records[1].value.i, 7);
  auto &s = r.records[0].value.shots;
  ASSERT_EQ(s.size(), 3u);
  EXPECT_TRUE(s[0].succeeded);
  EXPECT_EQ(s[0].records.size(), 2u);
  // The failed shot keeps only what it published before the failure.
  EXPECT_FALSE(s[1].succeeded);
  ASSERT_EQ(s[1].records.size(), 1u);
  EXPECT_EQ(s[1].records[0].label, "before");
  EXPECT_TRUE(s[2].succeeded);
  EXPECT_EQ(s[2].records.size(), 2u);
  sim->outputLog.clear();
}

CUDAQ_TEST(RecordDecoder, simulatorBatchStartedAfterAnErrorKeepsTheError) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  frame.deferError();
  __quantum__rt__batch([](void *) { FAIL(); }, nullptr, 2);
  EXPECT_TRUE(frame.deferred());
  EXPECT_TRUE(sim->outputLog.empty());
  // Nothing is written after an error, whether in a batch or not.
  recordInt("lost", 1);
  EXPECT_TRUE(sim->outputLog.empty());
  frame.ctx.deferredKernelException = nullptr;
}

CUDAQ_TEST(RecordDecoder, simulatorBatchRejectsNegativeCount) {
  auto *sim = freshSimulator();
  {
    KernelFrame frame;
    __quantum__rt__batch([](void *) { FAIL(); }, nullptr, -1);
    EXPECT_TRUE(frame.deferred());
    EXPECT_TRUE(sim->outputLog.empty());
    frame.ctx.deferredKernelException = nullptr;
  }
  // Outside a kernel frame the error is thrown.
  EXPECT_THROW(__quantum__rt__batch([](void *) { FAIL(); }, nullptr, -1),
               std::runtime_error);
}

CUDAQ_TEST(RecordDecoder, simulatorBatchFailureDoesNotDisturbTheCaller) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  // The caller holds a qubit in |1> while the batch runs.
  auto held = sim->allocateQubit();
  sim->x(held);
  struct Shots {
    int run = 0;
    KernelFrame *frame;
    std::vector<bool> bits;
  } shots{0, &frame, {}};
  __quantum__rt__batch(
      [](void *args) {
        auto *s = static_cast<Shots *>(args);
        auto *sim = nvqir::getCircuitSimulatorInternal();
        auto q = sim->allocateQubit();
        if (s->run++ == 0) {
          // The shot queues a gate, fails, and ends without applying it.
          sim->x(q);
          s->frame->deferError();
        } else {
          s->bits.push_back(sim->mz(q));
        }
        sim->deallocate(q);
      },
      &shots, 3);
  EXPECT_FALSE(frame.deferred());
  // The next shots start in |0>. A gate queued before the error is dropped, not
  // applied to a later shot.
  EXPECT_EQ(shots.bits, (std::vector<bool>{false, false}));
  // The caller's qubit is untouched.
  EXPECT_TRUE(sim->mz(held));
  sim->deallocate(held);
  sim->outputLog.clear();
}

CUDAQ_TEST(RecordDecoder, simulatorBatchReleasesTheQubitsOfEachShot) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  auto held = sim->allocateQubit();
  struct Shots {
    int run = 0;
    KernelFrame *frame;
  } shots{0, &frame};
  __quantum__rt__batch(
      [](void *args) {
        auto *s = static_cast<Shots *>(args);
        auto *sim = nvqir::getCircuitSimulatorInternal();
        // Allocate and release, as a kernel does, also in a nested batch and in
        // a shot that fails.
        auto q = sim->allocateQubit();
        if (s->run++ == 1)
          s->frame->deferError();
        __quantum__rt__batch(
            [](void *) {
              auto *sim = nvqir::getCircuitSimulatorInternal();
              sim->deallocate(sim->allocateQubit());
            },
            nullptr, 2);
        sim->deallocate(q);
      },
      &shots, 3);
  EXPECT_FALSE(frame.deferred());
  // Every qubit of the batch was released: the next allocation reuses the index
  // right after the caller's, and the caller's qubit is still allocated.
  auto next = sim->allocateQubit();
  EXPECT_EQ(next, held + 1);
  sim->deallocate(next);
  sim->deallocate(held);
  sim->outputLog.clear();
}

CUDAQ_TEST(RecordDecoder, launchReleasesTheQubitsAKernelDeallocates) {
  auto *sim = freshSimulator();
  KernelFrame frame;
  for (int i = 0; i < 3; ++i)
    sim->deallocate(sim->allocateQubit());
  auto next = sim->allocateQubit();
  EXPECT_EQ(next, 0u);
  sim->deallocate(next);
}
