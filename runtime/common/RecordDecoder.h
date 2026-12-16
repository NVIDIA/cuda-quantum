/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// Decoder for the explicit `record` output stream.
///
/// An explicit record is written to the output log as a one-element tuple, the
/// envelope, followed by the recorded value encoded with the QIR-style record
/// output calls. The envelope's label is `cudaq.record.v1`, or, when the record
/// has a user label, `cudaq.record.v1:` followed by the percent-encoded label.
/// The decoder rebuilds each value from the kinds and element counts of its
/// lines; the order of the records is the order of their envelopes.
///
/// A batch is written as a frame, a one-element tuple labeled
/// `cudaq.batch.v1` holding the requested number of shots, followed by those
/// shots in order. Each shot starts with a one-element tuple labeled
/// `cudaq.shot.v1` holding its index, then holds any records and batches, and
/// ends with a one-element tuple labeled `cudaq.shot.end.v1` holding its
/// status: 0 for a shot that succeeded. A batch ends with its last requested
/// shot.

namespace cudaq::records {

/// Label of the envelope, with the encoding version. Must match
/// `cudaq::opt::RecordEnvelopeLabel` in the compiler.
inline constexpr std::string_view envelopeLabel = "cudaq.record.v1";

/// Labels of the batch and shot lines. They are written by the code that
/// runs the batch, and cannot appear inside a record's value.
inline constexpr std::string_view batchLabel = "cudaq.batch.v1";
inline constexpr std::string_view shotLabel = "cudaq.shot.v1";
inline constexpr std::string_view shotEndLabel = "cudaq.shot.end.v1";

/// The deepest nesting that the decoder accepts, both for tuples and arrays
/// in a record, where the envelope is the first level, and for batches.
inline constexpr std::size_t maxNesting = 64;

/// Maximum number of bytes in a log line, excluding its newline.
inline constexpr std::size_t maxLineBytes = 64 * 1024;

/// Default budget for decoded vector and label storage, measured in bytes.
inline constexpr std::size_t defaultAllocationBudget = 64 * 1024 * 1024;

struct Shot;

/// An owning classical value, or a batch.
struct Value {
  /// Which member holds the value. Int holds an integer as a 64-bit two's
  /// complement value; Tuple and Array hold `items`; Batch holds the requested
  /// number of shots in `i` and the shots that were run in `shots`.
  enum class Kind { Bool, Int, Float, Tuple, Array, Batch };
  Kind kind = Kind::Bool;
  bool b = false;
  std::int64_t i = 0;
  double d = 0.0;
  std::vector<Value> items;
  std::vector<Shot> shots;
};

struct Record {
  /// Unset for a batch.
  std::optional<std::string> label;
  Value value;
};

/// One execution of a batch.
struct Shot {
  /// Position in the batch.
  std::size_t index = 0;
  /// The shot ended with status 0. A shot whose end is missing did not.
  bool succeeded = false;
  /// Complete records, in the order they were produced.
  std::vector<Record> records;
};

struct DecodeResult {
  /// Complete records, in the order they were produced.
  std::vector<Record> records;
  /// The log ended inside a record, a batch frame, or a shot. The partial
  /// record is not included; a partial batch is, with its last shot marked as
  /// not succeeded.
  bool truncated = false;
  /// Set when the log is malformed or exceeds a decoding limit. Decoding stops
  /// at that point and `records` holds the complete records before it.
  std::optional<std::string> error;

  bool ok() const { return !truncated && !error; }
};

/// Decode the output log of one execution with the default allocation budget.
DecodeResult decode(std::string_view log);

/// Decode with a byte budget for decoder-owned vector and label storage.
DecodeResult decode(std::string_view log, std::size_t allocationBudget);

} // namespace cudaq::records
