/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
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
/// runs the batch, and cannot appear inside a record's value. Must match
/// `cudaq::opt::BatchFrameLabel`, `ShotBeginLabel` and `ShotEndLabel` in the
/// compiler.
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

namespace detail {

template <typename T>
struct is_std_vector : std::false_type {};
template <typename T, typename A>
struct is_std_vector<std::vector<T, A>> : std::true_type {};

template <typename T>
struct is_std_array : std::false_type {};
template <typename T, std::size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

template <typename T>
struct is_std_tuple : std::false_type {};
template <typename... Ts>
struct is_std_tuple<std::tuple<Ts...>> : std::true_type {};
template <typename A, typename B>
struct is_std_tuple<std::pair<A, B>> : std::true_type {};

template <typename T>
inline constexpr bool always_false = false;

[[noreturn]] inline void recordTypeMismatch(const char *wanted) {
  throw std::runtime_error(std::string("the record cannot be read as ") +
                           wanted);
}

/// Convert a recorded value to \p T, throwing `std::runtime_error` when the
/// value does not have the shape or range of \p T.
template <typename T>
T recordValueAs(const Value &v) {
  using Kind = Value::Kind;
  if constexpr (std::is_same_v<T, bool>) {
    if (v.kind != Kind::Bool)
      recordTypeMismatch("a bool");
    return v.b;
  } else if constexpr (std::is_integral_v<T>) {
    if (v.kind != Kind::Int)
      recordTypeMismatch("an integer");
    // Integers are recorded as two's complement, so an unsigned type also
    // accepts the negative values that are its same-width signed counterpart.
    bool fits = std::in_range<T>(v.i);
    if constexpr (std::is_unsigned_v<T>)
      fits = fits || std::in_range<std::make_signed_t<T>>(v.i);
    if (!fits)
      recordTypeMismatch("an integer of this width");
    return static_cast<T>(v.i);
  } else if constexpr (std::is_floating_point_v<T>) {
    if (v.kind != Kind::Float)
      recordTypeMismatch("a floating-point number");
    return static_cast<T>(v.d);
  } else if constexpr (is_std_vector<T>::value) {
    if (v.kind != Kind::Array)
      recordTypeMismatch("a vector");
    T out;
    out.reserve(v.items.size());
    for (auto &item : v.items)
      out.push_back(recordValueAs<typename T::value_type>(item));
    return out;
  } else if constexpr (is_std_array<T>::value) {
    if (v.kind != Kind::Array || v.items.size() != std::tuple_size_v<T>)
      recordTypeMismatch("an array of this size");
    T out{};
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = recordValueAs<typename T::value_type>(v.items[i]);
    return out;
  } else if constexpr (is_std_tuple<T>::value) {
    if (v.kind != Kind::Tuple || v.items.size() != std::tuple_size_v<T>)
      recordTypeMismatch("a tuple of this size");
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return T{recordValueAs<std::tuple_element_t<I, T>>(v.items[I])...};
    }(std::make_index_sequence<std::tuple_size_v<T>>{});
  } else {
    static_assert(always_false<T>, "unsupported record type");
  }
}

} // namespace detail

/// One record, or a batch, with the label given to `cudaq::record`.
struct Record {
  /// Unset for a batch.
  std::optional<std::string> label;
  Value value;

  /// Read the value as \p T. Supported types are `bool`, integral and
  /// floating-point types, `std::vector`, `std::array`, `std::tuple` and
  /// `std::pair` of these. Throws `std::runtime_error` when the value does not
  /// fit \p T, and always for a batch.
  template <typename T>
  T as() const {
    return detail::recordValueAs<T>(value);
  }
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
