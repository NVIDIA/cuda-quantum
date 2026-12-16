/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "RecordDecoder.h"
#include "RecordLogParser.h"
#include <algorithm>
#include <stdexcept>
#include <utility>

using namespace cudaq::records;

namespace {

struct Line {
  std::string_view type;
  std::string_view value;
  std::string_view label;
};

/// Thrown internally; converted to a DecodeResult.
struct Truncated {};
struct Malformed {
  std::string_view message;
};

class Decoder {
public:
  Decoder(std::string_view log, std::size_t allocationBudget)
      : log(log), remainingAllocationBytes(allocationBudget) {}

  DecodeResult run() {
    DecodeResult result;
    try {
      decodeRecords(result.records, /*depth=*/0);
    } catch (const Truncated &) {
      result.truncated = true;
    } catch (const Malformed &m) {
      result.error =
          std::string(m.message) + " at line " + std::to_string(lineNumber);
    } catch (const std::runtime_error &e) {
      // An invalid number, from the token parsers shared with
      // `RecordLogParser`.
      result.error =
          std::string(e.what()) + " at line " + std::to_string(lineNumber);
    }
    return result;
  }

private:
  // Read the next complete line. At a record boundary running out of lines is
  // the normal end of the log; inside a record it is a truncation.
  bool nextLine(bool atBoundary) {
    if (pos >= log.size()) {
      if (atBoundary)
        return false;
      throw Truncated{};
    }
    ++lineNumber;
    auto remaining = log.substr(pos);
    auto nl = remaining.substr(0, maxLineBytes + 1).find('\n');
    if (nl == std::string_view::npos) {
      if (remaining.size() > maxLineBytes)
        throw Malformed{"output line exceeds the size limit"};
      throw Truncated{};
    }
    pos += nl + 1;
    cur = parseLine(remaining.substr(0, nl));
    return true;
  }

  static Line parseLine(std::string_view text) {
    constexpr std::string_view prefix = "OUTPUT\t";
    if (!text.starts_with(prefix))
      throw Malformed{"malformed output line"};
    text.remove_prefix(prefix.size());
    auto separator = text.find('\t');
    if (separator == std::string_view::npos)
      throw Malformed{"malformed output line"};
    auto type = text.substr(0, separator);
    text.remove_prefix(separator + 1);
    separator = text.find('\t');
    if (separator == std::string_view::npos)
      return {type, text, {}};
    auto label = text.substr(separator + 1);
    if (label.find('\t') != std::string_view::npos)
      throw Malformed{"malformed output line"};
    return {type, text.substr(0, separator), label};
  }

  void chargeAllocation(std::size_t count, std::size_t itemSize = 1) {
    if (count > remainingAllocationBytes / itemSize)
      throw Malformed{"decoded storage exceeds the allocation budget"};
    remainingAllocationBytes -= count * itemSize;
  }

  template <typename T>
  void append(std::vector<T> &items, T &&item) {
    auto capacity = items.capacity();
    if (items.size() == capacity) {
      // Count both buffers during growth. Cap geometric growth by the
      // remaining budget and never reserve from a declared element count.
      auto maxCapacity =
          std::min(items.max_size(), remainingAllocationBytes / sizeof(T));
      if (capacity >= maxCapacity)
        throw Malformed{"decoded storage exceeds the allocation budget"};
      auto growth =
          std::min(std::max(capacity, std::size_t{1}), maxCapacity - capacity);
      auto newCapacity = capacity + growth;
      chargeAllocation(newCapacity, sizeof(T));
      items.reserve(newCapacity);
      chargeAllocation(items.capacity() - newCapacity, sizeof(T));
      remainingAllocationBytes += capacity * sizeof(T);
    }
    items.push_back(std::move(item));
  }

  static int hexDigit(char c) {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    return -1;
  }

  /// Decode the user label carried by an envelope. The compiler's
  /// `encodeLabel` writes control characters and `%` as `%` followed by two
  /// hexadecimal digits; this reverses it.
  std::string decodeLabel(std::string_view s) {
    std::string out;
    if (s.size() > out.capacity()) {
      // Decoding never expands a label. Account for the stored terminator.
      chargeAllocation(s.size() + 1);
      out.reserve(s.size());
      chargeAllocation(out.capacity() - s.size());
    }
    for (std::size_t k = 0; k < s.size(); ++k) {
      if (s[k] != '%') {
        out += s[k];
        continue;
      }
      int hi = s.size() - k >= 3 ? hexDigit(s[k + 1]) : -1;
      int lo = hi >= 0 ? hexDigit(s[k + 2]) : -1;
      if (lo < 0)
        throw Malformed{"invalid percent-encoding in record label"};
      out += static_cast<char>(hi * 16 + lo);
      k += 2;
    }
    return out;
  }

  static bool isEnvelopeLabel(std::string_view label) {
    if (!label.starts_with(envelopeLabel))
      return false;
    auto rest = label.substr(envelopeLabel.size());
    return rest.empty() || rest.front() == ':';
  }

  // Whether `cur` is the one-element tuple that starts or ends a batch or shot.
  bool isMarker(std::string_view label) const {
    return cur.type == "TUPLE" && cur.value == "1" && cur.label == label;
  }

  // Read the integer that follows a marker.
  std::int64_t readMarkerInt() {
    nextLine(/*atBoundary=*/false);
    if (cur.type != "INT")
      throw Malformed{"expected an integer after a batch or shot marker"};
    return cudaq::detail::parseInteger<std::int64_t>(std::string(cur.value));
  }

  // Decode the records and batches of the whole log, at \p depth 0, or of one
  // shot, at the depth of its batch plus one. The records of a shot end at
  // its end marker, which is left in `cur`. Running out of lines is the normal
  // end of the log, but not of a shot.
  void decodeRecords(std::vector<Record> &out, std::size_t depth) {
    while (nextLine(/*atBoundary=*/depth == 0)) {
      if (depth > 0 && isMarker(shotEndLabel))
        return;
      if (isMarker(batchLabel))
        decodeBatch(out, depth);
      else
        append(out, decodeRecord());
    }
  }

  // Decode a batch whose frame is `cur`. The batch is added to \p out before
  // its shots are decoded, so a log that ends early leaves the shots decoded
  // so far.
  void decodeBatch(std::vector<Record> &out, std::size_t depth) {
    if (depth >= maxNesting)
      throw Malformed{"batch nesting limit exceeded"};
    auto requested = readMarkerInt();
    if (requested < 0)
      throw Malformed{"invalid batch size"};
    append(out, Record{});
    Value &batch = out.back().value;
    batch.kind = Value::Kind::Batch;
    batch.i = requested;
    for (std::int64_t index = 0; index < requested; ++index) {
      nextLine(/*atBoundary=*/false);
      if (!isMarker(shotLabel))
        throw Malformed{"expected a shot"};
      if (readMarkerInt() != index)
        throw Malformed{"shots are out of order"};
      append(batch.shots, Shot{static_cast<std::size_t>(index), false, {}});
      Shot &shot = batch.shots.back();
      decodeRecords(shot.records, depth + 1);
      shot.succeeded = readMarkerInt() == 0;
    }
  }

  Record decodeRecord() {
    // The current line must be the envelope: a one-element tuple whose label
    // is the envelope label, optionally followed by `:` and the user label.
    if (cur.type != "TUPLE" || cur.value != "1" || !isEnvelopeLabel(cur.label))
      throw Malformed{"expected a record envelope"};
    auto rest = cur.label.substr(envelopeLabel.size());
    Record rec;
    if (!rest.empty())
      rec.label = decodeLabel(rest.substr(1));
    nextLine(/*atBoundary=*/false);
    rec.value = decodeValue(/*depth=*/1);
    return rec;
  }

  // Decode the value whose first line is `cur`. \p depth counts the containers
  // that enclose it, the envelope included.
  Value decodeValue(std::size_t depth) {
    if (isEnvelopeLabel(cur.label) || cur.label == batchLabel ||
        cur.label == shotLabel || cur.label == shotEndLabel)
      throw Malformed{"unexpected record envelope inside a record"};
    Value v;
    if (cur.type == "BOOL") {
      if (cur.value != "true" && cur.value != "false")
        throw Malformed{"invalid Boolean"};
      v.kind = Value::Kind::Bool;
      v.b = cur.value == "true";
      return v;
    }
    if (cur.type == "INT") {
      v.kind = Value::Kind::Int;
      v.i = cudaq::detail::parseInteger<std::int64_t>(std::string(cur.value));
      return v;
    }
    if (cur.type == "DOUBLE") {
      v.kind = Value::Kind::Float;
      v.d = cudaq::detail::parseFloat<double>(std::string(cur.value));
      return v;
    }
    if (cur.type == "TUPLE" || cur.type == "ARRAY") {
      if (depth + 1 > maxNesting)
        throw Malformed{"record nesting limit exceeded"};
      v.kind = cur.type == "TUPLE" ? Value::Kind::Tuple : Value::Kind::Array;
      std::uint64_t n = cudaq::detail::parseSize(cur.value);
      for (std::uint64_t k = 0; k < n; ++k) {
        nextLine(/*atBoundary=*/false);
        append(v.items, decodeValue(depth + 1));
      }
      return v;
    }
    throw Malformed{"unexpected output type in a record"};
  }

  std::string_view log;
  std::size_t pos = 0;
  std::size_t lineNumber = 0;
  Line cur;
  std::size_t remainingAllocationBytes;
};

} // namespace

DecodeResult cudaq::records::decode(std::string_view log) {
  return decode(log, defaultAllocationBudget);
}

DecodeResult cudaq::records::decode(std::string_view log,
                                    std::size_t allocationBudget) {
  return Decoder(log, allocationBudget).run();
}
