/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "run.h"

/// The tab-separated fields of the line of \p text that spans [pos, end).
static std::vector<std::string> fieldsOf(const std::string &text,
                                         std::size_t pos, std::size_t end) {
  std::vector<std::string> fields;
  std::size_t at = pos;
  while (at <= end) {
    auto tab = text.find('\t', at);
    if (tab == std::string::npos || tab > end)
      tab = end;
    fields.push_back(text.substr(at, tab - at));
    at = tab + 1;
  }
  return fields;
}

static bool isScalarRecord(const std::vector<std::string> &fields) {
  return fields.size() >= 3 && fields[0] == "OUTPUT" &&
         (fields[1] == "BOOL" || fields[1] == "INT" || fields[1] == "DOUBLE");
}

/// An `ARRAY` record gives the number of scalar records that follow it.
static bool isArrayRecord(const std::vector<std::string> &fields) {
  return fields.size() >= 3 && fields[0] == "OUTPUT" && fields[1] == "ARRAY";
}

/// The scalar records of \p text, in order. The container records, `ARRAY` and
/// `TUPLE`, only say how the scalars after them are grouped. The values of a
/// vector are the scalars after its `ARRAY` record.
static std::vector<cudaq::detail::LogScalar>
scalarRecords(const std::string &text) {
  std::vector<cudaq::detail::LogScalar> scalars;
  std::size_t pos = 0;
  while (pos < text.size()) {
    auto end = text.find('\n', pos);
    if (end == std::string::npos)
      end = text.size();
    auto fields = fieldsOf(text, pos, end);
    if (isScalarRecord(fields))
      scalars.emplace_back(fields[1], fields[2]);
    pos = end + 1;
  }
  return scalars;
}

/// The shots of a log that marks none of them, found by reading it in turn: a
/// shot of a scalar output is one scalar record, and a shot of a vector output
/// is an `ARRAY` record and the scalar records it counts.
static std::vector<std::vector<cudaq::detail::LogScalar>>
shotsByShape(const std::string &text, cudaq::detail::OutputShape shape,
             std::size_t records) {
  std::vector<std::vector<cudaq::detail::LogScalar>> shots;
  std::size_t pos = 0;
  std::size_t remaining = 0; // elements of the current vector still to read
  while (pos < text.size()) {
    auto end = text.find('\n', pos);
    if (end == std::string::npos)
      end = text.size();
    auto fields = fieldsOf(text, pos, end);
    pos = end + 1;
    if (shape == cudaq::detail::OutputShape::Fixed) {
      // The container records say only how the scalars are grouped.
      if (isScalarRecord(fields)) {
        if (shots.empty() || shots.back().size() == records)
          shots.emplace_back();
        shots.back().emplace_back(fields[1], fields[2]);
      }
      continue;
    }
    if (shape == cudaq::detail::OutputShape::Scalar) {
      if (isScalarRecord(fields))
        shots.push_back({{fields[1], fields[2]}});
      else if (isArrayRecord(fields))
        throw std::runtime_error(
            "the output of the launch has a vector where the kernel logs a "
            "scalar");
      continue;
    }
    if (remaining) {
      if (!isScalarRecord(fields))
        continue;
      shots.back().emplace_back(fields[1], fields[2]);
      --remaining;
    } else if (isArrayRecord(fields)) {
      remaining = std::stoull(fields[2]);
      shots.emplace_back();
    } else if (isScalarRecord(fields)) {
      throw std::runtime_error(
          "the output of the launch has a value that is not in a vector: a "
          "vector output is logged whole, in one call");
    }
  }
  if (shape == cudaq::detail::OutputShape::Fixed && !shots.empty() &&
      shots.back().size() != records)
    throw std::runtime_error(
        "the output of the launch ends inside a value of " +
        std::to_string(records) + " records");
  if (remaining)
    throw std::runtime_error("the output of the launch ends inside a vector: " +
                             std::to_string(remaining) +
                             " element(s) are missing");
  return shots;
}

/// Split the log of a launch into the scalar records of each shot. A shot that
/// ends with a nonzero status has no output and is dropped.
std::vector<std::vector<cudaq::detail::LogScalar>>
cudaq::detail::shotRecords(const cudaq::run_result &log,
                           cudaq::detail::OutputShape shape,
                           std::size_t records) {
  std::vector<std::vector<cudaq::detail::LogScalar>> shots;
  if (!log.shotEnds.empty()) {
    std::size_t begin = 0;
    for (std::size_t end : log.shotEnds) {
      shots.push_back(scalarRecords(log.outputLog.substr(begin, end - begin)));
      begin = end;
    }
    return shots;
  }
  // The shots are framed: `START`, the records, and `END` with a status.
  std::string frame;
  bool inShot = false;
  std::size_t pos = 0;
  while (pos < log.outputLog.size()) {
    auto end = log.outputLog.find('\n', pos);
    if (end == std::string::npos)
      end = log.outputLog.size();
    const std::string line = log.outputLog.substr(pos, end - pos);
    pos = end + 1;
    if (line.rfind("START", 0) == 0) {
      inShot = true;
      frame.clear();
    } else if (line.rfind("END", 0) == 0) {
      if (inShot && line.find_first_not_of("0 \t", 3) == std::string::npos)
        shots.push_back(scalarRecords(frame));
      inShot = false;
    } else if (inShot) {
      frame += line + '\n';
    }
  }
  if (shots.empty() && !log.outputLog.empty() && !inShot &&
      shape != cudaq::detail::OutputShape::Unknown)
    return shotsByShape(log.outputLog, shape, records);
  if (shots.empty() && !log.outputLog.empty() && !inShot)
    throw std::runtime_error(
        "the output of the launch does not say where each shot ends");
  return shots;
}
