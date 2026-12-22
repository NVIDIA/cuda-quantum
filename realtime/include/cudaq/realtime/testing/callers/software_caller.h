/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file software_caller.h
/// @brief The base of every caller implemented in software, as opposed to an
///        FPGA: the end that sends requests to a service and receives its
///        responses.
///
/// Connecting is the only thing that differs between transports, so `connect`
/// is the only virtual function.  A caller takes its options as argument
/// lists, twice: at creation (geometry, device, local address) and at
/// `connect` (the peer).  Two lists, because a caller cannot be told everything
/// up front: the service's endpoint exists only once the service runs.
///
/// Only the concrete caller interprets its options, and strictly: an unknown,
/// repeated, missing or malformed option is an error.  Bridge providers ignore
/// what they do not recognize, which is how a misspelled option once served a
/// default silently.
///
/// The rings are valid from creation until destruction; frames move on them
/// once the caller is connected.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cudaq::realtime::testing {

class SoftwareCaller {
public:
  virtual ~SoftwareCaller() = default;
  SoftwareCaller(const SoftwareCaller &) = delete;
  SoftwareCaller &operator=(const SoftwareCaller &) = delete;

  /// Connect to the service that `args` describe.  Returns false, with `error`
  /// set, on a bad option or a failed connection.
  virtual bool connect(const std::vector<std::string> &args,
                       std::string &error) = 0;

  /// This end's rings: `tx` carries requests and `rx` responses.  Host memory,
  /// so the device and host views hold the same addresses.
  const cudaq_ringbuffer_t &rings() const { return rings_; }
  std::uint32_t num_slots() const { return num_slots_; }

protected:
  SoftwareCaller() = default;

  /// Set by the concrete caller's factory, once its transceiver has rings.
  void set_rings(const cudaq_ringbuffer_t &rings, std::uint32_t num_slots) {
    rings_ = rings;
    num_slots_ = num_slots;
  }

private:
  cudaq_ringbuffer_t rings_{};
  std::uint32_t num_slots_ = 0;
};

/// A caller's rings, from the four host addresses its transceiver reports and
/// the slot stride both rings share.
inline cudaq_ringbuffer_t host_rings(void *rx_flags, void *tx_flags,
                                     void *rx_data, void *tx_data,
                                     std::size_t stride) {
  cudaq_ringbuffer_t rings{};
  rings.rx_flags = static_cast<volatile std::uint64_t *>(rx_flags);
  rings.tx_flags = static_cast<volatile std::uint64_t *>(tx_flags);
  rings.rx_data = static_cast<std::uint8_t *>(rx_data);
  rings.tx_data = static_cast<std::uint8_t *>(tx_data);
  rings.rx_stride_sz = stride;
  rings.tx_stride_sz = stride;
  rings.rx_flags_host = rings.rx_flags;
  rings.tx_flags_host = rings.tx_flags;
  rings.rx_data_host = rings.rx_data;
  rings.tx_data_host = rings.tx_data;
  return rings;
}

/// One argument list, parsed: option name (with its leading `--`) to value.
using CallerOptions = std::map<std::string, std::string, std::less<>>;

/// Parse `args` as `--name=value` tokens whose name is in `allowed`.  Returns
/// false, with `error` set, on a token of another form, an empty value, an
/// unknown name or a repeated one.  Which options are required is the
/// concrete caller's to check.
inline bool
parse_caller_options(const std::vector<std::string> &args,
                     std::initializer_list<std::string_view> allowed,
                     CallerOptions &options, std::string &error) {
  options.clear();
  for (const std::string &arg : args) {
    const std::size_t eq = arg.find('=');
    if (arg.rfind("--", 0) != 0 || eq == std::string::npos || eq == 2 ||
        eq + 1 == arg.size()) {
      error = "malformed option '" + arg + "' (expected --name=value)";
      return false;
    }
    const std::string name = arg.substr(0, eq);
    if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
      error = "unknown option '" + name + "'";
      return false;
    }
    if (!options.emplace(name, arg.substr(eq + 1)).second) {
      error = "repeated option '" + name + "'";
      return false;
    }
  }
  return true;
}

/// `text` as an unsigned number, decimal or `0x` hex, of at most `max`.
/// Returns false when it is anything else.
inline bool parse_caller_number(const std::string &text, std::uint64_t max,
                                std::uint64_t &value) {
  const bool hex = text.rfind("0x", 0) == 0 || text.rfind("0X", 0) == 0;
  const std::string digits = hex ? text.substr(2) : text;
  const auto is_digit = [hex](unsigned char c) {
    return hex ? std::isxdigit(c) != 0 : std::isdigit(c) != 0;
  };
  if (digits.empty() || !std::all_of(digits.begin(), digits.end(), is_digit))
    return false;
  unsigned long long parsed = 0;
  try {
    parsed = std::stoull(digits, nullptr, hex ? 16 : 10);
  } catch (const std::out_of_range &) {
    return false;
  }
  if (parsed > max)
    return false;
  value = parsed;
  return true;
}

/// The value of option `name`, through `parse_caller_number`.  Returns false,
/// with `error` set, when it is missing or malformed.
inline bool caller_option_number(const CallerOptions &options,
                                 std::string_view name, std::uint64_t max,
                                 std::uint64_t &value, std::string &error) {
  const auto it = options.find(name);
  if (it == options.end()) {
    error = "missing option '" + std::string(name) + "'";
    return false;
  }
  if (!parse_caller_number(it->second, max, value)) {
    error = "malformed or out-of-range number in '" + it->first + "=" +
            it->second + "'";
    return false;
  }
  return true;
}

} // namespace cudaq::realtime::testing
