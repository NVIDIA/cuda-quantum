/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file ring_client.h
/// @brief Drive a connected caller's rings: post requests into the TX ring and
///        take responses from the RX ring.
///
/// The rings are everything a caller and its service share, so they are the
/// whole message surface: a test, or a replay engine, needs a connected caller
/// and this, and no server process.
///
/// Both rings are strict FIFO, so one cursor per ring is all the state there
/// is.  The two advance independently: a request the service drops consumes a
/// TX slot and produces no RX slot.
///
/// From the caller's side `tx` carries requests and `rx` responses.  Only the
/// `_host` views of the `cudaq_ringbuffer_t` are read.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/testing/rpc_frame.h"
#include "cudaq/realtime/testing/test_utils.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>

namespace cudaq::realtime::testing {

class RingClient {
public:
  /// Drive `rings`, `num_slots` slots each.  `max_args` bounds a request's
  /// argument bytes; it defaults to, and is capped at, the TX stride less the
  /// request header.  Set it lower for a service that reads less than its slot
  /// holds (gpu_roce sizes its frames from `--payload-size`).
  RingClient(const cudaq_ringbuffer_t &rings, std::uint32_t num_slots,
             std::optional<std::size_t> max_args = std::nullopt);

  /// Frame a request into the next TX slot and publish it.  Returns false, with
  /// nothing published, when `args` is longer than `max_args()`.
  bool post(const RequestFields &fields, std::string_view args);

  /// The primitives `post` is built on, for a caller that frames its own
  /// bytes: the next TX slot, cleared to zero, and publishing it, which
  /// advances the TX cursor.
  std::uint8_t *next_request_slot();
  void publish_request();

  /// Wait up to `timeout` for the next RX slot.  Returns its first byte, or
  /// `nullptr` on timeout.  The slot stays claimed until `release_response()`.
  const std::uint8_t *wait_response(std::chrono::milliseconds timeout);

  /// Release the next RX slot and advance the RX cursor.
  void release_response();

  /// Whether the next RX slot holds a response, without waiting: one look at
  /// its flag, for a caller polling several rings at once.
  bool response_ready() const;

  /// Whether the next RX slot stays empty for `window`.
  bool rx_stays_empty(std::chrono::milliseconds window) const;

  std::uint32_t tx_cursor() const { return tx_cursor_; }
  std::uint32_t rx_cursor() const { return rx_cursor_; }
  std::uint32_t num_slots() const { return num_slots_; }
  std::size_t max_args() const { return max_args_; }

private:
  std::uint64_t tx_flags() const {
    return reinterpret_cast<std::uint64_t>(rings_.tx_flags_host);
  }
  std::uint64_t rx_flags() const {
    return reinterpret_cast<std::uint64_t>(rings_.rx_flags_host);
  }
  std::uint8_t *tx_slot() const {
    return slot_data(reinterpret_cast<std::uint64_t>(rings_.tx_data_host),
                     tx_cursor_, rings_.tx_stride_sz);
  }

  cudaq_ringbuffer_t rings_;
  std::uint32_t num_slots_;
  std::size_t max_args_;
  std::uint32_t tx_cursor_ = 0;
  std::uint32_t rx_cursor_ = 0;
};

inline RingClient::RingClient(const cudaq_ringbuffer_t &rings,
                              std::uint32_t num_slots,
                              std::optional<std::size_t> max_args)
    : rings_(rings), num_slots_(num_slots) {
  const std::size_t capacity = rings.tx_stride_sz > sizeof(RPCHeader)
                                   ? rings.tx_stride_sz - sizeof(RPCHeader)
                                   : 0;
  max_args_ = std::min(max_args.value_or(capacity), capacity);
}

inline bool RingClient::post(const RequestFields &fields,
                             std::string_view args) {
  if (args.size() > max_args_)
    return false;
  write_request(next_request_slot(), rings_.tx_stride_sz, fields, args);
  publish_request();
  return true;
}

inline std::uint8_t *RingClient::next_request_slot() {
  std::uint8_t *slot = tx_slot();
  std::memset(slot, 0, rings_.tx_stride_sz);
  return slot;
}

inline void RingClient::publish_request() {
  store_flag(tx_flags(), tx_cursor_,
             reinterpret_cast<std::uint64_t>(tx_slot()));
  tx_cursor_ = (tx_cursor_ + 1) % num_slots_;
}

inline const std::uint8_t *
RingClient::wait_response(std::chrono::milliseconds timeout) {
  if (!wait_for_flag(rx_flags(), rx_cursor_, timeout))
    return nullptr;
  return slot_data(reinterpret_cast<std::uint64_t>(rings_.rx_data_host),
                   rx_cursor_, rings_.rx_stride_sz);
}

inline void RingClient::release_response() {
  store_flag(rx_flags(), rx_cursor_, 0);
  rx_cursor_ = (rx_cursor_ + 1) % num_slots_;
}

inline bool RingClient::response_ready() const {
  return load_flag(rx_flags(), rx_cursor_) != 0;
}

inline bool RingClient::rx_stays_empty(std::chrono::milliseconds window) const {
  return !wait_for_flag(rx_flags(), rx_cursor_, window);
}

} // namespace cudaq::realtime::testing
