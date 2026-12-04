/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "qdmi/client.h"
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace cudaq::qdmi {

inline void check(int status, std::string_view action) {
  if (status < QDMI_SUCCESS)
    throw std::runtime_error(std::string(action) + " (QDMI status " +
                             std::to_string(status) + ").");
}

// QDMI returns buffer sizes in bytes, including the terminator for strings.
template <class Container, class Read>
std::optional<Container> query(Read read, std::string_view action) {
  std::size_t size = 0;
  const auto status = read(0, nullptr, &size);
  if (status == QDMI_ERROR_NOTSUPPORTED)
    return std::nullopt;
  check(status, action);
  using Element = typename Container::value_type;
  if (size % sizeof(Element) != 0)
    throw std::runtime_error(std::string(action) + ": misaligned buffer size.");
  Container data;
  data.resize(size / sizeof(Element));
  if (size)
    check(read(size, data.data(), nullptr), action);
  if constexpr (std::is_same_v<Container, std::string>) {
    if (data.empty() || data.back() != '\0')
      throw std::runtime_error(std::string(action) +
                               ": missing string terminator.");
    data.pop_back();
  }
  return data;
}

} // namespace cudaq::qdmi
