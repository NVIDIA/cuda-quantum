/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once
/// What the daqiri bridge's device hooks read (device memory), and the host
/// helpers of daqiri_bridge_device.cu.  Pointers are device views: the RX
/// ring (the datagram link's pinned ring, through its device pointer), the
/// mapped pinned TX ring and flag arrays.
#include "cudaq/realtime/device_code/device_code.h"
#include <cstdint>

struct daqiri_dev_ctx {
  std::uint8_t *rx_data;
  std::uint8_t *tx_data;
  volatile std::uint64_t *rx_flags;
  volatile std::uint64_t *tx_flags;
  std::uint32_t num_slots;
  std::uint32_t slot_size;
  std::uint32_t cursor; ///< next RX slot the kernel expects
  std::uint32_t pad;
};

extern "C" {
int daqiri_bridge_device_code(cudaq_device_image_t *image);
daqiri_dev_ctx *
daqiri_bridge_device_ctx_create(const daqiri_dev_ctx *host_copy);
void daqiri_bridge_device_ctx_destroy(daqiri_dev_ctx *d);
}
