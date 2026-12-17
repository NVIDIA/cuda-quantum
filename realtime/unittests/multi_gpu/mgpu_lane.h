/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file mgpu_lane.h
/// @brief One lane of the multi-GPU tests: a test server serving the `mgpu`
///        handler on one GPU through one gpu_roce bridge, and the cpu_roce
///        caller the test drives it with, on the RoCE port next to that GPU.
///
/// The bring-up is `bring_up_gpu_roce`
/// (cudaq/realtime/testing/links/gpu_roce_link.h) as is, with one interim
/// difference, an API gap (GAPS_REALTIME.md G9): neither the test server nor
/// `LinkConfig` selects a GPU, and the link passes `--gpu=0`, so the server
/// is started with CUDA_VISIBLE_DEVICES set to the lane's GPU UUID, which
/// makes that GPU its device 0.  The test process itself makes no CUDA call,
/// so the variable only reaches the server.

#include "mgpu_protocol.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/testing/links/gpu_roce_link.h"
#include "cudaq/realtime/testing/links/link_config.h"
#include "cudaq/realtime/testing/roce_probe.h"
#include "cudaq/realtime/testing/service_link.h"
#include <cstdlib>
#include <string>

namespace mgpu {

using cudaq::realtime::testing::RoceEndpoint;

struct Lane {
  cudaq::realtime::testing::ServiceLink link;
  int gpu = -1;
  std::string uuid; ///< "GPU-..." as nvidia-smi prints it

  /// Whether the next response is in, without waiting.
  bool response_ready() { return link.ring().response_ready(); }
};

/// Start the server on GPU `lane.uuid`, in dispatch shape `kernel_type`, and
/// connect a caller to it on `port`.  Returns false, with `error` set, at the
/// first step that fails.
inline bool bring_up_lane(Lane &lane, const std::string &server_binary,
                          const RoceEndpoint &port,
                          cudaq_kernel_type_t kernel_type, std::string &error) {
  using namespace cudaq::realtime::testing;
  const LinkConfig config{server_binary, kernel_type, "",
                          gpu_roce_ring_slots(kSlotSize), kSlotSize};
  const char *previous = std::getenv("CUDA_VISIBLE_DEVICES");
  const std::string saved = previous ? previous : "";
  ::setenv("CUDA_VISIBLE_DEVICES", lane.uuid.c_str(), 1);
  const bool up = bring_up_gpu_roce(lane.link, config, RoceTopology{port, port},
                                    kPayloadSize, error);
  if (previous)
    ::setenv("CUDA_VISIBLE_DEVICES", saved.c_str(), 1);
  else
    ::unsetenv("CUDA_VISIBLE_DEVICES");
  return up;
}

} // namespace mgpu
