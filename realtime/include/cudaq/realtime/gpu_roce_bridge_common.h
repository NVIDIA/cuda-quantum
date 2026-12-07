/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file gpu_roce_bridge_common.h
/// @brief Header-only bridge skeleton for GpuRoceTransceiver-based RPC
/// dispatch.
///
/// Provides common infrastructure used by all GpuRoceTransceiver bridge tools:
///   - Command-line argument parsing for IB device, peer IP, QP, etc.
///   - GpuRoceTransceiver creation and QP connection
///   - Dispatch kernel wiring via the cudaq host API
///   - Main run loop with diagnostics
///   - Graceful shutdown
///
/// Each concrete bridge tool (generic increment, mock decoder, real decoder)
/// implements a small main() that:
///   1. Parses any tool-specific arguments
///   2. Sets up its RPC function table on the GPU
///   3. Calls bridge_run() with a BridgeConfig struct
///
/// This header is compiled by a standard C++ compiler; all CUDA and
/// GpuRoceTransceiver calls go through C interfaces (cudaq_realtime.h,
/// gpu_roce_wrapper.h).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <cuda_runtime.h>

#include "cudaq/realtime/daemon/bridge/gpu_roce/gpu_roce_doca_transport_ctx.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"

// GpuRoceTransceiver C wrapper (link against gpu_roce_wrapper_bridge static
// library)
#include "cudaq/realtime/daemon/bridge/gpu_roce/gpu_roce_wrapper.h"

namespace cudaq::realtime {

//==============================================================================
// CUDA Error Checking
//==============================================================================

#ifndef BRIDGE_CUDA_CHECK
#define BRIDGE_CUDA_CHECK(call)                                                \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "     \
                << cudaGetErrorString(err) << std::endl;                       \
      return 1;                                                                \
    }                                                                          \
  } while (0)
#endif

//==============================================================================
// Global Signal Handler
//==============================================================================

namespace detail {
inline std::atomic<bool> &bridge_shutdown_flag() {
  static std::atomic<bool> flag{false};
  return flag;
}
inline void bridge_signal_handler(int) { bridge_shutdown_flag() = true; }
} // namespace detail

//==============================================================================
// Bridge Configuration
//==============================================================================

/// @brief Configuration for the bridge's GpuRoceTransceiver and dispatch kernel
/// setup.
struct BridgeConfig {
  // IB / network
  std::string device = "rocep1s0f0"; ///< IB device name
  std::string peer_ip = "10.0.0.2";  ///< FPGA/emulator IP
  std::uint32_t remote_qp = 0x2;     ///< Remote QP number (FPGA default: 2)
  int gpu_id = 0;                    ///< GPU device ID
  int timeout_sec = 60;              ///< Runtime timeout in seconds

  // Ring buffer sizing
  std::uint32_t payload_size = 8; ///< RPC payload size in bytes
  size_t frame_size = 0; ///< Computed: `sizeof(RPCHeader) + payload_size`
  size_t page_size =
      384; ///< Ring buffer slot size (>= frame_size, 128-aligned)
  unsigned num_pages = 64; ///< Number of ring buffer slots

  // QP exchange (emulator mode)
  bool exchange_qp = false;  ///< Use QP exchange protocol
  int exchange_port = 12345; ///< TCP port for QP exchange

  // Forward mode: use GpuRoceTransceiver's built-in forward kernel (echo)
  // instead of separate RX + dispatch + TX kernels.  Useful for baseline
  // latency testing.
  bool forward = false;

  // Unified dispatch mode: single kernel combines RDMA RX, RPC dispatch, and
  // RDMA TX via direct DOCA verbs calls.  Eliminates the inter-kernel flag
  // handoff overhead of the 3-kernel path.  DEVICE_CALL handlers only; they
  // run on the `threads_per_block` block below, as in 3-kernel mode.
  bool unified = false;

  // Dispatch kernel config
  cudaq_function_entry_t *d_function_entries = nullptr; ///< GPU function table
  size_t func_count = 0;                                ///< Number of entries

  /// @brief Dispatch kernel grid configuration (both modes).
  /// One block of `threads_per_block` threads (default 32) is the block every
  /// DEVICE_CALL handler runs on, in unified mode as in 3-kernel mode.
  cudaq_kernel_type_t kernel_type = CUDAQ_KERNEL_REGULAR;
  std::uint32_t num_blocks = 1;
  std::uint32_t threads_per_block = 32;

  /// @brief Pointer to the dispatch kernel launch function.
  /// Default (nullptr): the dispatcher's own, for `kernel_type`.
  cudaq_dispatch_launch_fn_t launch_fn = nullptr;

  /// @brief Optional cleanup callback invoked during shutdown.
  std::function<void()> cleanup_fn;
};

//==============================================================================
// Common Argument Parsing
//==============================================================================

/// @brief Parse common bridge arguments from the command line.
///
/// Recognized flags: `--device=`, `--peer-ip=`, `--remote-qp=`, `--gpu=`,
/// `--timeout=`, `--page-size=`, `--num-pages=`, `--exchange-qp`,
/// `--exchange-port=`, `--threads=`. Unknown flags are silently ignored (so
/// tool-specific flags can co-exist).  Every token is examined, `argv[0]`
/// included: a bridge's create() may be handed only its own options, with no
/// program name in front.
///
/// `--threads=N` sets `threads_per_block`: the block every DEVICE_CALL handler
/// runs on, in unified and 3-kernel mode alike (default 32).
///
/// @param argc Argument count
/// @param argv Argument vector
/// @param [out] config Bridge configuration to populate
inline void parse_bridge_args(int argc, char *argv[], BridgeConfig &config) {
  for (int i = 0; i < argc; i++) {
    std::string arg = argv[i];
    if (arg.find("--device=") == 0)
      config.device = arg.substr(9);
    else if (arg.find("--peer-ip=") == 0)
      config.peer_ip = arg.substr(10);
    else if (arg.find("--remote-qp=") == 0)
      config.remote_qp = std::stoul(arg.substr(12), nullptr, 0);
    else if (arg.find("--gpu=") == 0)
      config.gpu_id = std::stoi(arg.substr(6));
    else if (arg.find("--timeout=") == 0)
      config.timeout_sec = std::stoi(arg.substr(10));
    else if (arg.find("--page-size=") == 0)
      config.page_size = std::stoull(arg.substr(12));
    else if (arg.find("--num-pages=") == 0)
      config.num_pages = std::stoul(arg.substr(12));
    else if (arg == "--exchange-qp")
      config.exchange_qp = true;
    else if (arg.find("--exchange-port=") == 0)
      config.exchange_port = std::stoi(arg.substr(16));
    else if (arg.find("--payload-size=") == 0)
      config.payload_size = std::stoul(arg.substr(15));
    else if (arg == "--forward")
      config.forward = true;
    else if (arg == "--unified")
      config.unified = true;
    else if (arg.find("--threads=") == 0)
      config.threads_per_block = std::stoul(arg.substr(10));
  }

  config.frame_size = sizeof(cudaq::realtime::RPCHeader) + config.payload_size;
}

/// @brief Default dispatch kernel launch wrapper.
///
/// Matches cudaq_dispatch_launch_fn_t signature; delegates to
/// cudaq_launch_dispatch_kernel_regular from libcudaq-realtime.
inline void bridge_launch_dispatch_kernel(
    volatile std::uint64_t *rx_flags, volatile std::uint64_t *tx_flags,
    std::uint8_t *rx_data, std::uint8_t *tx_data, std::size_t rx_stride_sz,
    std::size_t tx_stride_sz, cudaq_function_entry_t *function_table,
    std::size_t func_count, volatile int *shutdown_flag, std::uint64_t *stats,
    std::size_t num_slots, std::uint32_t num_blocks,
    std::uint32_t threads_per_block, cudaStream_t stream) {
  cudaq_launch_dispatch_kernel_regular(
      rx_flags, tx_flags, rx_data, tx_data, rx_stride_sz, tx_stride_sz,
      function_table, func_count, shutdown_flag, stats, num_slots, num_blocks,
      threads_per_block, stream);
}

} // namespace cudaq::realtime
