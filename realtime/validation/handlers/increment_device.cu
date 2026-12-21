/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file increment_device.cu
/// @brief The `rpc_increment` handler on the device path (`DEVICE_CALL`): the
///        handler, its function-table entry, and both ways of serving it.
///
/// The validation apps call `setup_rpc_increment_function_table`; the test
/// servers serve the entry this file registers (handler_registry.h).
///
/// A source of every executable that serves it, never an archive member:
/// nothing on the host references the handler, so device linking would leave
/// it out, and the registrar with it.
///
/// A DEVICE_CALL entry holds a device-function address, valid only in the
/// module the dispatch kernel runs in.  The 3-kernel dispatch kernel is
/// device-linked into this binary, so it takes the address in this binary's
/// own module, which only device code can read.  The unified kernel is linked
/// at run time into a module of its own, where the dispatcher hands out the
/// address of the handler exported below.

#include "handlers/handler_registry.h"
#include "handlers/increment.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/device_code/device_code.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

using cudaq::realtime::testing::HandlerRegistrar;
namespace increment = cudaq::realtime::testing::increment;

/// @brief Simple RPC handler that increments each byte of the payload by 1.
///
/// Matches the DeviceRPCFunction signature (same two-pointer form as the
/// host-call handler): reads the RPCHeader + payload from rx_slot, writes the
/// incremented payload after the RPCResponse in tx_slot (no overlap) and sets
/// result_len.  The dispatch kernel fills the other response header fields.
__device__ int rpc_increment_handler(const void *rx_slot, void *tx_slot,
                                     std::size_t slot_size) {
  const auto *header = static_cast<const cudaq::realtime::RPCHeader *>(rx_slot);
  const std::uint8_t *in_data =
      reinterpret_cast<const std::uint8_t *>(header + 1);
  auto *response = static_cast<cudaq::realtime::RPCResponse *>(tx_slot);
  std::uint8_t *out_data = reinterpret_cast<std::uint8_t *>(response + 1);
  const std::uint32_t arg_len = header->arg_len;
  const std::uint32_t max_result_len =
      slot_size - sizeof(cudaq::realtime::RPCResponse);
  std::uint32_t len = (arg_len < max_result_len) ? arg_len : max_result_len;
  // Every thread of the dispatch block runs this; each increments its own
  // bytes.
  const std::uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t i = thread; i < len; i += stride)
    out_data[i] = static_cast<std::uint8_t>(in_data[i] + 1);
  if (thread == 0)
    response->result_len = len;
  return 0;
}
CUDAQ_REALTIME_EXPORT_DEVICE_FUNCTION(rpc_increment_handler)

namespace {

__global__ void own_module_address_kernel(void **out) {
  *out = reinterpret_cast<void *>(&rpc_increment_handler);
}

/// The handler's address in this binary's own module, or nullptr.
void *own_module_address() {
  void **d_out = nullptr;
  void *out = nullptr;
  if (cudaMalloc(&d_out, sizeof(void *)) != cudaSuccess)
    return nullptr;
  own_module_address_kernel<<<1, 1>>>(d_out);
  if (cudaMemcpy(&out, d_out, sizeof(out), cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    out = nullptr;
  cudaFree(d_out);
  return out;
}

/// The handler's entry, less the handler address.
cudaq_function_entry_t entry() {
  cudaq_function_entry_t entry{};
  entry.function_id = increment::kFunctionId;
  entry.dispatch_mode = CUDAQ_DISPATCH_DEVICE_CALL;
  // One uint8 array in, one out.  Sizes are left at 0 because the handler is
  // dynamically bounded by arg_len.
  entry.schema.num_args = 1;
  entry.schema.num_results = 1;
  entry.schema.args[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  entry.schema.results[0].type_id = CUDAQ_TYPE_ARRAY_UINT8;
  return entry;
}

cudaq_status_t resolve(cudaq_function_entry_t &entry,
                       cudaq_dispatcher_t *dispatcher,
                       cudaq_kernel_type_t kernel_type) {
  if (kernel_type == CUDAQ_KERNEL_UNIFIED)
    return cudaq_dispatcher_get_device_handler(
        dispatcher, "rpc_increment_handler", &entry.handler.device_fn_ptr);
  entry.handler.device_fn_ptr = own_module_address();
  return entry.handler.device_fn_ptr ? CUDAQ_OK : CUDAQ_ERR_CUDA;
}

const HandlerRegistrar registrar{increment::kName, entry(), &resolve};

} // namespace

/// Fill the device entry `d_entries[0]` for `dispatcher`, whose dispatch
/// kernel is of `kernel_type`: see resolve() for where the address comes from.
extern "C" cudaq_status_t
setup_rpc_increment_function_table(cudaq_function_entry_t *d_entries,
                                   cudaq_dispatcher_t *dispatcher,
                                   cudaq_kernel_type_t kernel_type) {
  cudaq_function_entry_t host_entry = entry();
  const cudaq_status_t status = resolve(host_entry, dispatcher, kernel_type);
  if (status != CUDAQ_OK)
    return status;
  return cudaMemcpy(d_entries, &host_entry, sizeof(host_entry),
                    cudaMemcpyHostToDevice) == cudaSuccess
             ? CUDAQ_OK
             : CUDAQ_ERR_CUDA;
}
