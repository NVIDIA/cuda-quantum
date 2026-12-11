# Building CUDA-Q Realtime from Source

To build the CUDA-Q Realtime source code locally,
fork this repository and follow the instructions (from the `realtime` directory)
to build the code:

```bash
mkdir build && cd build
cmake -G Ninja .. -DCUDAQ_REALTIME_BUILD_TESTS=ON
# Build
ninja 
# Install
ninja install
```

## Requirements

- CMake 4.0+

- CUDA toolkit (12.6+ and 13.0+)

In the above `cmake` command, we enabled unit testing with `-DCUDAQ_REALTIME_BUILD_TESTS=ON`.
To execute those unit tests, run the `ctest` command from the `build` directory:

```bash
# Test CUDA-Q realtime
ctest 
```

Please check out the tests in the `unittests` folder
for more information about these tests.

> **_NOTE:_** The above build instructions and tests only cover
the basic CUDA-Q Realtime library, e.g., the dispatch library
and host API; no networking transport layer is included.

## Using the build script

`realtime/scripts/build_realtime.sh` wraps the steps above: it configures,
builds and installs CUDA-Q Realtime, mirroring the options of the top-level
`scripts/build_cudaq.sh`. Run it from anywhere in the CUDA-Q source tree:

```bash
# Release build, installed into $HOME/.cudaq_realtime
bash realtime/scripts/build_realtime.sh

# Debug build with Address and Undefined Behavior Sanitizers
bash realtime/scripts/build_realtime.sh -c Debug -s
```

## Enable Holoscan Sensor Bridge Support

[Holoscan Sensor Bridge](https://www.nvidia.com/en-us/technologies/holoscan-sensor-bridge/)
(`HSB`) provides a standard API and open-source software that
streams high-speed data directly to GPU memory through FPGA interfaces.

CUDA-Q Realtime supports `HSB`, enabling users to build applications
for realtime coprocessing between FPGA and GPU systems.

### Hardware Requirements

- NVIDIA ConnectX-7/BlueField

- FPGA

### Software Requirements

- `DOCA` version 3.4 with `gpunetio`

Please refer to [the download page](https://developer.nvidia.com/doca-downloads)
to install `DOCA` for your system.

> **_NOTE:_** Please make sure `doca-sdk-gpunetio` is installed along with `doca-all`.

### Build Holoscan Sensor Bridge

To build CUDA-Q Realtime with `HSB`, first, one needs to compile the `HSB` code.

After cloning `HSB` from [GitHub](https://github.com/nvidia-holoscan/holoscan-sensor-bridge),
build it with

```bash
# HSB_DIR is the top-level directory of HSB source code 
cmake -G Ninja -S "$HSB_DIR" -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DHOLOLINK_BUILD_ONLY_NATIVE=OFF \
        -DHOLOLINK_BUILD_PYTHON=OFF \
        -DHOLOLINK_BUILD_TESTS=OFF \
        -DHOLOLINK_BUILD_TOOLS=OFF \
        -DHOLOLINK_BUILD_EXAMPLES=OFF \
        -DHOLOLINK_BUILD_EMULATOR=OFF

cmake --build build \
        --target roce_receiver gpu_roce_transceiver hololink_core
```

> **_NOTE:_**  In order to compile Holoscan Sensor Bridge from source,
we need to install all of its dependencies.
Please refer to `HSB` [documentation](https://docs.nvidia.com/holoscan/sensor-bridge/getting-started/host-setup)
for more details.

<!--- -->

> **_NOTE:_** One can also use the Holoscan Sensor Bridge Docker [container](https://docs.nvidia.com/holoscan/sensor-bridge/getting-started/build)
to build CUDA-Q Realtime.

### Build CUDA-Q Realtime with `HSB`

To enable `HSB`, we can configure `cmake` when building CUDA-Q Realtime as follows:

```bash
HSB_ROOT=/path/to/holoscan-sensor-bridge \
  bash realtime/scripts/build_realtime.sh
```

### Running the FPGA RPC dispatch test

To run the end-to-end RPC dispatch testing between FPGA and GPU
using CUDA-Q Realtime and Holoscan Sensor Bridge,

- Program the FPGA with `HSB`.
  See the [CUDA-Q Realtime installation docs](https://nvidia.github.io/cuda-quantum/latest/using/realtime/installation.html#realtime-hsb-fpga-artifacts)
  for the reusable `nv_hsb_ip` RTL source, the RFSoC PYNQ source example,
  and the pre-built RFSoC bit-file.

- Run the test script (at `cuda-quantum/realtime/validation/gpu_roce_test.sh`).
For example,

```bash
bash gpu_roce_test.sh --page-size 512 --device mlx5_0 --gpu 0 --bridge-ip 192.168.0.101 --fpga-ip 192.168.0.2 --unified
```

> **_NOTE:_**
> The command line arguments need to be adjusted based on the system setup:
>
> - `--device` is the `IB` device name that is connected to the FPGA.
> - `--gpu` is the GPU device Id that we want to run the RPC callback on.
> - `--fpga-ip` is the IP address of the `HSB` FPGA.
> - `--bridge-ip` is the IP address of the NIC on the host machine.

Upon successful completion, the above script should print out the following:

```text
=== Verification Summary ===
  ILA samples captured:   100
  tvalid=0 (idle):        0
  RPC responses:          100
  Non-RPC frames:         0
  Unique messages verified: 100 of 100
  Responses matched:    100
  Header errors:        0
  Payload errors:       0

=== PTP Round-Trip Latency ===
  Samples:  100
  Min:      3589 ns
  Max:      6348 ns
  Avg:      3872.0 ns
  CSV written: ptp_latency.csv
  RESULT: PASS

=== Shutting down ===
```

> **_NOTE:_** In the above test script, we execute a simple RPC dispatch tests, whereby
the FPGA sends data (array of bytes) to the GPU; the GPU performs a simple increment
by one calculation on each of the byte in the incoming array and returns the array.
We then validate the data and measure the round-trip latency then output
the report as shown above.

<!--- -->

> **_NOTE:_** One can also execute the whole build and execution using
> the validation script as follows:
>
> ```bash
> bash gpu_roce_test.sh --page-size 512 --device mlx5_0 --gpu 0 --bridge-ip 192.168.0.101 --fpga-ip 192.168.0.2 --unified --build  --hsb-dir $HSB_DIR --cuda-quantum-dir $CUDAQ_DIR
> ```
>
> `$HSB_DIR` and `$CUDAQ_DIR` are the top-level source directories for HSB
> and CUDA-Q, respectively.
> Please note that `$CUDAQ_DIR` here is the parent directory
> that contains the `realtime` sub-directory.

For CPU dispatch, replace `--gpu 0` with `--cpu` in the test commands above.
Both execution paths use `roce_app` through the bridge API. HSB playback requires
the CUDA driver library (`libcuda.so.1`); CPU RoCE also requires `libibverbs`.

With `CUDAQ_REALTIME_BUILD_TESTS=ON`, `validation_app`
requires the CUDA compiler and dispatcher, but does not require HSB tools.
`roce_app` additionally requires `CUDAQ_REALTIME_ENABLE_HSB_TOOLS=ON`.
After building, run local validation from the repository root:

```bash
bash realtime/validation/validation_test.sh --udp
bash realtime/validation/validation_test.sh --udp --dispatch=unified
```

For FPGA validation, omit `--udp` and supply the device/FPGA settings shown in the
[installation guide](user_guide.md#setup). Both runners accept the same options.
See the [validation architecture](validation_workflow.md) for plugin integration.

Validation applications, playback providers and runners live in
`realtime/validation/`; their unit tests live in `realtime/unittests/validation/`.
Local validation tools are built under `realtime/build/validation/`.

## Enable the daqiri Bridge Provider

[daqiri](https://github.com/NVIDIA/daqiri) is a kernel-bypass network library
for NVIDIA NICs. `CUDAQ_REALTIME_ENABLE_DAQIRI=ON` (default `OFF`) builds the
daqiri bridge provider, `libcudaq-realtime-bridge-daqiri.so`, and the
`fpga_proxy` test peer against a daqiri install. `scripts/install_devdeps.sh`
builds that install alongside the HSB dependency: it fetches the daqiri commit
pinned in `scripts/deps_common.sh` (`CUDAQ_REALTIME_DAQIRI_REF`) and installs
daqiri's ibverbs engines as static libraries into `/tmp/daqiri/install`
(`DAQIRI_INSTALL_DIR`). The provider and `fpga_proxy` link these libraries.
Building needs `libibverbs-dev`, `librdmacm-dev` and `libnuma-dev`. For UDP
over a physical link, both tools use raw ibverbs and need rdma-core and an
NVIDIA ConnectX NIC. `scripts/build_realtime.sh` enables the provider when
it finds the install. To enable it with CMake:

```bash
bash realtime/scripts/install_devdeps.sh
# or daqiri alone:
#   bash -c '. realtime/scripts/deps_common.sh && cudaq_realtime_build_daqiri'
cmake -S realtime -B realtime/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCUDAQ_REALTIME_ENABLE_DAQIRI=ON -DDAQIRI_INSTALL_DIR=/tmp/daqiri/install
cmake --build realtime/build
```

The provider serves one wire, chosen with `--protocol`:

| `--protocol` | Wire | Request / response | Peer |
| --- | --- | --- | --- |
| `udp` (default) | UDP over `IPv4`, daqiri raw engine | one datagram per slot stride, each way | any UDP peer, `fpga_proxy --protocol=udp` |

It behaves like the `udp` provider on the wire: requests fill the ring in
arrival order and each response goes back to its request's source. A NIC flow
rule takes only datagrams for `--local-ip`/`--port` from the kernel; ARP and
all other traffic stay with it. It serves the ring and `--unified` shapes of
the host dispatcher and offers the GPU data plane. The provider's source
comment lists every argument.

Serve `rpc_increment` with the test server and call it with `fpga_proxy`.
The proxy uses daqiri to send UDP requests and receive responses. Run it on
a peer host with an `IPv4` address on its ConnectX interface. For a cable
connecting two ports on one host, put the ports in separate network
namespaces so traffic crosses the cable. With the built-in UDP provider
on the same host, use `--peer-ip=127.0.0.1` and host timing. The proxy
uses daqiri's socket engine for loopback.

```bash
B=realtime/build
# server, UDP on 192.168.0.2:4096
$B/unittests/test_server/cudaq-realtime-test-server \
  --transport=$B/lib/libcudaq-realtime-bridge-daqiri.so --dispatch=unified -- \
  --protocol=udp --local-ip=192.168.0.2 --port=4096 --unified
# peer, using the NIC TX completion and RX timestamps for RTT
$B/bin/fpga_proxy --protocol=udp --peer-ip=192.168.0.2 --port=4096 --hw-timestamps
```

It was tested in loopback on DGX Spark (GB10) with host dispatchers and with
GPU dispatchers (`--path=device`, `ring` and `unified`).
