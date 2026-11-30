QDMI devices
++++++++++++

The `Quantum Device Management Interface (QDMI)
<https://munich-quantum-software-stack.github.io/QDMI/>`__ is a vendor-neutral C
interface for quantum processors and simulators. The CUDA-Q ``qdmi`` target uses
MQT Core to compile circuits for the selected device, submit jobs through its
QDMI driver, and read the results. The device package handles
authentication and communication with the service.

Enable the target
`````````````````

The target requires the QDMI compiler from the MQT Core Runtime. Build
`MQT Core <https://github.com/munich-quantum-toolkit/core/pull/3223>`__ and
install its ``mqt-core_Runtime`` and ``qdmi_Development`` components into
the same prefix, then configure CUDA-Q with that prefix.

.. code-block:: bash

   cmake -S . -B build -DCUDAQ_ENABLE_QDMI_BACKEND=ON \
     -DCMAKE_PREFIX_PATH=/path/to/mqt-core

For a wheel built from the prototype, set ``CMAKE_PREFIX_PATH`` to the path
printed by ``python -m mqt.core --cmake-dir``.

See the `CUDA-Q build guide <https://github.com/NVIDIA/cuda-quantum/blob/main/Building.md>`__
for the remaining build settings and prerequisites. When building the CUDA-Q
development image, pass ``--build-arg qdmi_sdk=pinned-qdmi-sdk`` to build the
pinned MQT Core SDK, or ``--build-context mqt-core-sdk=/path/to/mqt-core``
to use an installed SDK. CUDA-Q and MQT Core each use their own LLVM toolchain.

Run a local simulator
`````````````````````

The MQT Core runtime includes the DDSIM simulator under the stable device ID
``mqt.ddsim.default``. Run a circuit without a provider account.

.. tab:: Python

   .. code-block:: python

      import cudaq

      @cudaq.kernel
      def bell():
          qubits = cudaq.qvector(2)
          h(qubits[0])
          x.ctrl(qubits[0], qubits[1])
          mz(qubits)

      cudaq.set_target("qdmi", device="mqt.ddsim.default")
      print(cudaq.sample(bell, shots_count=100))

.. tab:: C++

   Save this program as ``bell.cpp``.

   .. code-block:: cpp

      #include <cudaq.h>

      struct bell {
        void operator()() __qpu__ {
          cudaq::qvector qubits(2);
          h(qubits[0]);
          x<cudaq::ctrl>(qubits[0], qubits[1]);
          mz(qubits);
        }
      };

      int main() { cudaq::sample(100, bell{}).dump(); }

   .. code-block:: bash

      nvq++ --target qdmi --qdmi-device mqt.ddsim.default bell.cpp -o bell
      ./bell

Connect to a provider
`````````````````````

The driver discovers manifests installed beside it. Set
``MQT_CORE_QDMI_CONFIG_FILE`` to the absolute path of a provider's manifest in
another directory. Keep the manifest beside its device library so the driver
can resolve the library's relative path.

QDMI on IQM ships definitions for Garnet, Emerald, Sirius, and their hosted
mocks. Set ``IQM_TOKEN`` in your environment to your Resonance token, then install
QDMI on IQM and select its manifest.

.. code-block:: bash

   python3 -m pip install iqm-qdmi==1.6.1
   iqm_library=$(python3 -m iqm.qdmi --lib_path)
   export MQT_CORE_QDMI_CONFIG_FILE="${iqm_library%/*}/iqm-qdmi-device.qdmi.json"

Replace ``mqt.ddsim.default`` in the example with ``iqm.emerald.mock`` to run on
the Emerald mock on IQM Resonance. MQT Core uses the device's advertised
operations and placements.

For Amazon Braket, configure AWS credentials and select the provider's
installed manifest.

.. code-block:: bash

   export MQT_CORE_QDMI_CONFIG_FILE="$(python3 -m amazon.braket.qdmi --catalog_path)"

For example, ``amazon.braket.ionq.forte-1`` selects IonQ Forte. MQT Core
emits physical OpenQASM 3 using the gate set advertised by the device.

Provider-specific connection settings and additional device IDs are documented
in the `QDMI on IQM usage guide <https://iqm-finland.github.io/QDMI-on-IQM/usage.html>`__
and the `Amazon Braket QDMI guide <https://amazon-braket-qdmi-device.readthedocs.io/en/stable/>`__.
For custom manifests, see the `MQT Core driver configuration guide
<https://mqt.readthedocs.io/projects/core/stable/qdmi/configuration.html>`__.

Execution and results
`````````````````````

The target supports ``sample`` and ``observe``, including their asynchronous
forms, for kernels with terminal measurements. The compiler selects from
QIR Adaptive and Base, OpenQASM 2 and 3, and
IQM JSON according to the device's advertised formats. Use ``program_format`` in
Python or ``--qdmi-program-format`` in C++ to select a format explicitly. If
the device places the first result bit on the left, set
``result_order="bit0-left"`` in Python or ``--qdmi-result-order bit0-left`` in C++.

Use ``job_custom1`` through ``job_custom5`` in Python or
``--qdmi-job-custom1`` through ``--qdmi-job-custom5`` in C++ to pass
device-defined strings. IQM accepts JSON run options such as
``job_custom1='{"active_reset_cycles":2}'``.

Devices that support lookup by job ID can reopen serialized asynchronous
results. Configure the same device ID and authenticate before reopening a job.
Reopening an observe result also requires the original observable.
