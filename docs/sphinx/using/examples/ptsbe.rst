.. |:spellcheck-disable:| replace:: \

Pre-Trajectory Sampling with Batch Execution (PTSBE)
====================================================

.. _ptsbe:

Pre-Trajectory Sampling with Batch Execution (PTSBE) is a method for
efficiently sampling noisy quantum circuits [Patti2025]_. It builds on
quantum trajectory methods [Carmichael2007]_, which simulate noise by
stochastically selecting a Kraus operator at each noise site and evolving a
pure statevector rather than the full density matrix. Traditional trajectory 
methods construct a new statevector for every measurement shot.
PTSBE instead pre-samples a set of unique noise
realizations (trajectories) and batches shots across them, so the number of
statevector simulations scales with unique trajectories but not the total shots.
As the noise pre-sampling and state post-sampling are tasks with only 
low-degree polynomial complexity, while the state construction
is, in general, of exponential complexity, PTSBE allows us to gather noisy quantum data
orders of magnitude quicker than traditional trajectory sampling methods by
allowing finely-tuned batch sampling of simulated statevectors. PTSBE can be used to 
capture millions of times more noisy shot data, which can then be used as e.g., training data 
in ML tasks such as AI decoders, or it can be deployed proportionally, capturing the exact 
statistics of the problem while still offering a considerable speedup. In particular,
PTSBE achieves traditional trajectory simulation accuracy at a fraction of the computational 
cost when the number of unique trajectories (errors) is much smaller than the total
shot count [Patti2025]_.

Conceptual Overview
-------------------

A quantum circuit subject to noise can be described by a set of Kraus operators
applied at each gate location. At each noise site, the environment selects one
Kraus operator with some probability. A **trajectory** is one complete
assignment of Kraus operators across all noise sites in the circuit. Its
probability is the product of the probabilities of the chosen operators at
each site.

PTSBE works in three phases:

.. list-table::
   :widths: 10 30 60
   :header-rows: 1

   * - Phase
     - Name
     - Description
   * - 1
     - Trajectory Sampling
     - Draw *T* unique trajectories from the full noise space using a sampling
       strategy. Each trajectory specifies which Kraus operator fires at every
       noise site.
   * - 2
     - Shot Allocation
     - Distribute the total *N* shots across the *T* trajectories according to
       a shot allocation strategy (e.g. proportional to trajectory probability).
   * - 3
     - Batch Execution
     - Simulate each trajectory as a pure-state circuit. The per-trajectory
       measurement outcomes are merged into a single :class:`~cudaq.SampleResult`.

Because trajectories are reused across many shots, the number of circuit
simulations scales with the number of unique trajectories *T*, not the shot
count *N*.

When to Use PTSBE
-----------------

PTSBE is most beneficial when:

- The circuit has few distinct noise sites so the trajectory space is
  manageable.
- A large shot count is required (1 000 – 1 000 000+) so the reuse of
  trajectories provides a significant speed-up.
- The shots are intended for a data-hungry downstream task that is not necessarily
  inhibited by correlated sampling, such as training AI models

Benchmarks from the original paper [Patti2025]_ illustrate the potential
speed-ups:

- 35-qubit statevector simulation (magic state distillation): up to
  10⁶× speedup over conventional trajectory methods, producing one
  trillion shots on 4 NVIDIA H100 GPUs.
- 85-qubit tensor network simulation (magic state distillation): 16×
  speedup, producing one million shots.

PTSBE is particularly well-suited for generating large synthetic datasets of
noisy measurement outcomes, such as training data for machine-learning–based
quantum error correction (QEC) decoders [Patti2025]_.

PTSBE requires:

- A kernel with no operation that depends on a measurement result.
- A local simulator backend.

Mid-circuit measurements, ``reset`` and general noise channels, such as
amplitude damping, are supported on the ``nvidia`` and ``qpp-cpu`` targets.
See :ref:`ptsbe-mid-circuit` and :ref:`ptsbe-general-noise`, and
:ref:`ptsbe-unsupported-kernels` for what is rejected.

Quick Start
-----------

The example below simulates a two-qubit Bell circuit under depolarizing noise.

.. tab:: Python

   .. literalinclude:: ../../snippets/python/using/examples/ptsbe/bell_circuit_under_depol_noise.py
        :language: python
        :start-after: [Begin PTSBE_Bell]
        :end-before: [End PTSBE_Bell]


.. tab:: C++

   .. literalinclude:: ../../snippets/cpp/using/examples/ptsbe/bell_circuit_under_depol_noise.cpp
        :language: cpp
        :start-after: [Begin PTSBE_Bell]
        :end-before: [End PTSBE_Bell]



Usage Tutorial
--------------

Controlling the Number of Trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, PTSBE generates up to ``shots_count`` unique trajectories.
For large shot counts set ``max_trajectories`` to cap trajectory generation
and gain the batching benefit:

.. tab:: Python

   .. code-block:: python

      result = ptsbe.sample(
          bell,
          shots_count=100_000,
          noise_model=noise,
          max_trajectories=500,
      )

.. tab:: C++

   .. code-block:: cpp

      cudaq::ptsbe::sample_options opts;
      opts.shots = 100'000;
      opts.noise = noise;
      opts.ptsbe.max_trajectories = 500;

      auto result = cudaq::ptsbe::sample(opts, bell);

``max_trajectories`` limits the trajectories chosen before the simulation. An
open choice of a general noise channel, a mid-circuit measurement or a
``reset`` can divide a trajectory during the simulation, so the result can
have more trajectories. See :ref:`ptsbe-general-noise` and
:ref:`ptsbe-mid-circuit`.

Sampling the Qubits in Batches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the ``tensornet`` target, the measured qubits can be sampled a batch at a
time. Shots that share the bits drawn so far share one contraction. Set the
number of qubits per batch with ``qubit_batch_sizes``. With a list, each batch
gets its own size and the last entry repeats. ``last_qubit_batch_size`` sets
the size of the last batch. A batch can hold at most 30 qubits. Small batches
suit trajectories with few shots. Other targets ignore these options.

By default, when 22 or more qubits are measured, the trajectories with few
shots (fewer than 24) are sampled in batches of 12 qubits, and the others are
not sampled in batches. Setting ``qubit_batch_sizes`` samples every trajectory
in batches. Setting it to 0 samples none in batches.

When MPI is initialized, the qubits are not sampled in batches and these
options are ignored.

.. tab:: Python

   .. code-block:: python

      result = ptsbe.sample(
          kernel,
          shots_count=10_000,
          noise_model=noise,
          qubit_batch_sizes=10,
          last_qubit_batch_size=20,
      )

.. tab:: C++

   .. code-block:: cpp

      cudaq::ptsbe::sample_options opts;
      opts.shots = 10'000;
      opts.noise = noise;
      opts.ptsbe.qubit_batch_sizes = {10};
      opts.ptsbe.last_qubit_batch_size = 20;

      auto result = cudaq::ptsbe::sample(opts, kernel);

Non-Proportional Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~

By default, the counts follow the statistics of the noisy circuit. To collect
as many outcomes as possible instead, for example as training data, set
``proportional=False`` on the ``tensornet`` target. Every trajectory with
shots is then sampled in batches of qubits. The counts no longer follow the
statistics, and their total is not the number of shots. The number of shots
and the shot allocation still decide which trajectories are sampled.

The qubits are always sampled in batches in this mode. Unless
``qubit_batch_sizes`` is set, a batch has 12 qubits, for any number of
measured qubits.

- ``shots_per_qubit_batch`` (default 1) is the number of draws in each batch,
  for each distinct outcome of the batches before it. Above 1, the number of
  distinct outcomes, and with it the run time, can grow by up to this factor
  with every batch. Keep it at 1 for circuits with many measured qubits.
- ``last_qubit_batch_threshold`` makes the last batch give every outcome whose
  probability within the batch is above the threshold, once each, instead of
  draws. Outcomes below the numerical precision of the simulator are never
  given. If no outcome is above the threshold, a trajectory, or the whole
  result, can be empty.

With ``return_execution_data=True``, each trajectory lists the probability of
its outcomes in ``measurement_probabilities``. This is the probability given
the trajectory.

Other targets, and ``tensornet`` when MPI is initialized, raise an error.

.. tab:: Python

   .. code-block:: python

      result = ptsbe.sample(
          kernel,
          noise_model=noise,
          proportional=False,
          qubit_batch_sizes=10,
          last_qubit_batch_size=20,
          last_qubit_batch_threshold=1e-6,
          return_execution_data=True,
      )
      for trajectory in result.ptsbe_execution_data.trajectories:
          for bits, p in trajectory.measurement_probabilities.items():
              print(bits, p)

.. tab:: C++

   .. code-block:: cpp

      cudaq::ptsbe::sample_options opts;
      opts.noise = noise;
      opts.ptsbe.proportional = false;
      opts.ptsbe.qubit_batch_sizes = {10};
      opts.ptsbe.last_qubit_batch_size = 20;
      opts.ptsbe.last_qubit_batch_threshold = 1e-6;
      opts.ptsbe.return_execution_data = true;

      auto result = cudaq::ptsbe::sample(opts, kernel);
      for (const auto &trajectory : result.execution_data().trajectories)
        for (const auto &[bits, p] : trajectory.measurement_probabilities)
          printf("%s %g\n", bits.c_str(), p);

Choosing a Trajectory Sampling Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four strategies control which trajectories are selected from the noise space.

- :cpp:class:`cudaq::ptsbe::ProbabilisticSamplingStrategy` (default)
- :cpp:class:`cudaq::ptsbe::OrderedSamplingStrategy`
- :cpp:class:`cudaq::ptsbe::ExhaustiveSamplingStrategy`
- :cpp:class:`cudaq::ptsbe::ConditionalSamplingStrategy`

.. tab:: Python

   .. literalinclude:: ../../snippets/python/using/examples/ptsbe/sampling_strategies.py
        :language: python
        :start-after: [Begin PTSBE_Sampling]
        :end-before: [End PTSBE_Sampling]



.. tab:: C++

   .. literalinclude:: ../../snippets/cpp/using/examples/ptsbe/sampling_strategies.cpp
        :language: cpp
        :start-after: [Begin PTSBE_Sampling]
        :end-before: [End PTSBE_Sampling]



.. _ptsbe-shot-allocation:

Shot Allocation Strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~

After trajectories are selected, shots are distributed across them:

.. doxygenstruct:: cudaq::ptsbe::ShotAllocationStrategy
    :members:

.. doxygenenum:: cudaq::ptsbe::ShotAllocationStrategy::Type

.. tab:: Python

   .. literalinclude:: ../../snippets/python/using/examples/ptsbe/shot_allocation.py
        :language: python
        :start-after: [Begin PTSBE_Shot_Allocation]
        :end-before: [End PTSBE_Shot_Allocation]



.. tab:: C++

   .. literalinclude:: ../../snippets/cpp/using/examples/ptsbe/shot_allocation.cpp
        :language: cpp
        :start-after: [Begin PTSBE_Shot_Allocation]
        :end-before: [End PTSBE_Shot_Allocation]



When the shots are not allocated in proportion, as with ``UNIFORM``, the
counts no longer follow the circuit's statistics. Each trajectory in the
execution data has an ``estimated_probability``, its weight over the total
weight of the sampled trajectories, which can be used to weight its counts.

.. _ptsbe-general-noise:

General Noise Channels
~~~~~~~~~~~~~~~~~~~~~~

A noise channel such as depolarization is a mixture of unitary operators. Each
operator happens with a fixed probability, whatever the state of the qubits,
so PTSBE can choose the operator at every noise site before the simulation.

For a general noise channel, such as amplitude damping, the probability of
each operator depends on the state. PTSBE treats a channel as general when one
of its Kraus operators is not a unitary operator times a constant. The
operators are taken as given: a mixture of unitary operators that is written
with other Kraus operators is treated as general too. PTSBE handles a general
channel in two steps:

- Before the simulation, each operator gets the part of its probability that
  holds for every state. The rest is the residual probability of the channel.
  A trajectory either selects one of the operators or leaves the choice open.
- During the simulation, an open choice is made at random from the state at
  that point, with the rest of the probability of each operator in that
  state. A trajectory whose choices differ is divided into one trajectory per
  operator.

The same operators can be reached in more than one way: selected before the
simulation, or chosen during it. The ``probability`` of a trajectory in the
execution data is the sum over the ways that were sampled, so it is a lower
bound of the trajectory's probability and reaches it once every way is
sampled. Use ``estimated_probability`` to weight counts.

The call is the same as for any other noise model. By default, the counts
follow the statistics of the noisy circuit, as for a mixture of unitary
operators. In the example below, about 20% of the shots give ``00``.

.. tab:: Python

   .. literalinclude:: ../../snippets/python/using/examples/ptsbe/general_noise.py
        :language: python
        :start-after: [Begin PTSBE_General_Noise]
        :end-before: [End PTSBE_General_Noise]

.. tab:: C++

   .. literalinclude:: ../../snippets/cpp/using/examples/ptsbe/general_noise.cpp
        :language: cpp
        :start-after: [Begin PTSBE_General_Noise]
        :end-before: [End PTSBE_General_Noise]

General noise channels need the ``nvidia`` or ``qpp-cpu`` target and
``sample``. Of the built-in sampling strategies, only the default
``ProbabilisticSamplingStrategy`` supports them. See
:ref:`ptsbe-unsupported-kernels`.

In C++, set ``opts.ptsbe.kraus_remixing = cudaq::ptsbe::KrausRemixingOptions{}``
to search for an equivalent set of operators with a smaller residual
probability. It is off by default because, although it keeps the channel, it
can change the trajectory probabilities and the shot allocation.

Explicit Measurements
~~~~~~~~~~~~~~~~~~~~~~

By default the result has one bit per measured qubit, ordered by qubit index,
as with ``cudaq.sample`` (``cudaq::sample``). Set ``explicit_measurements`` to
get every measurement in the order it happened instead, as with the same
option of ``cudaq.sample``. It also populates the sequential data. A kernel
without a measurement is rejected with this option.

.. tab:: Python

   .. code-block:: python

      result = cudaq.ptsbe.sample(kernel,
                                  noise_model=noise,
                                  explicit_measurements=True)
      shots = result.get_sequential_data()

.. tab:: C++

   .. code-block:: cpp

      cudaq::ptsbe::sample_options options;
      options.noise = noise;
      options.ptsbe.explicit_measurements = true;
      auto result = cudaq::ptsbe::sample(options, kernel);
      auto shots = result.sequential_data();

.. note::

   Earlier versions ordered the bits by the first measurement of each qubit.
   A kernel that measures its qubits out of index order now gives its bits by
   qubit index unless ``explicit_measurements`` is set.

.. _ptsbe-mid-circuit:

Mid-Circuit Measurement and Reset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A measurement is mid-circuit when a later gate, ``reset``, measurement or
``apply_noise`` acts on its qubit. PTSBE supports mid-circuit measurements
and ``reset``, for example to measure and reuse an ancilla qubit over several
rounds:

- A mid-circuit measurement collapses the state. Its outcome is drawn at
  random from the state at that point. A trajectory whose outcomes differ is
  divided into one trajectory per outcome.
- A ``reset`` puts the qubit back in the 0 state. When the qubit could be
  found in 0 or in 1 at that point, the trajectory can be divided as for a
  measurement. The execution data does not list this outcome, so two of its
  trajectories can look the same.

A kernel with a mid-circuit measurement needs ``explicit_measurements``. The
result then has one bit per measurement, in the order they happen. A kernel
with ``reset`` and no mid-circuit measurement does not need it.

In the example below, an ancilla qubit measures the parity of two data qubits
twice. The four bits are the two ancilla measurements, then the two data
qubits. About 20% of the shots give ``0000``, the others ``1110``.

.. tab:: Python

   .. literalinclude:: ../../snippets/python/using/examples/ptsbe/mid_circuit_measurement.py
        :language: python
        :start-after: [Begin PTSBE_Mid_Circuit]
        :end-before: [End PTSBE_Mid_Circuit]

.. tab:: C++

   .. literalinclude:: ../../snippets/cpp/using/examples/ptsbe/mid_circuit_measurement.cpp
        :language: cpp
        :start-after: [Begin PTSBE_Mid_Circuit]
        :end-before: [End PTSBE_Mid_Circuit]

A noise channel on ``mz`` is applied before a mid-circuit measurement. With
``return_execution_data``, each trajectory lists the outcomes of its
mid-circuit measurements in ``measurement_outcomes``. ``branch_probabilities``
has the probability of each of these outcomes, given the noise of the
trajectory and the outcomes before it.

Mid-circuit measurements and ``reset`` need the ``nvidia`` or ``qpp-cpu``
target and ``sample``. An operation that depends on a measurement result is
not supported. See :ref:`ptsbe-unsupported-kernels`.

Inspecting Execution Data
~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``return_execution_data=True`` to attach the full execution trace —
circuit instructions, sampled trajectories, and per-trajectory counts — to
the result. This API is experimental and may be subject to change in future releases.

.. tab:: Python

   .. literalinclude:: ../../snippets/python/using/examples/ptsbe/inspect_execution_data.py
        :language: python
        :start-after: [Begin PTSBE_Execution_Data]
        :end-before: [End PTSBE_Execution_Data]

.. tab:: C++

   .. literalinclude:: ../../snippets/cpp/using/examples/ptsbe/inspect_execution_data.cpp
        :language: cpp
        :start-after: [Begin PTSBE_Execution_Data]
        :end-before: [End PTSBE_Execution_Data]

Trajectory vs Shot Trade-offs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The central tension in PTSBE is between trajectory count *T* and
shots per trajectory *N/T*.

Using more trajectories covers more of the noise space and reduces bias in the
estimated distribution, but since each trajectory is simulated independently the
simulation cost scales linearly with *T*.

Fewer trajectories mean each one accumulates more shots, which reduces
shot-noise variance per trajectory and lowers wall-clock time.

.. rubric:: Practical guidance

As a rule of thumb, ``max_trajectories`` between 100 and 10 000 covers the
majority of practical use cases. Below 100, bias may dominate. Above 10 000,
the simulation cost approaches that of a conventional density-matrix run.
Useful to perform a warm-up run sweeping the number of trajectories to understand
the convergence behavior.

.. _ptsbe-unsupported-kernels:

Unsupported Kernels
^^^^^^^^^^^^^^^^^^^^

PTSBE rejects the following with an error that names the cause:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Kernel or call
     - Notes
   * - An operation that depends on a measurement result
     - For example an ``if`` on the result of ``mz``. Use ``cudaq.run``
       (``cudaq::run``).
   * - A kernel that returns a value
     - PTSBE only has ``sample``. Use ``cudaq.run`` (``cudaq::run``). In C++
       this is a compile error.
   * - A measurement result stored in a variable
     - For example ``r = mz(q[0])`` (``auto r = mz(q[0]);``), even if it is
       not used. PTSBE returns a single global register.
   * - Qubits allocated from an initial state
     - For example ``cudaq.qvector([0.0, 1.0])``. Prepare the state with
       gates.
   * - A mid-circuit measurement without ``explicit_measurements=True``
     - Set ``explicit_measurements=True`` so every measurement is recorded in
       order.
   * - ``reset``, a mid-circuit measurement, or a general noise channel on a
       target other than ``nvidia`` and ``qpp-cpu``
     - A general noise channel has a Kraus operator that is not a unitary
       operator times a constant, as in amplitude damping. See
       :ref:`ptsbe-general-noise`. Use ``nvidia`` or ``qpp-cpu``.
   * - ``reset``, a mid-circuit measurement, or a general noise channel with
       ``sample_async``
     - Supported in ``sample`` only. With ``sample_async``, the error is
       raised when the result is retrieved.
   * - A general noise channel with ``OrderedSamplingStrategy``,
       ``ExhaustiveSamplingStrategy`` or ``ConditionalSamplingStrategy``
     - Use the default ``ProbabilisticSamplingStrategy``.

There is no PTSBE version of ``observe``.

Backend Requirements
^^^^^^^^^^^^^^^^^^^^^

PTSBE requires a backend that supports trajectory-based noisy simulation.
The supported targets are those marked with ``*`` in the
`simulator table <https://nvidia.github.io/cuda-quantum/latest/using/backends/simulators.html>`_,
plus ``density-matrix-cpu`` and ``qpp-cpu``. Mid-circuit measurements,
``reset`` and general noise channels need ``nvidia`` or ``qpp-cpu``:

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Target
     - Notes
   * - ``nvidia``
     - Single GPU, single/double precision. General purpose.
   * - ``nvidia, option=mgpu``
     - Multi-GPU / multi-node. Suitable for large qubit counts (33+).
   * - ``nvidia, option=mqpu``
     - Multi-QPU asynchronous distribution across multiple GPUs.
   * - ``tensornet``
     - Tensor network method. Exact simulation of shallow-depth circuits.
       Handles thousands of qubits.
   * - ``tensornet-mps``
     - Matrix product state (approximate). Efficient for square-shaped circuits.
   * - ``qpp-cpu``
     - CPU state vector simulator. Lightweight option for small circuits
       (< 28 qubits).

Set the target:

.. tab:: Python

   .. code-block:: python

      # Single GPU (most common for production)
      cudaq.set_target("nvidia")

      # CPU density matrix
      cudaq.set_target("density-matrix-cpu")

      # Multi-GPU for large circuits
      cudaq.set_target("nvidia", option="mgpu")

      # Tensor network for wide shallow circuits
      cudaq.set_target("tensornet")

.. tab:: C++

   .. code-block:: cpp

      // Set via CMake target or the --target flag at runtime.
      // See backend documentation for available options.

See :doc:`../backends/backends` for full details on each target including precision and
qubit count limits.

Environment Variables (Generalized Trajectory Walker)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a kernel uses general noise channels, ``reset``, or mid-circuit
measurements, ``ptsbe.sample`` executes through the trajectory walker engine,
which honors two optional runtime environment variables:

* ``CUDAQ_PTSBE_READOUT``: Controls terminal readout mode for proportional shot
  allocation (``immediate`` by default, sampling directly off each completed
  leaf state; set to ``replay`` to resolve and merge all trajectories first and
  replay each unique leaf from ``|0>``). Non-proportional shot allocation
  strategies (``UNIFORM``, ``LOW_WEIGHT_BIAS``, ``HIGH_WEIGHT_BIAS``) always
  use replay readout.
* ``CUDAQ_PTSBE_CACHE_BYTES``: Memory budget in bytes for the FIFO branch
  snapshot cache (GPU device memory on ``nvidia``; defaults to 4 GiB; set to
  ``0`` to disable snapshots and replay secondary branches from ``|0>``).

References
^^^^^^^^^^^

.. [Carmichael2007] Carmichael, H. J. *Quantum jumps revisited: An overview of quantum trajectory theory.* Quantum Future From Volta and
   Como to the Present and Beyond: Proceedings of the Xth Max Born Symposium Held in Przesieka, Poland, 24–27 September 1997. Berlin,
   Heidelberg: Springer Berlin Heidelberg, 2007.
   https://link.springer.com/chapter/10.1007/bfb0105336

.. [Patti2025] Taylor L. Patti, Thien Nguyen, Justin G. Lietz,
   Alexander J. McCaskey, Brucek Khailany,
   *Augmenting Simulated Noisy Quantum Data Collection by Orders of Magnitude Using Pre-Trajectory Sampling with Batched Execution.*
   Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis. 2025.
   https://arxiv.org/abs/2504.16297

.. |:spellcheck-enable:| replace:: \
