Troubleshooting
-----------------

Debugging and Verbose Simulation Output
+++++++++++++++++++++++++++++++++++++++++

One helpful mechanism of debugging CUDA-Q simulation execution is
the :code:`CUDAQ_LOG_LEVEL` environment variable. For any CUDA-Q
executable, just prepend this and turn it on:

.. tab:: Python

  .. code-block:: bash

      CUDAQ_LOG_LEVEL=info python3 file.py

.. tab:: C++

    .. code-block:: bash

      CUDAQ_LOG_LEVEL=info ./a.out

Similarly, one may write the IR to their console or to a file before remote
submission. This may be done through the :code:`CUDAQ_DUMP_JIT_IR` environment
variable. For any CUDA-Q executable, just prepend as follows:

.. tab:: Python

  .. code-block:: bash

      CUDAQ_DUMP_JIT_IR=1 python3 file.py
      # or
      CUDAQ_DUMP_JIT_IR=<output_filename> python3 file.py

.. tab:: C++

  .. code-block:: bash

      CUDAQ_DUMP_JIT_IR=1 ./a.out
      # or
      CUDAQ_DUMP_JIT_IR=<output_filename> ./a.out

Python Stack-Traces
++++++++++++++++++++++++

CUDA-Q does not parse command-line options when it is imported. To use CUDA-Q
runtime options, call :func:`cudaq.parse_args` explicitly before running the
rest of the program.

.. code-block:: python

    import cudaq

    cudaq.parse_args()

When :func:`cudaq.parse_args` processes Python command-line options, Python
stack-traces are suppressed by default to keep runtime errors concise. To show
the full stack-trace for debugging, pass
:code:`--cudaq-full-stack-trace` when invoking your script.

.. code-block:: bash

    python3 program.py --cudaq-full-stack-trace

This flag can be combined with other CUDA-Q Python runtime options such as
:code:`--target`, :code:`--target-option`, and :code:`--emulate`.

.. code-block:: bash

    python3 program.py --target nvidia --target-option fp64 --cudaq-full-stack-trace

Kernel Inlining in Python
++++++++++++++++++++++++++

By default, the compiler inlines a kernel that is called from another kernel
into its caller. Inlining lets the compiler optimize across the call, so
leaving it on is the right choice for performance. Turn it off when you want the
compiled program to keep the call boundaries between kernels, for example to
inspect the compiled code or to debug.

To turn inlining off for a whole run, pass :code:`--cudaq-disable-inlining` when
invoking your script. The option is read by :func:`cudaq.parse_args`, so the
script has to call it, as for the other CUDA-Q runtime options.

.. code-block:: bash

    python3 program.py --cudaq-disable-inlining

The flag can be combined with the other runtime options.

.. code-block:: bash

    python3 program.py --target nvidia --cudaq-disable-inlining --cudaq-full-stack-trace

To change the setting from within the Python interpreter, call
:func:`cudaq.set_inlining`. The setting is global to the process, so it is not
tied to one kernel, and calling :code:`cudaq.set_inlining(True)` restores the
default. :func:`cudaq.is_inlining_enabled` reports the current setting.

.. code-block:: python

    import cudaq

    cudaq.set_inlining(False)
    assert not cudaq.is_inlining_enabled()

    # Kernels that are compiled from here on keep their calls to other kernels.

    cudaq.set_inlining(True)  # back to the default
    assert cudaq.is_inlining_enabled()

The setting applies whenever a kernel is compiled, and it is not fixed at the
time the kernel is defined. A kernel may be compiled (JIT) again at runtime,
for example when it is launched. Such a recompilation uses the setting that is
in effect at that moment, so changing the setting can affect a kernel that was
compiled earlier. To get consistent results, set it before defining or
launching the kernels it should affect, and avoid changing it while kernels are
in use. The same choice is available when compiling C++ code with
:code:`nvq++`, with the :code:`-fno-inlining` option.

LLVM-based Python packages
++++++++++++++++++++++++++

Older CUDA-Q releases can expose their bundled LLVM symbols to other Python
extensions. On Linux, importing Numba or Triton after CUDA-Q can then abort the
process during JIT compilation or report duplicate LLVM command-line options.
For affected releases, import Numba or Triton before importing CUDA-Q. If the
application cannot control import order, run CUDA-Q in a separate process.

CUDA-Q keeps its LLVM-dependent compiler and backend libraries local. The only
symbols exposed globally by ``cudaq`` are the NVQIR simulation symbols
(``libnvqir``) and the nvq++ C API (``libcudaq-nvqpp-capi``), used
to launch kernels compiled from C++ with `nvq++`. Kernel launches use the active
CUDA-Q target without exposing the compiler's LLVM symbols globally.

External native extensions using other CUDA-Q libraries must still link to the
libraries they use. Compiler plugins should link to ``cudaq::MLIR``. They must
not rely on ``import cudaq`` placing those dependencies in the process-wide
symbol scope.
