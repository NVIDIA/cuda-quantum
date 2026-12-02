Using Quantum Hardware Providers
-----------------------------------

CUDA-Q contains support for using a set of hardware providers. 
For more information about executing quantum kernels on different hardware 
backends, please take a look at :doc:`hardware <../backends/hardware>`.

The kernels in these examples declare their output, and log the bits they want
counted with ``log_output`` (``cudaq.log_output`` in Python). ``sample`` and
``sample_async`` count those bits, in the order they are logged, which is not
necessarily the order they were measured. On a hardware provider, the logged
bits must be the results of measurements: the provider reports only the results
of the qubits that were measured, so a kernel that logs a computed value cannot
run there. Measurements that are not logged are not part of the result.
``sample_async`` returns an ``async_sample_result`` (``AsyncSampleResult`` in
Python), which can be written to a file and read in again later to get the
results of the job. See :ref:`cudaq-sample-output-kernels` for more.

.. _amazon-braket-examples:

Amazon Braket
==================================

The following code illustrates how to run kernels on Amazon Braket's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/braket.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/braket.cpp
      :language: cpp

.. _anyon-examples:

Anyon Technologies
====================

The following code illustrates how to run kernels on Anyon's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/anyon.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/anyon.cpp
      :language: cpp


.. _infleqtion-examples:

Infleqtion
==================================

The following code illustrates how to run kernels on Infleqtion's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/infleqtion.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/infleqtion.cpp
      :language: cpp


.. _ionq-examples:

IonQ
==================================

The following code illustrates how to run kernels on IonQ's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/ionq.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/ionq.cpp
      :language: cpp


.. _iqm-examples:

IQM
==================================

The following code illustrates how to run kernels on IQM's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/iqm.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/iqm.cpp
      :language: cpp


.. _oqc-examples:

OQC
==================================

The following code illustrates how to run kernels on OQC's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/oqc.py
      :language: python

.. tab:: C++  
   
   .. literalinclude:: ../../targets/cpp/oqc.cpp
      :language: cpp


.. _orca-examples:

ORCA Computing
==================================

The following code illustrates how to run kernels on ORCA Computing's backends.

ORCA Computing's PT Series implement the boson sampling model of quantum computation, in which 
multiple photons are interfered with each other within a network of beam splitters, and photon 
detectors measure where the photons leave this network.

The following image shows the schematic of a Time Bin Interferometer (TBI) boson sampling experiment 
that runs on ORCA Computing's backends. A TBI uses optical delay lines with reconfigurable coupling 
parameters. A TBI can be represented by a circuit diagram, like the one below, where this 
illustration example corresponds to 4 photons in 8 modes sent into alternating time-bins in a circuit 
composed of two delay lines in series. 

.. image:: ./images/orca_tbi.png
   :width: 400px
   :align: center

The parameters needed to define the time bin interferometer are the the input state, the loop 
lengths, beam splitter angles, and optionally the phase shifter angles, and the number of samples.
The *input state* is the initial state of the photons in the time bin interferometer, 
the left-most entry corresponds to the first mode entering the loop.
The *loop lengths* are the lengths of the different loops in the time bin interferometer.
The *beam splitter angles* and the phase shifter angles are controllable
parameters of the time bin interferometer.

This experiment is performed on ORCA's backends by the code below.

.. tab:: Python

   .. literalinclude:: ../../targets/python/orca.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/orca.cpp
      :language: cpp


.. _pasqal-examples:

Pasqal
==================================

The following code illustrates how to run kernels on Pasqal's backends.
For QRMI-routed Pasqal jobs, specify ``pasqal`` as the target; the ``machine``
argument is supplied by QRMI at runtime.

.. tab:: Python

   .. literalinclude:: ../../targets/python/pasqal.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/pasqal.cpp
      :language: cpp


.. _qbraid-examples:

qBraid
==================================

The following code illustrates how to run kernels on qBraid's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/qbraid.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/qbraid.cpp
      :language: cpp


.. _quantinuum-examples:

Quantinuum
==================================

The following code illustrates how to run kernels on Quantinuum's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/quantinuum.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/quantinuum.cpp
      :language: cpp


.. _quantum-machines-examples:

Quantum Machines
==================================

The following code illustrates how to run kernels on Quantum Machines' backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/quantum_machines.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/quantum_machines.cpp
      :language: cpp


.. _quera-examples:

QuEra Computing
==================================

The following code illustrates how to run kernels on QuEra's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/quera_basic.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/quera_basic.cpp
      :language: cpp


.. _scaleway-examples:

Scaleway
==================================

The following code illustrates how to run kernels on Scaleway's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/scaleway.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/scaleway.cpp
      :language: cpp

.. _tii-examples:

TII
==================================

The following code illustrates how to run kernels on TII's backends.

.. tab:: Python

   .. literalinclude:: ../../targets/python/tii.py
      :language: python

.. tab:: C++

   .. literalinclude:: ../../targets/cpp/tii.cpp
      :language: cpp
