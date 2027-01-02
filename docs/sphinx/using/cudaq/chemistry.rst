***************************************
Quantum Chemistry with CUDA-Q
***************************************

CUDA-Q provides a ``cudaq.chemistry`` module for quantum chemistry
applications, enabling users to create molecular Hamiltonians and run
variational quantum algorithms like VQE.

Prerequisites
=============

The chemistry module requires ``openfermion`` and ``openfermionpyscf``
to be installed. The latter provides the ``PySCF`` integration used to compute
molecular integrals:

.. code-block:: bash

    pip install openfermionpyscf

These packages are used to compute molecular integrals and generate the
Hamiltonian from molecular geometry.

Creating Molecular Hamiltonians
===============================

The primary entry point is :func:`cudaq.chemistry.create_molecular_hamiltonian`:

.. code-block:: python

    import cudaq

    # Define molecular geometry (atom, (x, y, z))
    geometry = [('H', (0., 0., 0.)), ('H', (0., 0., 0.7474))]

    # Create the Hamiltonian
    hamiltonian, data = cudaq.chemistry.create_molecular_hamiltonian(
        geometry,
        basis='sto-3g',        # Basis set
        multiplicity=1,        # Spin multiplicity
        charge=0               # Molecular charge
    )

    print(hamiltonian)

The function returns a tuple containing:

- A ``cudaq.SpinOperator`` representing the molecular Hamiltonian
- A molecular data object containing properties like ``n_electrons`` and
  ``n_orbitals``

Active Space Approximations
---------------------------

To reduce the number of qubits, you can freeze core orbitals by specifying
an active space. The example below treats only the two valence electrons of
``LiH`` and freezes the lithium 1s core orbital:

.. code-block:: python

    import cudaq

    # LiH: freeze the Li 1s core orbital (2 electrons)
    geometry = [('Li', (0., 0., 0.)), ('H', (0., 0., 1.6))]
    n_active_electrons = 2
    n_active_orbitals = 3
    hamiltonian, data = cudaq.chemistry.create_molecular_hamiltonian(
        geometry,
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_active_electrons=n_active_electrons,
        n_active_orbitals=n_active_orbitals
    )

    # Each spatial orbital contributes two qubits.
    print(f"Number of qubits: {2 * n_active_orbitals}")
    print(hamiltonian)

This will freeze the core orbitals and only include the specified number
of active electrons and orbitals in the Hamiltonian. In the ``sto-3g``
basis ``LiH`` has four electrons in six spatial orbitals; the active-space
Hamiltonian above has two electrons in three spatial orbitals (six qubits).

Available Basis Sets
--------------------

Common basis sets supported by ``PySCF`` include:

- ``sto-3g`` (minimal)
- ``6-31g`` (split-valence)
- ``6-31g*`` (with polarization)
- ``cc-pvdz`` (correlation-consistent)
- ``cc-pvtz``

Refer to the ``PySCF`` documentation for a complete list.

Built-in Ansatz Kernels
=======================

CUDA-Q provides built-in kernels for common variational ansatzes in
``cudaq.kernels``:

UCCSD (Unitary Coupled Cluster Singles and Doubles)
----------------------------------------------------

``uccsd`` is a CUDA-Q kernel that can be called from inside a
``@cudaq.kernel`` function:

.. code-block:: python

    import cudaq
    from cudaq.kernels import uccsd, uccsd_num_parameters

    num_electrons = 2
    num_qubits = 4

    # Get the number of parameters
    num_params = uccsd_num_parameters(num_electrons, num_qubits)
    print(f"Number of UCCSD parameters: {num_params}")

    @cudaq.kernel
    def ansatz(thetas: list[float]):
        q = cudaq.qvector(num_qubits)
        # Hartree-Fock initial state
        for i in range(num_electrons):
            x(q[i])
        # Apply UCCSD
        uccsd(q, thetas, num_electrons, num_qubits)

Hardware-Efficient Ansatz (``hwe``)
-----------------------------------

Unlike ``uccsd``, ``hwe`` is a host-side builder function. It appends the
ansatz gates to an existing kernel created with ``cudaq.make_kernel``:

.. code-block:: python

    import cudaq
    from cudaq.kernels import hwe, num_hwe_parameters

    num_qubits = 4
    num_layers = 4

    # hwe appends gates to an existing kernel, so create one first.
    kernel, thetas = cudaq.make_kernel(list)
    qubits = kernel.qalloc(num_qubits)

    # Hartree-Fock initial state
    kernel.x(qubits[0])
    kernel.x(qubits[1])

    # Append the hardware-efficient ansatz
    hwe(kernel, qubits, num_qubits, num_layers, thetas)

    # Get the number of parameters and execute the kernel
    num_params = num_hwe_parameters(num_qubits, num_layers)
    print(f"Number of HWE parameters: {num_params}")
    result = cudaq.sample(kernel, [0.0] * num_params)
    print(result)

Running VQE
===========

Once you have a Hamiltonian and an ansatz, you can run VQE using
CUDA-Q's optimizers. This example uses the ``uccsd`` kernel to find the
ground-state energy of the hydrogen molecule (``H2``):

.. code-block:: python

    import cudaq
    from cudaq.kernels import uccsd, uccsd_num_parameters

    # Create the H2 Hamiltonian
    geometry = [('H', (0., 0., 0.)), ('H', (0., 0., 0.7474))]
    hamiltonian, data = cudaq.chemistry.create_molecular_hamiltonian(
        geometry, 'sto-3g', 1, 0)
    num_electrons = data.n_electrons
    num_qubits = 2 * data.n_orbitals

    # Build the ansatz
    num_params = uccsd_num_parameters(num_electrons, num_qubits)

    @cudaq.kernel
    def ansatz(thetas: list[float]):
        q = cudaq.qvector(num_qubits)
        for i in range(num_electrons):
            x(q[i])
        uccsd(q, thetas, num_electrons, num_qubits)

    # Define the objective function
    def objective(x):
        return cudaq.observe(ansatz, hamiltonian, x).expectation()

    # Run the optimization
    optimizer = cudaq.optimizers.COBYLA()
    energy, params = optimizer.optimize(num_params, objective)

    print(f"Ground state energy: {energy:.6f} Hartree")

Complete Example: Hydrogen Molecule Ground State
================================================

.. code-block:: python

    import cudaq
    from cudaq.kernels import uccsd, uccsd_num_parameters

    # H2 molecule
    geometry = [('H', (0., 0., 0.)), ('H', (0., 0., 0.7474))]
    hamiltonian, data = cudaq.chemistry.create_molecular_hamiltonian(
        geometry, 'sto-3g', 1, 0)

    num_electrons = data.n_electrons
    num_qubits = 2 * data.n_orbitals

    num_params = uccsd_num_parameters(num_electrons, num_qubits)

    @cudaq.kernel
    def ansatz(thetas: list[float]):
        q = cudaq.qvector(num_qubits)
        for i in range(num_electrons):
            x(q[i])
        uccsd(q, thetas, num_electrons, num_qubits)

    def objective(x):
        return cudaq.observe(ansatz, hamiltonian, x).expectation()

    optimizer = cudaq.optimizers.COBYLA()
    optimizer.max_iterations = 100
    energy, params = optimizer.optimize(num_params, objective)

    print(f"H2 ground state energy: {energy:.6f} Hartree")
    print(f"Exact FCI energy: {data.fci_energy:.6f} Hartree")

Reference
=========

.. currentmodule:: cudaq.chemistry

.. autofunction:: create_molecular_hamiltonian

.. currentmodule:: cudaq.kernels

``uccsd(qubits, thetas, n_electrons, n_qubits)``
    CUDA-Q kernel implementing the unitary coupled cluster singles and doubles ansatz.

.. autofunction:: uccsd_num_parameters
.. autofunction:: hwe
.. autofunction:: num_hwe_parameters
