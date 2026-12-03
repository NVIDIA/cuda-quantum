::: wy-grid-for-nav
::: wy-side-scroll
::: {.wy-side-nav-search style="background: #76b900"}
[NVIDIA CUDA-Q](../index.html){.icon .icon-home}

::: version
pr-5958
:::

::: {role="search"}
:::
:::

::: {.wy-menu .wy-menu-vertical spy="affix" role="navigation" aria-label="Navigation menu"}
[Contents]{.caption-text}

-   [Quick Start](quick_start.html){.reference .internal}
    -   [Install CUDA-Q](quick_start.html#install-cuda-q){.reference
        .internal}
    -   [Validate your
        Installation](quick_start.html#validate-your-installation){.reference
        .internal}
    -   [CUDA-Q Academic](quick_start.html#cuda-q-academic){.reference
        .internal}
-   [Basics](basics/basics.html){.reference .internal}
    -   [What is a CUDA-Q Kernel?](basics/kernel_intro.html){.reference
        .internal}
    -   [Building your first CUDA-Q
        Program](basics/build_kernel.html){.reference .internal}
    -   [Running your first CUDA-Q
        Program](basics/run_kernel.html){.reference .internal}
        -   [Sample](basics/run_kernel.html#sample){.reference
            .internal}
        -   [Run](basics/run_kernel.html#run){.reference .internal}
        -   [Observe](basics/run_kernel.html#observe){.reference
            .internal}
        -   [Running on a
            GPU](basics/run_kernel.html#running-on-a-gpu){.reference
            .internal}
    -   [Defining targets and customizing
        compilation](basics/compile_kernel.html){.reference .internal}
        -   [Compiling for built-in
            targets](basics/compile_kernel.html#compiling-for-built-in-targets){.reference
            .internal}
        -   [Controlling the optimization level of the
            compiler](basics/compile_kernel.html#controlling-the-optimization-level-of-the-compiler){.reference
            .internal}
        -   [Using custom compile targets for finer-grained compilation
            control](basics/compile_kernel.html#using-custom-compile-targets-for-finer-grained-compilation-control){.reference
            .internal}
        -   [Customizing all the
            way](basics/compile_kernel.html#customizing-all-the-way){.reference
            .internal}
    -   [Troubleshooting](basics/troubleshooting.html){.reference
        .internal}
        -   [Debugging and Verbose Simulation
            Output](basics/troubleshooting.html#debugging-and-verbose-simulation-output){.reference
            .internal}
        -   [Python
            Stack-Traces](basics/troubleshooting.html#python-stack-traces){.reference
            .internal}
        -   [LLVM-based Python
            packages](basics/troubleshooting.html#llvm-based-python-packages){.reference
            .internal}
-   [Examples](examples/examples.html){.reference .internal}
    -   [Introduction](examples/introduction.html){.reference .internal}
    -   [Building Kernels](examples/building_kernels.html){.reference
        .internal}
        -   [Defining
            Kernels](examples/building_kernels.html#defining-kernels){.reference
            .internal}
        -   [Initializing
            states](examples/building_kernels.html#initializing-states){.reference
            .internal}
        -   [Applying
            Gates](examples/building_kernels.html#applying-gates){.reference
            .internal}
        -   [Controlled
            Operations](examples/building_kernels.html#controlled-operations){.reference
            .internal}
        -   [Multi-Controlled
            Operations](examples/building_kernels.html#multi-controlled-operations){.reference
            .internal}
        -   [Adjoint
            Operations](examples/building_kernels.html#adjoint-operations){.reference
            .internal}
        -   [Custom
            Operations](examples/building_kernels.html#custom-operations){.reference
            .internal}
        -   [Building Kernels with
            Kernels](examples/building_kernels.html#building-kernels-with-kernels){.reference
            .internal}
        -   [Parameterized
            Kernels](examples/building_kernels.html#parameterized-kernels){.reference
            .internal}
    -   [Quantum
        Operations](examples/quantum_operations.html){.reference
        .internal}
        -   [Quantum
            States](examples/quantum_operations.html#quantum-states){.reference
            .internal}
        -   [Quantum
            Gates](examples/quantum_operations.html#quantum-gates){.reference
            .internal}
        -   [Measurements](examples/quantum_operations.html#measurements){.reference
            .internal}
    -   [Measuring Kernels](examples/measuring_kernels.html){.reference
        .internal}
        -   [Measurement
            Handles](examples/measuring_kernels.html#measurement-handles){.reference
            .internal}
        -   [Mid-circuit Measurement and Conditional
            Logic](examples/measuring_kernels.html#mid-circuit-measurement-and-conditional-logic){.reference
            .internal}
    -   [Visualizing
        Kernels](../examples/python/visualization.html){.reference
        .internal}
        -   [Qubit
            Visualization](../examples/python/visualization.html#Qubit-Visualization){.reference
            .internal}
        -   [Kernel
            Visualization](../examples/python/visualization.html#Kernel-Visualization){.reference
            .internal}
    -   [Executing Kernels](examples/executing_kernels.html){.reference
        .internal}
        -   [Sample](examples/executing_kernels.html#sample){.reference
            .internal}
            -   [Sample
                Asynchronous](examples/executing_kernels.html#sample-asynchronous){.reference
                .internal}
        -   [Run](examples/executing_kernels.html#run){.reference
            .internal}
            -   [Return Custom Data
                Types](examples/executing_kernels.html#return-custom-data-types){.reference
                .internal}
            -   [Run
                Asynchronous](examples/executing_kernels.html#run-asynchronous){.reference
                .internal}
        -   [Observe](examples/executing_kernels.html#observe){.reference
            .internal}
            -   [Observe
                Asynchronous](examples/executing_kernels.html#observe-asynchronous){.reference
                .internal}
        -   [Get
            State](examples/executing_kernels.html#get-state){.reference
            .internal}
            -   [Get State
                Asynchronous](examples/executing_kernels.html#get-state-asynchronous){.reference
                .internal}
    -   [Computing Expectation
        Values](examples/expectation_values.html){.reference .internal}
        -   [Parallelizing across Multiple
            Processors](examples/expectation_values.html#parallelizing-across-multiple-processors){.reference
            .internal}
    -   [Multi-GPU
        Workflows](examples/multi_gpu_workflows.html){.reference
        .internal}
        -   [From CPU to
            GPU](examples/multi_gpu_workflows.html#from-cpu-to-gpu){.reference
            .internal}
        -   [Pooling the memory of multiple GPUs ([`mgpu`{.code
            .docutils .literal
            .notranslate}]{.pre})](examples/multi_gpu_workflows.html#pooling-the-memory-of-multiple-gpus-mgpu){.reference
            .internal}
        -   [Parallel execution over multiple QPUs ([`mqpu`{.code
            .docutils .literal
            .notranslate}]{.pre})](examples/multi_gpu_workflows.html#parallel-execution-over-multiple-qpus-mqpu){.reference
            .internal}
            -   [Batching Hamiltonian
                Terms](examples/multi_gpu_workflows.html#batching-hamiltonian-terms){.reference
                .internal}
            -   [Circuit
                Batching](examples/multi_gpu_workflows.html#circuit-batching){.reference
                .internal}
    -   [Optimizers &
        Gradients](../examples/python/optimizers_gradients.html){.reference
        .internal}
        -   [CUDA-Q Optimizer
            Overview](../examples/python/optimizers_gradients.html#CUDA-Q-Optimizer-Overview){.reference
            .internal}
            -   [Gradient-Free Optimizers (no gradients
                required):](../examples/python/optimizers_gradients.html#Gradient-Free-Optimizers-(no-gradients-required):){.reference
                .internal}
            -   [Gradient-Based Optimizers (require
                gradients):](../examples/python/optimizers_gradients.html#Gradient-Based-Optimizers-(require-gradients):){.reference
                .internal}
        -   [1. Built-in CUDA-Q Optimizers and
            Gradients](../examples/python/optimizers_gradients.html#1.-Built-in-CUDA-Q-Optimizers-and-Gradients){.reference
            .internal}
            -   [1.1 Adam Optimizer with Parameter
                Configuration](../examples/python/optimizers_gradients.html#1.1-Adam-Optimizer-with-Parameter-Configuration){.reference
                .internal}
            -   [1.2 SGD (Stochastic Gradient Descent)
                Optimizer](../examples/python/optimizers_gradients.html#1.2-SGD-(Stochastic-Gradient-Descent)-Optimizer){.reference
                .internal}
            -   [1.3 SPSA (Simultaneous Perturbation Stochastic
                Approximation)](../examples/python/optimizers_gradients.html#1.3-SPSA-(Simultaneous-Perturbation-Stochastic-Approximation)){.reference
                .internal}
        -   [2. Third-Party
            Optimizers](../examples/python/optimizers_gradients.html#2.-Third-Party-Optimizers){.reference
            .internal}
        -   [3. Parallel Parameter Shift
            Gradients](../examples/python/optimizers_gradients.html#3.-Parallel-Parameter-Shift-Gradients){.reference
            .internal}
    -   [Noisy
        Simulations](../examples/python/noisy_simulations.html){.reference
        .internal}
    -   [Pre-Trajectory Sampling with Batch
        Execution](examples/ptsbe.html){.reference .internal}
        -   [Conceptual
            Overview](examples/ptsbe.html#conceptual-overview){.reference
            .internal}
        -   [When to Use
            PTSBE](examples/ptsbe.html#when-to-use-ptsbe){.reference
            .internal}
        -   [Quick Start](examples/ptsbe.html#quick-start){.reference
            .internal}
        -   [Usage
            Tutorial](examples/ptsbe.html#usage-tutorial){.reference
            .internal}
            -   [Controlling the Number of
                Trajectories](examples/ptsbe.html#controlling-the-number-of-trajectories){.reference
                .internal}
            -   [Choosing a Trajectory Sampling
                Strategy](examples/ptsbe.html#choosing-a-trajectory-sampling-strategy){.reference
                .internal}
            -   [Shot Allocation
                Strategies](examples/ptsbe.html#shot-allocation-strategies){.reference
                .internal}
            -   [Inspecting Execution
                Data](examples/ptsbe.html#inspecting-execution-data){.reference
                .internal}
    -   [Detector Error
        Models](examples/dem_from_kernel.html){.reference .internal}
        -   [DEM
            Options](examples/dem_from_kernel.html#dem-options){.reference
            .internal}
        -   [Measurement
            Matrices](examples/dem_from_kernel.html#measurement-matrices){.reference
            .internal}
        -   [Limitations](examples/dem_from_kernel.html#limitations){.reference
            .internal}
    -   [Rotation Synthesis
        (Clifford+T)](examples/rotation_synthesis.html){.reference
        .internal}
        -   [Synthesizing a
            rotation](examples/rotation_synthesis.html#synthesizing-a-rotation){.reference
            .internal}
        -   [Estimating the T count of a
            kernel](examples/rotation_synthesis.html#estimating-the-t-count-of-a-kernel){.reference
            .internal}
        -   [Choosing
            epsilon](examples/rotation_synthesis.html#choosing-epsilon){.reference
            .internal}
        -   [Dependencies](examples/rotation_synthesis.html#dependencies){.reference
            .internal}
    -   [Constructing Operators](examples/operators.html){.reference
        .internal}
        -   [Constructing Spin
            Operators](examples/operators.html#constructing-spin-operators){.reference
            .internal}
        -   [Pauli Words and Exponentiating Pauli
            Words](examples/operators.html#pauli-words-and-exponentiating-pauli-words){.reference
            .internal}
    -   [Performance
        Optimizations](../examples/python/performance_optimizations.html){.reference
        .internal}
        -   [Gate
            Fusion](../examples/python/performance_optimizations.html#Gate-Fusion){.reference
            .internal}
    -   [Using Quantum Hardware
        Providers](examples/hardware_providers.html){.reference
        .internal}
        -   [Amazon
            Braket](examples/hardware_providers.html#amazon-braket){.reference
            .internal}
        -   [Anyon
            Technologies](examples/hardware_providers.html#anyon-technologies){.reference
            .internal}
        -   [Infleqtion](examples/hardware_providers.html#infleqtion){.reference
            .internal}
        -   [IonQ](examples/hardware_providers.html#ionq){.reference
            .internal}
        -   [IQM](examples/hardware_providers.html#iqm){.reference
            .internal}
        -   [OQC](examples/hardware_providers.html#oqc){.reference
            .internal}
        -   [ORCA
            Computing](examples/hardware_providers.html#orca-computing){.reference
            .internal}
        -   [Pasqal](examples/hardware_providers.html#pasqal){.reference
            .internal}
        -   [qBraid](examples/hardware_providers.html#qbraid){.reference
            .internal}
        -   [Quantinuum](examples/hardware_providers.html#quantinuum){.reference
            .internal}
        -   [Quantum
            Machines](examples/hardware_providers.html#quantum-machines){.reference
            .internal}
        -   [QuEra
            Computing](examples/hardware_providers.html#quera-computing){.reference
            .internal}
        -   [Scaleway](examples/hardware_providers.html#scaleway){.reference
            .internal}
        -   [TII](examples/hardware_providers.html#tii){.reference
            .internal}
    -   [When to Use sample vs.
        run](examples/sample_vs_run.html){.reference .internal}
        -   [Introduction](examples/sample_vs_run.html#introduction){.reference
            .internal}
        -   [Usage
            Guidelines](examples/sample_vs_run.html#usage-guidelines){.reference
            .internal}
        -   [What Is Supported with [`sample`{.docutils .literal
            .notranslate}]{.pre}](examples/sample_vs_run.html#what-is-supported-with-sample){.reference
            .internal}
        -   [What Is Not Supported with [`sample`{.docutils .literal
            .notranslate}]{.pre}](examples/sample_vs_run.html#what-is-not-supported-with-sample){.reference
            .internal}
        -   [How to
            Migrate](examples/sample_vs_run.html#how-to-migrate){.reference
            .internal}
            -   [Step 1: Add a return type to the
                kernel](examples/sample_vs_run.html#step-1-add-a-return-type-to-the-kernel){.reference
                .internal}
            -   [Step 2: Replace [`sample`{.docutils .literal
                .notranslate}]{.pre} with [`run`{.docutils .literal
                .notranslate}]{.pre}](examples/sample_vs_run.html#step-2-replace-sample-with-run){.reference
                .internal}
            -   [Step 3: Update result
                processing](examples/sample_vs_run.html#step-3-update-result-processing){.reference
                .internal}
        -   [Migration
            Examples](examples/sample_vs_run.html#migration-examples){.reference
            .internal}
            -   [Example 1: Simple conditional
                logic](examples/sample_vs_run.html#example-1-simple-conditional-logic){.reference
                .internal}
            -   [Example 2: Returning multiple measurement
                results](examples/sample_vs_run.html#example-2-returning-multiple-measurement-results){.reference
                .internal}
            -   [Example 3: Quantum
                teleportation](examples/sample_vs_run.html#example-3-quantum-teleportation){.reference
                .internal}
        -   [Additional
            Notes](examples/sample_vs_run.html#additional-notes){.reference
            .internal}
    -   [Dynamics Examples](examples/dynamics_examples.html){.reference
        .internal}
        -   [Python Examples (Jupyter
            Notebooks)](examples/dynamics_examples.html#python-examples-jupyter-notebooks){.reference
            .internal}
            -   [Introduction to CUDA-Q Dynamics (Jaynes-Cummings
                Model)](../examples/python/dynamics/dynamics_intro_1.html){.reference
                .internal}
            -   [Introduction to CUDA-Q Dynamics (Time Dependent
                Hamiltonians)](../examples/python/dynamics/dynamics_intro_2.html){.reference
                .internal}
            -   [Superconducting
                Qubits](../examples/python/dynamics/superconducting.html){.reference
                .internal}
            -   [Spin
                Qubits](../examples/python/dynamics/spinqubits.html){.reference
                .internal}
            -   [Trapped Ion
                Qubits](../examples/python/dynamics/iontrap.html){.reference
                .internal}
            -   [Control](../examples/python/dynamics/control.html){.reference
                .internal}
        -   [C++
            Examples](examples/dynamics_examples.html#c-examples){.reference
            .internal}
            -   [Introduction: Single Qubit
                Dynamics](examples/dynamics_examples.html#introduction-single-qubit-dynamics){.reference
                .internal}
            -   [Introduction: Cavity QED (Jaynes-Cummings
                Model)](examples/dynamics_examples.html#introduction-cavity-qed-jaynes-cummings-model){.reference
                .internal}
            -   [Superconducting Qubits: Cross-Resonance
                Gate](examples/dynamics_examples.html#superconducting-qubits-cross-resonance-gate){.reference
                .internal}
            -   [Spin Qubits: Heisenberg Spin
                Chain](examples/dynamics_examples.html#spin-qubits-heisenberg-spin-chain){.reference
                .internal}
            -   [Control: Driven
                Qubit](examples/dynamics_examples.html#control-driven-qubit){.reference
                .internal}
            -   [State
                Batching](examples/dynamics_examples.html#state-batching){.reference
                .internal}
            -   [Numerical
                Integrators](examples/dynamics_examples.html#numerical-integrators){.reference
                .internal}
-   [Applications](applications.html){.reference .internal}
    -   [Multi-reference Quantum Krylov Algorithm - [\\(H_2\\)]{.math
        .notranslate .nohighlight}
        Molecule](../applications/python/krylov.html){.reference
        .internal}
        -   [Setup](../applications/python/krylov.html#Setup){.reference
            .internal}
        -   [Computing the matrix
            elements](../applications/python/krylov.html#Computing-the-matrix-elements){.reference
            .internal}
        -   [Determining the ground state energy of the
            subspace](../applications/python/krylov.html#Determining-the-ground-state-energy-of-the-subspace){.reference
            .internal}
    -   [Quantum-Selected Configuration Interaction
        (QSCI)](../applications/python/qsci.html){.reference .internal}
        -   [0. Problem
            definition](../applications/python/qsci.html#0.-Problem-definition){.reference
            .internal}
        -   [1. Prepare an Approximate Quantum
            State](../applications/python/qsci.html#1.-Prepare-an-Approximate-Quantum-State){.reference
            .internal}
        -   [2 Quantum Sampling to Select
            Configuration](../applications/python/qsci.html#2-Quantum-Sampling-to-Select-Configuration){.reference
            .internal}
        -   [3. Classical Diagonalization on the Selected
            Subspace](../applications/python/qsci.html#3.-Classical-Diagonalization-on-the-Selected-Subspace){.reference
            .internal}
        -   [5. Compare
            results](../applications/python/qsci.html#5.-Compare-results){.reference
            .internal}
        -   [Reference](../applications/python/qsci.html#Reference){.reference
            .internal}
    -   [Using the Hadamard Test to Determine Quantum Krylov Subspace
        Decomposition Matrix
        Elements](../applications/python/hadamard_test.html){.reference
        .internal}
        -   [Numerical result as a
            reference:](../applications/python/hadamard_test.html#Numerical-result-as-a-reference:){.reference
            .internal}
        -   [Using [`Sample`{.docutils .literal .notranslate}]{.pre} to
            perform the Hadamard
            test](../applications/python/hadamard_test.html#Using-Sample-to-perform-the-Hadamard-test){.reference
            .internal}
        -   [Multi-GPU evaluation of QKSD matrix elements using the
            Hadamard
            Test](../applications/python/hadamard_test.html#Multi-GPU-evaluation-of-QKSD-matrix-elements-using-the-Hadamard-Test){.reference
            .internal}
            -   [Classically Diagonalize the Subspace
                Matrix](../applications/python/hadamard_test.html#Classically-Diagonalize-the-Subspace-Matrix){.reference
                .internal}
    -   [Spin-Hamiltonian Simulation Using
        CUDA-Q](../applications/python/hamiltonian_simulation.html){.reference
        .internal}
        -   [Introduction](../applications/python/hamiltonian_simulation.html#Introduction){.reference
            .internal}
            -   [Heisenberg
                Hamiltonian](../applications/python/hamiltonian_simulation.html#Heisenberg-Hamiltonian){.reference
                .internal}
            -   [Transverse Field Ising Model
                (TFIM)](../applications/python/hamiltonian_simulation.html#Transverse-Field-Ising-Model-(TFIM)){.reference
                .internal}
            -   [Time Evolution and Trotter
                Decomposition](../applications/python/hamiltonian_simulation.html#Time-Evolution-and-Trotter-Decomposition){.reference
                .internal}
        -   [Key
            steps](../applications/python/hamiltonian_simulation.html#Key-steps){.reference
            .internal}
            -   [1. Prepare initial
                state](../applications/python/hamiltonian_simulation.html#1.-Prepare-initial-state){.reference
                .internal}
            -   [2. Hamiltonian
                Trotterization](../applications/python/hamiltonian_simulation.html#2.-Hamiltonian-Trotterization){.reference
                .internal}
            -   [3. [`Compute`{.docutils .literal
                .notranslate}]{.pre}` `{.docutils .literal
                .notranslate}[`overlap`{.docutils .literal
                .notranslate}]{.pre}](../applications/python/hamiltonian_simulation.html#3.-Compute-overlap){.reference
                .internal}
            -   [4. Construct Heisenberg
                Hamiltonian](../applications/python/hamiltonian_simulation.html#4.-Construct-Heisenberg-Hamiltonian){.reference
                .internal}
            -   [5. Construct TFIM
                Hamiltonian](../applications/python/hamiltonian_simulation.html#5.-Construct-TFIM-Hamiltonian){.reference
                .internal}
            -   [6. Extract coefficients and Pauli
                words](../applications/python/hamiltonian_simulation.html#6.-Extract-coefficients-and-Pauli-words){.reference
                .internal}
        -   [Main
            code](../applications/python/hamiltonian_simulation.html#Main-code){.reference
            .internal}
        -   [Visualization of probablity over
            time](../applications/python/hamiltonian_simulation.html#Visualization-of-probablity-over-time){.reference
            .internal}
        -   [Expectation value over
            time:](../applications/python/hamiltonian_simulation.html#Expectation-value-over-time:){.reference
            .internal}
        -   [Visualization of expectation over
            time](../applications/python/hamiltonian_simulation.html#Visualization-of-expectation-over-time){.reference
            .internal}
        -   [Additional
            information](../applications/python/hamiltonian_simulation.html#Additional-information){.reference
            .internal}
        -   [Relevant
            references](../applications/python/hamiltonian_simulation.html#Relevant-references){.reference
            .internal}
    -   [Quantum
        Volume](../applications/python/quantum_volume.html){.reference
        .internal}
    -   [Readout Error
        Mitigation](../applications/python/readout_error_mitigation.html){.reference
        .internal}
        -   [Inverse confusion matrix from single-qubit noise
            model](../applications/python/readout_error_mitigation.html#Inverse-confusion-matrix-from-single-qubit-noise-model){.reference
            .internal}
        -   [Inverse confusion matrix from k local confusion
            matrices](../applications/python/readout_error_mitigation.html#Inverse-confusion-matrix-from-k-local-confusion-matrices){.reference
            .internal}
        -   [Inverse of full confusion
            matrix](../applications/python/readout_error_mitigation.html#Inverse-of-full-confusion-matrix){.reference
            .internal}
    -   [Quantum Enhanced Auxiliary Field Quantum Monte
        Carlo](../applications/python/afqmc.html){.reference .internal}
        -   [Hamiltonian preparation for
            VQE](../applications/python/afqmc.html#Hamiltonian-preparation-for-VQE){.reference
            .internal}
        -   [Run VQE with
            CUDA-Q](../applications/python/afqmc.html#Run-VQE-with-CUDA-Q){.reference
            .internal}
        -   [Auxiliary Field Quantum Monte Carlo
            (AFQMC)](../applications/python/afqmc.html#Auxiliary-Field-Quantum-Monte-Carlo-(AFQMC)){.reference
            .internal}
        -   [Preparation of the molecular
            Hamiltonian](../applications/python/afqmc.html#Preparation-of-the-molecular-Hamiltonian){.reference
            .internal}
        -   [Preparation of the trial wave
            function](../applications/python/afqmc.html#Preparation-of-the-trial-wave-function){.reference
            .internal}
        -   [Setup of the AFQMC
            parameters](../applications/python/afqmc.html#Setup-of-the-AFQMC-parameters){.reference
            .internal}
    -   [Factoring Integers With Shor's
        Algorithm](../applications/python/shors.html){.reference
        .internal}
        -   [Shor's
            algorithm](../applications/python/shors.html#Shor's-algorithm){.reference
            .internal}
            -   [Solving the order-finding problem
                classically](../applications/python/shors.html#Solving-the-order-finding-problem-classically){.reference
                .internal}
            -   [Solving the order-finding problem with a quantum
                algorithm](../applications/python/shors.html#Solving-the-order-finding-problem-with-a-quantum-algorithm){.reference
                .internal}
            -   [Determining the order from the measurement results of
                the phase
                kernel](../applications/python/shors.html#Determining-the-order-from-the-measurement-results-of-the-phase-kernel){.reference
                .internal}
            -   [Postscript](../applications/python/shors.html#Postscript){.reference
                .internal}
    -   [Generating the electronic
        Hamiltonian](../applications/python/generate_fermionic_ham.html){.reference
        .internal}
        -   [Second Quantized
            formulation.](../applications/python/generate_fermionic_ham.html#Second-Quantized-formulation.){.reference
            .internal}
            -   [Computational
                Implementation](../applications/python/generate_fermionic_ham.html#Computational-Implementation){.reference
                .internal}
            -   [(a) Generate the molecular Hamiltonian using Restricted
                Hartree Fock molecular
                orbitals](../applications/python/generate_fermionic_ham.html#(a)-Generate-the-molecular-Hamiltonian-using-Restricted-Hartree-Fock-molecular-orbitals){.reference
                .internal}
            -   [(b) Generate the molecular Hamiltonian using
                Unrestricted Hartree Fock molecular
                orbitals](../applications/python/generate_fermionic_ham.html#(b)-Generate-the-molecular-Hamiltonian-using-Unrestricted-Hartree-Fock-molecular-orbitals){.reference
                .internal}
            -   [(a) Generate the active space hamiltonian using RHF
                molecular
                orbitals.](../applications/python/generate_fermionic_ham.html#(a)-Generate-the-active-space-hamiltonian-using-RHF-molecular-orbitals.){.reference
                .internal}
            -   [(b) Generate the active space Hamiltonian using the
                natural orbitals computed from MP2
                simulation](../applications/python/generate_fermionic_ham.html#(b)-Generate-the-active-space-Hamiltonian-using-the-natural-orbitals-computed-from-MP2-simulation){.reference
                .internal}
            -   [(c) Generate the active space Hamiltonian computed from
                the CASSCF molecular
                orbitals](../applications/python/generate_fermionic_ham.html#(c)-Generate-the-active-space-Hamiltonian-computed-from-the-CASSCF-molecular-orbitals){.reference
                .internal}
            -   [(d) Generate the electronic Hamiltonian using
                ROHF](../applications/python/generate_fermionic_ham.html#(d)-Generate-the-electronic-Hamiltonian-using-ROHF){.reference
                .internal}
            -   [(e) Generate electronic Hamiltonian using
                UHF](../applications/python/generate_fermionic_ham.html#(e)-Generate-electronic-Hamiltonian-using-UHF){.reference
                .internal}
    -   [The UCCSD Wavefunction
        ansatz](../applications/python/uccsd_wf_ansatz.html){.reference
        .internal}
        -   [What is
            UCCSD?](../applications/python/uccsd_wf_ansatz.html#What-is-UCCSD?){.reference
            .internal}
        -   [Implementation in Quantum
            Computing](../applications/python/uccsd_wf_ansatz.html#Implementation-in-Quantum-Computing){.reference
            .internal}
        -   [Run
            VQE](../applications/python/uccsd_wf_ansatz.html#Run-VQE){.reference
            .internal}
        -   [Challenges and
            consideration](../applications/python/uccsd_wf_ansatz.html#Challenges-and-consideration){.reference
            .internal}
    -   [Approximate State Preparation using MPS Sequential
        Encoding](../applications/python/mps_encoding.html){.reference
        .internal}
        -   [Ran's
            approach](../applications/python/mps_encoding.html#Ran's-approach){.reference
            .internal}
    -   [Sample-Based Krylov Quantum Diagonalization
        (SKQD)](../applications/python/skqd.html){.reference .internal}
        -   [Why
            SKQD?](../applications/python/skqd.html#Why-SKQD?){.reference
            .internal}
        -   [Understanding Krylov
            Subspaces](../applications/python/skqd.html#Understanding-Krylov-Subspaces){.reference
            .internal}
            -   [What is a Krylov
                Subspace?](../applications/python/skqd.html#What-is-a-Krylov-Subspace?){.reference
                .internal}
            -   [The SKQD
                Algorithm](../applications/python/skqd.html#The-SKQD-Algorithm){.reference
                .internal}
        -   [Problem Setup: 22-Qubit Heisenberg
            Model](../applications/python/skqd.html#Problem-Setup:-22-Qubit-Heisenberg-Model){.reference
            .internal}
        -   [Krylov State Generation via Repeated
            Evolution](../applications/python/skqd.html#Krylov-State-Generation-via-Repeated-Evolution){.reference
            .internal}
        -   [Quantum Measurements and
            Sampling](../applications/python/skqd.html#Quantum-Measurements-and-Sampling){.reference
            .internal}
            -   [The Sampling
                Process](../applications/python/skqd.html#The-Sampling-Process){.reference
                .internal}
        -   [Classical Post-Processing and
            Diagonalization](../applications/python/skqd.html#Classical-Post-Processing-and-Diagonalization){.reference
            .internal}
            -   [Matrix Construction
                Details](../applications/python/skqd.html#Matrix-Construction-Details){.reference
                .internal}
            -   [Approach 1: GPU-Vectorized CSR Sparse
                Matrix](../applications/python/skqd.html#Approach-1:-GPU-Vectorized-CSR-Sparse-Matrix){.reference
                .internal}
            -   [Approach 2: Matrix-Free Lanczos via
                [`distributed_eigsh`{.docutils .literal
                .notranslate}]{.pre}](../applications/python/skqd.html#Approach-2:-Matrix-Free-Lanczos-via-distributed_eigsh){.reference
                .internal}
        -   [Results Analysis and
            Convergence](../applications/python/skqd.html#Results-Analysis-and-Convergence){.reference
            .internal}
            -   [What to
                Expect:](../applications/python/skqd.html#What-to-Expect:){.reference
                .internal}
        -   [Postprocessing Acceleration: CSR matrix approach, single
            GPU vs
            CPU](../applications/python/skqd.html#Postprocessing-Acceleration:-CSR-matrix-approach,-single-GPU-vs-CPU){.reference
            .internal}
        -   [Postprocessing Scale-Up and Scale-Out: Linear Operator
            Approach, Multi-GPU
            Multi-Node](../applications/python/skqd.html#Postprocessing-Scale-Up-and-Scale-Out:-Linear-Operator-Approach,-Multi-GPU-Multi-Node){.reference
            .internal}
            -   [Saving Hamiltonian
                Data](../applications/python/skqd.html#Saving-Hamiltonian-Data){.reference
                .internal}
            -   [Running the Distributed
                Solver](../applications/python/skqd.html#Running-the-Distributed-Solver){.reference
                .internal}
        -   [Summary](../applications/python/skqd.html#Summary){.reference
            .internal}
    -   [Entanglement Accelerates Quantum
        Simulation](../applications/python/entanglement_acc_hamiltonian_simulation.html){.reference
        .internal}
        -   [2. Model
            Definition](../applications/python/entanglement_acc_hamiltonian_simulation.html#2.-Model-Definition){.reference
            .internal}
            -   [2.1 Initial product
                state](../applications/python/entanglement_acc_hamiltonian_simulation.html#2.1-Initial-product-state){.reference
                .internal}
            -   [2.2 QIMF
                Hamiltonian](../applications/python/entanglement_acc_hamiltonian_simulation.html#2.2-QIMF-Hamiltonian){.reference
                .internal}
            -   [2.3 First-Order Trotter Formula
                (PF1)](../applications/python/entanglement_acc_hamiltonian_simulation.html#2.3-First-Order-Trotter-Formula-(PF1)){.reference
                .internal}
            -   [2.4 PF1 step for the QIMF
                partition](../applications/python/entanglement_acc_hamiltonian_simulation.html#2.4-PF1-step-for-the-QIMF-partition){.reference
                .internal}
            -   [2.5 Hamiltonian
                helpers](../applications/python/entanglement_acc_hamiltonian_simulation.html#2.5-Hamiltonian-helpers){.reference
                .internal}
        -   [3. Entanglement
            metrics](../applications/python/entanglement_acc_hamiltonian_simulation.html#3.-Entanglement-metrics){.reference
            .internal}
        -   [4. Simulation
            workflow](../applications/python/entanglement_acc_hamiltonian_simulation.html#4.-Simulation-workflow){.reference
            .internal}
            -   [4.1 Single-step Trotter
                error](../applications/python/entanglement_acc_hamiltonian_simulation.html#4.1-Single-step-Trotter-error){.reference
                .internal}
            -   [4.2 Dual trajectory
                update](../applications/python/entanglement_acc_hamiltonian_simulation.html#4.2-Dual-trajectory-update){.reference
                .internal}
        -   [5. Reproducing the paper's Figure
            1a](../applications/python/entanglement_acc_hamiltonian_simulation.html#5.-Reproducing-the-paper’s-Figure-1a){.reference
            .internal}
            -   [5.1 Visualising the joint
                behaviour](../applications/python/entanglement_acc_hamiltonian_simulation.html#5.1-Visualising-the-joint-behaviour){.reference
                .internal}
            -   [5.2 Interpreting the
                result](../applications/python/entanglement_acc_hamiltonian_simulation.html#5.2-Interpreting-the-result){.reference
                .internal}
        -   [6. References and further
            reading](../applications/python/entanglement_acc_hamiltonian_simulation.html#6.-References-and-further-reading){.reference
            .internal}
    -   [Pre-Trajectory Sampling with Batch Execution
        (PTSBE)](../applications/python/ptsbe.html){.reference
        .internal}
        -   [Set up the
            environment](../applications/python/ptsbe.html#Set-up-the-environment){.reference
            .internal}
        -   [Define the circuit and noise
            model](../applications/python/ptsbe.html#Define-the-circuit-and-noise-model){.reference
            .internal}
            -   [Inline noise with [`apply_noise`{.docutils .literal
                .notranslate}]{.pre}](../applications/python/ptsbe.html#Inline-noise-with-apply_noise){.reference
                .internal}
        -   [Run PTSBE
            sampling](../applications/python/ptsbe.html#Run-PTSBE-sampling){.reference
            .internal}
            -   [Larger circuit for execution
                data](../applications/python/ptsbe.html#Larger-circuit-for-execution-data){.reference
                .internal}
        -   [Inspecting trajectories with execution
            data](../applications/python/ptsbe.html#Inspecting-trajectories-with-execution-data){.reference
            .internal}
        -   [Performance of PTSBE vs standard noisy
            sampling](../applications/python/ptsbe.html#Performance-of-PTSBE-vs-standard-noisy-sampling){.reference
            .internal}
-   [Backends](backends/backends.html){.reference .internal}
    -   [Circuit Simulation](backends/simulators.html){.reference
        .internal}
        -   [State Vector
            Simulators](backends/sims/svsims.html){.reference .internal}
            -   [CPU](backends/sims/svsims.html#cpu){.reference
                .internal}
            -   [Single-GPU](backends/sims/svsims.html#single-gpu){.reference
                .internal}
            -   [Multi-GPU
                multi-node](backends/sims/svsims.html#multi-gpu-multi-node){.reference
                .internal}
        -   [Tensor Network
            Simulators](backends/sims/tnsims.html){.reference .internal}
            -   [Multi-GPU
                multi-node](backends/sims/tnsims.html#multi-gpu-multi-node){.reference
                .internal}
            -   [Matrix product
                state](backends/sims/tnsims.html#matrix-product-state){.reference
                .internal}
            -   [Fermioniq](backends/sims/tnsims.html#fermioniq){.reference
                .internal}
        -   [Multi-QPU
            Simulators](backends/sims/mqpusims.html){.reference
            .internal}
            -   [Simulate Multiple QPUs in
                Parallel](backends/sims/mqpusims.html#simulate-multiple-qpus-in-parallel){.reference
                .internal}
            -   [Multi-QPU with Multi-Node Multi-GPU
                Backends](backends/sims/mqpusims.html#multi-qpu-with-multi-node-multi-gpu-backends){.reference
                .internal}
        -   [Noisy Simulators](backends/sims/noisy.html){.reference
            .internal}
            -   [Trajectory Noisy
                Simulation](backends/sims/noisy.html#trajectory-noisy-simulation){.reference
                .internal}
            -   [Density
                Matrix](backends/sims/noisy.html#density-matrix){.reference
                .internal}
            -   [Stim](backends/sims/noisy.html#stim){.reference
                .internal}
            -   [[`cuStabilizer`{.docutils .literal
                .notranslate}]{.pre}](backends/sims/noisy.html#custabilizer){.reference
                .internal}
        -   [Photonics
            Simulators](backends/sims/photonics.html){.reference
            .internal}
            -   [orca-photonics](backends/sims/photonics.html#orca-photonics){.reference
                .internal}
    -   [Quantum Hardware (QPUs)](backends/hardware.html){.reference
        .internal}
        -   [Ion Trap QPUs](backends/hardware/iontrap.html){.reference
            .internal}
            -   [IonQ](backends/hardware/iontrap.html#ionq){.reference
                .internal}
            -   [Quantinuum](backends/hardware/iontrap.html#quantinuum){.reference
                .internal}
        -   [Superconducting
            QPUs](backends/hardware/superconducting.html){.reference
            .internal}
            -   [Anyon Technologies/Anyon
                Computing](backends/hardware/superconducting.html#anyon-technologies-anyon-computing){.reference
                .internal}
            -   [IQM](backends/hardware/superconducting.html#iqm){.reference
                .internal}
            -   [OQC](backends/hardware/superconducting.html#oqc){.reference
                .internal}
            -   [TII](backends/hardware/superconducting.html#tii){.reference
                .internal}
        -   [Neutral Atom
            QPUs](backends/hardware/neutralatom.html){.reference
            .internal}
            -   [Infleqtion](backends/hardware/neutralatom.html#infleqtion){.reference
                .internal}
            -   [Pasqal](backends/hardware/neutralatom.html#pasqal){.reference
                .internal}
            -   [QuEra
                Computing](backends/hardware/neutralatom.html#quera-computing){.reference
                .internal}
        -   [Photonic QPUs](backends/hardware/photonic.html){.reference
            .internal}
            -   [ORCA
                Computing](backends/hardware/photonic.html#orca-computing){.reference
                .internal}
        -   [Quantum Control
            Systems](backends/hardware/qcontrol.html){.reference
            .internal}
            -   [Quantum
                Machines](backends/hardware/qcontrol.html#quantum-machines){.reference
                .internal}
    -   [Dynamics
        Simulation](backends/dynamics_backends.html){.reference
        .internal}
    -   [Cloud](backends/cloud.html){.reference .internal}
        -   [Amazon Braket
            (braket)](backends/cloud/braket.html){.reference .internal}
            -   [Setting
                Credentials](backends/cloud/braket.html#setting-credentials){.reference
                .internal}
            -   [Submitting](backends/cloud/braket.html#submitting){.reference
                .internal}
        -   [Scaleway QaaS
            (scaleway)](backends/cloud/scaleway.html){.reference
            .internal}
            -   [Setting
                Credentials](backends/cloud/scaleway.html#setting-credentials){.reference
                .internal}
            -   [Submitting](backends/cloud/scaleway.html#submitting){.reference
                .internal}
            -   [Manage your QPU
                session](backends/cloud/scaleway.html#manage-your-qpu-session){.reference
                .internal}
        -   [qBraid](backends/cloud/qbraid.html){.reference .internal}
            -   [Setting
                Credentials](backends/cloud/qbraid.html#setting-credentials){.reference
                .internal}
            -   [Submitting](backends/cloud/qbraid.html#submitting){.reference
                .internal}
-   [Dynamics](#){.current .reference .internal}
    -   [Quick Start](#quick-start){.reference .internal}
    -   [Operator](#operator){.reference .internal}
    -   [Time-Dependent Dynamics](#time-dependent-dynamics){.reference
        .internal}
    -   [Super-operator
        Representation](#super-operator-representation){.reference
        .internal}
    -   [Numerical Integrators](#numerical-integrators){.reference
        .internal}
    -   [Batch simulation](#batch-simulation){.reference .internal}
    -   [Multi-GPU Multi-Node
        Execution](#multi-gpu-multi-node-execution){.reference
        .internal}
    -   [Examples](#examples){.reference .internal}
-   [Realtime](realtime.html){.reference .internal}
    -   [Installation](realtime/installation.html){.reference .internal}
        -   [Prerequisites](realtime/installation.html#prerequisites){.reference
            .internal}
        -   [HSB FPGA IP core and RFSoC
            bit-file](realtime/installation.html#hsb-fpga-ip-core-and-rfsoc-bit-file){.reference
            .internal}
        -   [Setup](realtime/installation.html#setup){.reference
            .internal}
        -   [Latency
            Measurement](realtime/installation.html#latency-measurement){.reference
            .internal}
    -   [Host API](realtime/host.html){.reference .internal}
        -   [What is the
            GpuRoceTransceiver?](realtime/host.html#what-is-the-gpurocetransceiver){.reference
            .internal}
        -   [Transport
            Mechanisms](realtime/host.html#transport-mechanisms){.reference
            .internal}
            -   [Supported Transport
                Options](realtime/host.html#supported-transport-options){.reference
                .internal}
        -   [The 3-Kernel Architecture (GpuRoceTransceiver Example)
            {#three-kernel-architecture}](realtime/host.html#the-3-kernel-architecture-gpurocetransceiver-example-three-kernel-architecture){.reference
            .internal}
            -   [Data Flow
                Summary](realtime/host.html#data-flow-summary){.reference
                .internal}
            -   [Why 3
                Kernels?](realtime/host.html#why-3-kernels){.reference
                .internal}
        -   [Unified Dispatch
            Mode](realtime/host.html#unified-dispatch-mode){.reference
            .internal}
            -   [Architecture](realtime/host.html#architecture){.reference
                .internal}
            -   [Transport-Agnostic
                Design](realtime/host.html#transport-agnostic-design){.reference
                .internal}
            -   [When to Use Which
                Mode](realtime/host.html#when-to-use-which-mode){.reference
                .internal}
            -   [Host API
                Extensions](realtime/host.html#host-api-extensions){.reference
                .internal}
            -   [Wiring Example (Unified Mode with
                GpuRoceTransceiver)](realtime/host.html#wiring-example-unified-mode-with-gpurocetransceiver){.reference
                .internal}
        -   [What This API Does (In One
            Paragraph)](realtime/host.html#what-this-api-does-in-one-paragraph){.reference
            .internal}
        -   [Scope](realtime/host.html#scope){.reference .internal}
        -   [Terms and
            Components](realtime/host.html#terms-and-components){.reference
            .internal}
        -   [Schema Data
            Structures](realtime/host.html#schema-data-structures){.reference
            .internal}
            -   [Type
                Descriptors](realtime/host.html#type-descriptors){.reference
                .internal}
            -   [Handler
                Schema](realtime/host.html#handler-schema){.reference
                .internal}
        -   [RPC Messaging
            Protocol](realtime/host.html#rpc-messaging-protocol){.reference
            .internal}
        -   [Host API
            Overview](realtime/host.html#host-api-overview){.reference
            .internal}
        -   [Manager and Dispatcher
            Topology](realtime/host.html#manager-and-dispatcher-topology){.reference
            .internal}
        -   [Host API
            Functions](realtime/host.html#host-api-functions){.reference
            .internal}
            -   [Occupancy Query and Eager Module
                Loading](realtime/host.html#occupancy-query-and-eager-module-loading){.reference
                .internal}
            -   [Graph-Based Dispatch
                Functions](realtime/host.html#graph-based-dispatch-functions){.reference
                .internal}
            -   [Kernel Launch Helper
                Functions](realtime/host.html#kernel-launch-helper-functions){.reference
                .internal}
        -   [Memory Layout and Ring Buffer
            Wiring](realtime/host.html#memory-layout-and-ring-buffer-wiring){.reference
            .internal}
        -   [Step-by-Step: Wiring the Host API
            (Minimal)](realtime/host.html#step-by-step-wiring-the-host-api-minimal){.reference
            .internal}
        -   [Device Handler and Function
            ID](realtime/host.html#device-handler-and-function-id){.reference
            .internal}
            -   [Multi-Argument Handler
                Example](realtime/host.html#multi-argument-handler-example){.reference
                .internal}
        -   [CUDA Graph Dispatch
            Mode](realtime/host.html#cuda-graph-dispatch-mode){.reference
            .internal}
            -   [Requirements](realtime/host.html#requirements){.reference
                .internal}
            -   [Graph-Based Dispatch
                API](realtime/host.html#graph-based-dispatch-api){.reference
                .internal}
            -   [Graph Handler Setup
                Example](realtime/host.html#graph-handler-setup-example){.reference
                .internal}
            -   [Graph Capture and
                Instantiation](realtime/host.html#graph-capture-and-instantiation){.reference
                .internal}
            -   [When to Use Graph
                Dispatch](realtime/host.html#when-to-use-graph-dispatch){.reference
                .internal}
            -   [Graph vs Device Call
                Dispatch](realtime/host.html#graph-vs-device-call-dispatch){.reference
                .internal}
        -   [Building and Sending an RPC
            Message](realtime/host.html#building-and-sending-an-rpc-message){.reference
            .internal}
        -   [Reading the
            Response](realtime/host.html#reading-the-response){.reference
            .internal}
        -   [Schema-Driven Argument
            Parsing](realtime/host.html#schema-driven-argument-parsing){.reference
            .internal}
        -   [GpuRoceTransceiver 3-Kernel Workflow
            (Primary)](realtime/host.html#gpurocetransceiver-3-kernel-workflow-primary){.reference
            .internal}
        -   [NIC-Free Testing (No GpuRoceTransceiver / No
            ConnectX-7)](realtime/host.html#nic-free-testing-no-gpurocetransceiver-no-connectx-7){.reference
            .internal}
        -   [Troubleshooting](realtime/host.html#troubleshooting){.reference
            .internal}
    -   [Messaging Protocol](realtime/protocol.html){.reference
        .internal}
        -   [Scope](realtime/protocol.html#scope){.reference .internal}
        -   [RPC Header /
            Response](realtime/protocol.html#rpc-header-response){.reference
            .internal}
        -   [Request ID
            Semantics](realtime/protocol.html#request-id-semantics){.reference
            .internal}
        -   [[`PTP`{.docutils .literal .notranslate}]{.pre} Timestamp
            Semantics](realtime/protocol.html#ptp-timestamp-semantics){.reference
            .internal}
        -   [Function ID
            Semantics](realtime/protocol.html#function-id-semantics){.reference
            .internal}
        -   [Schema and Payload
            Interpretation](realtime/protocol.html#schema-and-payload-interpretation){.reference
            .internal}
            -   [Type
                System](realtime/protocol.html#type-system){.reference
                .internal}
        -   [Payload
            Encoding](realtime/protocol.html#payload-encoding){.reference
            .internal}
            -   [Single-Argument
                Payloads](realtime/protocol.html#single-argument-payloads){.reference
                .internal}
            -   [Multi-Argument
                Payloads](realtime/protocol.html#multi-argument-payloads){.reference
                .internal}
            -   [Size
                Constraints](realtime/protocol.html#size-constraints){.reference
                .internal}
            -   [Encoding
                Examples](realtime/protocol.html#encoding-examples){.reference
                .internal}
            -   [Bit-Packed Data
                Encoding](realtime/protocol.html#bit-packed-data-encoding){.reference
                .internal}
            -   [Multi-Bit Measurement
                Encoding](realtime/protocol.html#multi-bit-measurement-encoding){.reference
                .internal}
        -   [Response
            Encoding](realtime/protocol.html#response-encoding){.reference
            .internal}
            -   [Single-Result
                Response](realtime/protocol.html#single-result-response){.reference
                .internal}
            -   [Multi-Result
                Response](realtime/protocol.html#multi-result-response){.reference
                .internal}
            -   [Status
                Codes](realtime/protocol.html#status-codes){.reference
                .internal}
        -   [QEC-Specific Usage
            Example](realtime/protocol.html#qec-specific-usage-example){.reference
            .internal}
            -   [QEC
                Terminology](realtime/protocol.html#qec-terminology){.reference
                .internal}
            -   [QEC Decoder
                Handler](realtime/protocol.html#qec-decoder-handler){.reference
                .internal}
            -   [Decoding
                Rounds](realtime/protocol.html#decoding-rounds){.reference
                .internal}
    -   [CPU RoCE Transport](realtime/cpu_transport.html){.reference
        .internal}
        -   [C ABI](realtime/cpu_transport.html#c-abi){.reference
            .internal}
        -   [Two-phase bring-up ([`setup`{.docutils .literal
            .notranslate}]{.pre} / [`connect`{.docutils .literal
            .notranslate}]{.pre})](realtime/cpu_transport.html#two-phase-bring-up-setup-connect){.reference
            .internal}
        -   [TX modes](realtime/cpu_transport.html#tx-modes){.reference
            .internal}
        -   [Testing](realtime/cpu_transport.html#testing){.reference
            .internal}
    -   [Device Call Channels](realtime/device_call.html){.reference
        .internal}
        -   [The [`device_call`{.docutils .literal .notranslate}]{.pre}
            model](realtime/device_call.html#the-device-call-model){.reference
            .internal}
        -   [Selecting a
            channel](realtime/device_call.html#selecting-a-channel){.reference
            .internal}
        -   [Extending an in-process
            service](realtime/device_call.html#extending-an-in-process-service){.reference
            .internal}
        -   [The [`cpu_roce`{.docutils .literal .notranslate}]{.pre}
            channel](realtime/device_call.html#the-cpu-roce-channel){.reference
            .internal}
            -   [Wire pattern
                (FPGA-compatible)](realtime/device_call.html#wire-pattern-fpga-compatible){.reference
                .internal}
            -   [Connection
                setup](realtime/device_call.html#connection-setup){.reference
                .internal}
            -   [Running
                it](realtime/device_call.html#running-it){.reference
                .internal}
            -   [Test
                harness](realtime/device_call.html#test-harness){.reference
                .internal}
-   [CUDA-Q QEC](cudaq-qec/cudaq-qec.html){.reference .internal}
-   [CUDA-Q
    Algorithms](cudaq-algorithms/cudaq-algorithms.html){.reference
    .internal}
-   [Installation](install/install.html){.reference .internal}
    -   [Local Installation](install/local_installation.html){.reference
        .internal}
        -   [Introduction](install/local_installation.html#introduction){.reference
            .internal}
            -   [Docker](install/local_installation.html#docker){.reference
                .internal}
            -   [Known Blackwell
                Issues](install/local_installation.html#known-blackwell-issues){.reference
                .internal}
            -   [Singularity](install/local_installation.html#singularity){.reference
                .internal}
            -   [Python
                wheels](install/local_installation.html#python-wheels){.reference
                .internal}
            -   [Pre-built
                binaries](install/local_installation.html#pre-built-binaries){.reference
                .internal}
        -   [Development with VS
            Code](install/local_installation.html#development-with-vs-code){.reference
            .internal}
            -   [Using a Docker
                container](install/local_installation.html#using-a-docker-container){.reference
                .internal}
            -   [Using a Singularity
                container](install/local_installation.html#using-a-singularity-container){.reference
                .internal}
        -   [Connecting to a Remote
            Host](install/local_installation.html#connecting-to-a-remote-host){.reference
            .internal}
            -   [Developing with Remote
                Tunnels](install/local_installation.html#developing-with-remote-tunnels){.reference
                .internal}
            -   [Remote Access via
                SSH](install/local_installation.html#remote-access-via-ssh){.reference
                .internal}
        -   [DGX
            Cloud](install/local_installation.html#dgx-cloud){.reference
            .internal}
            -   [Get
                Started](install/local_installation.html#get-started){.reference
                .internal}
            -   [Use
                JupyterLab](install/local_installation.html#use-jupyterlab){.reference
                .internal}
            -   [Use VS
                Code](install/local_installation.html#use-vs-code){.reference
                .internal}
        -   [Additional CUDA
            Tools](install/local_installation.html#additional-cuda-tools){.reference
            .internal}
            -   [Installation via
                PyPI](install/local_installation.html#installation-via-pypi){.reference
                .internal}
            -   [Installation In Container
                Images](install/local_installation.html#installation-in-container-images){.reference
                .internal}
            -   [Installing Pre-built
                Binaries](install/local_installation.html#installing-pre-built-binaries){.reference
                .internal}
        -   [Distributed Computing with
            MPI](install/local_installation.html#distributed-computing-with-mpi){.reference
            .internal}
        -   [Updating
            CUDA-Q](install/local_installation.html#updating-cuda-q){.reference
            .internal}
        -   [Dependencies and
            Compatibility](install/local_installation.html#dependencies-and-compatibility){.reference
            .internal}
            -   [Dynamic linking to GMP and
                MPFR](install/local_installation.html#dynamic-linking-to-gmp-and-mpfr){.reference
                .internal}
        -   [Next
            Steps](install/local_installation.html#next-steps){.reference
            .internal}
    -   [Data Center
        Installation](install/data_center_install.html){.reference
        .internal}
        -   [Prerequisites](install/data_center_install.html#prerequisites){.reference
            .internal}
        -   [Build
            Dependencies](install/data_center_install.html#build-dependencies){.reference
            .internal}
            -   [CUDA](install/data_center_install.html#cuda){.reference
                .internal}
            -   [Toolchain](install/data_center_install.html#toolchain){.reference
                .internal}
        -   [Building
            CUDA-Q](install/data_center_install.html#building-cuda-q){.reference
            .internal}
        -   [Python
            Support](install/data_center_install.html#python-support){.reference
            .internal}
        -   [C++
            Support](install/data_center_install.html#c-support){.reference
            .internal}
        -   [Installation on the
            Host](install/data_center_install.html#installation-on-the-host){.reference
            .internal}
            -   [CUDA Runtime
                Libraries](install/data_center_install.html#cuda-runtime-libraries){.reference
                .internal}
            -   [MPI](install/data_center_install.html#mpi){.reference
                .internal}
-   [Integration](integration/integration.html){.reference .internal}
    -   [Downstream CMake
        Integration](integration/cmake_app.html){.reference .internal}
        -   [Linking objects compiled with [`nvq++`{.code .docutils
            .literal .notranslate}]{.pre}` `{.code .docutils .literal
            .notranslate}[`-c`{.code .docutils .literal
            .notranslate}]{.pre}](integration/cmake_app.html#linking-objects-compiled-with-nvq-c){.reference
            .internal}
    -   [Combining CUDA with
        CUDA-Q](integration/cuda_gpu.html){.reference .internal}
    -   [Integrating with Third-Party
        Libraries](integration/libraries.html){.reference .internal}
        -   [Calling a CUDA-Q library from
            C++](integration/libraries.html#calling-a-cuda-q-library-from-c){.reference
            .internal}
        -   [Calling an C++ library from
            CUDA-Q](integration/libraries.html#calling-an-c-library-from-cuda-q){.reference
            .internal}
        -   [Interfacing between binaries compiled with a different
            toolchains](integration/libraries.html#interfacing-between-binaries-compiled-with-a-different-toolchains){.reference
            .internal}
-   [Extending](extending/extending.html){.reference .internal}
    -   [Compiler development](extending/compiler/index.html){.reference
        .internal}
        -   [Compiler IR](extending/compiler/cudaq_ir.html){.reference
            .internal}
            -   [CUDA-Q
                dialects](extending/compiler/cudaq_ir.html#cuda-q-dialects){.reference
                .internal}
            -   [Source and
                tests](extending/compiler/cudaq_ir.html#source-and-tests){.reference
                .internal}
        -   [Value-semantics IR change
            log](extending/compiler/ir_changelog.html){.reference
            .internal}
            -   [Producing this
                IR](extending/compiler/ir_changelog.html#producing-this-ir){.reference
                .internal}
            -   [Upcoming release ([`main`{.docutils .literal
                .notranslate}]{.pre}
                branch)](extending/compiler/ir_changelog.html#upcoming-release-main-branch){.reference
                .internal}
            -   [0.16.0](extending/compiler/ir_changelog.html#id5){.reference
                .internal}
        -   [External compiler pass
            plugins](extending/compiler/pass_plugins.html){.reference
            .internal}
            -   [Implement and register the
                pass](extending/compiler/pass_plugins.html#implement-and-register-the-pass){.reference
                .internal}
            -   [Build the
                plugin](extending/compiler/pass_plugins.html#build-the-plugin){.reference
                .internal}
            -   [Load and test the
                plugin](extending/compiler/pass_plugins.html#load-and-test-the-plugin){.reference
                .internal}
        -   [Using compile targets to customize
            compilation](extending/compiler/compile_targets.html){.reference
            .internal}
            -   [Constructing single-stage compile
                targets](extending/compiler/compile_targets.html#constructing-single-stage-compile-targets){.reference
                .internal}
            -   [Setting compile targets with [`set_target`{.docutils
                .literal
                .notranslate}]{.pre}](extending/compiler/compile_targets.html#setting-compile-targets-with-set-target){.reference
                .internal}
            -   [Example](extending/compiler/compile_targets.html#example){.reference
                .internal}
    -   [Add a hardware backend](extending/backend.html){.reference
        .internal}
        -   [Plugin Directory
            Structure](extending/backend.html#plugin-directory-structure){.reference
            .internal}
        -   [REST-Style Backends (Server
            Helper)](extending/backend.html#rest-style-backends-server-helper){.reference
            .internal}
            -   [Server Helper
                Class](extending/backend.html#server-helper-class){.reference
                .internal}
            -   [Target YAML
                Configuration](extending/backend.html#target-yaml-configuration){.reference
                .internal}
            -   [CMake Build
                File](extending/backend.html#cmake-build-file){.reference
                .internal}
        -   [Auxiliary Files and [`%PLUGIN_ROOT%`{.docutils .literal
            .notranslate}]{.pre}](extending/backend.html#auxiliary-files-and-plugin-root){.reference
            .internal}
        -   [Testing Your
            Backend](extending/backend.html#testing-your-backend){.reference
            .internal}
        -   [Example
            Usage](extending/backend.html#example-usage){.reference
            .internal}
        -   [Next Steps](extending/backend.html#next-steps){.reference
            .internal}
    -   [Package & distribute a backend
        plugin](extending/packaging.html){.reference .internal}
        -   [Plugin Package
            Layout](extending/packaging.html#plugin-package-layout){.reference
            .internal}
        -   [How to pre-compile a target config
            YAML](extending/packaging.html#how-to-pre-compile-a-target-config-yaml){.reference
            .internal}
        -   [Target YAML Reference (Plugin
            Fields)](extending/packaging.html#target-yaml-reference-plugin-fields){.reference
            .internal}
            -   [[`%PLUGIN_ROOT%`{.docutils .literal
                .notranslate}]{.pre}](extending/packaging.html#plugin-root){.reference
                .internal}
            -   [[`target-arguments`{.docutils .literal
                .notranslate}]{.pre}](extending/packaging.html#target-arguments){.reference
                .internal}
        -   [Building with [`CUDAQ_EXTERNAL_PROJECTS`{.docutils .literal
            .notranslate}]{.pre}](extending/packaging.html#building-with-cudaq-external-projects){.reference
            .internal}
            -   [Baking a target into the pre-compiled database instead
                of shipping a
                plugin](extending/packaging.html#baking-a-target-into-the-pre-compiled-database-instead-of-shipping-a-plugin){.reference
                .internal}
        -   [Python
            Packaging](extending/packaging.html#python-packaging){.reference
            .internal}
            -   [[`pyproject.toml`{.docutils .literal
                .notranslate}]{.pre}](extending/packaging.html#pyproject-toml){.reference
                .internal}
            -   [[`__init__.py`{.docutils .literal
                .notranslate}]{.pre}](extending/packaging.html#init-py){.reference
                .internal}
            -   [[`__main__.py`{.docutils .literal .notranslate}]{.pre}
                ([`--install-nvqpp`{.docutils .literal
                .notranslate}]{.pre}
                hook)](extending/packaging.html#main-py-install-nvqpp-hook){.reference
                .internal}
        -   [Installing the Plugin for End
            Users](extending/packaging.html#installing-the-plugin-for-end-users){.reference
            .internal}
            -   [[`pip`{.docutils .literal
                .notranslate}]{.pre}` `{.docutils .literal
                .notranslate}[`install`{.docutils .literal
                .notranslate}]{.pre} (Python --- zero
                config)](extending/packaging.html#pip-install-python-zero-config){.reference
                .internal}
            -   [[`--install-nvqpp`{.docutils .literal
                .notranslate}]{.pre} (make visible to [`nvq++`{.docutils
                .literal
                .notranslate}]{.pre})](extending/packaging.html#install-nvqpp-make-visible-to-nvq){.reference
                .internal}
            -   [[`cudaq-install-plugin`{.docutils .literal
                .notranslate}]{.pre} (C++-only
                workflows)](extending/packaging.html#cudaq-install-plugin-c-only-workflows){.reference
                .internal}
        -   [Discovery
            Mechanics](extending/packaging.html#discovery-mechanics){.reference
            .internal}
            -   [[`nvq++`{.docutils .literal .notranslate}]{.pre} target
                resolution](extending/packaging.html#nvq-target-resolution){.reference
                .internal}
            -   [Python target
                resolution](extending/packaging.html#python-target-resolution){.reference
                .internal}
            -   [Environment
                variables](extending/packaging.html#environment-variables){.reference
                .internal}
        -   [Reference
            Plugins](extending/packaging.html#reference-plugins){.reference
            .internal}
        -   [Quick-Start
            Checklist](extending/packaging.html#quick-start-checklist){.reference
            .internal}
    -   [Create an NVQIR
        simulator](extending/nvqir_simulator.html){.reference .internal}
        -   [[`CircuitSimulator`{.code .docutils .literal
            .notranslate}]{.pre}](extending/nvqir_simulator.html#circuitsimulator){.reference
            .internal}
        -   [Let's see this in
            action](extending/nvqir_simulator.html#let-s-see-this-in-action){.reference
            .internal}
-   [Community](../community/index.html){.reference .internal}
    -   [Projects](../community/index.html#projects){.reference
        .internal}
        -   [cudaq-convert](../community/cudaq_convert/index.html){.reference
            .internal}
            -   [Overview](../community/cudaq_convert/index.html#overview){.reference
                .internal}
            -   [Installation](../community/cudaq_convert/index.html#installation){.reference
                .internal}
            -   [Example](../community/cudaq_convert/index.html#example){.reference
                .internal}
            -   [Known
                limitations](../community/cudaq_convert/index.html#known-limitations){.reference
                .internal}
        -   [Eclipse Qrisp](../community/qrisp/index.html){.reference
            .internal}
            -   [Overview](../community/qrisp/index.html#overview){.reference
                .internal}
            -   [Installation](../community/qrisp/index.html#installation){.reference
                .internal}
            -   [Example](../community/qrisp/index.html#example){.reference
                .internal}
-   [Specifications](../specification/index.html){.reference .internal}
    -   [Language Specification](../specification/cudaq.html){.reference
        .internal}
        -   [1. Machine
            Model](../specification/cudaq/machine_model.html){.reference
            .internal}
        -   [2. Namespace and
            Standard](../specification/cudaq/namespace.html){.reference
            .internal}
        -   [3. Quantum
            Types](../specification/cudaq/types.html){.reference
            .internal}
            -   [3.1. [`cudaq::qudit<Levels>`{.code .docutils .literal
                .notranslate}]{.pre}](../specification/cudaq/types.html#cudaq-qudit-levels){.reference
                .internal}
            -   [3.2. [`cudaq::qubit`{.code .docutils .literal
                .notranslate}]{.pre}](../specification/cudaq/types.html#cudaq-qubit){.reference
                .internal}
            -   [3.3. Quantum
                Containers](../specification/cudaq/types.html#quantum-containers){.reference
                .internal}
        -   [4. Quantum
            Operators](../specification/cudaq/operators.html){.reference
            .internal}
            -   [4.1. [`cudaq::spin_op`{.code .docutils .literal
                .notranslate}]{.pre}](../specification/cudaq/operators.html#cudaq-spin-op){.reference
                .internal}
        -   [5. Quantum
            Operations](../specification/cudaq/operations.html){.reference
            .internal}
            -   [5.1. Operations on [`cudaq::qubit`{.code .docutils
                .literal
                .notranslate}]{.pre}](../specification/cudaq/operations.html#operations-on-cudaq-qubit){.reference
                .internal}
        -   [6. Quantum
            Kernels](../specification/cudaq/kernels.html){.reference
            .internal}
            -   [6.1. Atomic quantum
                regions](../specification/cudaq/kernels.html#atomic-quantum-regions){.reference
                .internal}
        -   [7. Sub-circuit
            Synthesis](../specification/cudaq/synthesis.html){.reference
            .internal}
        -   [8. Control
            Flow](../specification/cudaq/control_flow.html){.reference
            .internal}
        -   [9. Just-in-Time Kernel
            Creation](../specification/cudaq/dynamic_kernels.html){.reference
            .internal}
        -   [10. Quantum
            Patterns](../specification/cudaq/patterns.html){.reference
            .internal}
            -   [10.1.
                Compute-Action-Uncompute](../specification/cudaq/patterns.html#compute-action-uncompute){.reference
                .internal}
        -   [11.
            Platform](../specification/cudaq/platform.html){.reference
            .internal}
        -   [12. Algorithmic
            Primitives](../specification/cudaq/algorithmic_primitives.html){.reference
            .internal}
            -   [12.1. [`cudaq::sample`{.code .docutils .literal
                .notranslate}]{.pre}](../specification/cudaq/algorithmic_primitives.html#cudaq-sample){.reference
                .internal}
            -   [12.2. [`cudaq::run`{.code .docutils .literal
                .notranslate}]{.pre}](../specification/cudaq/algorithmic_primitives.html#cudaq-run){.reference
                .internal}
            -   [12.3. [`cudaq::observe`{.code .docutils .literal
                .notranslate}]{.pre}](../specification/cudaq/algorithmic_primitives.html#cudaq-observe){.reference
                .internal}
            -   [12.4. [`cudaq::optimizer`{.code .docutils .literal
                .notranslate}]{.pre} (deprecated, functionality moved to
                CUDA-Q
                libraries)](../specification/cudaq/algorithmic_primitives.html#cudaq-optimizer-deprecated-functionality-moved-to-cuda-q-libraries){.reference
                .internal}
            -   [12.5. [`cudaq::gradient`{.code .docutils .literal
                .notranslate}]{.pre} (deprecated, functionality moved to
                CUDA-Q
                libraries)](../specification/cudaq/algorithmic_primitives.html#cudaq-gradient-deprecated-functionality-moved-to-cuda-q-libraries){.reference
                .internal}
        -   [13. Example
            Programs](../specification/cudaq/examples.html){.reference
            .internal}
            -   [13.1. Hello World - Simple Bell
                State](../specification/cudaq/examples.html#hello-world-simple-bell-state){.reference
                .internal}
            -   [13.2. GHZ State Preparation and
                Sampling](../specification/cudaq/examples.html#ghz-state-preparation-and-sampling){.reference
                .internal}
            -   [13.3. Quantum Phase
                Estimation](../specification/cudaq/examples.html#quantum-phase-estimation){.reference
                .internal}
            -   [13.4. Deuteron Binding Energy Parameter
                Sweep](../specification/cudaq/examples.html#deuteron-binding-energy-parameter-sweep){.reference
                .internal}
            -   [13.5. Grover's
                Algorithm](../specification/cudaq/examples.html#grover-s-algorithm){.reference
                .internal}
            -   [13.6. Iterative Phase
                Estimation](../specification/cudaq/examples.html#iterative-phase-estimation){.reference
                .internal}
    -   [Quake
        Specification](../specification/quake-dialect.html){.reference
        .internal}
        -   [General
            Introduction](../specification/quake-dialect.html#general-introduction){.reference
            .internal}
        -   [Motivation](../specification/quake-dialect.html#motivation){.reference
            .internal}
        -   [Calling between reference and value
            forms](../specification/quake-dialect.html#calling-between-reference-and-value-forms){.reference
            .internal}
-   [API Reference](../api/api.html){.reference .internal}
    -   [C++ API](../api/languages/cpp_api.html){.reference .internal}
        -   [Operators](../api/languages/cpp_api.html#operators){.reference
            .internal}
        -   [Quantum](../api/languages/cpp_api.html#quantum){.reference
            .internal}
        -   [Common](../api/languages/cpp_api.html#common){.reference
            .internal}
        -   [Noise
            Modeling](../api/languages/cpp_api.html#noise-modeling){.reference
            .internal}
        -   [Kernel
            Builder](../api/languages/cpp_api.html#kernel-builder){.reference
            .internal}
        -   [Algorithms](../api/languages/cpp_api.html#algorithms){.reference
            .internal}
        -   [Quantum Error
            Correction](../api/languages/cpp_api.html#quantum-error-correction){.reference
            .internal}
        -   [Platform](../api/languages/cpp_api.html#platform){.reference
            .internal}
        -   [Utilities](../api/languages/cpp_api.html#utilities){.reference
            .internal}
        -   [Namespaces](../api/languages/cpp_api.html#namespaces){.reference
            .internal}
        -   [PTSBE](../api/languages/cpp_api.html#ptsbe){.reference
            .internal}
            -   [Sampling
                Functions](../api/languages/cpp_api.html#sampling-functions){.reference
                .internal}
            -   [Options](../api/languages/cpp_api.html#options){.reference
                .internal}
            -   [Result
                Type](../api/languages/cpp_api.html#result-type){.reference
                .internal}
            -   [Trajectory Sampling
                Strategies](../api/languages/cpp_api.html#trajectory-sampling-strategies){.reference
                .internal}
            -   [Shot Allocation
                Strategy](../api/languages/cpp_api.html#shot-allocation-strategy){.reference
                .internal}
            -   [Execution
                Data](../api/languages/cpp_api.html#execution-data){.reference
                .internal}
            -   [Trajectory and Selection
                Types](../api/languages/cpp_api.html#trajectory-and-selection-types){.reference
                .internal}
    -   [Python API](../api/languages/python_api.html){.reference
        .internal}
        -   [Program
            Construction](../api/languages/python_api.html#program-construction){.reference
            .internal}
            -   [[`make_kernel()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.make_kernel){.reference
                .internal}
            -   [[`PyKernel`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.PyKernel){.reference
                .internal}
            -   [[`Kernel`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.Kernel){.reference
                .internal}
            -   [[`PyKernelDecorator`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.PyKernelDecorator){.reference
                .internal}
            -   [[`kernel()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.kernel){.reference
                .internal}
        -   [Kernel
            Execution](../api/languages/python_api.html#kernel-execution){.reference
            .internal}
            -   [[`sample()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.sample){.reference
                .internal}
            -   [[`sample_async()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.sample_async){.reference
                .internal}
            -   [[`run()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.run){.reference
                .internal}
            -   [[`run_async()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.run_async){.reference
                .internal}
            -   [[`observe()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.observe){.reference
                .internal}
            -   [[`observe_async()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.observe_async){.reference
                .internal}
            -   [[`get_state()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.get_state){.reference
                .internal}
            -   [[`get_state_async()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.get_state_async){.reference
                .internal}
            -   [[`vqe()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.vqe){.reference
                .internal}
            -   [[`draw()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.draw){.reference
                .internal}
            -   [[`translate()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.translate){.reference
                .internal}
            -   [[`compile()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.compile){.reference
                .internal}
            -   [[`estimate()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.estimate){.reference
                .internal}
            -   [[`estimate_resources()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.estimate_resources){.reference
                .internal}
            -   [[`dem_from_kernel()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.dem_from_kernel){.reference
                .internal}
        -   [[`cudaq.contrib`{.docutils .literal
            .notranslate}]{.pre}](../api/languages/python_api.html#cudaq-contrib){.reference
            .internal}
            -   [Quantum
                Embeddings](../api/languages/python_api.html#quantum-embeddings){.reference
                .internal}
            -   [Qiskit and OpenQASM
                Interoperability](../api/languages/python_api.html#qiskit-and-openqasm-interoperability){.reference
                .internal}
        -   [Quantum Error
            Correction](../api/languages/python_api.html#quantum-error-correction){.reference
            .internal}
            -   [[`detector()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.detector){.reference
                .internal}
            -   [[`detectors()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.detectors){.reference
                .internal}
            -   [[`logical_observable()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.logical_observable){.reference
                .internal}
            -   [[`to_bools()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.to_bools){.reference
                .internal}
        -   [Backend
            Configuration](../api/languages/python_api.html#backend-configuration){.reference
            .internal}
            -   [[`parse_args()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.parse_args){.reference
                .internal}
            -   [[`has_target()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.has_target){.reference
                .internal}
            -   [[`get_target()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.get_target){.reference
                .internal}
            -   [[`get_targets()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.get_targets){.reference
                .internal}
            -   [[`set_target()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.set_target){.reference
                .internal}
            -   [[`reset_target()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.reset_target){.reference
                .internal}
            -   [[`set_noise()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.set_noise){.reference
                .internal}
            -   [[`unset_noise()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.unset_noise){.reference
                .internal}
            -   [[`register_set_target_callback()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.register_set_target_callback){.reference
                .internal}
            -   [[`unregister_set_target_callback()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.unregister_set_target_callback){.reference
                .internal}
            -   [[`cudaq.apply_noise()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.cudaq.apply_noise){.reference
                .internal}
            -   [[`initialize_cudaq()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.initialize_cudaq){.reference
                .internal}
            -   [[`num_available_gpus()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.num_available_gpus){.reference
                .internal}
            -   [[`set_random_seed()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.set_random_seed){.reference
                .internal}
        -   [Dynamics](../api/languages/python_api.html#dynamics){.reference
            .internal}
            -   [[`evolve()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.evolve){.reference
                .internal}
            -   [[`evolve_async()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.evolve_async){.reference
                .internal}
            -   [[`Schedule`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.Schedule){.reference
                .internal}
            -   [[`BaseIntegrator`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.dynamics.integrator.BaseIntegrator){.reference
                .internal}
            -   [[`InitialState`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.dynamics.helpers.InitialState){.reference
                .internal}
            -   [[`InitialStateType`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.InitialStateType){.reference
                .internal}
            -   [[`IntermediateResultSave`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.IntermediateResultSave){.reference
                .internal}
        -   [Operators](../api/languages/python_api.html#operators){.reference
            .internal}
            -   [[`OperatorSum`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.OperatorSum){.reference
                .internal}
            -   [[`ProductOperator`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.ProductOperator){.reference
                .internal}
            -   [[`ElementaryOperator`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.ElementaryOperator){.reference
                .internal}
            -   [[`ScalarOperator`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.ScalarOperator){.reference
                .internal}
            -   [[`RydbergHamiltonian`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.RydbergHamiltonian){.reference
                .internal}
            -   [[`SuperOperator`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.SuperOperator){.reference
                .internal}
            -   [[`operators.define()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.define){.reference
                .internal}
            -   [[`operators.instantiate()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.operators.instantiate){.reference
                .internal}
            -   [Spin
                Operators](../api/languages/python_api.html#spin-operators){.reference
                .internal}
            -   [Fermion
                Operators](../api/languages/python_api.html#fermion-operators){.reference
                .internal}
            -   [Boson
                Operators](../api/languages/python_api.html#boson-operators){.reference
                .internal}
            -   [General
                Operators](../api/languages/python_api.html#general-operators){.reference
                .internal}
        -   [Data
            Types](../api/languages/python_api.html#data-types){.reference
            .internal}
            -   [[`SimulationPrecision`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.SimulationPrecision){.reference
                .internal}
            -   [[`Target`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.Target){.reference
                .internal}
            -   [[`State`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.State){.reference
                .internal}
            -   [[`Tensor`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.Tensor){.reference
                .internal}
            -   [[`QuakeValue`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.QuakeValue){.reference
                .internal}
            -   [[`qubit`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.qubit){.reference
                .internal}
            -   [[`qreg`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.qreg){.reference
                .internal}
            -   [[`qvector`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.qvector){.reference
                .internal}
            -   [[`measure_handle`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.measure_handle){.reference
                .internal}
            -   [[`ComplexMatrix`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.ComplexMatrix){.reference
                .internal}
            -   [[`SampleResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.SampleResult){.reference
                .internal}
            -   [[`AsyncSampleResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.AsyncSampleResult){.reference
                .internal}
            -   [[`DEMResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.DEMResult){.reference
                .internal}
            -   [[`ObserveResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.ObserveResult){.reference
                .internal}
            -   [[`AsyncObserveResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.AsyncObserveResult){.reference
                .internal}
            -   [[`AsyncStateResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.AsyncStateResult){.reference
                .internal}
            -   [[`OptimizationResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.OptimizationResult){.reference
                .internal}
            -   [[`EvolveResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.EvolveResult){.reference
                .internal}
            -   [[`AsyncEvolveResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.AsyncEvolveResult){.reference
                .internal}
            -   [[`Resources`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.Resources){.reference
                .internal}
            -   [[`EstimateResult`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.EstimateResult){.reference
                .internal}
            -   [Optimizers](../api/languages/python_api.html#optimizers){.reference
                .internal}
            -   [Gradients](../api/languages/python_api.html#gradients){.reference
                .internal}
            -   [Noisy
                Simulation](../api/languages/python_api.html#noisy-simulation){.reference
                .internal}
        -   [MPI
            Submodule](../api/languages/python_api.html#mpi-submodule){.reference
            .internal}
            -   [[`initialize()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.initialize){.reference
                .internal}
            -   [[`rank()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.rank){.reference
                .internal}
            -   [[`num_ranks()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.num_ranks){.reference
                .internal}
            -   [[`all_gather()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.all_gather){.reference
                .internal}
            -   [[`broadcast()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.broadcast){.reference
                .internal}
            -   [[`is_initialized()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.is_initialized){.reference
                .internal}
            -   [[`split_communicator()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.split_communicator){.reference
                .internal}
            -   [[`set_communicator()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.set_communicator){.reference
                .internal}
            -   [[`finalize()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.mpi.finalize){.reference
                .internal}
        -   [ORCA
            Submodule](../api/languages/python_api.html#orca-submodule){.reference
            .internal}
            -   [[`sample()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.orca.sample){.reference
                .internal}
        -   [PTSBE
            Submodule](../api/languages/python_api.html#ptsbe-submodule){.reference
            .internal}
            -   [Sampling
                Functions](../api/languages/python_api.html#sampling-functions){.reference
                .internal}
            -   [Result
                Type](../api/languages/python_api.html#result-type){.reference
                .internal}
            -   [Trajectory Sampling
                Strategies](../api/languages/python_api.html#trajectory-sampling-strategies){.reference
                .internal}
            -   [Shot Allocation
                Strategy](../api/languages/python_api.html#shot-allocation-strategy){.reference
                .internal}
            -   [Execution
                Data](../api/languages/python_api.html#execution-data){.reference
                .internal}
            -   [Trajectory and Selection
                Types](../api/languages/python_api.html#trajectory-and-selection-types){.reference
                .internal}
        -   [Synth
            Submodule](../api/languages/python_api.html#synth-submodule){.reference
            .internal}
            -   [[`gridsynth()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.synth.gridsynth){.reference
                .internal}
            -   [[`rz_error()`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.synth.rz_error){.reference
                .internal}
            -   [[`CliffordTSequence`{.docutils .literal
                .notranslate}]{.pre}](../api/languages/python_api.html#cudaq.synth.CliffordTSequence){.reference
                .internal}
    -   [Quantum Operations](../api/default_ops.html){.reference
        .internal}
        -   [Unitary Operations on
            Qubits](../api/default_ops.html#unitary-operations-on-qubits){.reference
            .internal}
            -   [[`x`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#x){.reference
                .internal}
            -   [[`y`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#y){.reference
                .internal}
            -   [[`z`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#z){.reference
                .internal}
            -   [[`h`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#h){.reference
                .internal}
            -   [[`r1`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#r1){.reference
                .internal}
            -   [[`rx`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#rx){.reference
                .internal}
            -   [[`ry`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#ry){.reference
                .internal}
            -   [[`rz`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#rz){.reference
                .internal}
            -   [[`s`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#s){.reference
                .internal}
            -   [[`t`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#t){.reference
                .internal}
            -   [[`swap`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#swap){.reference
                .internal}
            -   [[`u3`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#u3){.reference
                .internal}
            -   [[`exp_pauli`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#exp-pauli){.reference
                .internal}
        -   [Adjoint and Controlled
            Operations](../api/default_ops.html#adjoint-and-controlled-operations){.reference
            .internal}
        -   [Measurements on
            Qubits](../api/default_ops.html#measurements-on-qubits){.reference
            .internal}
            -   [[`mz`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#mz){.reference
                .internal}
            -   [[`mx`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#mx){.reference
                .internal}
            -   [[`my`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#my){.reference
                .internal}
        -   [User-Defined Custom
            Operations](../api/default_ops.html#user-defined-custom-operations){.reference
            .internal}
        -   [Photonic Operations on
            Qudits](../api/default_ops.html#photonic-operations-on-qudits){.reference
            .internal}
            -   [[`create`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#create){.reference
                .internal}
            -   [[`annihilate`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#annihilate){.reference
                .internal}
            -   [[`phase_shift`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#phase-shift){.reference
                .internal}
            -   [[`beam_splitter`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#beam-splitter){.reference
                .internal}
            -   [[`mz`{.code .docutils .literal
                .notranslate}]{.pre}](../api/default_ops.html#id1){.reference
                .internal}
-   [Other Versions](../versions.html){.reference .internal}

[Preview]{.caption-text}

-   [cudaq-logical](../preview/logical/index.html){.reference .external}
-   [cudaq-edem](edem.html){.reference .internal}
    -   [Standalone build](edem.html#standalone-build){.reference
        .internal}
    -   [Python bindings and
        wheel](edem.html#python-bindings-and-wheel){.reference
        .internal}
    -   [CUDA-Q build](edem.html#cuda-q-build){.reference .internal}
    -   [Installed package](edem.html#installed-package){.reference
        .internal}
    -   [Packaging checks](edem.html#packaging-checks){.reference
        .internal}
    -   [Native interface and
        memory](edem.html#native-interface-and-memory){.reference
        .internal}
    -   [C++ ownership helper](edem.html#c-ownership-helper){.reference
        .internal}
    -   [Component boundary](edem.html#component-boundary){.reference
        .internal}
    -   [Fault distributions](edem.html#fault-distributions){.reference
        .internal}
    -   [Python construction](edem.html#python-construction){.reference
        .internal}
    -   [Packed format](edem.html#packed-format){.reference .internal}
    -   [Serial composition and DEM
        projection](edem.html#serial-composition-and-dem-projection){.reference
        .internal}
    -   [Exact noise conversion and column
        coalescing](edem.html#exact-noise-conversion-and-column-coalescing){.reference
        .internal}
:::
:::

::: {.section .wy-nav-content-wrap toggle="wy-nav-shift"}
[NVIDIA CUDA-Q](../index.html)

::: wy-nav-content
::: rst-content
::: {role="navigation" aria-label="Page navigation"}
-   [](../index.html){.icon .icon-home aria-label="Home"}
-   Dynamics Simulation
-   

::: {.rst-breadcrumbs-buttons role="navigation" aria-label="Sequential page navigation"}
[[]{.fa .fa-arrow-circle-left aria-hidden="true"}
Previous](backends/cloud/qbraid.html "qBraid"){.btn .btn-neutral
.float-left accesskey="p"} [Next []{.fa .fa-arrow-circle-right
aria-hidden="true"}](realtime.html "CUDA-Q Realtime"){.btn .btn-neutral
.float-right accesskey="n"}
:::

------------------------------------------------------------------------
:::

::: {.document role="main" itemscope="itemscope" itemtype="http://schema.org/Article"}
::: {itemprop="articleBody"}
::: {#dynamics-simulation .section}
# Dynamics Simulation[¶](#dynamics-simulation "Permalink to this heading"){.headerlink}

CUDA-Q enables the design, simulation and execution of quantum dynamics
via the [`evolve`{.docutils .literal .notranslate}]{.pre} API.
Specifically, this API allows us to solve the time evolution of quantum
systems or models. In the simulation mode, CUDA-Q provides the
[`dynamics`{.docutils .literal .notranslate}]{.pre} backend target,
which is based on the cuQuantum library, optimized for performance and
scale on NVIDIA GPU.

::: {#quick-start .section}
## Quick Start[¶](#quick-start "Permalink to this heading"){.headerlink}

In the example below, we demonstrate a simple time evolution simulation
workflow comprising of the following steps:

1.  Define a quantum system model

A quantum system model is defined by a Hamiltonian. For example, a
superconducting
[transmon](https://en.wikipedia.org/wiki/Transmon){.reference .external}
qubit can be modeled by the following Hamiltonian

::: {.math .notranslate .nohighlight}
\\\[H = \\frac{\\omega_z}{2} \\sigma_z + \\omega_x \\cos(\\omega_d
t)\\sigma_x,\\\]
:::

where [\\(\\sigma_z\\)]{.math .notranslate .nohighlight} and
[\\(\\sigma_x\\)]{.math .notranslate .nohighlight} are Pauli Z and X
operators, respectively.

Using CUDA-Q [`operator`{.code .docutils .literal .notranslate}]{.pre},
the above time-dependent Hamiltonian can be set up as follows.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    omega_z = 6.5
    omega_x = 4.0
    omega_d = 0.5

    import numpy as np
    from cudaq import spin, ScalarOperator

    # Qubit Hamiltonian
    hamiltonian = 0.5 * omega_z * spin.z(0)
    # Add modulated driving term to the Hamiltonian
    hamiltonian += omega_x * ScalarOperator(lambda t: np.cos(omega_d * t)) * spin.x(
        0)
:::
:::

In particular, [`ScalarOperator`{.code .docutils .literal
.notranslate}]{.pre} provides an easy way to model arbitrary
time-dependent control signals. Details about CUDA-Q [`operator`{.code
.docutils .literal .notranslate}]{.pre}, including builtin operators
that it supports can be found [[here]{.std
.std-ref}](#operators){.reference .internal}.
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        // Parameters
        double omega_z = 6.5;
        double omega_x = 4.0;
        double omega_d = 0.5;

        // Qubit Hamiltonian
        auto hamiltonian = spin_op(0.5 * omega_z * spin_op::z(0));

        // Time dependent modulation
        auto mod_func =
            [omega_d](const parameter_map &params) -> std::complex<double> {
          auto it = params.find("t");
          if (it != params.end()) {
            double t = it->second.real();
            const auto result = std::cos(omega_d * t);
            return result;
          }
          throw std::runtime_error("Cannot find the time parameter.");
        };

        hamiltonian += mod_func * spin_op::x(0) * omega_x;
:::
:::

Details about CUDA-Q [`operator`{.code .docutils .literal
.notranslate}]{.pre}, including builtin operators that it supports can
be found [[here]{.std .std-ref}](#operators){.reference .internal}.
:::
:::

2.  Setup the evolution simulation

The below code snippet shows how to simulate the time-evolution of the
above system with [`cudaq.evolve`{.code .docutils .literal
.notranslate}]{.pre}.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    import cudaq
    import cupy as cp
    from cudaq.dynamics import Schedule

    # Set the target to our dynamics simulator
    cudaq.set_target("dynamics")

    # Dimensions of sub-systems: a single two-level system.
    dimensions = {0: 2}

    # Initial state of the system (ground state).
    rho0 = cudaq.State.from_data(
        cp.array([[1.0, 0.0], [0.0, 0.0]], dtype=cp.complex128))

    # Schedule of time steps.
    steps = np.linspace(0, t_final, n_steps)
    schedule = Schedule(steps, ["t"])

    # Run the simulation.
    evolution_result = cudaq.evolve(
        hamiltonian,
        dimensions,
        schedule,
        rho0,
        observables=[spin.x(0), spin.y(0), spin.z(0)],
        collapse_operators=[],
        store_intermediate_results=cudaq.IntermediateResultSave.ALL)
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        double t_final = 1.0;
        int n_steps = 100;

        // Define dimensions of subsystem (single two-level system)
        cudaq::dimension_map dimensions = {{0, 2}};

        // Initial state (ground state)
        auto psi0 =
            cudaq::state::from_data(std::vector<std::complex<double>>{1.0, 0.0});

        // Schedule of time steps
        std::vector<double> steps(n_steps);
        for (int i = 0; i < n_steps; i++)
          steps[i] = i * t_final / (n_steps - 1);

        schedule schedule(steps, {"t"});

        // Numerical integrator
        // Here we choose a Runge-`Kutta` method for time evolution.
        cudaq::integrators::runge_kutta integrator(4, 0.01);

        // Observables to track
        auto observables = {cudaq::spin_op::x(0), cudaq::spin_op::y(0),
                            cudaq::spin_op::z(0)};

        // Run simulation
        // We evolve the system under the defined Hamiltonian. No collapsed
        // operators are provided (closed system evolution). The evolution returns
        // expectation values for all defined observables at each time step.
        auto evolution_result =
            cudaq::evolve(hamiltonian, dimensions, schedule, psi0, integrator, {},
                          observables, cudaq::IntermediateResultSave::All);
:::
:::
:::
:::

Specifically, we need to set up the simulation by providing:

-   The system model in terms of a Hamiltonian as well as any
    decoherence terms, so-called [`collapse_operators`{.code .docutils
    .literal .notranslate}]{.pre}.

-   The dimensionality of component systems in the model. CUDA-Q
    [`evolve`{.code .docutils .literal .notranslate}]{.pre} allows users
    to model arbitrary multi-level systems, such as photonic Fock space.

-   The initial quantum state.

-   The time schedule, aka time steps, of the evolution.

-   Any 'observable' operator that we want to measure the expectation
    value with respect to the evolving state.

::: {.admonition .note}
Note

By default, [`evolve`{.code .docutils .literal .notranslate}]{.pre} will
only return the final state and expectation values. To save intermediate
results (at each time step specified in the schedule), the
[`store_intermediate_results`{.code .docutils .literal
.notranslate}]{.pre} flag must be set to [`True`{.code .docutils
.literal .notranslate}]{.pre}.
:::

3.  Retrieve and plot the results

Once the simulation is complete, we can retrieve the final state and the
expectation values as well as intermediate values at each time step
(with
[`store_intermediate_results=cudaq.IntermediateResultSave.ALL`{.code
.docutils .literal .notranslate}]{.pre}).

::: {.admonition .note}
Note

Storing intermediate states can be memory-intensive, especially for
large systems. If you only need the intermediate expectation values, you
can set [`store_intermediate_results`{.code .docutils .literal
.notranslate}]{.pre} to
[`cudaq.IntermediateResultSave.EXPECTATION_VALUES`{.code .docutils
.literal .notranslate}]{.pre} (Python) /
[`cudaq::IntermediateResultSave::ExpectationValue`{.code .docutils
.literal .notranslate}]{.pre} (C++) instead.
:::

For example, we can plot the Pauli expectation value for the above
simulation as follows.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
        get_result = lambda idx, res: [
            exp_vals[idx].expectation() for exp_vals in res.expectation_values()
        ]

        import matplotlib.pyplot as plt

        plt.plot(steps, get_result(0, evolution_result))
        plt.plot(steps, get_result(1, evolution_result))
        plt.plot(steps, get_result(2, evolution_result))
        plt.ylabel("Expectation value")
        plt.xlabel("Time")
        plt.legend(("Sigma-X", "Sigma-Y", "Sigma-Z"))
:::
:::

In particular, for each time step, [`evolve`{.code .docutils .literal
.notranslate}]{.pre} captures an array of expectation values, one for
each observable. Hence, we convert them into sequences for plotting
purposes.
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        // Extract and print results
        for (size_t i = 0; i < steps.size(); i++) {
          double ex =
              evolution_result.expectation_values.value()[i][0].expectation();
          double ey =
              evolution_result.expectation_values.value()[i][1].expectation();
          double ez =
              evolution_result.expectation_values.value()[i][2].expectation();
          std::cout << steps[i] << " " << ex << " " << ey << " " << ez << "\n";
        }
:::
:::
:::
:::

Examples that illustrate how to use the [`dynamics`{.docutils .literal
.notranslate}]{.pre} target are available in the [CUDA-Q
repository](https://github.com/NVIDIA/cuda-quantum/tree/main/docs/sphinx/examples/python/dynamics){.reference
.external}.
:::

::: {#operator .section}
## Operator[¶](#operator "Permalink to this heading"){.headerlink}

CUDA-Q provides builtin definitions for commonly-used operators, such as
the ladder operators ([\\(a\\)]{.math .notranslate .nohighlight} and
[\\(a\^\\dagger\\)]{.math .notranslate .nohighlight}) of a harmonic
oscillator, the Pauli spin operators for a two-level system, etc.

Here is a list of those operators.

+-------------------+--------------------------------------------------+
| Name              | Description                                      |
+===================+==================================================+
| [`identity`{.code | Identity operator                                |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`zero`{.code     | Zero or null operator                            |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`                | Bosonic annihilation operator ([\\(a\\)]{.math   |
| annihilate`{.code | .notranslate .nohighlight})                      |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`create`{.code   | Bosonic creation operator                        |
| .docutils         | ([\\(a\^\\dagger\\)]{.math .notranslate          |
| .literal          | .nohighlight})                                   |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`number`{.code   | Number operator of a bosonic mode (equivalent to |
| .docutils         | [\\(a\^\\dagger a\\)]{.math .notranslate         |
| .literal          | .nohighlight})                                   |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`parity`{.code   | Parity operator of a bosonic mode (defined as    |
| .docutils         | [\\(e\^{i\\pi a\^\\dagger a}\\)]{.math           |
| .literal          | .notranslate .nohighlight})                      |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`displace`{.code | Displacement operator of complex amplitude       |
| .docutils         | [\\(\\alpha\\)]{.math .notranslate .nohighlight} |
| .literal          | ([`displacement`{.code .docutils .literal        |
| .no               | .notranslate}]{.pre}). It is defined as          |
| translate}]{.pre} | [\\(e\^{\\alpha a\^\\dagger - \\alpha\^\*        |
|                   | a}\\)]{.math .notranslate .nohighlight}.         |
+-------------------+--------------------------------------------------+
| [`squeeze`{.code  | Squeezing operator of complex squeezing          |
| .docutils         | amplitude [\\(z\\)]{.math .notranslate           |
| .literal          | .nohighlight} ([`squeezing`{.code .docutils      |
| .no               | .literal .notranslate}]{.pre}). It is defined as |
| translate}]{.pre} | [\\(\\exp(\\frac{1}{2}(z\^\*a\^2 - z             |
|                   | a\^{\\dagger 2}))\\)]{.math .notranslate         |
|                   | .nohighlight}.                                   |
+-------------------+--------------------------------------------------+
| [`position`{.code | Position operator (equivalent to                 |
| .docutils         | [\\((a\^\\dagger + a)/2\\)]{.math .notranslate   |
| .literal          | .nohighlight})                                   |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`momentum`{.code | Momentum operator (equivalent to                 |
| .docutils         | [\\(i(a\^\\dagger - a)/2\\)]{.math .notranslate  |
| .literal          | .nohighlight})                                   |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`spin.x`{.code   | Pauli [\\(\\sigma_x\\)]{.math .notranslate       |
| .docutils         | .nohighlight} operator                           |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`spin.y`{.code   | Pauli [\\(\\sigma_y\\)]{.math .notranslate       |
| .docutils         | .nohighlight} operator                           |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`spin.z`{.code   | Pauli [\\(\\sigma_z\\)]{.math .notranslate       |
| .docutils         | .nohighlight} operator                           |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [                 | Pauli raising ([\\(\\sigma\_+\\)]{.math          |
| `spin.plus`{.code | .notranslate .nohighlight}) operator             |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`                | Pauli lowering ([\\(\\sigma\_-\\)]{.math         |
| spin.minus`{.code | .notranslate .nohighlight}) operator             |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+

: [Builtin
Operators]{.caption-text}[¶](#id1 "Permalink to this table"){.headerlink}

As an example, let's look at the Jaynes-Cummings model, which describes
the interaction between a two-level atom and a light (Boson) field.

Mathematically, the Hamiltonian can be expressed as

::: {.math .notranslate .nohighlight}
\\\[H = \\omega_c a\^\\dagger a + \\omega_a \\frac{\\sigma_z}{2} +
\\frac{\\Omega}{2}(a\\sigma\_+ + a\^\\dagger \\sigma\_-).\\\]
:::

This Hamiltonian can be converted to CUDA-Q [`Operator`{.code .docutils
.literal .notranslate}]{.pre} representation with

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    from cudaq import operators

    hamiltonian = omega_c * operators.create(1) * operators.annihilate(1) \
                    + (omega_a / 2) * spin.z(0) \
                    + (Omega / 2) * (operators.annihilate(1) * spin.plus(0) + operators.create(1) * spin.minus(0))
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        // Jaynes-Cummings Hamiltonian
        auto jc_hamiltonian =
            omega_c * boson_op::create(1) * boson_op::annihilate(1) +
            (omega_a / 2.0) * spin_op::z(0) +
            (Omega / 2.0) * (boson_op::annihilate(1) * spin_op::plus(0) +
                             boson_op::create(1) * spin_op::minus(0));
:::
:::
:::
:::

In the above code snippet, we map the cavity light field to degree index
1 and the two-level atom to degree index 0. The description of composite
quantum system dynamics is independent from the Hilbert space of the
system components. The latter is specified by the dimension map that is
provided to the [`cudaq.evolve`{.code .docutils .literal
.notranslate}]{.pre} call.

Builtin operators support both dense and multi-diagonal sparse formats.
Depending on the sparsity of operator matrix and/or the sub-system
dimension, CUDA-Q will either use the dense or multi-diagonal data
formats for optimal performance.

Specifically, the following environment variable options are applicable
to the [`dynamics`{.code .docutils .literal .notranslate}]{.pre} target.
Any environment variables must be set prior to setting the target or
running "[`import`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`cudaq`{.code .docutils .literal .notranslate}]{.pre}".

+-------------+--------------------+-----------------------------------+
| Option      | Value              | Description                       |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ_DYN | Non-negative       | The minimum sub-system dimension  |
| AMICS_MIN_M | number             | on which the operator acts to     |
| ULTIDIAGONA |                    | activate multi-diagonal data      |
| L_DIMENSION |                    | format. For example, if a minimum |
| `{.docutils |                    | dimension configuration of        |
| .literal    |                    | [`N`{.code .docutils .literal     |
| .notransl   |                    | .notranslate}]{.pre} is set, all  |
| ate}]{.pre} |                    | operators acting on degrees of    |
|             |                    | freedom (sub-system) whose        |
|             |                    | dimension is less than or equal   |
|             |                    | to [`N`{.code .docutils .literal  |
|             |                    | .notranslate}]{.pre} would always |
|             |                    | use the dense format. The final   |
|             |                    | data format to be used depends on |
|             |                    | the next configuration. The       |
|             |                    | default is 4.                     |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ_D   | Non-negative       | The maximum number of diagonals   |
| YNAMICS_MAX | number             | for multi-diagonal                |
| _DIAGONAL_C |                    | representation. If the operator   |
| OUNT_FOR_MU |                    | matrix has more diagonals than    |
| LTIDIAGONAL |                    | this value, the dense format will |
| `{.docutils |                    | be used. Default is 1, i.e.,      |
| .literal    |                    | operators with only one diagonal  |
| .notransl   |                    | line (center, lower, or upper)    |
| ate}]{.pre} |                    | will use the multi-diagonal       |
|             |                    | sparse storage.                   |
+-------------+--------------------+-----------------------------------+
| [`C         | Non-negative       | The maximum dimension of a fused  |
| UDAQ_DYNAMI | number             | dense operator. Product terms     |
| CS_MAX_FUSE |                    | with constant coefficients that   |
| D_DIMENSION |                    | act on sub-systems of at most     |
| `{.docutils |                    | this dimension are summed into a  |
| .literal    |                    | single dense operator per group   |
| .notransl   |                    | of degrees of freedom, with terms |
| ate}]{.pre} |                    | acting on a subset of a group's   |
|             |                    | degrees folded into that group.   |
|             |                    | For master equations, an operator |
|             |                    | acting on both sides of the       |
|             |                    | density matrix has the square of  |
|             |                    | its sub-system's dimension:       |
|             |                    | constant Hamiltonian terms and    |
|             |                    | collapse operators                |
|             |                    | [\\(L\\)]{.math .notranslate      |
|             |                    | .nohighlight} on sub-systems      |
|             |                    | whose squared dimension is at     |
|             |                    | most this value are combined into |
|             |                    | dense superoperators acting on    |
|             |                    | both sides at once, one per group |
|             |                    | of overlapping degrees of         |
|             |                    | freedom. For other constant       |
|             |                    | collapse operators within this    |
|             |                    | dimension, the                    |
|             |                    | [\\(-\\frac{1}{2}\\{L\^\\dagger   |
|             |                    | L, \\rho\\}\\)]{.math             |
|             |                    | .notranslate .nohighlight} part   |
|             |                    | is folded into the Hamiltonian    |
|             |                    | terms. Factors of [\\(L\^\\dagger |
|             |                    | L\\)]{.math .notranslate          |
|             |                    | .nohighlight} that act on the     |
|             |                    | same degrees of freedom are       |
|             |                    | multiplied into a single          |
|             |                    | multi-diagonal operator when the  |
|             |                    | product qualifies for             |
|             |                    | multi-diagonal storage. Fusion    |
|             |                    | reduces the number of passes over |
|             |                    | the state. Increasing the maximum |
|             |                    | dimension may decrease            |
|             |                    | performance. Default is 64; 0     |
|             |                    | disables all fusion.              |
+-------------+--------------------+-----------------------------------+

: [**Additional environment variable options for the \`dynamics\`
target**]{.caption-text}[¶](#id2 "Permalink to this table"){.headerlink}
:::

::: {#time-dependent-dynamics .section}
## Time-Dependent Dynamics[¶](#time-dependent-dynamics "Permalink to this heading"){.headerlink}

In the previous examples of operator construction, we assumed that the
systems under consideration were described by time-independent
Hamiltonian. However, we may want to simulate systems whose Hamiltonian
operators have explicit time dependence.

CUDA-Q provides multiple ways to construct time-dependent operators.

1.  Time-dependent coefficient

CUDA-Q [`ScalarOperator`{.code .docutils .literal .notranslate}]{.pre}
can be used to wrap a Python/C++ function that returns the coefficient
value at a specific time.

As an example, we will look at a time-dependent Hamiltonian of the form
[\\(H = H_0 + f(t)H_1\\)]{.math .notranslate .nohighlight}, where
[\\(f(t)\\)]{.math .notranslate .nohighlight} is the time-dependent
driving strength given as [\\(cos(\\omega t)\\)]{.math .notranslate
.nohighlight}.

The following code sets up the problem

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    # Define the static (drift) and control terms
    H0 = spin.z(0)
    H1 = spin.x(0)
    H = H0 + ScalarOperator(lambda t: np.cos(omega * t)) * H1
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        // Hamiltonian with driving frequency
        double omega = M_PI;
        auto H0 = spin_op::z(0);
        auto H1 = spin_op::x(0);
        auto mod_func =
            [omega](const std::unordered_map<std::string, std::complex<double>>
                        &parameters) {
              auto entry = parameters.find("t");
              if (entry == parameters.end())
                throw std::runtime_error("Cannot find value of expected parameter");
              const auto t = entry->second.real();
              return std::cos(omega * t);
            };
        auto driven_hamiltonian = H0 + mod_func * H1;
:::
:::
:::
:::

2.  Time-dependent operator

We can also construct a time-dependent operator from a function that
returns a complex matrix representing the time dynamics of that
operator.

As an example, let's looks at the [displacement
operator](https://en.wikipedia.org/wiki/Displacement_operator){.reference
.external}. It can be defined as follows:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    import numpy
    import scipy
    from cudaq import operators, NumericType
    from numpy.typing import NDArray


    def displacement_matrix(
            dimension: int,
            displacement: NumericType) -> NDArray[numpy.complexfloating]:
        """
        Returns the displacement operator matrix.
        Args:
            displacement: Amplitude of the displacement operator.
                See also https://en.wikipedia.org/wiki/Displacement_operator.
        """
        displacement = complex(displacement)
        term1 = displacement * operators.create(0).to_matrix({0: dimension})
        term2 = numpy.conjugate(displacement) * operators.annihilate(0).to_matrix(
            {0: dimension})
        return scipy.linalg.expm(term1 - term2)


    # The second argument here indicates the defined operator
    # acts on a single degree of freedom, which can have any dimension.
    # An argument [2], for example, would indicate that it can only
    # act on a single degree of freedom with dimension two.
    operators.define("displace", [0], displacement_matrix)


    def displacement(degree: int) -> operators.MatrixOperatorElement:
        """
        Instantiates a displacement operator acting on the given degree of freedom.
        """
        return operators.instantiate("displace", [degree])
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        auto displacement_matrix =
            [](const std::vector<std::int64_t> &dimensions,
               const std::unordered_map<std::string, std::complex<double>>
                   &parameters) -> cudaq::complex_matrix {
          // Returns the displacement operator matrix.
          //  Args:
          //   - displacement: Amplitude of the displacement operator.
          // See also https://en.wikipedia.org/wiki/Displacement_operator.
          std::size_t dimension = dimensions[0];
          auto entry = parameters.find("displacement");
          if (entry == parameters.end())
            throw std::runtime_error("missing value for parameter 'displacement'");
          auto displacement_amplitude = entry->second;
          auto create = cudaq::complex_matrix(dimension, dimension);
          auto annihilate = cudaq::complex_matrix(dimension, dimension);
          for (std::size_t i = 0; i + 1 < dimension; i++) {
            create[{i + 1, i}] = std::sqrt(static_cast<double>(i + 1));
            annihilate[{i, i + 1}] = std::sqrt(static_cast<double>(i + 1));
          }
          auto term1 = displacement_amplitude * create;
          auto term2 = std::conj(displacement_amplitude) * annihilate;
          return (term1 - term2).exponential();
        };

        cudaq::matrix_handler::define("displace_op", {-1}, displacement_matrix);

        // Instantiate a displacement operator acting on the given degree of
        // freedom.
        auto displacement = [](std::size_t degree) {
          return cudaq::matrix_handler::instantiate("displace_op", {degree});
        };
:::
:::
:::
:::

The defined operator is parameterized by the [`displacement`{.code
.docutils .literal .notranslate}]{.pre} amplitude. To create simulate
the evolution of an operator under a time dependent displacement
amplitude, we can define how the amplitude changes in time:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    import cudaq

    # Define a system consisting of a single degree of freedom (0) with dimension 3.
    system_dimensions = {0: 3}
    system_operator = displacement(0)

    # Define the time dependency of the system operator as a schedule that linearly
    # increases the displacement parameter from 0 to 1.
    time_dependence = Schedule(numpy.linspace(0, 1, 100), ['displacement'])
    initial_state = cudaq.State.from_data(
        numpy.ones(3, dtype=numpy.complex128) / numpy.sqrt(3))

    # Simulate the evolution of the system under this time dependent operator.
    cudaq.evolve(system_operator, system_dimensions, time_dependence, initial_state)
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        // Define a system consisting of a single degree of freedom (0) with
        // dimension 3.
        cudaq::dimension_map system_dimensions{{0, 3}};
        auto system_operator = displacement(0);

        // Define the time dependency of the system operator as a schedule that
        // linearly increases the displacement parameter from 0 to 1.
        cudaq::schedule time_dependence(cudaq::linspace(0, 1, 100),
                                        {"displacement"});
        const std::vector<std::complex<double>> state_vec(3, 1.0 / std::sqrt(3.0));
        auto initial_state = cudaq::state::from_data(state_vec);
        cudaq::integrators::runge_kutta integrator(4, 0.01);
        // Simulate the evolution of the system under this time dependent operator.
        cudaq::evolve(system_operator, system_dimensions, time_dependence,
                      initial_state, integrator);
:::
:::
:::
:::

Let's say we want to add a squeezing term to the system operator. We can
independently vary the squeezing amplitude and the displacement
amplitude by instantiating a schedule with a custom function that
returns the desired value for each parameter:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    system_operator = displacement(0) + operators.squeeze(0)


    # Define a schedule such that displacement amplitude increases linearly in time
    # but the squeezing amplitude decreases, that is follows the inverse schedule.
    def parameter_values(time_steps):

        def compute_value(param_name, step_idx):
            match param_name:
                case 'displacement':
                    return time_steps[int(step_idx)]
                case 'squeezing':
                    return time_steps[-int(step_idx + 1)]
                case _:
                    raise ValueError(f"value for parameter {param_name} undefined")

        return Schedule(range(len(time_steps)), system_operator.parameters.keys(),
                        compute_value)


    time_dependence = parameter_values(numpy.linspace(0, 1, 100))
    cudaq.evolve(system_operator, system_dimensions, time_dependence, initial_state)
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        auto hamiltonian = displacement(0) + cudaq::matrix_op::squeeze(0);

        // Define a schedule such that displacement amplitude increases linearly in
        // time but the squeezing amplitude decreases, that is follows the inverse
        // schedule. def parameter_values(time_steps):
        auto parameter_values = [](const std::vector<double> &time_steps) {
          auto compute_value = [time_steps](const std::string &param_name,
                                            const std::complex<double> &step) {
            int step_idx = (int)step.real();
            if (param_name == "displacement")
              return time_steps[step_idx];
            if (param_name == "squeezing")
              return time_steps[time_steps.size() - (step_idx + 1)];

            throw std::runtime_error("value for parameter " + param_name +
                                     " undefined");
          };

          std::vector<std::complex<double>> steps;
          for (int i = 0; i < time_steps.size(); ++i)
            steps.emplace_back(i);
          return cudaq::schedule(steps, {"displacement", "squeezing"},
                                 compute_value);
        };

        auto time_dependence_param = parameter_values(cudaq::linspace(0, 1, 100));
        cudaq::evolve(hamiltonian, system_dimensions, time_dependence_param,
                      initial_state, integrator);
:::
:::
:::
:::

Compile and Run C++ program

::: {.tab-set .docutils}
C++

::: {.tab-content .docutils}
::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target dynamics dynamics.cpp -o dynamics && ./dynamics
:::
:::
:::
:::
:::

::: {#super-operator-representation .section}
## Super-operator Representation[¶](#super-operator-representation "Permalink to this heading"){.headerlink}

In the previous examples, we assumed that the system dynamics is driven
by a [`Lindblad`{.code .docutils .literal .notranslate}]{.pre} master
equation, which is specified by the Hamiltonian operator and the
collapse operators.

However, we may want to simulate an arbitrary state evolution equation,
whereby the right-hand-side of the differential equation is provided as
a generic super-operator.

CUDA-Q provides a [`SuperOperator`{.code .docutils .literal
.notranslate}]{.pre} (Python) / [`super_op`{.code .docutils .literal
.notranslate}]{.pre} (C++) class that can be used to represent the
right-hand-side of the evolution equation. A super-operator can be
constructed as a linear combination (sum) of left and/or right
multiplication actions of [`Operator`{.code .docutils .literal
.notranslate}]{.pre} instances.

As an example, we will look at specifying the Schrodinger's equation
[\\(\\frac{d\|\\Psi\\rangle}{dt} = -i H \|\\Psi\\rangle\\)]{.math
.notranslate .nohighlight} as a super-operator.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    import cudaq
    from cudaq import spin, Schedule, RungeKuttaIntegrator
    import numpy as np

    hamiltonian = 2.0 * np.pi * 0.1 * spin.x(0)
    steps = np.linspace(0, 1, 10)
    schedule = Schedule(steps, ["t"])
    dimensions = {0: 2}
    # initial state
    psi0 = cudaq.dynamics.InitialState.ZERO
    # Create a super-operator that represents the evolution of the system
    # under the Hamiltonian `-iH|psi>`, where `H` is the Hamiltonian.
    se_super_op = cudaq.SuperOperator()
    # Apply `-iH|psi>` super-operator
    se_super_op += cudaq.SuperOperator.left_multiply(-1j * hamiltonian)
    evolution_result = cudaq.evolve(se_super_op,
                                    dimensions,
                                    schedule,
                                    psi0,
                                    observables=[spin.z(0)],
                                    store_intermediate_results=True,
                                    integrator=RungeKuttaIntegrator())
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
        const cudaq::dimension_map dims = {{0, 2}};
        cudaq::product_op<cudaq::matrix_handler> ham_ =
            2.0 * M_PI * 0.1 * cudaq::spin_op::x(0);
        cudaq::sum_op<cudaq::matrix_handler> ham(ham_);
        constexpr int numSteps = 10;
        cudaq::schedule schedule(cudaq::linspace(0.0, 1.0, numSteps), {"t"});
        auto initialState =
            cudaq::state::from_data(std::vector<std::complex<double>>{1.0, 0.0});
        cudaq::integrators::runge_kutta integrator(1, 0.001);
        // Create a super-operator to evolve the system under the Schrödinger
        // equation `-iH * |psi>`, where `H` is the Hamiltonian.
        cudaq::super_op sup;
        // Apply `-iH * |psi>` superop
        sup +=
            cudaq::super_op::left_multiply(std::complex<double>(0.0, -1.0) * ham);
        auto result = cudaq::evolve(sup, dims, schedule, initialState, integrator,
                                    {cudaq::spin_op::z(0)},
                                    cudaq::IntermediateResultSave::All);
:::
:::
:::
:::

The super-operator, once constructed, can be used in the [`evolve`{.code
.docutils .literal .notranslate}]{.pre} API instead of the Hamiltonian
and collapse operators as shown in the above examples.
:::

::: {#numerical-integrators .section}
## Numerical Integrators[¶](#numerical-integrators "Permalink to this heading"){.headerlink}

For Python, CUDA-Q provides a set of numerical integrators, to be used
with the [`dynamics`{.docutils .literal .notranslate}]{.pre} backend
target.

+-------------------+--------------------------------------------------+
| Name              | Description                                      |
+===================+==================================================+
| [`RungeKutta      | Explicit 4th-order Runge-Kutta method (default   |
| Integrator`{.code | integrator)                                      |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`ScipyZvode      | Complex-valued variable-coefficient ordinary     |
| Integrator`{.code | differential equation solver (provided by SciPy) |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUDA            | Runge-Kutta of order 5 of                        |
| TorchDiffEqDopri5 | Dormand-Prince-Shampine (provided by             |
| Integrator`{.code | [`torchdiffeq`{.code .docutils .literal          |
| .docutils         | .notranslate}]{.pre})                            |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUDATorchD      | Runge-Kutta of order 2 (provided by              |
| iffEqAdaptiveHeun | [`torchdiffeq`{.code .docutils .literal          |
| Integrator`{.code | .notranslate}]{.pre})                            |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUD             | Runge-Kutta of order 3 of Bogacki-Shampine       |
| ATorchDiffEqBosh3 | (provided by [`torchdiffeq`{.code .docutils      |
| Integrator`{.code | .literal .notranslate}]{.pre})                   |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUDA            | Runge-Kutta of order 8 of                        |
| TorchDiffEqDopri8 | Dormand-Prince-Shampine (provided by             |
| Integrator`{.code | [`torchdiffeq`{.code .docutils .literal          |
| .docutils         | .notranslate}]{.pre})                            |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUD             | Euler method (provided by [`torchdiffeq`{.code   |
| ATorchDiffEqEuler | .docutils .literal .notranslate}]{.pre})         |
| Integrator`{.code |                                                  |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUDATorchDi     | Explicit Adams-Bashforth method (provided by     |
| ffEqExplicitAdams | [`torchdiffeq`{.code .docutils .literal          |
| Integrator`{.code | .notranslate}]{.pre})                            |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUDATorchDi     | Implicit Adams-Bashforth-Moulton method          |
| ffEqImplicitAdams | (provided by [`torchdiffeq`{.code .docutils      |
| Integrator`{.code | .literal .notranslate}]{.pre})                   |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`CUDATo          | Midpoint method (provided by                     |
| rchDiffEqMidpoint | [`torchdiffeq`{.code .docutils .literal          |
| Integrator`{.code | .notranslate}]{.pre})                            |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`C               | Fourth-order Runge-Kutta with 3/8 rule (provided |
| UDATorchDiffEqRK4 | by [`torchdiffeq`{.code .docutils .literal       |
| Integrator`{.code | .notranslate}]{.pre})                            |
| .docutils         |                                                  |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+

: [Numerical
Integrators]{.caption-text}[¶](#id3 "Permalink to this table"){.headerlink}

::: {.admonition .note}
Note

To use Torch-based integrators, users need to install
[`torchdiffeq`{.code .docutils .literal .notranslate}]{.pre} (e.g., with
[`pip`{.code .docutils .literal .notranslate}]{.pre}` `{.code .docutils
.literal .notranslate}[`install`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`torchdiffeq`{.code .docutils .literal
.notranslate}]{.pre}). This is an optional dependency of CUDA-Q, thus
will not be installed by default.
:::

::: {.admonition .note}
Note

If you are using CUDA 12.8 on Blackwell, you may need to install nightly
torch.

See [[Blackwell Torch Dependencies]{.std
.std-ref}](install/local_installation.html#blackwell-torch-dependences){.reference
.internal} for more information.
:::

::: {.admonition .warning}
Warning

Torch-based integrators require a CUDA-enabled Torch installation.
Depending on your platform (e.g., [`aarch64`{.code .docutils .literal
.notranslate}]{.pre}), the default Torch pip package may not have CUDA
support.

The below command can be used to verify your installation:

::: {.highlight-bash .notranslate}
::: highlight
    python3 -c "import torch; print(torch.version.cuda)"
:::
:::

If the output is a '[`None`{.code .docutils .literal
.notranslate}]{.pre}' string, it indicates that your Torch installation
does not support CUDA. In this case, you need to install a CUDA-enabled
Torch package via other mechanisms, e.g., building Torch from source or
using their Docker images.
:::

For C++, CUDA-Q provides the following integrators, to be used with the
[`dynamics`{.docutils .literal .notranslate}]{.pre} backend target.

+-------------------+--------------------------------------------------+
| Name              | Description                                      |
+===================+==================================================+
| [`r               | 1st-order (Euler method), 2nd-order (Midpoint    |
| unge_kutta`{.code | method), and 4th-order (classical Runge-Kutta    |
| .docutils         | method). Good general-purpose choice.            |
| .literal          |                                                  |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`cran            | Implicit predictor-corrector method. Well-suited |
| k_nicolson`{.code | for stiff systems or when energy conservation is |
| .docutils         | important. Configurable number of corrector      |
| .literal          | iterations.                                      |
| .no               |                                                  |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+
| [`magnus          | Approximates the matrix exponential via a finite |
| _expansion`{.code | Taylor series truncation, approximating unitary  |
| .docutils         | evolution. Suitable for smooth, oscillatory      |
| .literal          | Hamiltonians. Configurable number of Taylor      |
| .no               | terms.                                           |
| translate}]{.pre} |                                                  |
+-------------------+--------------------------------------------------+

: [Numerical
Integrators]{.caption-text}[¶](#id4 "Permalink to this table"){.headerlink}
:::

::: {#batch-simulation .section}
## Batch simulation[¶](#batch-simulation "Permalink to this heading"){.headerlink}

CUDA-Q [`dynamics`{.docutils .literal .notranslate}]{.pre} target
supports batch simulation, which allows users to run multiple
simulations simultaneously. This batching capability applies to (1)
multiple initial states and/or (2) multiple Hamiltonians.

Batching can significantly improve performance when simulating many
small identical system dynamics, e.g., parameter sweeping or tomography.

For example, we can simulate the time evolution of multiple initial
states with the same Hamiltonian as follows:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    import cudaq
    import cupy as cp
    import numpy as np
    from cudaq import spin, Schedule, RungeKuttaIntegrator
    # Set the target to our dynamics simulator
    cudaq.set_target("dynamics")

    # Qubit Hamiltonian
    hamiltonian = 2 * np.pi * 0.1 * spin.x(0)

    # Dimensions of sub-system. We only have a single degree of freedom of dimension 2 (two-level system).
    dimensions = {0: 2}

    # Initial states in the `SIC-POVM` set: https://en.wikipedia.org/wiki/SIC-POVM
    psi_1 = cudaq.State.from_data(cp.array([1.0, 0.0], dtype=cp.complex128))
    psi_2 = cudaq.State.from_data(
        cp.array([1.0 / np.sqrt(3.0), np.sqrt(2.0 / 3.0)], dtype=cp.complex128))
    psi_3 = cudaq.State.from_data(
        cp.array([
            1.0 / np.sqrt(3.0),
            np.sqrt(2.0 / 3.0) * np.exp(1j * 2.0 * np.pi / 3.0)
        ],
                 dtype=cp.complex128))
    psi_4 = cudaq.State.from_data(
        cp.array([
            1.0 / np.sqrt(3.0),
            np.sqrt(2.0 / 3.0) * np.exp(1j * 4.0 * np.pi / 3.0)
        ],
                 dtype=cp.complex128))

    # We run the evolution for all the SIC state to determine the process tomography.
    sic_states = [psi_1, psi_2, psi_3, psi_4]
    # Schedule of time steps.
    steps = np.linspace(0, 10, 101)
    schedule = Schedule(steps, ["time"])

    # Run the batch simulation.
    evolution_results = cudaq.evolve(
        hamiltonian,
        dimensions,
        schedule,
        sic_states,
        observables=[spin.x(0), spin.y(0), spin.z(0)],
        collapse_operators=[],
        store_intermediate_results=cudaq.IntermediateResultSave.EXPECTATION_VALUE,
        integrator=RungeKuttaIntegrator())
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
      // Qubit Hamiltonian
      auto hamiltonian = 2 * M_PI * 0.1 * cudaq::spin_op::x(0);

      // A single qubit with dimension 2.
      cudaq::dimension_map dimensions = {{0, 2}};

      // Initial states in the `SIC-POVM` set:
      // https://en.wikipedia.org/wiki/SIC-POVM
      auto psi_1 =
          cudaq::state::from_data(std::vector<std::complex<double>>{1.0, 0.0});
      auto psi_2 = cudaq::state::from_data(std::vector<std::complex<double>>{
          1.0 / std::sqrt(3.0), std::sqrt(2.0 / 3.0)});
      auto psi_3 = cudaq::state::from_data(std::vector<std::complex<double>>{
          1.0 / std::sqrt(3.0),
          std::sqrt(2.0 / 3.0) *
              std::exp(std::complex<double>{0.0, 1.0} * 2.0 * M_PI / 3.0)});
      auto psi_4 = cudaq::state::from_data(std::vector<std::complex<double>>{
          1.0 / std::sqrt(3.0),
          std::sqrt(2.0 / 3.0) *
              std::exp(std::complex<double>{0.0, 1.0} * 4.0 * M_PI / 3.0)});
      // We run the evolution for all the SIC state to determine the process
      // tomography.
      std::vector<cudaq::state> sic_states = {psi_1, psi_2, psi_3, psi_4};

      // Schedule of time steps.
      std::vector<double> steps = cudaq::linspace(0.0, 10.0, 101);
      cudaq::schedule schedule(steps);

      // A default Runge-`Kutta` integrator
      cudaq::integrators::runge_kutta integrator;

      // Run the batch simulation.
      auto evolve_results = cudaq::evolve(
          hamiltonian, dimensions, schedule, sic_states, integrator, {},
          {cudaq::spin_op::x(0), cudaq::spin_op::y(0), cudaq::spin_op::z(0)},
          cudaq::IntermediateResultSave::ExpectationValue);
:::
:::
:::
:::

Similarly, we can also batch simulate the time evolution of multiple
Hamiltonians as follows:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    import cudaq
    import cupy as cp
    import numpy as np
    from cudaq import spin, Schedule, ScalarOperator, RungeKuttaIntegrator
    # Set the target to our dynamics simulator
    cudaq.set_target("dynamics")

    # Dimensions of sub-system.
    dimensions = {0: 2}

    # Qubit resonant frequency
    omega_z = 10.0 * 2 * np.pi

    # Transverse term
    omega_x = 2 * np.pi

    # Harmonic driving frequency (sweeping in the +/- 10% range around the resonant frequency).
    omega_drive = np.linspace(0.1 * omega_z, 1.1 * omega_z, 16)

    # Initial state of the system (ground state).
    psi0 = cudaq.State.from_data(cp.array([1.0, 0.0], dtype=cp.complex128))

    # Batch the Hamiltonian operator together
    hamiltonians = [
        0.5 * omega_z * spin.z(0) + omega_x *
        ScalarOperator(lambda t, omega=omega: np.cos(omega * t)) * spin.x(0)
        for omega in omega_drive
    ]

    # Initial states for each Hamiltonian in the batch.
    # Here, we use the ground state for all Hamiltonians.
    initial_states = [psi0] * len(hamiltonians)

    # Schedule of time steps.
    steps = np.linspace(0, 0.5, 5000)
    schedule = Schedule(steps, ["t"])

    # Run the batch simulation.
    evolution_results = cudaq.evolve(
        hamiltonians,
        dimensions,
        schedule,
        initial_states,
        observables=[spin.x(0), spin.y(0), spin.z(0)],
        collapse_operators=[],
        store_intermediate_results=cudaq.IntermediateResultSave.EXPECTATION_VALUE,
        integrator=RungeKuttaIntegrator())
:::
:::

In this example, we show the most generic batching capability, where
each Hamiltonian in the batch corresponds to a specific initial state.
In other words, the vector of Hamiltonians and the vector of initial
states are of the same length. If only one initial state is provided, it
will be used for all Hamiltonians in the batch.
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
      // Dimensions of sub-system
      cudaq::dimension_map dimensions = {{0, 2}};
      // Qubit resonant frequency
      const double omega_z = 10.0 * 2 * M_PI;
      // Transverse driving term
      const double omega_x = 2 * M_PI;
      // Harmonic driving frequency (sweeping in the +/- 10% range around the
      // resonant frequency).
      const auto omega_drive = cudaq::linspace(0.9 * omega_z, 1.1 * omega_z, 16);
      const auto zero_state =
          cudaq::state::from_data(std::vector<std::complex<double>>{1.0, 0.0});
      // List of Hamiltonians to be batched together
      std::vector<cudaq::spin_op> hamiltonians;

      for (const auto &omega : omega_drive) {
        auto mod_func =
            [omega](const cudaq::parameter_map &params) -> std::complex<double> {
          auto it = params.find("t");
          if (it != params.end()) {
            double t = it->second.real();
            return std::cos(omega * t);
          }
          throw std::runtime_error("Cannot find the time parameter.");
        };

        // Add the Hamiltonian for each drive frequency to the batch.
        hamiltonians.emplace_back(0.5 * omega_z * cudaq::spin_op::z(0) +
                                  mod_func * cudaq::spin_op::x(0) * omega_x);
      }

      // The qubit starts in the |0> state for all operators in the batch.
      std::vector<cudaq::state> initial_states(hamiltonians.size(), zero_state);
      // Schedule of time steps
      const std::vector<double> steps = cudaq::linspace(0.0, 0.5, 5000);
      // The schedule carries the time parameter `labelled` `t`, which is used by
      // the callback.
      cudaq::schedule schedule(steps, {"t"});

      // A default Runge-`Kutta` integrator (4`th` order) with time step `dt`
      // depending on the schedule.
      cudaq::integrators::runge_kutta integrator;

      // Run the batch simulation.
      auto evolve_results = cudaq::evolve(
          hamiltonians, dimensions, schedule, initial_states, integrator, {},
          {cudaq::spin_op::x(0), cudaq::spin_op::y(0), cudaq::spin_op::z(0)},
          cudaq::IntermediateResultSave::ExpectationValue);
:::
:::
:::
:::

The results of the batch simulation will be returned as a list of evolve
result objects, one for each Hamiltonian in the batch. For example, we
can extract the time evolution results of the expectation values for
each Hamiltonian in the batch as follows:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    # The results of the batched evolution is an array of evolution results,
    # one for each Hamiltonian operator in the batch.

    # For example, we can split the results into separate arrays for each observable.
    all_exp_val_x = []
    all_exp_val_y = []
    all_exp_val_z = []
    # Iterate over the evolution results in the batch:
    for evolution_result in evolution_results:
        # Extract the expectation values for each observable at the respective Hamiltonian operator in the batch.
        exp_val_x = [
            exp_vals[0].expectation()
            for exp_vals in evolution_result.expectation_values()
        ]
        exp_val_y = [
            exp_vals[1].expectation()
            for exp_vals in evolution_result.expectation_values()
        ]
        exp_val_z = [
            exp_vals[2].expectation()
            for exp_vals in evolution_result.expectation_values()
        ]

        # Append the results to the respective lists.
        # These will be nested lists, where each inner list corresponds to the results for a specific Hamiltonian operator in the batch.
        all_exp_val_x.append(exp_val_x)
        all_exp_val_y.append(exp_val_y)
        all_exp_val_z.append(exp_val_z)
:::
:::

The expectation values are returned as a list of lists, where each inner
list corresponds to the expectation values for the observables at each
time step for the respective Hamiltonian in the batch.

::: {.highlight-bash .notranslate}
::: highlight
    all_exp_val_x = [[0.0, ...], [0.0, ...], ..., [0.0, ...]]
    all_exp_val_y = [[0.0, ...], [0.0, ...], ..., [0.0, ...]]
    all_exp_val_z = [[1.0, ...], [1.0, ...], ..., [1.0, ...]]
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
      // The results of the batched evolution is an array of evolution results, one
      // for each Hamiltonian operator in the batch.

      // For example, we can split the results into separate arrays for each
      // observable. These will be nested lists, where each inner list corresponds
      // to the results for a specific Hamiltonian operator in the batch.
      std::vector<std::vector<double>> all_exp_val_x;
      std::vector<std::vector<double>> all_exp_val_y;
      std::vector<std::vector<double>> all_exp_val_z;
      // Iterate over the evolution results in the batch:
      for (auto &evolution_result : evolve_results) {
        // Extract the expectation values for each observable at the respective
        // Hamiltonian operator in the batch.
        std::vector<double> exp_val_x, exp_val_y, exp_val_z;
        for (auto &exp_vals : evolution_result.expectation_values.value()) {
          exp_val_x.push_back(exp_vals[0].expectation());
          exp_val_y.push_back(exp_vals[1].expectation());
          exp_val_z.push_back(exp_vals[2].expectation());
        }

        // Append the results to the respective lists.
        all_exp_val_x.push_back(exp_val_x);
        all_exp_val_y.push_back(exp_val_y);
        all_exp_val_z.push_back(exp_val_z);
      }
:::
:::

The expectation values are returned as a list of lists, where each inner
list corresponds to the expectation values for the observables at each
time step for the respective Hamiltonian in the batch.

::: {.highlight-bash .notranslate}
::: highlight
    all_exp_val_x = [[0.0, ...], [0.0, ...], ..., [0.0, ...]]
    all_exp_val_y = [[0.0, ...], [0.0, ...], ..., [0.0, ...]]
    all_exp_val_z = [[1.0, ...], [1.0, ...], ..., [1.0, ...]]
:::
:::
:::
:::

Collapse operators and super-operators can also be batched in a similar
manner. Specifically, if the [`collapse_operators`{.code .docutils
.literal .notranslate}]{.pre} parameter is a nested list of operators
([\\(\\{\\{L\\}\_1, \\{\\{L\\}\_2, \...\\}\\)]{.math .notranslate
.nohighlight}), then each set of collapsed operators in the list will be
applied to the corresponding Hamiltonian in the batch.

In order for all Hamiltonians to be batched, they must have the same
structure, i.e., same number of product terms and those terms must act
on the same degrees of freedom. The order of the terms in the
Hamiltonian does not matter, nor do the coefficient values/callback
functions and the specific operators on those product terms. Here are a
couple of examples of Hamiltonians that can or cannot be batched:

+----------------------+----------------------+----------------------+
| First Hamiltonian    | Second Hamiltonian   | Batchable?           |
+======================+======================+======================+
| [\\(H_1 = \\omega_1  | [\\(H_2 = \\omega_2  | Yes (different       |
| \\                   | \\                   | coefficients, same   |
| sigma_z(0)\\)]{.math | sigma_z(0)\\)]{.math | operator)            |
| .notranslate         | .notranslate         |                      |
| .nohighlight}        | .nohighlight}        |                      |
+----------------------+----------------------+----------------------+
| [\\(H_1 = \\omega_z  | [\\(H_2 = \\omega_z  | Yes (same structure, |
| \\sigma_z(0) +       | \\sigma_z(0) +       | different callback   |
| \\cos(\\omega_xt)    | \\sin(\\omega_xt)    | coefficients)        |
| \\                   | \\                   |                      |
| sigma_x(1)\\)]{.math | sigma_x(1)\\)]{.math |                      |
| .notranslate         | .notranslate         |                      |
| .nohighlight}        | .nohighlight}        |                      |
+----------------------+----------------------+----------------------+
| [\\(H_1 = \\omega_z  | [\\(H_2 = \\omega_z  | Yes (different       |
| \\sigma_z(0) +       | \\sigma_z(0) +       | operators on the     |
| \\cos(\\omega_xt)    | \\cos(\\omega_xt)    | same degree of       |
| \\                   | \\                   | freedom)             |
| sigma_x(1)\\)]{.math | sigma_y(1)\\)]{.math |                      |
| .notranslate         | .notranslate         |                      |
| .nohighlight}        | .nohighlight}        |                      |
+----------------------+----------------------+----------------------+
| [\\(H_1 = \\omega_z  | [\\(H_2 = \\omega_z  | No (different number |
| \\sigma_z(0) +       | \\sigma_z(0) +       | of product terms)    |
| \\cos(\\omega_xt)    | \\cos(\\omega_xt)    |                      |
| \\                   | \\sigma_x(1) +       |                      |
| sigma_x(1)\\)]{.math | \\cos(\\omega_yt)    |                      |
| .notranslate         | \\                   |                      |
| .nohighlight}        | sigma_y(1)\\)]{.math |                      |
|                      | .notranslate         |                      |
|                      | .nohighlight}        |                      |
+----------------------+----------------------+----------------------+
| [\\(H_1 = \\omega_z  | [\\(H_2 = \\omega_z  | No (different        |
| \\sigma_z(0) +       | \\sigma_z(0) +       | structures, two-body |
| \\cos(\\omega_xt)    | \\cos(\\omega_xt)    | operators vs. tensor |
| \\sigma\_{xx}(0,     | \\sigma_x(0)\\       | product of           |
| 1)\\)]{.math         | sigma_x(1)\\)]{.math | single-body          |
| .notranslate         | .notranslate         | operators)           |
| .nohighlight}        | .nohighlight}        |                      |
+----------------------+----------------------+----------------------+

When the Hamiltonians are **not** [`batchable`{.code .docutils .literal
.notranslate}]{.pre}, CUDA-Q will still run the simulations, but each
Hamiltonian will be simulated separately in a sequential manner. CUDA-Q
will log a warning "The input Hamiltonian and collapse operators are not
compatible for batching. Running the simulation in non-batched mode.",
when that happens.

::: {.admonition .note}
Note

Depending on the number of Hamiltonian operators together with factors
such as the integrator, schedule step size, and whether intermediate
results are stored, the batch simulation can be memory-intensive. If you
encounter out-of-memory issues, the [`max_batch_size`{.code .docutils
.literal .notranslate}]{.pre} parameter can be used to limit the number
of Hamiltonians that are batched together in one run. For example, if
you set [`max_batch_size=2`{.code .docutils .literal
.notranslate}]{.pre}, then we will run the simulations in batches of 2
Hamiltonians at a time, i.e., the first two Hamiltonians will be
simulated together, then the next two, and so on.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-python .notranslate}
::: highlight
    # Run the batch simulation with a maximum batch size of 2.
    # This means that the evolution will be performed in batches of 2 Hamiltonian operators at a time, which can be useful for memory management or
    # performance tuning.
    results = cudaq.evolve(
        hamiltonians,
        dimensions,
        schedule,
        initial_states,
        observables=[spin.x(0), spin.y(0), spin.z(0)],
        collapse_operators=[],
        store_intermediate_results=cudaq.IntermediateResultSave.EXPECTATION_VALUE,
        integrator=RungeKuttaIntegrator(),
        max_batch_size=2)  # Set the maximum batch size to 2
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-cpp .notranslate}
::: highlight
      // Run the batch simulation with a maximum batch size of 2.
      // This means that the evolution will be performed in batches of 2 Hamiltonian
      // operators at a time, which can be useful for memory management or
      // performance tuning.
      auto results = cudaq::evolve(
          hamiltonians, dimensions, schedule, initial_states, integrator, {},
          {cudaq::spin_op::x(0), cudaq::spin_op::y(0), cudaq::spin_op::z(0)},
          cudaq::IntermediateResultSave::ExpectationValue, /*max_batch_size=*/2);
:::
:::
:::
:::
:::
:::

::: {#multi-gpu-multi-node-execution .section}
## Multi-GPU Multi-Node Execution[¶](#multi-gpu-multi-node-execution "Permalink to this heading"){.headerlink}

CUDA-Q [`dynamics`{.docutils .literal .notranslate}]{.pre} target
supports parallel execution on multiple GPUs. To enable parallel
execution, the application must initialize MPI as follows.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
> <div>
>
> ::: {.highlight-python .notranslate}
> ::: highlight
>     cudaq.mpi.initialize()
>
>     # Set the target to our dynamics simulator
>     cudaq.set_target("dynamics")
>
>     # Initial state (expressed as an enum)
>     psi0 = cudaq.dynamics.InitialState.ZERO
>
>     # Run the simulation
>     evolution_result = cudaq.evolve(
>         H,
>         dimensions,
>         schedule,
>         psi0,
>         observables=[],
>         collapse_operators=[],
>         store_intermediate_results=cudaq.IntermediateResultSave.NONE,
>         integrator=RungeKuttaIntegrator())
>
>     cudaq.mpi.finalize()
> :::
> :::
>
> ::: {.highlight-bash .notranslate}
> ::: highlight
>     mpiexec -np <N> python3 program.py
> :::
> :::
>
> </div>

where [`N`{.docutils .literal .notranslate}]{.pre} is the number of
processes.
:::

C++

::: {.tab-content .docutils}
> <div>
>
> ::: {.highlight-cpp .notranslate}
> ::: highlight
>         cudaq::mpi::initialize();
>         // Initial state (expressed as an enum)
>         auto psi0 = cudaq::InitialState::ZERO;
>
>         // Run the simulation
>         auto evolution_result =
>             cudaq::evolve(H, dimensions, schedule, psi0, integrator);
>
>         cudaq::mpi::finalize();
> :::
> :::
>
> ::: {.highlight-bash .notranslate}
> ::: highlight
>     nvq++ --target dynamics example.cpp -o a.out
>     mpiexec -np <N> a.out
> :::
> :::
>
> </div>

where [`N`{.docutils .literal .notranslate}]{.pre} is the number of
processes.
:::
:::

By initializing the MPI execution environment (via
[`cudaq.mpi.initialize()`{.code .docutils .literal .notranslate}]{.pre})
in the application code and invoking it via an MPI launcher, we have
activated the multi-node multi-GPU feature of the [`dynamics`{.docutils
.literal .notranslate}]{.pre} target. Specifically, it will detect the
number of processes (GPUs) and distribute the computation across all
available GPUs.

::: {.admonition .note}
Note

The number of MPI processes must be a power of 2, one GPU per process.
:::

::: {.admonition .note}
Note

Not all integrators are capable of handling distributed state. Errors
will be raised if parallel execution is activated but the selected
integrator does not support distributed state.
:::

::: {.admonition .note}
Note

When running batched simulations in a multi-GPU multi-node environment,
the batch size will be automatically divided by the number of MPI
processes. Hence, the batch size needs to be divisible by the number of
processes. For example, if the original batch size is 8 and there are 4
MPI processes, then each process (GPU) will simulate a batch size of 2.
Errors will be raised if the batch size is not divisible by the number
of processes.

Each process will return its own set of results. The user is responsible
for gathering the results from all processes if needed.
:::
:::

::: {#examples .section}
## Examples[¶](#examples "Permalink to this heading"){.headerlink}

The [[Dynamics Examples]{.std
.std-ref}](examples/dynamics_examples.html#dynamics-examples){.reference
.internal} section of the docs contains a number of excellent dynamics
examples demonstrating how to simulate basic physics models, specific
qubit modalities, and utilize multi-GPU multi-Node capabilities.

Benchmarks for measuring the performance of the [`dynamics`{.docutils
.literal .notranslate}]{.pre} target on one or more GPUs, using a
Heisenberg spin chain with dissipation and a Jaynes-Cummings cavity QED
model, are described in the [benchmarks
README](https://github.com/NVIDIA/cuda-quantum/blob/main/docs/sphinx/examples/python/dynamics/benchmarks/README.md){.reference
.external}.
:::
:::
:::
:::

::: {.rst-footer-buttons role="navigation" aria-label="Footer"}
[[]{.fa .fa-arrow-circle-left aria-hidden="true"}
Previous](backends/cloud/qbraid.html "qBraid"){.btn .btn-neutral
.float-left accesskey="p" rel="prev"} [Next []{.fa
.fa-arrow-circle-right
aria-hidden="true"}](realtime.html "CUDA-Q Realtime"){.btn .btn-neutral
.float-right accesskey="n" rel="next"}
:::

------------------------------------------------------------------------

::: {role="contentinfo"}
© Copyright 2026, NVIDIA Corporation & Affiliates.
:::

Built with [Sphinx](https://www.sphinx-doc.org/) using a
[theme](https://github.com/readthedocs/sphinx_rtd_theme) provided by
[Read the Docs](https://readthedocs.org).
:::
:::
:::
:::
