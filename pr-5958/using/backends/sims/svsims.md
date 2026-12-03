::: wy-grid-for-nav
::: wy-side-scroll
::: {.wy-side-nav-search style="background: #76b900"}
[NVIDIA CUDA-Q](../../../index.html){.icon .icon-home}

::: version
pr-5958
:::

::: {role="search"}
:::
:::

::: {.wy-menu .wy-menu-vertical spy="affix" role="navigation" aria-label="Navigation menu"}
[Contents]{.caption-text}

-   [Quick Start](../../quick_start.html){.reference .internal}
    -   [Install
        CUDA-Q](../../quick_start.html#install-cuda-q){.reference
        .internal}
    -   [Validate your
        Installation](../../quick_start.html#validate-your-installation){.reference
        .internal}
    -   [CUDA-Q
        Academic](../../quick_start.html#cuda-q-academic){.reference
        .internal}
-   [Basics](../../basics/basics.html){.reference .internal}
    -   [What is a CUDA-Q
        Kernel?](../../basics/kernel_intro.html){.reference .internal}
    -   [Building your first CUDA-Q
        Program](../../basics/build_kernel.html){.reference .internal}
    -   [Running your first CUDA-Q
        Program](../../basics/run_kernel.html){.reference .internal}
        -   [Sample](../../basics/run_kernel.html#sample){.reference
            .internal}
        -   [Run](../../basics/run_kernel.html#run){.reference
            .internal}
        -   [Observe](../../basics/run_kernel.html#observe){.reference
            .internal}
        -   [Running on a
            GPU](../../basics/run_kernel.html#running-on-a-gpu){.reference
            .internal}
    -   [Defining targets and customizing
        compilation](../../basics/compile_kernel.html){.reference
        .internal}
        -   [Compiling for built-in
            targets](../../basics/compile_kernel.html#compiling-for-built-in-targets){.reference
            .internal}
        -   [Controlling the optimization level of the
            compiler](../../basics/compile_kernel.html#controlling-the-optimization-level-of-the-compiler){.reference
            .internal}
        -   [Using custom compile targets for finer-grained compilation
            control](../../basics/compile_kernel.html#using-custom-compile-targets-for-finer-grained-compilation-control){.reference
            .internal}
        -   [Customizing all the
            way](../../basics/compile_kernel.html#customizing-all-the-way){.reference
            .internal}
    -   [Troubleshooting](../../basics/troubleshooting.html){.reference
        .internal}
        -   [Debugging and Verbose Simulation
            Output](../../basics/troubleshooting.html#debugging-and-verbose-simulation-output){.reference
            .internal}
        -   [Python
            Stack-Traces](../../basics/troubleshooting.html#python-stack-traces){.reference
            .internal}
        -   [LLVM-based Python
            packages](../../basics/troubleshooting.html#llvm-based-python-packages){.reference
            .internal}
-   [Examples](../../examples/examples.html){.reference .internal}
    -   [Introduction](../../examples/introduction.html){.reference
        .internal}
    -   [Building
        Kernels](../../examples/building_kernels.html){.reference
        .internal}
        -   [Defining
            Kernels](../../examples/building_kernels.html#defining-kernels){.reference
            .internal}
        -   [Initializing
            states](../../examples/building_kernels.html#initializing-states){.reference
            .internal}
        -   [Applying
            Gates](../../examples/building_kernels.html#applying-gates){.reference
            .internal}
        -   [Controlled
            Operations](../../examples/building_kernels.html#controlled-operations){.reference
            .internal}
        -   [Multi-Controlled
            Operations](../../examples/building_kernels.html#multi-controlled-operations){.reference
            .internal}
        -   [Adjoint
            Operations](../../examples/building_kernels.html#adjoint-operations){.reference
            .internal}
        -   [Custom
            Operations](../../examples/building_kernels.html#custom-operations){.reference
            .internal}
        -   [Building Kernels with
            Kernels](../../examples/building_kernels.html#building-kernels-with-kernels){.reference
            .internal}
        -   [Parameterized
            Kernels](../../examples/building_kernels.html#parameterized-kernels){.reference
            .internal}
    -   [Quantum
        Operations](../../examples/quantum_operations.html){.reference
        .internal}
        -   [Quantum
            States](../../examples/quantum_operations.html#quantum-states){.reference
            .internal}
        -   [Quantum
            Gates](../../examples/quantum_operations.html#quantum-gates){.reference
            .internal}
        -   [Measurements](../../examples/quantum_operations.html#measurements){.reference
            .internal}
    -   [Measuring
        Kernels](../../examples/measuring_kernels.html){.reference
        .internal}
        -   [Measurement
            Handles](../../examples/measuring_kernels.html#measurement-handles){.reference
            .internal}
        -   [Mid-circuit Measurement and Conditional
            Logic](../../examples/measuring_kernels.html#mid-circuit-measurement-and-conditional-logic){.reference
            .internal}
    -   [Visualizing
        Kernels](../../../examples/python/visualization.html){.reference
        .internal}
        -   [Qubit
            Visualization](../../../examples/python/visualization.html#Qubit-Visualization){.reference
            .internal}
        -   [Kernel
            Visualization](../../../examples/python/visualization.html#Kernel-Visualization){.reference
            .internal}
    -   [Executing
        Kernels](../../examples/executing_kernels.html){.reference
        .internal}
        -   [Sample](../../examples/executing_kernels.html#sample){.reference
            .internal}
            -   [Sample
                Asynchronous](../../examples/executing_kernels.html#sample-asynchronous){.reference
                .internal}
        -   [Run](../../examples/executing_kernels.html#run){.reference
            .internal}
            -   [Return Custom Data
                Types](../../examples/executing_kernels.html#return-custom-data-types){.reference
                .internal}
            -   [Run
                Asynchronous](../../examples/executing_kernels.html#run-asynchronous){.reference
                .internal}
        -   [Observe](../../examples/executing_kernels.html#observe){.reference
            .internal}
            -   [Observe
                Asynchronous](../../examples/executing_kernels.html#observe-asynchronous){.reference
                .internal}
        -   [Get
            State](../../examples/executing_kernels.html#get-state){.reference
            .internal}
            -   [Get State
                Asynchronous](../../examples/executing_kernels.html#get-state-asynchronous){.reference
                .internal}
    -   [Computing Expectation
        Values](../../examples/expectation_values.html){.reference
        .internal}
        -   [Parallelizing across Multiple
            Processors](../../examples/expectation_values.html#parallelizing-across-multiple-processors){.reference
            .internal}
    -   [Multi-GPU
        Workflows](../../examples/multi_gpu_workflows.html){.reference
        .internal}
        -   [From CPU to
            GPU](../../examples/multi_gpu_workflows.html#from-cpu-to-gpu){.reference
            .internal}
        -   [Pooling the memory of multiple GPUs ([`mgpu`{.code
            .docutils .literal
            .notranslate}]{.pre})](../../examples/multi_gpu_workflows.html#pooling-the-memory-of-multiple-gpus-mgpu){.reference
            .internal}
        -   [Parallel execution over multiple QPUs ([`mqpu`{.code
            .docutils .literal
            .notranslate}]{.pre})](../../examples/multi_gpu_workflows.html#parallel-execution-over-multiple-qpus-mqpu){.reference
            .internal}
            -   [Batching Hamiltonian
                Terms](../../examples/multi_gpu_workflows.html#batching-hamiltonian-terms){.reference
                .internal}
            -   [Circuit
                Batching](../../examples/multi_gpu_workflows.html#circuit-batching){.reference
                .internal}
    -   [Optimizers &
        Gradients](../../../examples/python/optimizers_gradients.html){.reference
        .internal}
        -   [CUDA-Q Optimizer
            Overview](../../../examples/python/optimizers_gradients.html#CUDA-Q-Optimizer-Overview){.reference
            .internal}
            -   [Gradient-Free Optimizers (no gradients
                required):](../../../examples/python/optimizers_gradients.html#Gradient-Free-Optimizers-(no-gradients-required):){.reference
                .internal}
            -   [Gradient-Based Optimizers (require
                gradients):](../../../examples/python/optimizers_gradients.html#Gradient-Based-Optimizers-(require-gradients):){.reference
                .internal}
        -   [1. Built-in CUDA-Q Optimizers and
            Gradients](../../../examples/python/optimizers_gradients.html#1.-Built-in-CUDA-Q-Optimizers-and-Gradients){.reference
            .internal}
            -   [1.1 Adam Optimizer with Parameter
                Configuration](../../../examples/python/optimizers_gradients.html#1.1-Adam-Optimizer-with-Parameter-Configuration){.reference
                .internal}
            -   [1.2 SGD (Stochastic Gradient Descent)
                Optimizer](../../../examples/python/optimizers_gradients.html#1.2-SGD-(Stochastic-Gradient-Descent)-Optimizer){.reference
                .internal}
            -   [1.3 SPSA (Simultaneous Perturbation Stochastic
                Approximation)](../../../examples/python/optimizers_gradients.html#1.3-SPSA-(Simultaneous-Perturbation-Stochastic-Approximation)){.reference
                .internal}
        -   [2. Third-Party
            Optimizers](../../../examples/python/optimizers_gradients.html#2.-Third-Party-Optimizers){.reference
            .internal}
        -   [3. Parallel Parameter Shift
            Gradients](../../../examples/python/optimizers_gradients.html#3.-Parallel-Parameter-Shift-Gradients){.reference
            .internal}
    -   [Noisy
        Simulations](../../../examples/python/noisy_simulations.html){.reference
        .internal}
    -   [Pre-Trajectory Sampling with Batch
        Execution](../../examples/ptsbe.html){.reference .internal}
        -   [Conceptual
            Overview](../../examples/ptsbe.html#conceptual-overview){.reference
            .internal}
        -   [When to Use
            PTSBE](../../examples/ptsbe.html#when-to-use-ptsbe){.reference
            .internal}
        -   [Quick
            Start](../../examples/ptsbe.html#quick-start){.reference
            .internal}
        -   [Usage
            Tutorial](../../examples/ptsbe.html#usage-tutorial){.reference
            .internal}
            -   [Controlling the Number of
                Trajectories](../../examples/ptsbe.html#controlling-the-number-of-trajectories){.reference
                .internal}
            -   [Choosing a Trajectory Sampling
                Strategy](../../examples/ptsbe.html#choosing-a-trajectory-sampling-strategy){.reference
                .internal}
            -   [Shot Allocation
                Strategies](../../examples/ptsbe.html#shot-allocation-strategies){.reference
                .internal}
            -   [Inspecting Execution
                Data](../../examples/ptsbe.html#inspecting-execution-data){.reference
                .internal}
    -   [Detector Error
        Models](../../examples/dem_from_kernel.html){.reference
        .internal}
        -   [DEM
            Options](../../examples/dem_from_kernel.html#dem-options){.reference
            .internal}
        -   [Measurement
            Matrices](../../examples/dem_from_kernel.html#measurement-matrices){.reference
            .internal}
        -   [Limitations](../../examples/dem_from_kernel.html#limitations){.reference
            .internal}
    -   [Rotation Synthesis
        (Clifford+T)](../../examples/rotation_synthesis.html){.reference
        .internal}
        -   [Synthesizing a
            rotation](../../examples/rotation_synthesis.html#synthesizing-a-rotation){.reference
            .internal}
        -   [Estimating the T count of a
            kernel](../../examples/rotation_synthesis.html#estimating-the-t-count-of-a-kernel){.reference
            .internal}
        -   [Choosing
            epsilon](../../examples/rotation_synthesis.html#choosing-epsilon){.reference
            .internal}
        -   [Dependencies](../../examples/rotation_synthesis.html#dependencies){.reference
            .internal}
    -   [Constructing
        Operators](../../examples/operators.html){.reference .internal}
        -   [Constructing Spin
            Operators](../../examples/operators.html#constructing-spin-operators){.reference
            .internal}
        -   [Pauli Words and Exponentiating Pauli
            Words](../../examples/operators.html#pauli-words-and-exponentiating-pauli-words){.reference
            .internal}
    -   [Performance
        Optimizations](../../../examples/python/performance_optimizations.html){.reference
        .internal}
        -   [Gate
            Fusion](../../../examples/python/performance_optimizations.html#Gate-Fusion){.reference
            .internal}
    -   [Using Quantum Hardware
        Providers](../../examples/hardware_providers.html){.reference
        .internal}
        -   [Amazon
            Braket](../../examples/hardware_providers.html#amazon-braket){.reference
            .internal}
        -   [Anyon
            Technologies](../../examples/hardware_providers.html#anyon-technologies){.reference
            .internal}
        -   [Infleqtion](../../examples/hardware_providers.html#infleqtion){.reference
            .internal}
        -   [IonQ](../../examples/hardware_providers.html#ionq){.reference
            .internal}
        -   [IQM](../../examples/hardware_providers.html#iqm){.reference
            .internal}
        -   [OQC](../../examples/hardware_providers.html#oqc){.reference
            .internal}
        -   [ORCA
            Computing](../../examples/hardware_providers.html#orca-computing){.reference
            .internal}
        -   [Pasqal](../../examples/hardware_providers.html#pasqal){.reference
            .internal}
        -   [qBraid](../../examples/hardware_providers.html#qbraid){.reference
            .internal}
        -   [Quantinuum](../../examples/hardware_providers.html#quantinuum){.reference
            .internal}
        -   [Quantum
            Machines](../../examples/hardware_providers.html#quantum-machines){.reference
            .internal}
        -   [QuEra
            Computing](../../examples/hardware_providers.html#quera-computing){.reference
            .internal}
        -   [Scaleway](../../examples/hardware_providers.html#scaleway){.reference
            .internal}
        -   [TII](../../examples/hardware_providers.html#tii){.reference
            .internal}
    -   [When to Use sample vs.
        run](../../examples/sample_vs_run.html){.reference .internal}
        -   [Introduction](../../examples/sample_vs_run.html#introduction){.reference
            .internal}
        -   [Usage
            Guidelines](../../examples/sample_vs_run.html#usage-guidelines){.reference
            .internal}
        -   [What Is Supported with [`sample`{.docutils .literal
            .notranslate}]{.pre}](../../examples/sample_vs_run.html#what-is-supported-with-sample){.reference
            .internal}
        -   [What Is Not Supported with [`sample`{.docutils .literal
            .notranslate}]{.pre}](../../examples/sample_vs_run.html#what-is-not-supported-with-sample){.reference
            .internal}
        -   [How to
            Migrate](../../examples/sample_vs_run.html#how-to-migrate){.reference
            .internal}
            -   [Step 1: Add a return type to the
                kernel](../../examples/sample_vs_run.html#step-1-add-a-return-type-to-the-kernel){.reference
                .internal}
            -   [Step 2: Replace [`sample`{.docutils .literal
                .notranslate}]{.pre} with [`run`{.docutils .literal
                .notranslate}]{.pre}](../../examples/sample_vs_run.html#step-2-replace-sample-with-run){.reference
                .internal}
            -   [Step 3: Update result
                processing](../../examples/sample_vs_run.html#step-3-update-result-processing){.reference
                .internal}
        -   [Migration
            Examples](../../examples/sample_vs_run.html#migration-examples){.reference
            .internal}
            -   [Example 1: Simple conditional
                logic](../../examples/sample_vs_run.html#example-1-simple-conditional-logic){.reference
                .internal}
            -   [Example 2: Returning multiple measurement
                results](../../examples/sample_vs_run.html#example-2-returning-multiple-measurement-results){.reference
                .internal}
            -   [Example 3: Quantum
                teleportation](../../examples/sample_vs_run.html#example-3-quantum-teleportation){.reference
                .internal}
        -   [Additional
            Notes](../../examples/sample_vs_run.html#additional-notes){.reference
            .internal}
    -   [Dynamics
        Examples](../../examples/dynamics_examples.html){.reference
        .internal}
        -   [Python Examples (Jupyter
            Notebooks)](../../examples/dynamics_examples.html#python-examples-jupyter-notebooks){.reference
            .internal}
            -   [Introduction to CUDA-Q Dynamics (Jaynes-Cummings
                Model)](../../../examples/python/dynamics/dynamics_intro_1.html){.reference
                .internal}
            -   [Introduction to CUDA-Q Dynamics (Time Dependent
                Hamiltonians)](../../../examples/python/dynamics/dynamics_intro_2.html){.reference
                .internal}
            -   [Superconducting
                Qubits](../../../examples/python/dynamics/superconducting.html){.reference
                .internal}
            -   [Spin
                Qubits](../../../examples/python/dynamics/spinqubits.html){.reference
                .internal}
            -   [Trapped Ion
                Qubits](../../../examples/python/dynamics/iontrap.html){.reference
                .internal}
            -   [Control](../../../examples/python/dynamics/control.html){.reference
                .internal}
        -   [C++
            Examples](../../examples/dynamics_examples.html#c-examples){.reference
            .internal}
            -   [Introduction: Single Qubit
                Dynamics](../../examples/dynamics_examples.html#introduction-single-qubit-dynamics){.reference
                .internal}
            -   [Introduction: Cavity QED (Jaynes-Cummings
                Model)](../../examples/dynamics_examples.html#introduction-cavity-qed-jaynes-cummings-model){.reference
                .internal}
            -   [Superconducting Qubits: Cross-Resonance
                Gate](../../examples/dynamics_examples.html#superconducting-qubits-cross-resonance-gate){.reference
                .internal}
            -   [Spin Qubits: Heisenberg Spin
                Chain](../../examples/dynamics_examples.html#spin-qubits-heisenberg-spin-chain){.reference
                .internal}
            -   [Control: Driven
                Qubit](../../examples/dynamics_examples.html#control-driven-qubit){.reference
                .internal}
            -   [State
                Batching](../../examples/dynamics_examples.html#state-batching){.reference
                .internal}
            -   [Numerical
                Integrators](../../examples/dynamics_examples.html#numerical-integrators){.reference
                .internal}
-   [Applications](../../applications.html){.reference .internal}
    -   [Multi-reference Quantum Krylov Algorithm - [\\(H_2\\)]{.math
        .notranslate .nohighlight}
        Molecule](../../../applications/python/krylov.html){.reference
        .internal}
        -   [Setup](../../../applications/python/krylov.html#Setup){.reference
            .internal}
        -   [Computing the matrix
            elements](../../../applications/python/krylov.html#Computing-the-matrix-elements){.reference
            .internal}
        -   [Determining the ground state energy of the
            subspace](../../../applications/python/krylov.html#Determining-the-ground-state-energy-of-the-subspace){.reference
            .internal}
    -   [Quantum-Selected Configuration Interaction
        (QSCI)](../../../applications/python/qsci.html){.reference
        .internal}
        -   [0. Problem
            definition](../../../applications/python/qsci.html#0.-Problem-definition){.reference
            .internal}
        -   [1. Prepare an Approximate Quantum
            State](../../../applications/python/qsci.html#1.-Prepare-an-Approximate-Quantum-State){.reference
            .internal}
        -   [2 Quantum Sampling to Select
            Configuration](../../../applications/python/qsci.html#2-Quantum-Sampling-to-Select-Configuration){.reference
            .internal}
        -   [3. Classical Diagonalization on the Selected
            Subspace](../../../applications/python/qsci.html#3.-Classical-Diagonalization-on-the-Selected-Subspace){.reference
            .internal}
        -   [5. Compare
            results](../../../applications/python/qsci.html#5.-Compare-results){.reference
            .internal}
        -   [Reference](../../../applications/python/qsci.html#Reference){.reference
            .internal}
    -   [Using the Hadamard Test to Determine Quantum Krylov Subspace
        Decomposition Matrix
        Elements](../../../applications/python/hadamard_test.html){.reference
        .internal}
        -   [Numerical result as a
            reference:](../../../applications/python/hadamard_test.html#Numerical-result-as-a-reference:){.reference
            .internal}
        -   [Using [`Sample`{.docutils .literal .notranslate}]{.pre} to
            perform the Hadamard
            test](../../../applications/python/hadamard_test.html#Using-Sample-to-perform-the-Hadamard-test){.reference
            .internal}
        -   [Multi-GPU evaluation of QKSD matrix elements using the
            Hadamard
            Test](../../../applications/python/hadamard_test.html#Multi-GPU-evaluation-of-QKSD-matrix-elements-using-the-Hadamard-Test){.reference
            .internal}
            -   [Classically Diagonalize the Subspace
                Matrix](../../../applications/python/hadamard_test.html#Classically-Diagonalize-the-Subspace-Matrix){.reference
                .internal}
    -   [Spin-Hamiltonian Simulation Using
        CUDA-Q](../../../applications/python/hamiltonian_simulation.html){.reference
        .internal}
        -   [Introduction](../../../applications/python/hamiltonian_simulation.html#Introduction){.reference
            .internal}
            -   [Heisenberg
                Hamiltonian](../../../applications/python/hamiltonian_simulation.html#Heisenberg-Hamiltonian){.reference
                .internal}
            -   [Transverse Field Ising Model
                (TFIM)](../../../applications/python/hamiltonian_simulation.html#Transverse-Field-Ising-Model-(TFIM)){.reference
                .internal}
            -   [Time Evolution and Trotter
                Decomposition](../../../applications/python/hamiltonian_simulation.html#Time-Evolution-and-Trotter-Decomposition){.reference
                .internal}
        -   [Key
            steps](../../../applications/python/hamiltonian_simulation.html#Key-steps){.reference
            .internal}
            -   [1. Prepare initial
                state](../../../applications/python/hamiltonian_simulation.html#1.-Prepare-initial-state){.reference
                .internal}
            -   [2. Hamiltonian
                Trotterization](../../../applications/python/hamiltonian_simulation.html#2.-Hamiltonian-Trotterization){.reference
                .internal}
            -   [3. [`Compute`{.docutils .literal
                .notranslate}]{.pre}` `{.docutils .literal
                .notranslate}[`overlap`{.docutils .literal
                .notranslate}]{.pre}](../../../applications/python/hamiltonian_simulation.html#3.-Compute-overlap){.reference
                .internal}
            -   [4. Construct Heisenberg
                Hamiltonian](../../../applications/python/hamiltonian_simulation.html#4.-Construct-Heisenberg-Hamiltonian){.reference
                .internal}
            -   [5. Construct TFIM
                Hamiltonian](../../../applications/python/hamiltonian_simulation.html#5.-Construct-TFIM-Hamiltonian){.reference
                .internal}
            -   [6. Extract coefficients and Pauli
                words](../../../applications/python/hamiltonian_simulation.html#6.-Extract-coefficients-and-Pauli-words){.reference
                .internal}
        -   [Main
            code](../../../applications/python/hamiltonian_simulation.html#Main-code){.reference
            .internal}
        -   [Visualization of probablity over
            time](../../../applications/python/hamiltonian_simulation.html#Visualization-of-probablity-over-time){.reference
            .internal}
        -   [Expectation value over
            time:](../../../applications/python/hamiltonian_simulation.html#Expectation-value-over-time:){.reference
            .internal}
        -   [Visualization of expectation over
            time](../../../applications/python/hamiltonian_simulation.html#Visualization-of-expectation-over-time){.reference
            .internal}
        -   [Additional
            information](../../../applications/python/hamiltonian_simulation.html#Additional-information){.reference
            .internal}
        -   [Relevant
            references](../../../applications/python/hamiltonian_simulation.html#Relevant-references){.reference
            .internal}
    -   [Quantum
        Volume](../../../applications/python/quantum_volume.html){.reference
        .internal}
    -   [Readout Error
        Mitigation](../../../applications/python/readout_error_mitigation.html){.reference
        .internal}
        -   [Inverse confusion matrix from single-qubit noise
            model](../../../applications/python/readout_error_mitigation.html#Inverse-confusion-matrix-from-single-qubit-noise-model){.reference
            .internal}
        -   [Inverse confusion matrix from k local confusion
            matrices](../../../applications/python/readout_error_mitigation.html#Inverse-confusion-matrix-from-k-local-confusion-matrices){.reference
            .internal}
        -   [Inverse of full confusion
            matrix](../../../applications/python/readout_error_mitigation.html#Inverse-of-full-confusion-matrix){.reference
            .internal}
    -   [Quantum Enhanced Auxiliary Field Quantum Monte
        Carlo](../../../applications/python/afqmc.html){.reference
        .internal}
        -   [Hamiltonian preparation for
            VQE](../../../applications/python/afqmc.html#Hamiltonian-preparation-for-VQE){.reference
            .internal}
        -   [Run VQE with
            CUDA-Q](../../../applications/python/afqmc.html#Run-VQE-with-CUDA-Q){.reference
            .internal}
        -   [Auxiliary Field Quantum Monte Carlo
            (AFQMC)](../../../applications/python/afqmc.html#Auxiliary-Field-Quantum-Monte-Carlo-(AFQMC)){.reference
            .internal}
        -   [Preparation of the molecular
            Hamiltonian](../../../applications/python/afqmc.html#Preparation-of-the-molecular-Hamiltonian){.reference
            .internal}
        -   [Preparation of the trial wave
            function](../../../applications/python/afqmc.html#Preparation-of-the-trial-wave-function){.reference
            .internal}
        -   [Setup of the AFQMC
            parameters](../../../applications/python/afqmc.html#Setup-of-the-AFQMC-parameters){.reference
            .internal}
    -   [Factoring Integers With Shor's
        Algorithm](../../../applications/python/shors.html){.reference
        .internal}
        -   [Shor's
            algorithm](../../../applications/python/shors.html#Shor's-algorithm){.reference
            .internal}
            -   [Solving the order-finding problem
                classically](../../../applications/python/shors.html#Solving-the-order-finding-problem-classically){.reference
                .internal}
            -   [Solving the order-finding problem with a quantum
                algorithm](../../../applications/python/shors.html#Solving-the-order-finding-problem-with-a-quantum-algorithm){.reference
                .internal}
            -   [Determining the order from the measurement results of
                the phase
                kernel](../../../applications/python/shors.html#Determining-the-order-from-the-measurement-results-of-the-phase-kernel){.reference
                .internal}
            -   [Postscript](../../../applications/python/shors.html#Postscript){.reference
                .internal}
    -   [Generating the electronic
        Hamiltonian](../../../applications/python/generate_fermionic_ham.html){.reference
        .internal}
        -   [Second Quantized
            formulation.](../../../applications/python/generate_fermionic_ham.html#Second-Quantized-formulation.){.reference
            .internal}
            -   [Computational
                Implementation](../../../applications/python/generate_fermionic_ham.html#Computational-Implementation){.reference
                .internal}
            -   [(a) Generate the molecular Hamiltonian using Restricted
                Hartree Fock molecular
                orbitals](../../../applications/python/generate_fermionic_ham.html#(a)-Generate-the-molecular-Hamiltonian-using-Restricted-Hartree-Fock-molecular-orbitals){.reference
                .internal}
            -   [(b) Generate the molecular Hamiltonian using
                Unrestricted Hartree Fock molecular
                orbitals](../../../applications/python/generate_fermionic_ham.html#(b)-Generate-the-molecular-Hamiltonian-using-Unrestricted-Hartree-Fock-molecular-orbitals){.reference
                .internal}
            -   [(a) Generate the active space hamiltonian using RHF
                molecular
                orbitals.](../../../applications/python/generate_fermionic_ham.html#(a)-Generate-the-active-space-hamiltonian-using-RHF-molecular-orbitals.){.reference
                .internal}
            -   [(b) Generate the active space Hamiltonian using the
                natural orbitals computed from MP2
                simulation](../../../applications/python/generate_fermionic_ham.html#(b)-Generate-the-active-space-Hamiltonian-using-the-natural-orbitals-computed-from-MP2-simulation){.reference
                .internal}
            -   [(c) Generate the active space Hamiltonian computed from
                the CASSCF molecular
                orbitals](../../../applications/python/generate_fermionic_ham.html#(c)-Generate-the-active-space-Hamiltonian-computed-from-the-CASSCF-molecular-orbitals){.reference
                .internal}
            -   [(d) Generate the electronic Hamiltonian using
                ROHF](../../../applications/python/generate_fermionic_ham.html#(d)-Generate-the-electronic-Hamiltonian-using-ROHF){.reference
                .internal}
            -   [(e) Generate electronic Hamiltonian using
                UHF](../../../applications/python/generate_fermionic_ham.html#(e)-Generate-electronic-Hamiltonian-using-UHF){.reference
                .internal}
    -   [The UCCSD Wavefunction
        ansatz](../../../applications/python/uccsd_wf_ansatz.html){.reference
        .internal}
        -   [What is
            UCCSD?](../../../applications/python/uccsd_wf_ansatz.html#What-is-UCCSD?){.reference
            .internal}
        -   [Implementation in Quantum
            Computing](../../../applications/python/uccsd_wf_ansatz.html#Implementation-in-Quantum-Computing){.reference
            .internal}
        -   [Run
            VQE](../../../applications/python/uccsd_wf_ansatz.html#Run-VQE){.reference
            .internal}
        -   [Challenges and
            consideration](../../../applications/python/uccsd_wf_ansatz.html#Challenges-and-consideration){.reference
            .internal}
    -   [Approximate State Preparation using MPS Sequential
        Encoding](../../../applications/python/mps_encoding.html){.reference
        .internal}
        -   [Ran's
            approach](../../../applications/python/mps_encoding.html#Ran's-approach){.reference
            .internal}
    -   [Sample-Based Krylov Quantum Diagonalization
        (SKQD)](../../../applications/python/skqd.html){.reference
        .internal}
        -   [Why
            SKQD?](../../../applications/python/skqd.html#Why-SKQD?){.reference
            .internal}
        -   [Understanding Krylov
            Subspaces](../../../applications/python/skqd.html#Understanding-Krylov-Subspaces){.reference
            .internal}
            -   [What is a Krylov
                Subspace?](../../../applications/python/skqd.html#What-is-a-Krylov-Subspace?){.reference
                .internal}
            -   [The SKQD
                Algorithm](../../../applications/python/skqd.html#The-SKQD-Algorithm){.reference
                .internal}
        -   [Problem Setup: 22-Qubit Heisenberg
            Model](../../../applications/python/skqd.html#Problem-Setup:-22-Qubit-Heisenberg-Model){.reference
            .internal}
        -   [Krylov State Generation via Repeated
            Evolution](../../../applications/python/skqd.html#Krylov-State-Generation-via-Repeated-Evolution){.reference
            .internal}
        -   [Quantum Measurements and
            Sampling](../../../applications/python/skqd.html#Quantum-Measurements-and-Sampling){.reference
            .internal}
            -   [The Sampling
                Process](../../../applications/python/skqd.html#The-Sampling-Process){.reference
                .internal}
        -   [Classical Post-Processing and
            Diagonalization](../../../applications/python/skqd.html#Classical-Post-Processing-and-Diagonalization){.reference
            .internal}
            -   [Matrix Construction
                Details](../../../applications/python/skqd.html#Matrix-Construction-Details){.reference
                .internal}
            -   [Approach 1: GPU-Vectorized CSR Sparse
                Matrix](../../../applications/python/skqd.html#Approach-1:-GPU-Vectorized-CSR-Sparse-Matrix){.reference
                .internal}
            -   [Approach 2: Matrix-Free Lanczos via
                [`distributed_eigsh`{.docutils .literal
                .notranslate}]{.pre}](../../../applications/python/skqd.html#Approach-2:-Matrix-Free-Lanczos-via-distributed_eigsh){.reference
                .internal}
        -   [Results Analysis and
            Convergence](../../../applications/python/skqd.html#Results-Analysis-and-Convergence){.reference
            .internal}
            -   [What to
                Expect:](../../../applications/python/skqd.html#What-to-Expect:){.reference
                .internal}
        -   [Postprocessing Acceleration: CSR matrix approach, single
            GPU vs
            CPU](../../../applications/python/skqd.html#Postprocessing-Acceleration:-CSR-matrix-approach,-single-GPU-vs-CPU){.reference
            .internal}
        -   [Postprocessing Scale-Up and Scale-Out: Linear Operator
            Approach, Multi-GPU
            Multi-Node](../../../applications/python/skqd.html#Postprocessing-Scale-Up-and-Scale-Out:-Linear-Operator-Approach,-Multi-GPU-Multi-Node){.reference
            .internal}
            -   [Saving Hamiltonian
                Data](../../../applications/python/skqd.html#Saving-Hamiltonian-Data){.reference
                .internal}
            -   [Running the Distributed
                Solver](../../../applications/python/skqd.html#Running-the-Distributed-Solver){.reference
                .internal}
        -   [Summary](../../../applications/python/skqd.html#Summary){.reference
            .internal}
    -   [Entanglement Accelerates Quantum
        Simulation](../../../applications/python/entanglement_acc_hamiltonian_simulation.html){.reference
        .internal}
        -   [2. Model
            Definition](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#2.-Model-Definition){.reference
            .internal}
            -   [2.1 Initial product
                state](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#2.1-Initial-product-state){.reference
                .internal}
            -   [2.2 QIMF
                Hamiltonian](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#2.2-QIMF-Hamiltonian){.reference
                .internal}
            -   [2.3 First-Order Trotter Formula
                (PF1)](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#2.3-First-Order-Trotter-Formula-(PF1)){.reference
                .internal}
            -   [2.4 PF1 step for the QIMF
                partition](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#2.4-PF1-step-for-the-QIMF-partition){.reference
                .internal}
            -   [2.5 Hamiltonian
                helpers](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#2.5-Hamiltonian-helpers){.reference
                .internal}
        -   [3. Entanglement
            metrics](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#3.-Entanglement-metrics){.reference
            .internal}
        -   [4. Simulation
            workflow](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#4.-Simulation-workflow){.reference
            .internal}
            -   [4.1 Single-step Trotter
                error](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#4.1-Single-step-Trotter-error){.reference
                .internal}
            -   [4.2 Dual trajectory
                update](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#4.2-Dual-trajectory-update){.reference
                .internal}
        -   [5. Reproducing the paper's Figure
            1a](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#5.-Reproducing-the-paper’s-Figure-1a){.reference
            .internal}
            -   [5.1 Visualising the joint
                behaviour](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#5.1-Visualising-the-joint-behaviour){.reference
                .internal}
            -   [5.2 Interpreting the
                result](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#5.2-Interpreting-the-result){.reference
                .internal}
        -   [6. References and further
            reading](../../../applications/python/entanglement_acc_hamiltonian_simulation.html#6.-References-and-further-reading){.reference
            .internal}
    -   [Pre-Trajectory Sampling with Batch Execution
        (PTSBE)](../../../applications/python/ptsbe.html){.reference
        .internal}
        -   [Set up the
            environment](../../../applications/python/ptsbe.html#Set-up-the-environment){.reference
            .internal}
        -   [Define the circuit and noise
            model](../../../applications/python/ptsbe.html#Define-the-circuit-and-noise-model){.reference
            .internal}
            -   [Inline noise with [`apply_noise`{.docutils .literal
                .notranslate}]{.pre}](../../../applications/python/ptsbe.html#Inline-noise-with-apply_noise){.reference
                .internal}
        -   [Run PTSBE
            sampling](../../../applications/python/ptsbe.html#Run-PTSBE-sampling){.reference
            .internal}
            -   [Larger circuit for execution
                data](../../../applications/python/ptsbe.html#Larger-circuit-for-execution-data){.reference
                .internal}
        -   [Inspecting trajectories with execution
            data](../../../applications/python/ptsbe.html#Inspecting-trajectories-with-execution-data){.reference
            .internal}
        -   [Performance of PTSBE vs standard noisy
            sampling](../../../applications/python/ptsbe.html#Performance-of-PTSBE-vs-standard-noisy-sampling){.reference
            .internal}
-   [Backends](../backends.html){.reference .internal}
    -   [Circuit Simulation](../simulators.html){.reference .internal}
        -   [State Vector Simulators](#){.current .reference .internal}
            -   [CPU](#cpu){.reference .internal}
            -   [Single-GPU](#single-gpu){.reference .internal}
            -   [Multi-GPU multi-node](#multi-gpu-multi-node){.reference
                .internal}
        -   [Tensor Network Simulators](tnsims.html){.reference
            .internal}
            -   [Multi-GPU
                multi-node](tnsims.html#multi-gpu-multi-node){.reference
                .internal}
            -   [Matrix product
                state](tnsims.html#matrix-product-state){.reference
                .internal}
            -   [Fermioniq](tnsims.html#fermioniq){.reference .internal}
        -   [Multi-QPU Simulators](mqpusims.html){.reference .internal}
            -   [Simulate Multiple QPUs in
                Parallel](mqpusims.html#simulate-multiple-qpus-in-parallel){.reference
                .internal}
            -   [Multi-QPU with Multi-Node Multi-GPU
                Backends](mqpusims.html#multi-qpu-with-multi-node-multi-gpu-backends){.reference
                .internal}
        -   [Noisy Simulators](noisy.html){.reference .internal}
            -   [Trajectory Noisy
                Simulation](noisy.html#trajectory-noisy-simulation){.reference
                .internal}
            -   [Density Matrix](noisy.html#density-matrix){.reference
                .internal}
            -   [Stim](noisy.html#stim){.reference .internal}
            -   [[`cuStabilizer`{.docutils .literal
                .notranslate}]{.pre}](noisy.html#custabilizer){.reference
                .internal}
        -   [Photonics Simulators](photonics.html){.reference .internal}
            -   [orca-photonics](photonics.html#orca-photonics){.reference
                .internal}
    -   [Quantum Hardware (QPUs)](../hardware.html){.reference
        .internal}
        -   [Ion Trap QPUs](../hardware/iontrap.html){.reference
            .internal}
            -   [IonQ](../hardware/iontrap.html#ionq){.reference
                .internal}
            -   [Quantinuum](../hardware/iontrap.html#quantinuum){.reference
                .internal}
        -   [Superconducting
            QPUs](../hardware/superconducting.html){.reference
            .internal}
            -   [Anyon Technologies/Anyon
                Computing](../hardware/superconducting.html#anyon-technologies-anyon-computing){.reference
                .internal}
            -   [IQM](../hardware/superconducting.html#iqm){.reference
                .internal}
            -   [OQC](../hardware/superconducting.html#oqc){.reference
                .internal}
            -   [TII](../hardware/superconducting.html#tii){.reference
                .internal}
        -   [Neutral Atom QPUs](../hardware/neutralatom.html){.reference
            .internal}
            -   [Infleqtion](../hardware/neutralatom.html#infleqtion){.reference
                .internal}
            -   [Pasqal](../hardware/neutralatom.html#pasqal){.reference
                .internal}
            -   [QuEra
                Computing](../hardware/neutralatom.html#quera-computing){.reference
                .internal}
        -   [Photonic QPUs](../hardware/photonic.html){.reference
            .internal}
            -   [ORCA
                Computing](../hardware/photonic.html#orca-computing){.reference
                .internal}
        -   [Quantum Control
            Systems](../hardware/qcontrol.html){.reference .internal}
            -   [Quantum
                Machines](../hardware/qcontrol.html#quantum-machines){.reference
                .internal}
    -   [Dynamics Simulation](../dynamics_backends.html){.reference
        .internal}
    -   [Cloud](../cloud.html){.reference .internal}
        -   [Amazon Braket (braket)](../cloud/braket.html){.reference
            .internal}
            -   [Setting
                Credentials](../cloud/braket.html#setting-credentials){.reference
                .internal}
            -   [Submitting](../cloud/braket.html#submitting){.reference
                .internal}
        -   [Scaleway QaaS
            (scaleway)](../cloud/scaleway.html){.reference .internal}
            -   [Setting
                Credentials](../cloud/scaleway.html#setting-credentials){.reference
                .internal}
            -   [Submitting](../cloud/scaleway.html#submitting){.reference
                .internal}
            -   [Manage your QPU
                session](../cloud/scaleway.html#manage-your-qpu-session){.reference
                .internal}
        -   [qBraid](../cloud/qbraid.html){.reference .internal}
            -   [Setting
                Credentials](../cloud/qbraid.html#setting-credentials){.reference
                .internal}
            -   [Submitting](../cloud/qbraid.html#submitting){.reference
                .internal}
-   [Dynamics](../../dynamics.html){.reference .internal}
    -   [Quick Start](../../dynamics.html#quick-start){.reference
        .internal}
    -   [Operator](../../dynamics.html#operator){.reference .internal}
    -   [Time-Dependent
        Dynamics](../../dynamics.html#time-dependent-dynamics){.reference
        .internal}
    -   [Super-operator
        Representation](../../dynamics.html#super-operator-representation){.reference
        .internal}
    -   [Numerical
        Integrators](../../dynamics.html#numerical-integrators){.reference
        .internal}
    -   [Batch
        simulation](../../dynamics.html#batch-simulation){.reference
        .internal}
    -   [Multi-GPU Multi-Node
        Execution](../../dynamics.html#multi-gpu-multi-node-execution){.reference
        .internal}
    -   [Examples](../../dynamics.html#examples){.reference .internal}
-   [Realtime](../../realtime.html){.reference .internal}
    -   [Installation](../../realtime/installation.html){.reference
        .internal}
        -   [Prerequisites](../../realtime/installation.html#prerequisites){.reference
            .internal}
        -   [HSB FPGA IP core and RFSoC
            bit-file](../../realtime/installation.html#hsb-fpga-ip-core-and-rfsoc-bit-file){.reference
            .internal}
        -   [Setup](../../realtime/installation.html#setup){.reference
            .internal}
        -   [Latency
            Measurement](../../realtime/installation.html#latency-measurement){.reference
            .internal}
    -   [Host API](../../realtime/host.html){.reference .internal}
        -   [What is the
            GpuRoceTransceiver?](../../realtime/host.html#what-is-the-gpurocetransceiver){.reference
            .internal}
        -   [Transport
            Mechanisms](../../realtime/host.html#transport-mechanisms){.reference
            .internal}
            -   [Supported Transport
                Options](../../realtime/host.html#supported-transport-options){.reference
                .internal}
        -   [The 3-Kernel Architecture (GpuRoceTransceiver Example)
            {#three-kernel-architecture}](../../realtime/host.html#the-3-kernel-architecture-gpurocetransceiver-example-three-kernel-architecture){.reference
            .internal}
            -   [Data Flow
                Summary](../../realtime/host.html#data-flow-summary){.reference
                .internal}
            -   [Why 3
                Kernels?](../../realtime/host.html#why-3-kernels){.reference
                .internal}
        -   [Unified Dispatch
            Mode](../../realtime/host.html#unified-dispatch-mode){.reference
            .internal}
            -   [Architecture](../../realtime/host.html#architecture){.reference
                .internal}
            -   [Transport-Agnostic
                Design](../../realtime/host.html#transport-agnostic-design){.reference
                .internal}
            -   [When to Use Which
                Mode](../../realtime/host.html#when-to-use-which-mode){.reference
                .internal}
            -   [Host API
                Extensions](../../realtime/host.html#host-api-extensions){.reference
                .internal}
            -   [Wiring Example (Unified Mode with
                GpuRoceTransceiver)](../../realtime/host.html#wiring-example-unified-mode-with-gpurocetransceiver){.reference
                .internal}
        -   [What This API Does (In One
            Paragraph)](../../realtime/host.html#what-this-api-does-in-one-paragraph){.reference
            .internal}
        -   [Scope](../../realtime/host.html#scope){.reference
            .internal}
        -   [Terms and
            Components](../../realtime/host.html#terms-and-components){.reference
            .internal}
        -   [Schema Data
            Structures](../../realtime/host.html#schema-data-structures){.reference
            .internal}
            -   [Type
                Descriptors](../../realtime/host.html#type-descriptors){.reference
                .internal}
            -   [Handler
                Schema](../../realtime/host.html#handler-schema){.reference
                .internal}
        -   [RPC Messaging
            Protocol](../../realtime/host.html#rpc-messaging-protocol){.reference
            .internal}
        -   [Host API
            Overview](../../realtime/host.html#host-api-overview){.reference
            .internal}
        -   [Manager and Dispatcher
            Topology](../../realtime/host.html#manager-and-dispatcher-topology){.reference
            .internal}
        -   [Host API
            Functions](../../realtime/host.html#host-api-functions){.reference
            .internal}
            -   [Occupancy Query and Eager Module
                Loading](../../realtime/host.html#occupancy-query-and-eager-module-loading){.reference
                .internal}
            -   [Graph-Based Dispatch
                Functions](../../realtime/host.html#graph-based-dispatch-functions){.reference
                .internal}
            -   [Kernel Launch Helper
                Functions](../../realtime/host.html#kernel-launch-helper-functions){.reference
                .internal}
        -   [Memory Layout and Ring Buffer
            Wiring](../../realtime/host.html#memory-layout-and-ring-buffer-wiring){.reference
            .internal}
        -   [Step-by-Step: Wiring the Host API
            (Minimal)](../../realtime/host.html#step-by-step-wiring-the-host-api-minimal){.reference
            .internal}
        -   [Device Handler and Function
            ID](../../realtime/host.html#device-handler-and-function-id){.reference
            .internal}
            -   [Multi-Argument Handler
                Example](../../realtime/host.html#multi-argument-handler-example){.reference
                .internal}
        -   [CUDA Graph Dispatch
            Mode](../../realtime/host.html#cuda-graph-dispatch-mode){.reference
            .internal}
            -   [Requirements](../../realtime/host.html#requirements){.reference
                .internal}
            -   [Graph-Based Dispatch
                API](../../realtime/host.html#graph-based-dispatch-api){.reference
                .internal}
            -   [Graph Handler Setup
                Example](../../realtime/host.html#graph-handler-setup-example){.reference
                .internal}
            -   [Graph Capture and
                Instantiation](../../realtime/host.html#graph-capture-and-instantiation){.reference
                .internal}
            -   [When to Use Graph
                Dispatch](../../realtime/host.html#when-to-use-graph-dispatch){.reference
                .internal}
            -   [Graph vs Device Call
                Dispatch](../../realtime/host.html#graph-vs-device-call-dispatch){.reference
                .internal}
        -   [Building and Sending an RPC
            Message](../../realtime/host.html#building-and-sending-an-rpc-message){.reference
            .internal}
        -   [Reading the
            Response](../../realtime/host.html#reading-the-response){.reference
            .internal}
        -   [Schema-Driven Argument
            Parsing](../../realtime/host.html#schema-driven-argument-parsing){.reference
            .internal}
        -   [GpuRoceTransceiver 3-Kernel Workflow
            (Primary)](../../realtime/host.html#gpurocetransceiver-3-kernel-workflow-primary){.reference
            .internal}
        -   [NIC-Free Testing (No GpuRoceTransceiver / No
            ConnectX-7)](../../realtime/host.html#nic-free-testing-no-gpurocetransceiver-no-connectx-7){.reference
            .internal}
        -   [Troubleshooting](../../realtime/host.html#troubleshooting){.reference
            .internal}
    -   [Messaging Protocol](../../realtime/protocol.html){.reference
        .internal}
        -   [Scope](../../realtime/protocol.html#scope){.reference
            .internal}
        -   [RPC Header /
            Response](../../realtime/protocol.html#rpc-header-response){.reference
            .internal}
        -   [Request ID
            Semantics](../../realtime/protocol.html#request-id-semantics){.reference
            .internal}
        -   [[`PTP`{.docutils .literal .notranslate}]{.pre} Timestamp
            Semantics](../../realtime/protocol.html#ptp-timestamp-semantics){.reference
            .internal}
        -   [Function ID
            Semantics](../../realtime/protocol.html#function-id-semantics){.reference
            .internal}
        -   [Schema and Payload
            Interpretation](../../realtime/protocol.html#schema-and-payload-interpretation){.reference
            .internal}
            -   [Type
                System](../../realtime/protocol.html#type-system){.reference
                .internal}
        -   [Payload
            Encoding](../../realtime/protocol.html#payload-encoding){.reference
            .internal}
            -   [Single-Argument
                Payloads](../../realtime/protocol.html#single-argument-payloads){.reference
                .internal}
            -   [Multi-Argument
                Payloads](../../realtime/protocol.html#multi-argument-payloads){.reference
                .internal}
            -   [Size
                Constraints](../../realtime/protocol.html#size-constraints){.reference
                .internal}
            -   [Encoding
                Examples](../../realtime/protocol.html#encoding-examples){.reference
                .internal}
            -   [Bit-Packed Data
                Encoding](../../realtime/protocol.html#bit-packed-data-encoding){.reference
                .internal}
            -   [Multi-Bit Measurement
                Encoding](../../realtime/protocol.html#multi-bit-measurement-encoding){.reference
                .internal}
        -   [Response
            Encoding](../../realtime/protocol.html#response-encoding){.reference
            .internal}
            -   [Single-Result
                Response](../../realtime/protocol.html#single-result-response){.reference
                .internal}
            -   [Multi-Result
                Response](../../realtime/protocol.html#multi-result-response){.reference
                .internal}
            -   [Status
                Codes](../../realtime/protocol.html#status-codes){.reference
                .internal}
        -   [QEC-Specific Usage
            Example](../../realtime/protocol.html#qec-specific-usage-example){.reference
            .internal}
            -   [QEC
                Terminology](../../realtime/protocol.html#qec-terminology){.reference
                .internal}
            -   [QEC Decoder
                Handler](../../realtime/protocol.html#qec-decoder-handler){.reference
                .internal}
            -   [Decoding
                Rounds](../../realtime/protocol.html#decoding-rounds){.reference
                .internal}
    -   [CPU RoCE
        Transport](../../realtime/cpu_transport.html){.reference
        .internal}
        -   [C ABI](../../realtime/cpu_transport.html#c-abi){.reference
            .internal}
        -   [Two-phase bring-up ([`setup`{.docutils .literal
            .notranslate}]{.pre} / [`connect`{.docutils .literal
            .notranslate}]{.pre})](../../realtime/cpu_transport.html#two-phase-bring-up-setup-connect){.reference
            .internal}
        -   [TX
            modes](../../realtime/cpu_transport.html#tx-modes){.reference
            .internal}
        -   [Testing](../../realtime/cpu_transport.html#testing){.reference
            .internal}
    -   [Device Call
        Channels](../../realtime/device_call.html){.reference .internal}
        -   [The [`device_call`{.docutils .literal .notranslate}]{.pre}
            model](../../realtime/device_call.html#the-device-call-model){.reference
            .internal}
        -   [Selecting a
            channel](../../realtime/device_call.html#selecting-a-channel){.reference
            .internal}
        -   [Extending an in-process
            service](../../realtime/device_call.html#extending-an-in-process-service){.reference
            .internal}
        -   [The [`cpu_roce`{.docutils .literal .notranslate}]{.pre}
            channel](../../realtime/device_call.html#the-cpu-roce-channel){.reference
            .internal}
            -   [Wire pattern
                (FPGA-compatible)](../../realtime/device_call.html#wire-pattern-fpga-compatible){.reference
                .internal}
            -   [Connection
                setup](../../realtime/device_call.html#connection-setup){.reference
                .internal}
            -   [Running
                it](../../realtime/device_call.html#running-it){.reference
                .internal}
            -   [Test
                harness](../../realtime/device_call.html#test-harness){.reference
                .internal}
-   [CUDA-Q QEC](../../cudaq-qec/cudaq-qec.html){.reference .internal}
-   [CUDA-Q
    Algorithms](../../cudaq-algorithms/cudaq-algorithms.html){.reference
    .internal}
-   [Installation](../../install/install.html){.reference .internal}
    -   [Local
        Installation](../../install/local_installation.html){.reference
        .internal}
        -   [Introduction](../../install/local_installation.html#introduction){.reference
            .internal}
            -   [Docker](../../install/local_installation.html#docker){.reference
                .internal}
            -   [Known Blackwell
                Issues](../../install/local_installation.html#known-blackwell-issues){.reference
                .internal}
            -   [Singularity](../../install/local_installation.html#singularity){.reference
                .internal}
            -   [Python
                wheels](../../install/local_installation.html#python-wheels){.reference
                .internal}
            -   [Pre-built
                binaries](../../install/local_installation.html#pre-built-binaries){.reference
                .internal}
        -   [Development with VS
            Code](../../install/local_installation.html#development-with-vs-code){.reference
            .internal}
            -   [Using a Docker
                container](../../install/local_installation.html#using-a-docker-container){.reference
                .internal}
            -   [Using a Singularity
                container](../../install/local_installation.html#using-a-singularity-container){.reference
                .internal}
        -   [Connecting to a Remote
            Host](../../install/local_installation.html#connecting-to-a-remote-host){.reference
            .internal}
            -   [Developing with Remote
                Tunnels](../../install/local_installation.html#developing-with-remote-tunnels){.reference
                .internal}
            -   [Remote Access via
                SSH](../../install/local_installation.html#remote-access-via-ssh){.reference
                .internal}
        -   [DGX
            Cloud](../../install/local_installation.html#dgx-cloud){.reference
            .internal}
            -   [Get
                Started](../../install/local_installation.html#get-started){.reference
                .internal}
            -   [Use
                JupyterLab](../../install/local_installation.html#use-jupyterlab){.reference
                .internal}
            -   [Use VS
                Code](../../install/local_installation.html#use-vs-code){.reference
                .internal}
        -   [Additional CUDA
            Tools](../../install/local_installation.html#additional-cuda-tools){.reference
            .internal}
            -   [Installation via
                PyPI](../../install/local_installation.html#installation-via-pypi){.reference
                .internal}
            -   [Installation In Container
                Images](../../install/local_installation.html#installation-in-container-images){.reference
                .internal}
            -   [Installing Pre-built
                Binaries](../../install/local_installation.html#installing-pre-built-binaries){.reference
                .internal}
        -   [Distributed Computing with
            MPI](../../install/local_installation.html#distributed-computing-with-mpi){.reference
            .internal}
        -   [Updating
            CUDA-Q](../../install/local_installation.html#updating-cuda-q){.reference
            .internal}
        -   [Dependencies and
            Compatibility](../../install/local_installation.html#dependencies-and-compatibility){.reference
            .internal}
            -   [Dynamic linking to GMP and
                MPFR](../../install/local_installation.html#dynamic-linking-to-gmp-and-mpfr){.reference
                .internal}
        -   [Next
            Steps](../../install/local_installation.html#next-steps){.reference
            .internal}
    -   [Data Center
        Installation](../../install/data_center_install.html){.reference
        .internal}
        -   [Prerequisites](../../install/data_center_install.html#prerequisites){.reference
            .internal}
        -   [Build
            Dependencies](../../install/data_center_install.html#build-dependencies){.reference
            .internal}
            -   [CUDA](../../install/data_center_install.html#cuda){.reference
                .internal}
            -   [Toolchain](../../install/data_center_install.html#toolchain){.reference
                .internal}
        -   [Building
            CUDA-Q](../../install/data_center_install.html#building-cuda-q){.reference
            .internal}
        -   [Python
            Support](../../install/data_center_install.html#python-support){.reference
            .internal}
        -   [C++
            Support](../../install/data_center_install.html#c-support){.reference
            .internal}
        -   [Installation on the
            Host](../../install/data_center_install.html#installation-on-the-host){.reference
            .internal}
            -   [CUDA Runtime
                Libraries](../../install/data_center_install.html#cuda-runtime-libraries){.reference
                .internal}
            -   [MPI](../../install/data_center_install.html#mpi){.reference
                .internal}
-   [Integration](../../integration/integration.html){.reference
    .internal}
    -   [Downstream CMake
        Integration](../../integration/cmake_app.html){.reference
        .internal}
        -   [Linking objects compiled with [`nvq++`{.code .docutils
            .literal .notranslate}]{.pre}` `{.code .docutils .literal
            .notranslate}[`-c`{.code .docutils .literal
            .notranslate}]{.pre}](../../integration/cmake_app.html#linking-objects-compiled-with-nvq-c){.reference
            .internal}
    -   [Combining CUDA with
        CUDA-Q](../../integration/cuda_gpu.html){.reference .internal}
    -   [Integrating with Third-Party
        Libraries](../../integration/libraries.html){.reference
        .internal}
        -   [Calling a CUDA-Q library from
            C++](../../integration/libraries.html#calling-a-cuda-q-library-from-c){.reference
            .internal}
        -   [Calling an C++ library from
            CUDA-Q](../../integration/libraries.html#calling-an-c-library-from-cuda-q){.reference
            .internal}
        -   [Interfacing between binaries compiled with a different
            toolchains](../../integration/libraries.html#interfacing-between-binaries-compiled-with-a-different-toolchains){.reference
            .internal}
-   [Extending](../../extending/extending.html){.reference .internal}
    -   [Compiler
        development](../../extending/compiler/index.html){.reference
        .internal}
        -   [Compiler
            IR](../../extending/compiler/cudaq_ir.html){.reference
            .internal}
            -   [CUDA-Q
                dialects](../../extending/compiler/cudaq_ir.html#cuda-q-dialects){.reference
                .internal}
            -   [Source and
                tests](../../extending/compiler/cudaq_ir.html#source-and-tests){.reference
                .internal}
        -   [Value-semantics IR change
            log](../../extending/compiler/ir_changelog.html){.reference
            .internal}
            -   [Producing this
                IR](../../extending/compiler/ir_changelog.html#producing-this-ir){.reference
                .internal}
            -   [Upcoming release ([`main`{.docutils .literal
                .notranslate}]{.pre}
                branch)](../../extending/compiler/ir_changelog.html#upcoming-release-main-branch){.reference
                .internal}
            -   [0.16.0](../../extending/compiler/ir_changelog.html#id5){.reference
                .internal}
        -   [External compiler pass
            plugins](../../extending/compiler/pass_plugins.html){.reference
            .internal}
            -   [Implement and register the
                pass](../../extending/compiler/pass_plugins.html#implement-and-register-the-pass){.reference
                .internal}
            -   [Build the
                plugin](../../extending/compiler/pass_plugins.html#build-the-plugin){.reference
                .internal}
            -   [Load and test the
                plugin](../../extending/compiler/pass_plugins.html#load-and-test-the-plugin){.reference
                .internal}
        -   [Using compile targets to customize
            compilation](../../extending/compiler/compile_targets.html){.reference
            .internal}
            -   [Constructing single-stage compile
                targets](../../extending/compiler/compile_targets.html#constructing-single-stage-compile-targets){.reference
                .internal}
            -   [Setting compile targets with [`set_target`{.docutils
                .literal
                .notranslate}]{.pre}](../../extending/compiler/compile_targets.html#setting-compile-targets-with-set-target){.reference
                .internal}
            -   [Example](../../extending/compiler/compile_targets.html#example){.reference
                .internal}
    -   [Add a hardware
        backend](../../extending/backend.html){.reference .internal}
        -   [Plugin Directory
            Structure](../../extending/backend.html#plugin-directory-structure){.reference
            .internal}
        -   [REST-Style Backends (Server
            Helper)](../../extending/backend.html#rest-style-backends-server-helper){.reference
            .internal}
            -   [Server Helper
                Class](../../extending/backend.html#server-helper-class){.reference
                .internal}
            -   [Target YAML
                Configuration](../../extending/backend.html#target-yaml-configuration){.reference
                .internal}
            -   [CMake Build
                File](../../extending/backend.html#cmake-build-file){.reference
                .internal}
        -   [Auxiliary Files and [`%PLUGIN_ROOT%`{.docutils .literal
            .notranslate}]{.pre}](../../extending/backend.html#auxiliary-files-and-plugin-root){.reference
            .internal}
        -   [Testing Your
            Backend](../../extending/backend.html#testing-your-backend){.reference
            .internal}
        -   [Example
            Usage](../../extending/backend.html#example-usage){.reference
            .internal}
        -   [Next
            Steps](../../extending/backend.html#next-steps){.reference
            .internal}
    -   [Package & distribute a backend
        plugin](../../extending/packaging.html){.reference .internal}
        -   [Plugin Package
            Layout](../../extending/packaging.html#plugin-package-layout){.reference
            .internal}
        -   [How to pre-compile a target config
            YAML](../../extending/packaging.html#how-to-pre-compile-a-target-config-yaml){.reference
            .internal}
        -   [Target YAML Reference (Plugin
            Fields)](../../extending/packaging.html#target-yaml-reference-plugin-fields){.reference
            .internal}
            -   [[`%PLUGIN_ROOT%`{.docutils .literal
                .notranslate}]{.pre}](../../extending/packaging.html#plugin-root){.reference
                .internal}
            -   [[`target-arguments`{.docutils .literal
                .notranslate}]{.pre}](../../extending/packaging.html#target-arguments){.reference
                .internal}
        -   [Building with [`CUDAQ_EXTERNAL_PROJECTS`{.docutils .literal
            .notranslate}]{.pre}](../../extending/packaging.html#building-with-cudaq-external-projects){.reference
            .internal}
            -   [Baking a target into the pre-compiled database instead
                of shipping a
                plugin](../../extending/packaging.html#baking-a-target-into-the-pre-compiled-database-instead-of-shipping-a-plugin){.reference
                .internal}
        -   [Python
            Packaging](../../extending/packaging.html#python-packaging){.reference
            .internal}
            -   [[`pyproject.toml`{.docutils .literal
                .notranslate}]{.pre}](../../extending/packaging.html#pyproject-toml){.reference
                .internal}
            -   [[`__init__.py`{.docutils .literal
                .notranslate}]{.pre}](../../extending/packaging.html#init-py){.reference
                .internal}
            -   [[`__main__.py`{.docutils .literal .notranslate}]{.pre}
                ([`--install-nvqpp`{.docutils .literal
                .notranslate}]{.pre}
                hook)](../../extending/packaging.html#main-py-install-nvqpp-hook){.reference
                .internal}
        -   [Installing the Plugin for End
            Users](../../extending/packaging.html#installing-the-plugin-for-end-users){.reference
            .internal}
            -   [[`pip`{.docutils .literal
                .notranslate}]{.pre}` `{.docutils .literal
                .notranslate}[`install`{.docutils .literal
                .notranslate}]{.pre} (Python --- zero
                config)](../../extending/packaging.html#pip-install-python-zero-config){.reference
                .internal}
            -   [[`--install-nvqpp`{.docutils .literal
                .notranslate}]{.pre} (make visible to [`nvq++`{.docutils
                .literal
                .notranslate}]{.pre})](../../extending/packaging.html#install-nvqpp-make-visible-to-nvq){.reference
                .internal}
            -   [[`cudaq-install-plugin`{.docutils .literal
                .notranslate}]{.pre} (C++-only
                workflows)](../../extending/packaging.html#cudaq-install-plugin-c-only-workflows){.reference
                .internal}
        -   [Discovery
            Mechanics](../../extending/packaging.html#discovery-mechanics){.reference
            .internal}
            -   [[`nvq++`{.docutils .literal .notranslate}]{.pre} target
                resolution](../../extending/packaging.html#nvq-target-resolution){.reference
                .internal}
            -   [Python target
                resolution](../../extending/packaging.html#python-target-resolution){.reference
                .internal}
            -   [Environment
                variables](../../extending/packaging.html#environment-variables){.reference
                .internal}
        -   [Reference
            Plugins](../../extending/packaging.html#reference-plugins){.reference
            .internal}
        -   [Quick-Start
            Checklist](../../extending/packaging.html#quick-start-checklist){.reference
            .internal}
    -   [Create an NVQIR
        simulator](../../extending/nvqir_simulator.html){.reference
        .internal}
        -   [[`CircuitSimulator`{.code .docutils .literal
            .notranslate}]{.pre}](../../extending/nvqir_simulator.html#circuitsimulator){.reference
            .internal}
        -   [Let's see this in
            action](../../extending/nvqir_simulator.html#let-s-see-this-in-action){.reference
            .internal}
-   [Community](../../../community/index.html){.reference .internal}
    -   [Projects](../../../community/index.html#projects){.reference
        .internal}
        -   [cudaq-convert](../../../community/cudaq_convert/index.html){.reference
            .internal}
            -   [Overview](../../../community/cudaq_convert/index.html#overview){.reference
                .internal}
            -   [Installation](../../../community/cudaq_convert/index.html#installation){.reference
                .internal}
            -   [Example](../../../community/cudaq_convert/index.html#example){.reference
                .internal}
            -   [Known
                limitations](../../../community/cudaq_convert/index.html#known-limitations){.reference
                .internal}
        -   [Eclipse
            Qrisp](../../../community/qrisp/index.html){.reference
            .internal}
            -   [Overview](../../../community/qrisp/index.html#overview){.reference
                .internal}
            -   [Installation](../../../community/qrisp/index.html#installation){.reference
                .internal}
            -   [Example](../../../community/qrisp/index.html#example){.reference
                .internal}
-   [Specifications](../../../specification/index.html){.reference
    .internal}
    -   [Language
        Specification](../../../specification/cudaq.html){.reference
        .internal}
        -   [1. Machine
            Model](../../../specification/cudaq/machine_model.html){.reference
            .internal}
        -   [2. Namespace and
            Standard](../../../specification/cudaq/namespace.html){.reference
            .internal}
        -   [3. Quantum
            Types](../../../specification/cudaq/types.html){.reference
            .internal}
            -   [3.1. [`cudaq::qudit<Levels>`{.code .docutils .literal
                .notranslate}]{.pre}](../../../specification/cudaq/types.html#cudaq-qudit-levels){.reference
                .internal}
            -   [3.2. [`cudaq::qubit`{.code .docutils .literal
                .notranslate}]{.pre}](../../../specification/cudaq/types.html#cudaq-qubit){.reference
                .internal}
            -   [3.3. Quantum
                Containers](../../../specification/cudaq/types.html#quantum-containers){.reference
                .internal}
        -   [4. Quantum
            Operators](../../../specification/cudaq/operators.html){.reference
            .internal}
            -   [4.1. [`cudaq::spin_op`{.code .docutils .literal
                .notranslate}]{.pre}](../../../specification/cudaq/operators.html#cudaq-spin-op){.reference
                .internal}
        -   [5. Quantum
            Operations](../../../specification/cudaq/operations.html){.reference
            .internal}
            -   [5.1. Operations on [`cudaq::qubit`{.code .docutils
                .literal
                .notranslate}]{.pre}](../../../specification/cudaq/operations.html#operations-on-cudaq-qubit){.reference
                .internal}
        -   [6. Quantum
            Kernels](../../../specification/cudaq/kernels.html){.reference
            .internal}
            -   [6.1. Atomic quantum
                regions](../../../specification/cudaq/kernels.html#atomic-quantum-regions){.reference
                .internal}
        -   [7. Sub-circuit
            Synthesis](../../../specification/cudaq/synthesis.html){.reference
            .internal}
        -   [8. Control
            Flow](../../../specification/cudaq/control_flow.html){.reference
            .internal}
        -   [9. Just-in-Time Kernel
            Creation](../../../specification/cudaq/dynamic_kernels.html){.reference
            .internal}
        -   [10. Quantum
            Patterns](../../../specification/cudaq/patterns.html){.reference
            .internal}
            -   [10.1.
                Compute-Action-Uncompute](../../../specification/cudaq/patterns.html#compute-action-uncompute){.reference
                .internal}
        -   [11.
            Platform](../../../specification/cudaq/platform.html){.reference
            .internal}
        -   [12. Algorithmic
            Primitives](../../../specification/cudaq/algorithmic_primitives.html){.reference
            .internal}
            -   [12.1. [`cudaq::sample`{.code .docutils .literal
                .notranslate}]{.pre}](../../../specification/cudaq/algorithmic_primitives.html#cudaq-sample){.reference
                .internal}
            -   [12.2. [`cudaq::run`{.code .docutils .literal
                .notranslate}]{.pre}](../../../specification/cudaq/algorithmic_primitives.html#cudaq-run){.reference
                .internal}
            -   [12.3. [`cudaq::observe`{.code .docutils .literal
                .notranslate}]{.pre}](../../../specification/cudaq/algorithmic_primitives.html#cudaq-observe){.reference
                .internal}
            -   [12.4. [`cudaq::optimizer`{.code .docutils .literal
                .notranslate}]{.pre} (deprecated, functionality moved to
                CUDA-Q
                libraries)](../../../specification/cudaq/algorithmic_primitives.html#cudaq-optimizer-deprecated-functionality-moved-to-cuda-q-libraries){.reference
                .internal}
            -   [12.5. [`cudaq::gradient`{.code .docutils .literal
                .notranslate}]{.pre} (deprecated, functionality moved to
                CUDA-Q
                libraries)](../../../specification/cudaq/algorithmic_primitives.html#cudaq-gradient-deprecated-functionality-moved-to-cuda-q-libraries){.reference
                .internal}
        -   [13. Example
            Programs](../../../specification/cudaq/examples.html){.reference
            .internal}
            -   [13.1. Hello World - Simple Bell
                State](../../../specification/cudaq/examples.html#hello-world-simple-bell-state){.reference
                .internal}
            -   [13.2. GHZ State Preparation and
                Sampling](../../../specification/cudaq/examples.html#ghz-state-preparation-and-sampling){.reference
                .internal}
            -   [13.3. Quantum Phase
                Estimation](../../../specification/cudaq/examples.html#quantum-phase-estimation){.reference
                .internal}
            -   [13.4. Deuteron Binding Energy Parameter
                Sweep](../../../specification/cudaq/examples.html#deuteron-binding-energy-parameter-sweep){.reference
                .internal}
            -   [13.5. Grover's
                Algorithm](../../../specification/cudaq/examples.html#grover-s-algorithm){.reference
                .internal}
            -   [13.6. Iterative Phase
                Estimation](../../../specification/cudaq/examples.html#iterative-phase-estimation){.reference
                .internal}
    -   [Quake
        Specification](../../../specification/quake-dialect.html){.reference
        .internal}
        -   [General
            Introduction](../../../specification/quake-dialect.html#general-introduction){.reference
            .internal}
        -   [Motivation](../../../specification/quake-dialect.html#motivation){.reference
            .internal}
        -   [Calling between reference and value
            forms](../../../specification/quake-dialect.html#calling-between-reference-and-value-forms){.reference
            .internal}
-   [API Reference](../../../api/api.html){.reference .internal}
    -   [C++ API](../../../api/languages/cpp_api.html){.reference
        .internal}
        -   [Operators](../../../api/languages/cpp_api.html#operators){.reference
            .internal}
        -   [Quantum](../../../api/languages/cpp_api.html#quantum){.reference
            .internal}
        -   [Common](../../../api/languages/cpp_api.html#common){.reference
            .internal}
        -   [Noise
            Modeling](../../../api/languages/cpp_api.html#noise-modeling){.reference
            .internal}
        -   [Kernel
            Builder](../../../api/languages/cpp_api.html#kernel-builder){.reference
            .internal}
        -   [Algorithms](../../../api/languages/cpp_api.html#algorithms){.reference
            .internal}
        -   [Quantum Error
            Correction](../../../api/languages/cpp_api.html#quantum-error-correction){.reference
            .internal}
        -   [Platform](../../../api/languages/cpp_api.html#platform){.reference
            .internal}
        -   [Utilities](../../../api/languages/cpp_api.html#utilities){.reference
            .internal}
        -   [Namespaces](../../../api/languages/cpp_api.html#namespaces){.reference
            .internal}
        -   [PTSBE](../../../api/languages/cpp_api.html#ptsbe){.reference
            .internal}
            -   [Sampling
                Functions](../../../api/languages/cpp_api.html#sampling-functions){.reference
                .internal}
            -   [Options](../../../api/languages/cpp_api.html#options){.reference
                .internal}
            -   [Result
                Type](../../../api/languages/cpp_api.html#result-type){.reference
                .internal}
            -   [Trajectory Sampling
                Strategies](../../../api/languages/cpp_api.html#trajectory-sampling-strategies){.reference
                .internal}
            -   [Shot Allocation
                Strategy](../../../api/languages/cpp_api.html#shot-allocation-strategy){.reference
                .internal}
            -   [Execution
                Data](../../../api/languages/cpp_api.html#execution-data){.reference
                .internal}
            -   [Trajectory and Selection
                Types](../../../api/languages/cpp_api.html#trajectory-and-selection-types){.reference
                .internal}
    -   [Python API](../../../api/languages/python_api.html){.reference
        .internal}
        -   [Program
            Construction](../../../api/languages/python_api.html#program-construction){.reference
            .internal}
            -   [[`make_kernel()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.make_kernel){.reference
                .internal}
            -   [[`PyKernel`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.PyKernel){.reference
                .internal}
            -   [[`Kernel`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.Kernel){.reference
                .internal}
            -   [[`PyKernelDecorator`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.PyKernelDecorator){.reference
                .internal}
            -   [[`kernel()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.kernel){.reference
                .internal}
        -   [Kernel
            Execution](../../../api/languages/python_api.html#kernel-execution){.reference
            .internal}
            -   [[`sample()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.sample){.reference
                .internal}
            -   [[`sample_async()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.sample_async){.reference
                .internal}
            -   [[`run()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.run){.reference
                .internal}
            -   [[`run_async()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.run_async){.reference
                .internal}
            -   [[`observe()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.observe){.reference
                .internal}
            -   [[`observe_async()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.observe_async){.reference
                .internal}
            -   [[`get_state()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.get_state){.reference
                .internal}
            -   [[`get_state_async()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.get_state_async){.reference
                .internal}
            -   [[`vqe()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.vqe){.reference
                .internal}
            -   [[`draw()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.draw){.reference
                .internal}
            -   [[`translate()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.translate){.reference
                .internal}
            -   [[`compile()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.compile){.reference
                .internal}
            -   [[`estimate()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.estimate){.reference
                .internal}
            -   [[`estimate_resources()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.estimate_resources){.reference
                .internal}
            -   [[`dem_from_kernel()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.dem_from_kernel){.reference
                .internal}
        -   [[`cudaq.contrib`{.docutils .literal
            .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq-contrib){.reference
            .internal}
            -   [Quantum
                Embeddings](../../../api/languages/python_api.html#quantum-embeddings){.reference
                .internal}
            -   [Qiskit and OpenQASM
                Interoperability](../../../api/languages/python_api.html#qiskit-and-openqasm-interoperability){.reference
                .internal}
        -   [Quantum Error
            Correction](../../../api/languages/python_api.html#quantum-error-correction){.reference
            .internal}
            -   [[`detector()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.detector){.reference
                .internal}
            -   [[`detectors()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.detectors){.reference
                .internal}
            -   [[`logical_observable()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.logical_observable){.reference
                .internal}
            -   [[`to_bools()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.to_bools){.reference
                .internal}
        -   [Backend
            Configuration](../../../api/languages/python_api.html#backend-configuration){.reference
            .internal}
            -   [[`parse_args()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.parse_args){.reference
                .internal}
            -   [[`has_target()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.has_target){.reference
                .internal}
            -   [[`get_target()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.get_target){.reference
                .internal}
            -   [[`get_targets()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.get_targets){.reference
                .internal}
            -   [[`set_target()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.set_target){.reference
                .internal}
            -   [[`reset_target()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.reset_target){.reference
                .internal}
            -   [[`set_noise()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.set_noise){.reference
                .internal}
            -   [[`unset_noise()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.unset_noise){.reference
                .internal}
            -   [[`register_set_target_callback()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.register_set_target_callback){.reference
                .internal}
            -   [[`unregister_set_target_callback()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.unregister_set_target_callback){.reference
                .internal}
            -   [[`cudaq.apply_noise()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.cudaq.apply_noise){.reference
                .internal}
            -   [[`initialize_cudaq()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.initialize_cudaq){.reference
                .internal}
            -   [[`num_available_gpus()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.num_available_gpus){.reference
                .internal}
            -   [[`set_random_seed()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.set_random_seed){.reference
                .internal}
        -   [Dynamics](../../../api/languages/python_api.html#dynamics){.reference
            .internal}
            -   [[`evolve()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.evolve){.reference
                .internal}
            -   [[`evolve_async()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.evolve_async){.reference
                .internal}
            -   [[`Schedule`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.Schedule){.reference
                .internal}
            -   [[`BaseIntegrator`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.dynamics.integrator.BaseIntegrator){.reference
                .internal}
            -   [[`InitialState`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.dynamics.helpers.InitialState){.reference
                .internal}
            -   [[`InitialStateType`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.InitialStateType){.reference
                .internal}
            -   [[`IntermediateResultSave`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.IntermediateResultSave){.reference
                .internal}
        -   [Operators](../../../api/languages/python_api.html#operators){.reference
            .internal}
            -   [[`OperatorSum`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.OperatorSum){.reference
                .internal}
            -   [[`ProductOperator`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.ProductOperator){.reference
                .internal}
            -   [[`ElementaryOperator`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.ElementaryOperator){.reference
                .internal}
            -   [[`ScalarOperator`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.ScalarOperator){.reference
                .internal}
            -   [[`RydbergHamiltonian`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.RydbergHamiltonian){.reference
                .internal}
            -   [[`SuperOperator`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.SuperOperator){.reference
                .internal}
            -   [[`operators.define()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.define){.reference
                .internal}
            -   [[`operators.instantiate()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.operators.instantiate){.reference
                .internal}
            -   [Spin
                Operators](../../../api/languages/python_api.html#spin-operators){.reference
                .internal}
            -   [Fermion
                Operators](../../../api/languages/python_api.html#fermion-operators){.reference
                .internal}
            -   [Boson
                Operators](../../../api/languages/python_api.html#boson-operators){.reference
                .internal}
            -   [General
                Operators](../../../api/languages/python_api.html#general-operators){.reference
                .internal}
        -   [Data
            Types](../../../api/languages/python_api.html#data-types){.reference
            .internal}
            -   [[`SimulationPrecision`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.SimulationPrecision){.reference
                .internal}
            -   [[`Target`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.Target){.reference
                .internal}
            -   [[`State`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.State){.reference
                .internal}
            -   [[`Tensor`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.Tensor){.reference
                .internal}
            -   [[`QuakeValue`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.QuakeValue){.reference
                .internal}
            -   [[`qubit`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.qubit){.reference
                .internal}
            -   [[`qreg`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.qreg){.reference
                .internal}
            -   [[`qvector`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.qvector){.reference
                .internal}
            -   [[`measure_handle`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.measure_handle){.reference
                .internal}
            -   [[`ComplexMatrix`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.ComplexMatrix){.reference
                .internal}
            -   [[`SampleResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.SampleResult){.reference
                .internal}
            -   [[`AsyncSampleResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.AsyncSampleResult){.reference
                .internal}
            -   [[`DEMResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.DEMResult){.reference
                .internal}
            -   [[`ObserveResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.ObserveResult){.reference
                .internal}
            -   [[`AsyncObserveResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.AsyncObserveResult){.reference
                .internal}
            -   [[`AsyncStateResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.AsyncStateResult){.reference
                .internal}
            -   [[`OptimizationResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.OptimizationResult){.reference
                .internal}
            -   [[`EvolveResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.EvolveResult){.reference
                .internal}
            -   [[`AsyncEvolveResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.AsyncEvolveResult){.reference
                .internal}
            -   [[`Resources`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.Resources){.reference
                .internal}
            -   [[`EstimateResult`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.EstimateResult){.reference
                .internal}
            -   [Optimizers](../../../api/languages/python_api.html#optimizers){.reference
                .internal}
            -   [Gradients](../../../api/languages/python_api.html#gradients){.reference
                .internal}
            -   [Noisy
                Simulation](../../../api/languages/python_api.html#noisy-simulation){.reference
                .internal}
        -   [MPI
            Submodule](../../../api/languages/python_api.html#mpi-submodule){.reference
            .internal}
            -   [[`initialize()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.initialize){.reference
                .internal}
            -   [[`rank()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.rank){.reference
                .internal}
            -   [[`num_ranks()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.num_ranks){.reference
                .internal}
            -   [[`all_gather()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.all_gather){.reference
                .internal}
            -   [[`broadcast()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.broadcast){.reference
                .internal}
            -   [[`is_initialized()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.is_initialized){.reference
                .internal}
            -   [[`split_communicator()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.split_communicator){.reference
                .internal}
            -   [[`set_communicator()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.set_communicator){.reference
                .internal}
            -   [[`finalize()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.mpi.finalize){.reference
                .internal}
        -   [ORCA
            Submodule](../../../api/languages/python_api.html#orca-submodule){.reference
            .internal}
            -   [[`sample()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.orca.sample){.reference
                .internal}
        -   [PTSBE
            Submodule](../../../api/languages/python_api.html#ptsbe-submodule){.reference
            .internal}
            -   [Sampling
                Functions](../../../api/languages/python_api.html#sampling-functions){.reference
                .internal}
            -   [Result
                Type](../../../api/languages/python_api.html#result-type){.reference
                .internal}
            -   [Trajectory Sampling
                Strategies](../../../api/languages/python_api.html#trajectory-sampling-strategies){.reference
                .internal}
            -   [Shot Allocation
                Strategy](../../../api/languages/python_api.html#shot-allocation-strategy){.reference
                .internal}
            -   [Execution
                Data](../../../api/languages/python_api.html#execution-data){.reference
                .internal}
            -   [Trajectory and Selection
                Types](../../../api/languages/python_api.html#trajectory-and-selection-types){.reference
                .internal}
        -   [Synth
            Submodule](../../../api/languages/python_api.html#synth-submodule){.reference
            .internal}
            -   [[`gridsynth()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.synth.gridsynth){.reference
                .internal}
            -   [[`rz_error()`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.synth.rz_error){.reference
                .internal}
            -   [[`CliffordTSequence`{.docutils .literal
                .notranslate}]{.pre}](../../../api/languages/python_api.html#cudaq.synth.CliffordTSequence){.reference
                .internal}
    -   [Quantum Operations](../../../api/default_ops.html){.reference
        .internal}
        -   [Unitary Operations on
            Qubits](../../../api/default_ops.html#unitary-operations-on-qubits){.reference
            .internal}
            -   [[`x`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#x){.reference
                .internal}
            -   [[`y`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#y){.reference
                .internal}
            -   [[`z`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#z){.reference
                .internal}
            -   [[`h`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#h){.reference
                .internal}
            -   [[`r1`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#r1){.reference
                .internal}
            -   [[`rx`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#rx){.reference
                .internal}
            -   [[`ry`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#ry){.reference
                .internal}
            -   [[`rz`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#rz){.reference
                .internal}
            -   [[`s`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#s){.reference
                .internal}
            -   [[`t`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#t){.reference
                .internal}
            -   [[`swap`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#swap){.reference
                .internal}
            -   [[`u3`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#u3){.reference
                .internal}
            -   [[`exp_pauli`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#exp-pauli){.reference
                .internal}
        -   [Adjoint and Controlled
            Operations](../../../api/default_ops.html#adjoint-and-controlled-operations){.reference
            .internal}
        -   [Measurements on
            Qubits](../../../api/default_ops.html#measurements-on-qubits){.reference
            .internal}
            -   [[`mz`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#mz){.reference
                .internal}
            -   [[`mx`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#mx){.reference
                .internal}
            -   [[`my`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#my){.reference
                .internal}
        -   [User-Defined Custom
            Operations](../../../api/default_ops.html#user-defined-custom-operations){.reference
            .internal}
        -   [Photonic Operations on
            Qudits](../../../api/default_ops.html#photonic-operations-on-qudits){.reference
            .internal}
            -   [[`create`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#create){.reference
                .internal}
            -   [[`annihilate`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#annihilate){.reference
                .internal}
            -   [[`phase_shift`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#phase-shift){.reference
                .internal}
            -   [[`beam_splitter`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#beam-splitter){.reference
                .internal}
            -   [[`mz`{.code .docutils .literal
                .notranslate}]{.pre}](../../../api/default_ops.html#id1){.reference
                .internal}
-   [Other Versions](../../../versions.html){.reference .internal}

[Preview]{.caption-text}

-   [cudaq-logical](../../../preview/logical/index.html){.reference
    .external}
-   [cudaq-edem](../../edem.html){.reference .internal}
    -   [Standalone build](../../edem.html#standalone-build){.reference
        .internal}
    -   [Python bindings and
        wheel](../../edem.html#python-bindings-and-wheel){.reference
        .internal}
    -   [CUDA-Q build](../../edem.html#cuda-q-build){.reference
        .internal}
    -   [Installed
        package](../../edem.html#installed-package){.reference
        .internal}
    -   [Packaging checks](../../edem.html#packaging-checks){.reference
        .internal}
    -   [Native interface and
        memory](../../edem.html#native-interface-and-memory){.reference
        .internal}
    -   [C++ ownership
        helper](../../edem.html#c-ownership-helper){.reference
        .internal}
    -   [Component
        boundary](../../edem.html#component-boundary){.reference
        .internal}
    -   [Fault
        distributions](../../edem.html#fault-distributions){.reference
        .internal}
    -   [Python
        construction](../../edem.html#python-construction){.reference
        .internal}
    -   [Packed format](../../edem.html#packed-format){.reference
        .internal}
    -   [Serial composition and DEM
        projection](../../edem.html#serial-composition-and-dem-projection){.reference
        .internal}
    -   [Exact noise conversion and column
        coalescing](../../edem.html#exact-noise-conversion-and-column-coalescing){.reference
        .internal}
:::
:::

::: {.section .wy-nav-content-wrap toggle="wy-nav-shift"}
[NVIDIA CUDA-Q](../../../index.html)

::: wy-nav-content
::: rst-content
::: {role="navigation" aria-label="Page navigation"}
-   [](../../../index.html){.icon .icon-home aria-label="Home"}
-   [CUDA-Q Backends](../backends.html)
-   [CUDA-Q Circuit Simulation Backends](../simulators.html)
-   State Vector Simulators
-   

::: {.rst-breadcrumbs-buttons role="navigation" aria-label="Sequential page navigation"}
[[]{.fa .fa-arrow-circle-left aria-hidden="true"}
Previous](../simulators.html "CUDA-Q Circuit Simulation Backends"){.btn
.btn-neutral .float-left accesskey="p"} [Next []{.fa
.fa-arrow-circle-right
aria-hidden="true"}](tnsims.html "Tensor Network Simulators"){.btn
.btn-neutral .float-right accesskey="n"}
:::

------------------------------------------------------------------------
:::

::: {.document role="main" itemscope="itemscope" itemtype="http://schema.org/Article"}
::: {itemprop="articleBody"}
::: {#state-vector-simulators .section}
# State Vector Simulators[¶](#state-vector-simulators "Permalink to this heading"){.headerlink}

::: {#cpu .section}
## CPU[¶](#cpu "Permalink to this heading"){.headerlink}

[]{#openmp-cpu-only}The [`qpp-cpu`{.code .docutils .literal
.notranslate}]{.pre} backend provides a state vector simulator based on
the CPU-only, OpenMP threaded
[Q++](https://github.com/softwareqinc/qpp){.reference .external}
library. This backend is good for basic testing and experimentation with
just a few qubits, but performs poorly for all but the smallest
simulations and is the default target when running on CPU-only systems.

To execute a program on the [`qpp-cpu`{.code .docutils .literal
.notranslate}]{.pre} target even if a GPU-accelerated backend is
available,

use the following commands:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-bash .notranslate}
::: highlight
    python3 program.py [...] --target qpp-cpu
:::
:::

The target can also be defined in the application code by calling

::: {.highlight-python .notranslate}
::: highlight
    cudaq.set_target('qpp-cpu')
:::
:::

If a target is set in the application code, this target will override
the [`--target`{.code .docutils .literal .notranslate}]{.pre} command
line flag given during program invocation.
:::

C++

::: {.tab-content .docutils}
::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target qpp-cpu program.cpp [...] -o program.x
    ./program.x
:::
:::
:::
:::
:::

::: {#single-gpu .section}
## Single-GPU[¶](#single-gpu "Permalink to this heading"){.headerlink}

[]{#default-simulator}[]{#cuquantum-single-gpu}The [`nvidia`{.code
.docutils .literal .notranslate}]{.pre} backend provides single- and
multi-GPU state-vector simulators accelerated with the
[`cuStateVec`{.code .docutils .literal .notranslate}]{.pre} library,
version 1.14 or newer. The [cuStateVec
documentation](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/index.html){.reference
.external} provides more information about GPU-accelerated state-vector
simulation.

The [`nvidia`{.code .docutils .literal .notranslate}]{.pre} target
supports multiple configurable options including specification of
floating point precision.

To execute a program on the [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} backend, use the following commands:

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
Single Precision (Default):

::: {.highlight-bash .notranslate}
::: highlight
    python3 program.py [...] --target nvidia --target-option fp32
:::
:::

Double Precision:

::: {.highlight-bash .notranslate}
::: highlight
    python3 program.py [...] --target nvidia --target-option fp64
:::
:::

The target can also be defined in the application code by calling

::: {.highlight-python .notranslate}
::: highlight
    cudaq.set_target('nvidia', option = 'fp64')
:::
:::

If a target is set in the application code, this target will override
the [`--target`{.code .docutils .literal .notranslate}]{.pre} command
line flag given during program invocation.
:::

C++

::: {.tab-content .docutils}
Single Precision (Default):

::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target nvidia --target-option fp32 program.cpp [...] -o program.x
    ./program.x
:::
:::

Double Precision (Default):

::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target nvidia --target-option fp64 program.cpp [...] -o program.x
    ./program.x
:::
:::
:::
:::

::: {.admonition .note}
Note

This backend requires an NVIDIA GPU and CUDA runtime libraries. If you
do not have these dependencies installed, you may encounter an error
stating [`Invalid`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`simulator`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`requested`{.code .docutils .literal .notranslate}]{.pre}.
See the section [[Dependencies and Compatibility]{.std
.std-ref}](../../install/local_installation.html#dependencies-and-compatibility){.reference
.internal} for more information about how to install dependencies.
:::

In the single-GPU mode, the [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} backend provides the following environment variable
options. Any environment variables must be set prior to setting the
target or running "[`import`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`cudaq`{.code .docutils .literal .notranslate}]{.pre}". It
is worth drawing attention to gate fusion, a powerful tool for improving
simulation performance which is discussed in greater detail
[here](https://nvidia.github.io/cuda-quantum/latest/examples/python/performance_optimizations.html){.reference
.external}.

+-------------+--------------------+-----------------------------------+
| Option      | Value              | Description                       |
+-------------+--------------------+-----------------------------------+
| [`C         | integer (maximum   | The maximum number of qubits used |
| UDAQ_FUSION | effective value:   | for dense gate fusion. When       |
| _MAX_QUBITS | 10)                | unset, [`cuStateVecEx`{.docutils  |
| `{.docutils |                    | .literal .notranslate}]{.pre}     |
| .literal    |                    | [automatically selects the fusion |
| .notransl   |                    | size](https://docs.nvidia.c       |
| ate}]{.pre} |                    | om/cuda/cuquantum/latest/custatev |
|             |                    | ec/api-reference/custatevecex/ind |
|             |                    | ex.html#svupdater-api){.reference |
|             |                    | .external}. On compute capability |
|             |                    | 10.7 (Rubin) with                 |
|             |                    | [`cuStateVec`{.docutils .literal  |
|             |                    | .notranslate}]{.pre} 1.15 or      |
|             |                    | earlier, CUDA-Q instead selects 3 |
|             |                    | in [`FP64`{.code .docutils        |
|             |                    | .literal .notranslate}]{.pre} and |
|             |                    | 4 in [`FP32`{.code .docutils      |
|             |                    | .literal .notranslate}]{.pre},    |
|             |                    | which measured faster than the    |
|             |                    | library choice there. Values      |
|             |                    | greater than 10 are clamped to    |
|             |                    | 10, while a non-positive value    |
|             |                    | disables gate fusion.             |
+-------------+--------------------+-----------------------------------+
| [`CUDA      | integer greater    | The maximum number of qubits used |
| Q_FUSION_DI | than or equal to   | for diagonal gate fusion. When    |
| AGONAL_GATE | -1 (maximum        | unset or set to -1,               |
| _MAX_QUBITS | effective value:   | [`cuStateVecEx`{.docutils         |
| `{.docutils | 20)                | .literal .notranslate}]{.pre}     |
| .literal    |                    | automatically selects the fusion  |
| .notransl   |                    | size. Values greater than 20 are  |
| ate}]{.pre} |                    | clamped to 20, while 0 disables   |
|             |                    | diagonal gate fusion.             |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ_F   | positive integer   | Number of CPU threads used for    |
| USION_NUM_H | (maximum effective | circuit processing. Values        |
| OST_THREADS | value: 32)         | greater than 32 are clamped to    |
| `{.docutils |                    | 32. The default value is          |
| .literal    |                    | [`8`{.code .docutils .literal     |
| .notransl   |                    | .notranslate}]{.pre}.             |
| ate}]{.pre} |                    |                                   |
+-------------+--------------------+-----------------------------------+
| [`C         | non-negative       | CPU memory size (in GB) allowed   |
| UDAQ_MAX_CP | integer, or        | for state-vector migration.       |
| U_MEMORY_GB | [`NONE`{.code      | [`NONE`{.code .docutils .literal  |
| `{.docutils | .docutils .literal | .notranslate}]{.pre} means        |
| .literal    | .n                 | unlimited (up to physical memory  |
| .notransl   | otranslate}]{.pre} | constraints). Default is 0GB      |
| ate}]{.pre} |                    | (disabled, variable is not set to |
|             |                    | any value).                       |
+-------------+--------------------+-----------------------------------+
| [`C         | positive integer,  | GPU memory (in GB) allowed for    |
| UDAQ_MAX_GP | or [`NONE`{.code   | on-device state-vector            |
| U_MEMORY_GB | .docutils .literal | allocation. As the state-vector   |
| `{.docutils | .n                 | size exceeds this limit, host     |
| .literal    | otranslate}]{.pre} | memory will be utilized for       |
| .notransl   |                    | migration. [`NONE`{.code          |
| ate}]{.pre} |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} means        |
|             |                    | unlimited (up to physical memory  |
|             |                    | constraints). This is the         |
|             |                    | default.                          |
+-------------+--------------------+-----------------------------------+
| [`CUD       | [`TRUE`{.code      | \[Blackwell (compute capability   |
| AQ_ALLOW_FP | .docutils .literal | 10.0+) only\] Enable or disable   |
| 32_EMULATED | .n                 | floating point math emulation. If |
| `{.docutils | otranslate}]{.pre} | enabled, allows [`FP32`{.code     |
| .literal    | ([`1`{.code        | .docutils .literal                |
| .notransl   | .docutils .literal | .notranslate}]{.pre} emulation    |
| ate}]{.pre} | .no                | kernels using [`BFloat16`{.code   |
|             | translate}]{.pre}, | .docutils .literal                |
|             | [`ON`{.code        | .notranslate}]{.pre}              |
|             | .docutils .literal | ([`BF16`{.code .docutils .literal |
|             | .no                | .notranslate}]{.pre}) whenever    |
|             | translate}]{.pre}) | possible. Enabled by default.     |
|             | or [`FALSE`{.code  |                                   |
|             | .docutils .literal |                                   |
|             | .n                 |                                   |
|             | otranslate}]{.pre} |                                   |
|             | ([`0`{.code        |                                   |
|             | .docutils .literal |                                   |
|             | .no                |                                   |
|             | translate}]{.pre}, |                                   |
|             | [`OFF`{.code       |                                   |
|             | .docutils .literal |                                   |
|             | .no                |                                   |
|             | translate}]{.pre}) |                                   |
+-------------+--------------------+-----------------------------------+
| [`C         | non-negative       | The minimum random-number count   |
| UDAQ_GPU_RN | integer            | that uses GPU generation. The     |
| G_THRESHOLD |                    | default is 100,000; 0 selects GPU |
| `{.docutils |                    | generation for every request.     |
| .literal    |                    |                                   |
| .notransl   |                    |                                   |
| ate}]{.pre} |                    |                                   |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ_ENA | [`TRUE`{.code      | Enable or disable [CUDA memory    |
| BLE_MEMPOOL | .docutils .literal | pool](https://de                  |
| `{.docutils | .n                 | veloper.nvidia.com/blog/using-cud |
| .literal    | otranslate}]{.pre} | a-stream-ordered-memory-allocator |
| .notransl   | ([`1`{.code        | -part-1/#memory_pools){.reference |
| ate}]{.pre} | .docutils .literal | .external} for state vector       |
|             | .no                | allocation/deallocation. Enabled  |
|             | translate}]{.pre}, | by default.                       |
|             | [`ON`{.code        |                                   |
|             | .docutils .literal |                                   |
|             | .no                |                                   |
|             | translate}]{.pre}) |                                   |
|             | or [`FALSE`{.code  |                                   |
|             | .docutils .literal |                                   |
|             | .n                 |                                   |
|             | otranslate}]{.pre} |                                   |
|             | ([`0`{.code        |                                   |
|             | .docutils .literal |                                   |
|             | .no                |                                   |
|             | translate}]{.pre}, |                                   |
|             | [`OFF`{.code       |                                   |
|             | .docutils .literal |                                   |
|             | .no                |                                   |
|             | translate}]{.pre}) |                                   |
+-------------+--------------------+-----------------------------------+

: [**Environment variable options supported in single-GPU
mode**]{.caption-text}[¶](#id1 "Permalink to this table"){.headerlink}

::: deprecated
[Deprecated since version 0.8: ]{.versionmodified .deprecated}The
[`nvidia-fp64`{.code .docutils .literal .notranslate}]{.pre} target,
which is equivalent to setting the [`fp64`{.code .docutils .literal
.notranslate}]{.pre} option on the [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} target, is deprecated and will be removed in a
future release.
:::

::: {.admonition .note}
Note

The [`CUDAQ_MATRIX_EXP_VAL_MAX_SIZE`{.docutils .literal
.notranslate}]{.pre} environment variable has been removed. The
[`nvidia`{.docutils .literal .notranslate}]{.pre} state-vector backend
now evaluates Pauli expectations directly on host-migrated states
without a dense-matrix fallback, so migrated Pauli terms no longer
require a separate width limit.
:::

::: {#grace-superchip-host-migration .admonition .note}
Note

**Grace host-migration tuning:** The [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} target uses
[cuStateVec](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/ex-sv-migration.html){.reference
.external} to extend a state vector into host memory when migration is
enabled. To get the most out of Grace Hopper and Grace Blackwell
systems, follow the [NVIDIA Grace Performance Tuning
Guide](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/os-settings.html){.reference
.external}. Relevant operating-system settings include page size,
Transparent Huge Pages, Init on Alloc, and Automatic NUMA Scheduling and
Balancing. Refer to the tuning guide for the current recommendations.
:::
:::

::: {#multi-gpu-multi-node .section}
## Multi-GPU multi-node[¶](#multi-gpu-multi-node "Permalink to this heading"){.headerlink}

The [`nvidia`{.code .docutils .literal .notranslate}]{.pre} backend also
provides a state vector simulator accelerated with the
[`cuStateVec`{.code .docutils .literal .notranslate}]{.pre} library with
support for Multi-GPU, Multi-node distribution of the state vector.

This backend is necessary to scale applications that require a state
vector that cannot fit on a single GPU memory.

The multi-node multi-GPU simulator expects to run within an MPI context.
To execute a program on the multi-node multi-GPU NVIDIA target, use the
following commands (adjust the value of the [`-np`{.code .docutils
.literal .notranslate}]{.pre} flag as needed to reflect available GPU
resources on your system):

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
Double precision simulation:

::: {.highlight-bash .notranslate}
::: highlight
    mpiexec -np 2 python3 program.py [...] --target nvidia --target-option fp64,mgpu
:::
:::

Single precision simulation:

::: {.highlight-bash .notranslate}
::: highlight
    mpiexec -np 2 python3 program.py [...] --target nvidia --target-option fp32,mgpu
:::
:::

::: {.admonition .note}
Note

If you installed CUDA-Q via [`pip`{.code .docutils .literal
.notranslate}]{.pre}, you will need to install the necessary MPI
dependencies separately; please follow the instructions for installing
dependencies in the [Project
Description](https://pypi.org/project/cuda-quantum/#description){.reference
.external}.
:::

In addition to using MPI in the simulator, you can use it in your
application code by installing
[mpi4py](https://mpi4py.readthedocs.io/){.reference .external}, and
invoking the program with the command

::: {.highlight-bash .notranslate}
::: highlight
    mpiexec -np 2 python3 -m mpi4py program.py [...] --target nvidia --target-option fp64,mgpu
:::
:::

The target can also be defined in the application code by calling

::: {.highlight-python .notranslate}
::: highlight
    cudaq.set_target('nvidia', option='mgpu,fp64')
:::
:::

If a target is set in the application code, this target will override
the [`--target`{.code .docutils .literal .notranslate}]{.pre} command
line flag given during program invocation.

::: {.admonition .note}
Note

-   The order of the option settings is interchangeable. For example,
    [`cudaq.set_target('nvidia',`{.code .docutils .literal
    .notranslate}]{.pre}` `{.code .docutils .literal
    .notranslate}[`option='mgpu,fp64')`{.code .docutils .literal
    .notranslate}]{.pre} is equivalent to
    [`cudaq.set_target('nvidia',`{.code .docutils .literal
    .notranslate}]{.pre}` `{.code .docutils .literal
    .notranslate}[`option='fp64,mgpu')`{.code .docutils .literal
    .notranslate}]{.pre}.

-   The [`nvidia`{.code .docutils .literal .notranslate}]{.pre} target
    has single-precision as the default setting. Thus, using
    [`option='mgpu'`{.code .docutils .literal .notranslate}]{.pre}
    implies that [`option='mgpu,fp32'`{.code .docutils .literal
    .notranslate}]{.pre}.
:::
:::

C++

::: {.tab-content .docutils}
Double precision simulation:

::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target nvidia  --target-option mgpu,fp64 program.cpp [...] -o program.x
    mpiexec -np 2 ./program.x
:::
:::

Single precision simulation:

::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target nvidia  --target-option mgpu,fp32 program.cpp [...] -o program.x
    mpiexec -np 2 ./program.x
:::
:::
:::
:::

::: {.admonition .note}
Note

This backend requires an NVIDIA GPU, compatible CUDA runtime libraries,
[`cuStateVec`{.code .docutils .literal .notranslate}]{.pre} 1.14 or
newer, and an MPI installation. Missing CUDA or [`cuStateVec`{.code
.docutils .literal .notranslate}]{.pre} libraries may result in an
[`invalid`{.code .docutils .literal .notranslate}]{.pre}` `{.code
.docutils .literal .notranslate}[`simulator`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`requested`{.code .docutils .literal .notranslate}]{.pre}
error. See [[Dependencies and Compatibility]{.std
.std-ref}](../../install/local_installation.html#dependencies-and-compatibility){.reference
.internal} for installation instructions.

The number of processes and nodes should be always power-of-2.

Host-device state vector migration is also supported in the multi-GPU
multi-node configuration. On Grace Hopper and Grace Blackwell systems,
see [[the Grace host-migration tuning note]{.std
.std-ref}](#grace-superchip-host-migration){.reference .internal}.
:::

In addition to those environment variable options supported in the
single-GPU mode, the [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} backend provides the following environment variable
options particularly for the multi-node multi-GPU configuration. Any
environment variables must be set prior to setting the target or running
"[`import`{.code .docutils .literal .notranslate}]{.pre}` `{.code
.docutils .literal .notranslate}[`cudaq`{.code .docutils .literal
.notranslate}]{.pre}".

+-------------+--------------------+-----------------------------------+
| Option      | Value              | Description                       |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ_M   | string             | The shared library name for       |
| GPU_LIB_MPI |                    | inter-process communication. The  |
| `{.docutils |                    | default value is                  |
| .literal    |                    | [`libmpi.so`{.code .docutils      |
| .notransl   |                    | .literal .notranslate}]{.pre}.    |
| ate}]{.pre} |                    |                                   |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ     | [`AUTO`{.code      | Select the communicator provider. |
| _MGPU_COMM_ | .docutils .literal | The default [`AUTO`{.code         |
| PLUGIN_TYPE | .no                | .docutils .literal                |
| `{.docutils | translate}]{.pre}, | .notranslate}]{.pre} uses         |
| .literal    | [`SELF`{.code      | activated CUDA-Q MPI when         |
| .notransl   | .docutils .literal | available and otherwise detects   |
| ate}]{.pre} | .no                | OpenMPI or MPICH from             |
|             | translate}]{.pre}, | [`CUDAQ_MGPU_LIB_MPI`{.code       |
|             | [`EXTERNAL`{.code  | .docutils .literal                |
|             | .docutils .literal | .notranslate}]{.pre}.             |
|             | .no                | [`SELF`{.code .docutils .literal  |
|             | translate}]{.pre}, | .notranslate}]{.pre} requires and |
|             | [`OpenMPI`{.code   | uses activated CUDA-Q MPI across  |
|             | .docutils .literal | all ranks. [`OpenMPI`{.code       |
|             | .no                | .docutils .literal                |
|             | translate}]{.pre}, | .notranslate}]{.pre},             |
|             | or [`MPICH`{.code  | [`MPICH`{.code .docutils .literal |
|             | .docutils .literal | .notranslate}]{.pre}, and         |
|             | .n                 | [`EXTERNAL`{.code .docutils       |
|             | otranslate}]{.pre} | .literal .notranslate}]{.pre}     |
|             |                    | always use the corresponding      |
|             |                    | [`cuStateVecEx`{.docutils         |
|             |                    | .literal .notranslate}]{.pre}     |
|             |                    | provider and bypass CUDA-Q MPI.   |
|             |                    | If [`EXTERNAL`{.code .docutils    |
|             |                    | .literal .notranslate}]{.pre} is  |
|             |                    | selected,                         |
|             |                    | [`CUDAQ_MGPU_LIB_MPI`{.code       |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} must point   |
|             |                    | to a [`cuStateVecEx`{.docutils    |
|             |                    | .literal .notranslate}]{.pre}     |
|             |                    | communicator module. Custom       |
|             |                    | communicators set with            |
|             |                    | [`cu                              |
|             |                    | daq::mpi::set_communicator`{.code |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} are          |
|             |                    | supported only by CUDA-Q-backed   |
|             |                    | [`AUTO`{.code .docutils .literal  |
|             |                    | .notranslate}]{.pre} and          |
|             |                    | [`SELF`{.code .docutils .literal  |
|             |                    | .notranslate}]{.pre}.             |
+-------------+--------------------+-----------------------------------+
| [`CUD       | positive integer   | The qubit count threshold where   |
| AQ_MGPU_NQU |                    | state vector distribution is      |
| BITS_THRESH |                    | activated. Below this threshold,  |
| `{.docutils |                    | simulation is performed as        |
| .literal    |                    | independent (non-distributed)     |
| .notransl   |                    | tasks across all MPI processes    |
| ate}]{.pre} |                    | for optimal performance. Default  |
|             |                    | is 25.                            |
+-------------+--------------------+-----------------------------------+
| [`CUDA      | integer (maximum   | Legacy multi-GPU alias for        |
| Q_MGPU_FUSE | effective value:   | [`C                               |
| `{.docutils | 10)                | UDAQ_FUSION_MAX_QUBITS`{.docutils |
| .literal    |                    | .literal .notranslate}]{.pre}.    |
| .notransl   |                    | The generic variable takes        |
| ate}]{.pre} |                    | precedence when both are set.     |
|             |                    | When neither variable is set,     |
|             |                    | [`cuStateVecEx`{.docutils         |
|             |                    | .literal .notranslate}]{.pre}     |
|             |                    | automatically selects the dense   |
|             |                    | fusion size. The Rubin exception  |
|             |                    | described for                     |
|             |                    | [`C                               |
|             |                    | UDAQ_FUSION_MAX_QUBITS`{.docutils |
|             |                    | .literal .notranslate}]{.pre}     |
|             |                    | applies. Values greater than 10   |
|             |                    | are clamped to 10, while a        |
|             |                    | non-positive value disables gate  |
|             |                    | fusion.                           |
+-------------+--------------------+-----------------------------------+
| [`CUDA      | non-negative       | Specify the number of global      |
| Q_MGPU_P2P_ | integer            | device-index bits that use        |
| DEVICE_BITS |                    | GPUDirect P2P communication. A    |
| `{.docutils |                    | value of 0 disables P2P           |
| .literal    |                    | communication.                    |
| .notransl   |                    |                                   |
| ate}]{.pre} |                    |                                   |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ     | [`MNNVL`{.code     | Automatically set the number of   |
| _GPU_FABRIC | .docutils .literal | P2P device bits based on the      |
| `{.docutils | .no                | total number of processes when    |
| .literal    | translate}]{.pre}, | multi-node NVLink ([`MNNVL`{.code |
| .notransl   | [`NVL`{.code       | .docutils .literal                |
| ate}]{.pre} | .docutils .literal | .notranslate}]{.pre}) is          |
|             | .no                | selected; or the number of        |
|             | translate}]{.pre}, | processes per node when NVLink    |
|             | [`NONE`{.code      | ([`NVL`{.code .docutils .literal  |
|             | .docutils .literal | .notranslate}]{.pre}) is          |
|             | .no                | selected; or disable P2P (with    |
|             | translate}]{.pre}, | [`NONE`{.code .docutils .literal  |
|             | or NVLink domain   | .notranslate}]{.pre}); or a       |
|             | size (power of 2   | specific NVLink domain size.      |
|             | integer)           |                                   |
+-------------+--------------------+-----------------------------------+
| [`C         | comma-separated    | Specify the network structure     |
| UDAQ_GLOBAL | list of positive   | (faster to slower). For example,  |
| _INDEX_BITS | integers           | assuming a 32 MPI processes       |
| `{.docutils |                    | simulation, whereby the network   |
| .literal    |                    | topology is divided into 4 groups |
| .notransl   |                    | of 8 processes, which have faster |
| ate}]{.pre} |                    | communication network between     |
|             |                    | them. In this case, the           |
|             |                    | [`CUDAQ_GLOBAL_INDEX_BITS`{.code  |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} environment  |
|             |                    | variable can be set to            |
|             |                    | [`3,2`{.code .docutils .literal   |
|             |                    | .notranslate}]{.pre}. The first   |
|             |                    | [`3`{.code .docutils .literal     |
|             |                    | .notranslate}]{.pre}              |
|             |                    | ([`log2(8)`{.code .docutils       |
|             |                    | .literal .notranslate}]{.pre})    |
|             |                    | represents **8** processes with   |
|             |                    | fast communication within the     |
|             |                    | group and the second [`2`{.code   |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} represents   |
|             |                    | the **4** groups (8 processes     |
|             |                    | each) in those total 32           |
|             |                    | processes. The sum of all         |
|             |                    | elements in this list is          |
|             |                    | [`5`{.code .docutils .literal     |
|             |                    | .notranslate}]{.pre},             |
|             |                    | corresponding to the total number |
|             |                    | of MPI processes ([`2^5`{.code    |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre}` `{.code     |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}[`=`{.code .docutils |
|             |                    | .literal                          |
|             |                    | .notranslate}]{.pre}` `{.code     |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}[`32`{.code          |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre}). If none    |
|             |                    | specified, the global index bits  |
|             |                    | are set based on P2P device bits. |
+-------------+--------------------+-----------------------------------+
| [`          | positive integer   | Specify host-device memory        |
| CUDAQ_HOST_ |                    | migration w.r.t. the network      |
| DEVICE_MIGR |                    | structure. If provided, this      |
| ATION_LEVEL |                    | setting determines the position   |
| `{.docutils |                    | to insert the number of migration |
| .literal    |                    | index bits to the                 |
| .notransl   |                    | [`CUDAQ_GLOBAL_INDEX_BITS`{.code  |
| ate}]{.pre} |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} list. By     |
|             |                    | default, if not set, the number   |
|             |                    | of migration index bits (CPU-GPU  |
|             |                    | data transfers) is appended to    |
|             |                    | the end of the array of index     |
|             |                    | bits (aka, state vector           |
|             |                    | distribution scheme). This        |
|             |                    | default behavior is optimized for |
|             |                    | systems with fast GPU-GPU         |
|             |                    | interconnects (NVLink,            |
|             |                    | InfiniBand, etc.)                 |
+-------------+--------------------+-----------------------------------+
| [`CUDAQ_DAT | positive integer   | Specify the temporary buffer size |
| A_TRANSFER_ | greater than or    | ([`1`{.code .docutils .literal    |
| BUFFER_BITS | equal to 24        | .notranslate}]{.pre}` `{.code     |
| `{.docutils |                    | .docutils .literal                |
| .literal    |                    | .notranslate}[`<<`{.code          |
| .notransl   |                    | .docutils .literal                |
| ate}]{.pre} |                    | .notranslate}]{.pre}` `{.code     |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}[`CUDAQ              |
|             |                    | _DATA_TRANSFER_BUFFER_BITS`{.code |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} bytes) for   |
|             |                    | inter-node data transfer. The     |
|             |                    | default is set to 26 (64 MB). The |
|             |                    | minimum allowed value is 24 (16   |
|             |                    | MB). Depending on systems,        |
|             |                    | setting a larger value to         |
|             |                    | [`CUDAQ                           |
|             |                    | _DATA_TRANSFER_BUFFER_BITS`{.code |
|             |                    | .docutils .literal                |
|             |                    | .notranslate}]{.pre} can          |
|             |                    | accelerate inter-node data        |
|             |                    | transfers.                        |
+-------------+--------------------+-----------------------------------+

: [**Additional environment variable options for multi-node multi-GPU
mode**]{.caption-text}[¶](#id2 "Permalink to this table"){.headerlink}

::: deprecated
[Deprecated since version 0.8: ]{.versionmodified .deprecated}The
[`nvidia-mgpu`{.code .docutils .literal .notranslate}]{.pre} backend,
which is equivalent to the multi-node multi-GPU double-precision option
([`mgpu,fp64`{.code .docutils .literal .notranslate}]{.pre}) of the
[`nvidia`{.code .docutils .literal .notranslate}]{.pre} target, is
deprecated and will be removed in a future release.
:::

The above configuration options of the [`nvidia`{.code .docutils
.literal .notranslate}]{.pre} backend can be tuned to reduce your
simulation runtimes. One of the performance improvements is to fuse
multiple gates together during runtime. For example, [`x(qubit0)`{.code
.docutils .literal .notranslate}]{.pre} and [`x(qubit1)`{.code .docutils
.literal .notranslate}]{.pre} can be fused together into a single 4x4
matrix operation on the state vector rather than 2 separate 2x2 matrix
operations on the state vector. This fusion reduces memory bandwidth on
the GPU because the state vector is transferred into and out of memory
fewer times. By default, [`cuStateVecEx`{.docutils .literal
.notranslate}]{.pre} automatically selects the dense and diagonal fusion
sizes. The number of gates fused can **significantly** affect
performance of some circuits, so users can override the dense fusion
size by setting [`CUDAQ_FUSION_MAX_QUBITS`{.docutils .literal
.notranslate}]{.pre} as shown below. The legacy
[`CUDAQ_MGPU_FUSE`{.docutils .literal .notranslate}]{.pre} alias
continues to be supported for multi-GPU simulations.

::: {.tab-set .docutils}
Python

::: {.tab-content .docutils}
::: {.highlight-bash .notranslate}
::: highlight
    CUDAQ_FUSION_MAX_QUBITS=5 mpiexec -np 2 python3 program.py [...] --target nvidia --target-option mgpu,fp64
:::
:::
:::

C++

::: {.tab-content .docutils}
::: {.highlight-bash .notranslate}
::: highlight
    nvq++ --target nvidia --target-option mgpu,fp64 program.cpp [...] -o program.x
    CUDAQ_FUSION_MAX_QUBITS=5 mpiexec -np 2 ./program.x
:::
:::
:::
:::

::: {.admonition .note}
Note

On multi-node systems without [`MNNVL`{.code .docutils .literal
.notranslate}]{.pre} support, the [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} target in [`mgpu`{.code .docutils .literal
.notranslate}]{.pre} mode may fail to allocate memory. Users can disable
GPU-fabric P2P memory sharing by setting the environment variable
[`CUDAQ_GPU_FABRIC=NONE`{.code .docutils .literal .notranslate}]{.pre}.
:::

::: {#gpu-fabric-and-peer-to-peer-memory-sharing .section}
[]{#mgpu-gpu-fabric}

### GPU fabric and peer-to-peer memory sharing[¶](#gpu-fabric-and-peer-to-peer-memory-sharing "Permalink to this heading"){.headerlink}

[`CUDAQ_GPU_FABRIC`{.code .docutils .literal .notranslate}]{.pre}, and
the lower-level [`CUDAQ_MGPU_P2P_DEVICE_BITS`{.code .docutils .literal
.notranslate}]{.pre} it derives, decide how many global index bits
travel over GPUDirect P2P instead of the communicator -- equivalently,
how many ranks form one P2P domain. The [`nvidia`{.code .docutils
.literal .notranslate}]{.pre} backend maps that choice onto one of the
[memory sharing
methods](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/ex-statevector-distribution.html#memory-sharing-methods){.reference
.external} of the [`cuStateVec`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`Ex`{.code .docutils .literal .notranslate}]{.pre} API,
which is what lets the ranks of a domain map each other's sub state
vector memory:

+-----------------+---------------------------+------------------------+
| Setting         | P2P domain                | Memory sharing method  |
+-----------------+---------------------------+------------------------+
| [`M             | All ranks of the          | Fabric Handle,         |
| NNVL`{.docutils | communicator              | requested explicitly   |
| .literal        |                           |                        |
| .notr           |                           |                        |
| anslate}]{.pre} |                           |                        |
+-----------------+---------------------------+------------------------+
| [               | The ranks that share a    | Auto-detect: Fabric    |
| `NVL`{.docutils | physical node, or the     | Handle or              |
| .literal        | given number of ranks     | [`PidFd`{.code         |
| .notra          |                           | .docutils .literal     |
| nslate}]{.pre}, |                           | .notranslate}]{.pre},  |
| or an explicit  |                           | whichever the system   |
| domain size     |                           | provides               |
+-----------------+---------------------------+------------------------+
| [`              | No P2P domain; every      | None                   |
| NONE`{.docutils | transfer goes through the |                        |
| .literal        | communicator              |                        |
| .notr           |                           |                        |
| anslate}]{.pre} |                           |                        |
+-----------------+---------------------------+------------------------+

: [**P2P domain and memory sharing
method**]{.caption-text}[¶](#id3 "Permalink to this table"){.headerlink}

[`MNNVL`{.code .docutils .literal .notranslate}]{.pre} and [`NVL`{.code
.docutils .literal .notranslate}]{.pre} differ only in the width of that
domain. [`MNNVL`{.code .docutils .literal .notranslate}]{.pre} covers
systems whose NVLink fabric spans nodes, such as [`GB200`{.code
.docutils .literal .notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`NVL36`{.code .docutils .literal .notranslate}]{.pre} and
[`GB200`{.code .docutils .literal .notranslate}]{.pre}` `{.code
.docutils .literal .notranslate}[`NVL72`{.code .docutils .literal
.notranslate}]{.pre}, so the whole communicator becomes a single P2P
domain. Multi-node NVLink requires Fabric Handle ([Memory Sharing
Methods](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/ex-statevector-distribution.html#memory-sharing-methods){.reference
.external}). [`NVL`{.code .docutils .literal .notranslate}]{.pre}
confines each domain to one physical node, which matches a node-local
NVLink or [`NVSwitch`{.code .docutils .literal .notranslate}]{.pre}
topology; CUDA-Q enforces that by requiring every host to hold the same
number of ranks and each host's ranks to occupy a contiguous block. A
node-local domain works with either method, Fabric Handle or
[`PidFd`{.code .docutils .literal .notranslate}]{.pre}, so [`NVL`{.code
.docutils .literal .notranslate}]{.pre} utilizes the [`cuStateVec`{.code
.docutils .literal .notranslate}]{.pre} auto-selection feature.

::: {.admonition .note}
Note

[`MNNVL`{.code .docutils .literal .notranslate}]{.pre} and [`NVL`{.code
.docutils .literal .notranslate}]{.pre} size the P2P domain after the
NVLink topology, so confirm that CUDA reports NVLink P2P between the
GPUs you intend to place in one domain:

::: {.highlight-bash .notranslate}
::: highlight
    nvidia-smi topo -p2p n   # expect OK for every GPU pair in the domain
    nvidia-smi topo -m       # NV# entries mark the NVLink connections
:::
:::

Any pair reporting [`NS`{.code .docutils .literal .notranslate}]{.pre},
[`CNS`{.code .docutils .literal .notranslate}]{.pre}, [`TNS`{.code
.docutils .literal .notranslate}]{.pre}, or [`GNS`{.code .docutils
.literal .notranslate}]{.pre} has no NVLink P2P path. Shrink the domain
to the GPUs that report [`OK`{.code .docutils .literal
.notranslate}]{.pre}, or set [`CUDAQ_GPU_FABRIC=NONE`{.code .docutils
.literal .notranslate}]{.pre} and let the communicator carry those index
bits.
:::

Fabric Handle needs the [`IMEX`{.code .docutils .literal
.notranslate}]{.pre} channels of the NVIDIA driver. Verify they are
present before relying on it: [`/proc/devices`{.code .docutils .literal
.notranslate}]{.pre} must list [`nvidia-caps-imex-channels`{.code
.docutils .literal .notranslate}]{.pre}, and an accessible device node
must exist under [`/dev/nvidia-caps-imex-channels/`{.code .docutils
.literal .notranslate}]{.pre} ([`cuMemCreate`{.code .docutils .literal
.notranslate}]{.pre}, in [CUDA Driver API -- Virtual Memory
Management](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html){.reference
.external}):

::: {.highlight-bash .notranslate}
::: highlight
    grep nvidia-caps-imex-channels /proc/devices
    ls /dev/nvidia-caps-imex-channels/
:::
:::

Without them, [`CUDAQ_GPU_FABRIC=MNNVL`{.code .docutils .literal
.notranslate}]{.pre} will abort while creating the state vector with an
[`invalid`{.code .docutils .literal .notranslate}]{.pre}` `{.code
.docutils .literal .notranslate}[`configuration`{.code .docutils
.literal .notranslate}]{.pre} error, and [`CUDAQ_GPU_FABRIC=NVL`{.code
.docutils .literal .notranslate}]{.pre} may also abort with that same
message if [`PidFd`{.code .docutils .literal .notranslate}]{.pre} is
unavailable as well. To get more information, we can raise the
[`cuStateVec`{.code .docutils .literal .notranslate}]{.pre} log level
([Useful
tips](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/examples.html#useful-tips){.reference
.external}) to learn which method the backend requested and why it was
rejected:

::: {.highlight-bash .notranslate}
::: highlight
    CUSTATEVEC_LOG_LEVEL=1 mpiexec -np 2 ./program.x
:::
:::

For example, the log may show [`FABRIC_HANDLE`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`memory`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`sharing`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`method`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`is`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`not`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`available`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`on`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`this`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`system`{.code .docutils .literal .notranslate}]{.pre} for
[`CUDAQ_GPU_FABRIC=MNNVL`{.code .docutils .literal .notranslate}]{.pre}.
For [`CUDAQ_GPU_FABRIC=NVL`{.code .docutils .literal
.notranslate}]{.pre} (with auto-detection), the log may show [`No`{.code
.docutils .literal .notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`memory`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`sharing`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`method`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`is`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`available`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`on`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`this`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`system`{.code .docutils .literal .notranslate}]{.pre}
when neither method is usable.

::: {#requirements-of-the-pidfd-method .section}
#### Requirements of the [`PidFd`{.code .docutils .literal .notranslate}]{.pre} method[¶](#requirements-of-the-pidfd-method "Permalink to this heading"){.headerlink}

On systems without Fabric Handle, the [`nvidia`{.code .docutils .literal
.notranslate}]{.pre} target falls back to [`PidFd`{.code .docutils
.literal .notranslate}]{.pre} for per-node P2P memory sharing
([`CUDAQ_GPU_FABRIC=NVL`{.code .docutils .literal .notranslate}]{.pre}).
[`PidFd`{.code .docutils .literal .notranslate}]{.pre} exports a POSIX
file descriptor from each rank and imports it into the peer ranks
through the [`pidfd_open`{.code .docutils .literal .notranslate}]{.pre}
and [`pidfd_getfd`{.code .docutils .literal .notranslate}]{.pre} Linux
system calls. Miss any of the following and the [`nvidia`{.code
.docutils .literal .notranslate}]{.pre} target aborts while creating the
state vector, with [`No`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`memory`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`sharing`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`method`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`is`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`available`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`on`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`this`{.code .docutils .literal
.notranslate}]{.pre}` `{.code .docutils .literal
.notranslate}[`system`{.code .docutils .literal .notranslate}]{.pre} in
the [`cuStateVec`{.code .docutils .literal .notranslate}]{.pre} log:

-   **Kernel 5.6 or newer** ([Memory Sharing
    Methods](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/ex-statevector-distribution.html#memory-sharing-methods){.reference
    .external}). This can be checked with [`uname`{.code .docutils
    .literal .notranslate}]{.pre}` `{.code .docutils .literal
    .notranslate}[`-r`{.code .docutils .literal .notranslate}]{.pre}.

-   **One hardware node.** File descriptor sharing crosses processes,
    not machines, so every rank of a P2P domain must run on the same
    host. [`CUDAQ_GPU_FABRIC=NVL`{.code .docutils .literal
    .notranslate}]{.pre} already guarantees that; a manually set
    [`CUDAQ_MGPU_P2P_DEVICE_BITS`{.code .docutils .literal
    .notranslate}]{.pre} is not validated against the host layout, so it
    needs to be set accordingly.

-   **Permission to import the descriptor.** [`pidfd_getfd`{.code
    .docutils .literal .notranslate}]{.pre} requires
    [`PTRACE_MODE_ATTACH_REALCREDS`{.code .docutils .literal
    .notranslate}]{.pre} over the peer process, the same check that
    governs [`ptrace`{.code .docutils .literal .notranslate}]{.pre}
    ([pidfd_getfd(2)](https://man7.org/linux/man-pages/man2/pidfd_getfd.2.html){.reference
    .external}). Containers and some hosts deny it by default, as
    described below.

The default [`Docker`{.code .docutils .literal .notranslate}]{.pre}
[`seccomp`{.code .docutils .literal .notranslate}]{.pre} profile allows
[`pidfd_getfd`{.code .docutils .literal .notranslate}]{.pre} only for
containers that hold the [`SYS_PTRACE`{.code .docutils .literal
.notranslate}]{.pre} capability ([default
profile](https://github.com/moby/profiles/blob/main/seccomp/default.json){.reference
.external}). Grant it at startup:

::: {.highlight-bash .notranslate}
::: highlight
    docker run --cap-add SYS_PTRACE ...
    # or drop the profile entirely
    docker run --security-opt seccomp=unconfined ...
:::
:::

On bare metal, check [`/proc/sys/kernel/yama/ptrace_scope`{.code
.docutils .literal .notranslate}]{.pre}. At 1 or higher, the
[`Yama`{.code .docutils .literal .notranslate}]{.pre} module lets a
process attach only to its own descendants unless the caller holds
[`SYS_PTRACE`{.code .docutils .literal .notranslate}]{.pre}
([ptrace(2)](https://man7.org/linux/man-pages/man2/ptrace.2.html){.reference
.external}). Ranks launched by the same [`mpirun`{.code .docutils
.literal .notranslate}]{.pre} are siblings, not descendants, so they
fail that check whenever they run without the capability. Give the ranks
[`SYS_PTRACE`{.code .docutils .literal .notranslate}]{.pre}, or relax
the setting:

::: {.highlight-bash .notranslate}
::: highlight
    cat /proc/sys/kernel/yama/ptrace_scope   # 0 adds no restriction beyond the standard checks
    sudo sysctl -w kernel.yama.ptrace_scope=0
:::
:::

::: {.admonition .note}
Note

When neither method is available, set [`CUDAQ_GPU_FABRIC=NONE`{.code
.docutils .literal .notranslate}]{.pre}. That drops the P2P layer, so
every global index bit is carried by the communicator and the results
stay correct; the transfers take the MPI path instead of direct
GPU-to-GPU copies.
:::
:::
:::
:::
:::
:::
:::

::: {.rst-footer-buttons role="navigation" aria-label="Footer"}
[[]{.fa .fa-arrow-circle-left aria-hidden="true"}
Previous](../simulators.html "CUDA-Q Circuit Simulation Backends"){.btn
.btn-neutral .float-left accesskey="p" rel="prev"} [Next []{.fa
.fa-arrow-circle-right
aria-hidden="true"}](tnsims.html "Tensor Network Simulators"){.btn
.btn-neutral .float-right accesskey="n" rel="next"}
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
