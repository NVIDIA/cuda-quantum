::: wy-grid-for-nav
::: wy-side-scroll
::: {.wy-side-nav-search style="background: #76b900"}
[NVIDIA CUDA-Q](index.html){.icon .icon-home}

::: version
latest
:::

::: {role="search"}
:::
:::

::: {.wy-menu .wy-menu-vertical spy="affix" role="navigation" aria-label="Navigation menu"}
[Contents]{.caption-text}

-   [Quick Start](using/quick_start.html){.reference .internal}
    -   [Install
        CUDA-Q](using/quick_start.html#install-cuda-q){.reference
        .internal}
    -   [Validate your
        Installation](using/quick_start.html#validate-your-installation){.reference
        .internal}
    -   [CUDA-Q
        Academic](using/quick_start.html#cuda-q-academic){.reference
        .internal}
-   [Basics](using/basics/basics.html){.reference .internal}
    -   [What is a CUDA-Q
        Kernel?](using/basics/kernel_intro.html){.reference .internal}
    -   [Building your first CUDA-Q
        Program](using/basics/build_kernel.html){.reference .internal}
    -   [Running your first CUDA-Q
        Program](using/basics/run_kernel.html){.reference .internal}
        -   [Sample](using/basics/run_kernel.html#sample){.reference
            .internal}
        -   [Run](using/basics/run_kernel.html#run){.reference
            .internal}
        -   [Observe](using/basics/run_kernel.html#observe){.reference
            .internal}
        -   [Running on a
            GPU](using/basics/run_kernel.html#running-on-a-gpu){.reference
            .internal}
    -   [Defining targets and customizing
        compilation](using/basics/compile_kernel.html){.reference
        .internal}
        -   [Compiling for built-in
            targets](using/basics/compile_kernel.html#compiling-for-built-in-targets){.reference
            .internal}
        -   [Controlling the optimization level of the
            compiler](using/basics/compile_kernel.html#controlling-the-optimization-level-of-the-compiler){.reference
            .internal}
        -   [Using custom compile targets for finer-grained compilation
            control](using/basics/compile_kernel.html#using-custom-compile-targets-for-finer-grained-compilation-control){.reference
            .internal}
        -   [Customizing all the
            way](using/basics/compile_kernel.html#customizing-all-the-way){.reference
            .internal}
    -   [Troubleshooting](using/basics/troubleshooting.html){.reference
        .internal}
        -   [Debugging and Verbose Simulation
            Output](using/basics/troubleshooting.html#debugging-and-verbose-simulation-output){.reference
            .internal}
        -   [Python
            Stack-Traces](using/basics/troubleshooting.html#python-stack-traces){.reference
            .internal}
        -   [LLVM-based Python
            packages](using/basics/troubleshooting.html#llvm-based-python-packages){.reference
            .internal}
-   [Examples](using/examples/examples.html){.reference .internal}
    -   [Introduction](using/examples/introduction.html){.reference
        .internal}
    -   [Building
        Kernels](using/examples/building_kernels.html){.reference
        .internal}
        -   [Defining
            Kernels](using/examples/building_kernels.html#defining-kernels){.reference
            .internal}
        -   [Initializing
            states](using/examples/building_kernels.html#initializing-states){.reference
            .internal}
        -   [Applying
            Gates](using/examples/building_kernels.html#applying-gates){.reference
            .internal}
        -   [Controlled
            Operations](using/examples/building_kernels.html#controlled-operations){.reference
            .internal}
        -   [Multi-Controlled
            Operations](using/examples/building_kernels.html#multi-controlled-operations){.reference
            .internal}
        -   [Adjoint
            Operations](using/examples/building_kernels.html#adjoint-operations){.reference
            .internal}
        -   [Custom
            Operations](using/examples/building_kernels.html#custom-operations){.reference
            .internal}
        -   [Building Kernels with
            Kernels](using/examples/building_kernels.html#building-kernels-with-kernels){.reference
            .internal}
        -   [Parameterized
            Kernels](using/examples/building_kernels.html#parameterized-kernels){.reference
            .internal}
    -   [Quantum
        Operations](using/examples/quantum_operations.html){.reference
        .internal}
        -   [Quantum
            States](using/examples/quantum_operations.html#quantum-states){.reference
            .internal}
        -   [Quantum
            Gates](using/examples/quantum_operations.html#quantum-gates){.reference
            .internal}
        -   [Measurements](using/examples/quantum_operations.html#measurements){.reference
            .internal}
    -   [Measuring
        Kernels](using/examples/measuring_kernels.html){.reference
        .internal}
        -   [Measurement
            Handles](using/examples/measuring_kernels.html#measurement-handles){.reference
            .internal}
        -   [Mid-circuit Measurement and Conditional
            Logic](using/examples/measuring_kernels.html#mid-circuit-measurement-and-conditional-logic){.reference
            .internal}
    -   [Visualizing
        Kernels](examples/python/visualization.html){.reference
        .internal}
        -   [Qubit
            Visualization](examples/python/visualization.html#Qubit-Visualization){.reference
            .internal}
        -   [Kernel
            Visualization](examples/python/visualization.html#Kernel-Visualization){.reference
            .internal}
    -   [Executing
        Kernels](using/examples/executing_kernels.html){.reference
        .internal}
        -   [Sample](using/examples/executing_kernels.html#sample){.reference
            .internal}
            -   [Sample
                Asynchronous](using/examples/executing_kernels.html#sample-asynchronous){.reference
                .internal}
        -   [Run](using/examples/executing_kernels.html#run){.reference
            .internal}
            -   [Return Custom Data
                Types](using/examples/executing_kernels.html#return-custom-data-types){.reference
                .internal}
            -   [Run
                Asynchronous](using/examples/executing_kernels.html#run-asynchronous){.reference
                .internal}
        -   [Observe](using/examples/executing_kernels.html#observe){.reference
            .internal}
            -   [Observe
                Asynchronous](using/examples/executing_kernels.html#observe-asynchronous){.reference
                .internal}
        -   [Get
            State](using/examples/executing_kernels.html#get-state){.reference
            .internal}
            -   [Get State
                Asynchronous](using/examples/executing_kernels.html#get-state-asynchronous){.reference
                .internal}
    -   [Computing Expectation
        Values](using/examples/expectation_values.html){.reference
        .internal}
        -   [Parallelizing across Multiple
            Processors](using/examples/expectation_values.html#parallelizing-across-multiple-processors){.reference
            .internal}
    -   [Multi-GPU
        Workflows](using/examples/multi_gpu_workflows.html){.reference
        .internal}
        -   [From CPU to
            GPU](using/examples/multi_gpu_workflows.html#from-cpu-to-gpu){.reference
            .internal}
        -   [Pooling the memory of multiple GPUs ([`mgpu`{.code
            .docutils .literal
            .notranslate}]{.pre})](using/examples/multi_gpu_workflows.html#pooling-the-memory-of-multiple-gpus-mgpu){.reference
            .internal}
        -   [Parallel execution over multiple QPUs ([`mqpu`{.code
            .docutils .literal
            .notranslate}]{.pre})](using/examples/multi_gpu_workflows.html#parallel-execution-over-multiple-qpus-mqpu){.reference
            .internal}
            -   [Batching Hamiltonian
                Terms](using/examples/multi_gpu_workflows.html#batching-hamiltonian-terms){.reference
                .internal}
            -   [Circuit
                Batching](using/examples/multi_gpu_workflows.html#circuit-batching){.reference
                .internal}
    -   [Optimizers &
        Gradients](examples/python/optimizers_gradients.html){.reference
        .internal}
        -   [CUDA-Q Optimizer
            Overview](examples/python/optimizers_gradients.html#CUDA-Q-Optimizer-Overview){.reference
            .internal}
            -   [Gradient-Free Optimizers (no gradients
                required):](examples/python/optimizers_gradients.html#Gradient-Free-Optimizers-(no-gradients-required):){.reference
                .internal}
            -   [Gradient-Based Optimizers (require
                gradients):](examples/python/optimizers_gradients.html#Gradient-Based-Optimizers-(require-gradients):){.reference
                .internal}
        -   [1. Built-in CUDA-Q Optimizers and
            Gradients](examples/python/optimizers_gradients.html#1.-Built-in-CUDA-Q-Optimizers-and-Gradients){.reference
            .internal}
            -   [1.1 Adam Optimizer with Parameter
                Configuration](examples/python/optimizers_gradients.html#1.1-Adam-Optimizer-with-Parameter-Configuration){.reference
                .internal}
            -   [1.2 SGD (Stochastic Gradient Descent)
                Optimizer](examples/python/optimizers_gradients.html#1.2-SGD-(Stochastic-Gradient-Descent)-Optimizer){.reference
                .internal}
            -   [1.3 SPSA (Simultaneous Perturbation Stochastic
                Approximation)](examples/python/optimizers_gradients.html#1.3-SPSA-(Simultaneous-Perturbation-Stochastic-Approximation)){.reference
                .internal}
        -   [2. Third-Party
            Optimizers](examples/python/optimizers_gradients.html#2.-Third-Party-Optimizers){.reference
            .internal}
        -   [3. Parallel Parameter Shift
            Gradients](examples/python/optimizers_gradients.html#3.-Parallel-Parameter-Shift-Gradients){.reference
            .internal}
    -   [Noisy
        Simulations](examples/python/noisy_simulations.html){.reference
        .internal}
    -   [Pre-Trajectory Sampling with Batch
        Execution](using/examples/ptsbe.html){.reference .internal}
        -   [Conceptual
            Overview](using/examples/ptsbe.html#conceptual-overview){.reference
            .internal}
        -   [When to Use
            PTSBE](using/examples/ptsbe.html#when-to-use-ptsbe){.reference
            .internal}
        -   [Quick
            Start](using/examples/ptsbe.html#quick-start){.reference
            .internal}
        -   [Usage
            Tutorial](using/examples/ptsbe.html#usage-tutorial){.reference
            .internal}
            -   [Controlling the Number of
                Trajectories](using/examples/ptsbe.html#controlling-the-number-of-trajectories){.reference
                .internal}
            -   [Choosing a Trajectory Sampling
                Strategy](using/examples/ptsbe.html#choosing-a-trajectory-sampling-strategy){.reference
                .internal}
            -   [Shot Allocation
                Strategies](using/examples/ptsbe.html#shot-allocation-strategies){.reference
                .internal}
            -   [Inspecting Execution
                Data](using/examples/ptsbe.html#inspecting-execution-data){.reference
                .internal}
    -   [Detector Error
        Models](using/examples/dem_from_kernel.html){.reference
        .internal}
        -   [DEM
            Options](using/examples/dem_from_kernel.html#dem-options){.reference
            .internal}
        -   [Measurement
            Matrices](using/examples/dem_from_kernel.html#measurement-matrices){.reference
            .internal}
        -   [Limitations](using/examples/dem_from_kernel.html#limitations){.reference
            .internal}
    -   [Rotation Synthesis
        (Clifford+T)](using/examples/rotation_synthesis.html){.reference
        .internal}
        -   [Synthesizing a
            rotation](using/examples/rotation_synthesis.html#synthesizing-a-rotation){.reference
            .internal}
        -   [Estimating the T count of a
            kernel](using/examples/rotation_synthesis.html#estimating-the-t-count-of-a-kernel){.reference
            .internal}
        -   [Choosing
            epsilon](using/examples/rotation_synthesis.html#choosing-epsilon){.reference
            .internal}
        -   [Dependencies](using/examples/rotation_synthesis.html#dependencies){.reference
            .internal}
    -   [Constructing
        Operators](using/examples/operators.html){.reference .internal}
        -   [Constructing Spin
            Operators](using/examples/operators.html#constructing-spin-operators){.reference
            .internal}
        -   [Pauli Words and Exponentiating Pauli
            Words](using/examples/operators.html#pauli-words-and-exponentiating-pauli-words){.reference
            .internal}
    -   [Performance
        Optimizations](examples/python/performance_optimizations.html){.reference
        .internal}
        -   [Gate
            Fusion](examples/python/performance_optimizations.html#Gate-Fusion){.reference
            .internal}
    -   [Using Quantum Hardware
        Providers](using/examples/hardware_providers.html){.reference
        .internal}
        -   [Amazon
            Braket](using/examples/hardware_providers.html#amazon-braket){.reference
            .internal}
        -   [Anyon
            Technologies](using/examples/hardware_providers.html#anyon-technologies){.reference
            .internal}
        -   [Infleqtion](using/examples/hardware_providers.html#infleqtion){.reference
            .internal}
        -   [IonQ](using/examples/hardware_providers.html#ionq){.reference
            .internal}
        -   [IQM](using/examples/hardware_providers.html#iqm){.reference
            .internal}
        -   [OQC](using/examples/hardware_providers.html#oqc){.reference
            .internal}
        -   [ORCA
            Computing](using/examples/hardware_providers.html#orca-computing){.reference
            .internal}
        -   [Pasqal](using/examples/hardware_providers.html#pasqal){.reference
            .internal}
        -   [qBraid](using/examples/hardware_providers.html#qbraid){.reference
            .internal}
        -   [Quantinuum](using/examples/hardware_providers.html#quantinuum){.reference
            .internal}
        -   [Quantum
            Machines](using/examples/hardware_providers.html#quantum-machines){.reference
            .internal}
        -   [QuEra
            Computing](using/examples/hardware_providers.html#quera-computing){.reference
            .internal}
        -   [Scaleway](using/examples/hardware_providers.html#scaleway){.reference
            .internal}
        -   [TII](using/examples/hardware_providers.html#tii){.reference
            .internal}
    -   [When to Use sample vs.
        run](using/examples/sample_vs_run.html){.reference .internal}
        -   [Introduction](using/examples/sample_vs_run.html#introduction){.reference
            .internal}
        -   [Usage
            Guidelines](using/examples/sample_vs_run.html#usage-guidelines){.reference
            .internal}
        -   [What Is Supported with [`sample`{.docutils .literal
            .notranslate}]{.pre}](using/examples/sample_vs_run.html#what-is-supported-with-sample){.reference
            .internal}
        -   [What Is Not Supported with [`sample`{.docutils .literal
            .notranslate}]{.pre}](using/examples/sample_vs_run.html#what-is-not-supported-with-sample){.reference
            .internal}
        -   [How to
            Migrate](using/examples/sample_vs_run.html#how-to-migrate){.reference
            .internal}
            -   [Step 1: Add a return type to the
                kernel](using/examples/sample_vs_run.html#step-1-add-a-return-type-to-the-kernel){.reference
                .internal}
            -   [Step 2: Replace [`sample`{.docutils .literal
                .notranslate}]{.pre} with [`run`{.docutils .literal
                .notranslate}]{.pre}](using/examples/sample_vs_run.html#step-2-replace-sample-with-run){.reference
                .internal}
            -   [Step 3: Update result
                processing](using/examples/sample_vs_run.html#step-3-update-result-processing){.reference
                .internal}
        -   [Migration
            Examples](using/examples/sample_vs_run.html#migration-examples){.reference
            .internal}
            -   [Example 1: Simple conditional
                logic](using/examples/sample_vs_run.html#example-1-simple-conditional-logic){.reference
                .internal}
            -   [Example 2: Returning multiple measurement
                results](using/examples/sample_vs_run.html#example-2-returning-multiple-measurement-results){.reference
                .internal}
            -   [Example 3: Quantum
                teleportation](using/examples/sample_vs_run.html#example-3-quantum-teleportation){.reference
                .internal}
        -   [Additional
            Notes](using/examples/sample_vs_run.html#additional-notes){.reference
            .internal}
    -   [Dynamics
        Examples](using/examples/dynamics_examples.html){.reference
        .internal}
        -   [Python Examples (Jupyter
            Notebooks)](using/examples/dynamics_examples.html#python-examples-jupyter-notebooks){.reference
            .internal}
            -   [Introduction to CUDA-Q Dynamics (Jaynes-Cummings
                Model)](examples/python/dynamics/dynamics_intro_1.html){.reference
                .internal}
            -   [Introduction to CUDA-Q Dynamics (Time Dependent
                Hamiltonians)](examples/python/dynamics/dynamics_intro_2.html){.reference
                .internal}
            -   [Superconducting
                Qubits](examples/python/dynamics/superconducting.html){.reference
                .internal}
            -   [Spin
                Qubits](examples/python/dynamics/spinqubits.html){.reference
                .internal}
            -   [Trapped Ion
                Qubits](examples/python/dynamics/iontrap.html){.reference
                .internal}
            -   [Control](examples/python/dynamics/control.html){.reference
                .internal}
        -   [C++
            Examples](using/examples/dynamics_examples.html#c-examples){.reference
            .internal}
            -   [Introduction: Single Qubit
                Dynamics](using/examples/dynamics_examples.html#introduction-single-qubit-dynamics){.reference
                .internal}
            -   [Introduction: Cavity QED (Jaynes-Cummings
                Model)](using/examples/dynamics_examples.html#introduction-cavity-qed-jaynes-cummings-model){.reference
                .internal}
            -   [Superconducting Qubits: Cross-Resonance
                Gate](using/examples/dynamics_examples.html#superconducting-qubits-cross-resonance-gate){.reference
                .internal}
            -   [Spin Qubits: Heisenberg Spin
                Chain](using/examples/dynamics_examples.html#spin-qubits-heisenberg-spin-chain){.reference
                .internal}
            -   [Control: Driven
                Qubit](using/examples/dynamics_examples.html#control-driven-qubit){.reference
                .internal}
            -   [State
                Batching](using/examples/dynamics_examples.html#state-batching){.reference
                .internal}
            -   [Numerical
                Integrators](using/examples/dynamics_examples.html#numerical-integrators){.reference
                .internal}
-   [Applications](using/applications.html){.reference .internal}
    -   [Multi-reference Quantum Krylov Algorithm - [\\(H_2\\)]{.math
        .notranslate .nohighlight}
        Molecule](applications/python/krylov.html){.reference .internal}
        -   [Setup](applications/python/krylov.html#Setup){.reference
            .internal}
        -   [Computing the matrix
            elements](applications/python/krylov.html#Computing-the-matrix-elements){.reference
            .internal}
        -   [Determining the ground state energy of the
            subspace](applications/python/krylov.html#Determining-the-ground-state-energy-of-the-subspace){.reference
            .internal}
    -   [Quantum-Selected Configuration Interaction
        (QSCI)](applications/python/qsci.html){.reference .internal}
        -   [0. Problem
            definition](applications/python/qsci.html#0.-Problem-definition){.reference
            .internal}
        -   [1. Prepare an Approximate Quantum
            State](applications/python/qsci.html#1.-Prepare-an-Approximate-Quantum-State){.reference
            .internal}
        -   [2 Quantum Sampling to Select
            Configuration](applications/python/qsci.html#2-Quantum-Sampling-to-Select-Configuration){.reference
            .internal}
        -   [3. Classical Diagonalization on the Selected
            Subspace](applications/python/qsci.html#3.-Classical-Diagonalization-on-the-Selected-Subspace){.reference
            .internal}
        -   [5. Compare
            results](applications/python/qsci.html#5.-Compare-results){.reference
            .internal}
        -   [Reference](applications/python/qsci.html#Reference){.reference
            .internal}
    -   [Using the Hadamard Test to Determine Quantum Krylov Subspace
        Decomposition Matrix
        Elements](applications/python/hadamard_test.html){.reference
        .internal}
        -   [Numerical result as a
            reference:](applications/python/hadamard_test.html#Numerical-result-as-a-reference:){.reference
            .internal}
        -   [Using [`Sample`{.docutils .literal .notranslate}]{.pre} to
            perform the Hadamard
            test](applications/python/hadamard_test.html#Using-Sample-to-perform-the-Hadamard-test){.reference
            .internal}
        -   [Multi-GPU evaluation of QKSD matrix elements using the
            Hadamard
            Test](applications/python/hadamard_test.html#Multi-GPU-evaluation-of-QKSD-matrix-elements-using-the-Hadamard-Test){.reference
            .internal}
            -   [Classically Diagonalize the Subspace
                Matrix](applications/python/hadamard_test.html#Classically-Diagonalize-the-Subspace-Matrix){.reference
                .internal}
    -   [Spin-Hamiltonian Simulation Using
        CUDA-Q](applications/python/hamiltonian_simulation.html){.reference
        .internal}
        -   [Introduction](applications/python/hamiltonian_simulation.html#Introduction){.reference
            .internal}
            -   [Heisenberg
                Hamiltonian](applications/python/hamiltonian_simulation.html#Heisenberg-Hamiltonian){.reference
                .internal}
            -   [Transverse Field Ising Model
                (TFIM)](applications/python/hamiltonian_simulation.html#Transverse-Field-Ising-Model-(TFIM)){.reference
                .internal}
            -   [Time Evolution and Trotter
                Decomposition](applications/python/hamiltonian_simulation.html#Time-Evolution-and-Trotter-Decomposition){.reference
                .internal}
        -   [Key
            steps](applications/python/hamiltonian_simulation.html#Key-steps){.reference
            .internal}
            -   [1. Prepare initial
                state](applications/python/hamiltonian_simulation.html#1.-Prepare-initial-state){.reference
                .internal}
            -   [2. Hamiltonian
                Trotterization](applications/python/hamiltonian_simulation.html#2.-Hamiltonian-Trotterization){.reference
                .internal}
            -   [3. [`Compute`{.docutils .literal
                .notranslate}]{.pre}` `{.docutils .literal
                .notranslate}[`overlap`{.docutils .literal
                .notranslate}]{.pre}](applications/python/hamiltonian_simulation.html#3.-Compute-overlap){.reference
                .internal}
            -   [4. Construct Heisenberg
                Hamiltonian](applications/python/hamiltonian_simulation.html#4.-Construct-Heisenberg-Hamiltonian){.reference
                .internal}
            -   [5. Construct TFIM
                Hamiltonian](applications/python/hamiltonian_simulation.html#5.-Construct-TFIM-Hamiltonian){.reference
                .internal}
            -   [6. Extract coefficients and Pauli
                words](applications/python/hamiltonian_simulation.html#6.-Extract-coefficients-and-Pauli-words){.reference
                .internal}
        -   [Main
            code](applications/python/hamiltonian_simulation.html#Main-code){.reference
            .internal}
        -   [Visualization of probablity over
            time](applications/python/hamiltonian_simulation.html#Visualization-of-probablity-over-time){.reference
            .internal}
        -   [Expectation value over
            time:](applications/python/hamiltonian_simulation.html#Expectation-value-over-time:){.reference
            .internal}
        -   [Visualization of expectation over
            time](applications/python/hamiltonian_simulation.html#Visualization-of-expectation-over-time){.reference
            .internal}
        -   [Additional
            information](applications/python/hamiltonian_simulation.html#Additional-information){.reference
            .internal}
        -   [Relevant
            references](applications/python/hamiltonian_simulation.html#Relevant-references){.reference
            .internal}
    -   [Quantum
        Volume](applications/python/quantum_volume.html){.reference
        .internal}
    -   [Readout Error
        Mitigation](applications/python/readout_error_mitigation.html){.reference
        .internal}
        -   [Inverse confusion matrix from single-qubit noise
            model](applications/python/readout_error_mitigation.html#Inverse-confusion-matrix-from-single-qubit-noise-model){.reference
            .internal}
        -   [Inverse confusion matrix from k local confusion
            matrices](applications/python/readout_error_mitigation.html#Inverse-confusion-matrix-from-k-local-confusion-matrices){.reference
            .internal}
        -   [Inverse of full confusion
            matrix](applications/python/readout_error_mitigation.html#Inverse-of-full-confusion-matrix){.reference
            .internal}
    -   [Quantum Enhanced Auxiliary Field Quantum Monte
        Carlo](applications/python/afqmc.html){.reference .internal}
        -   [Hamiltonian preparation for
            VQE](applications/python/afqmc.html#Hamiltonian-preparation-for-VQE){.reference
            .internal}
        -   [Run VQE with
            CUDA-Q](applications/python/afqmc.html#Run-VQE-with-CUDA-Q){.reference
            .internal}
        -   [Auxiliary Field Quantum Monte Carlo
            (AFQMC)](applications/python/afqmc.html#Auxiliary-Field-Quantum-Monte-Carlo-(AFQMC)){.reference
            .internal}
        -   [Preparation of the molecular
            Hamiltonian](applications/python/afqmc.html#Preparation-of-the-molecular-Hamiltonian){.reference
            .internal}
        -   [Preparation of the trial wave
            function](applications/python/afqmc.html#Preparation-of-the-trial-wave-function){.reference
            .internal}
        -   [Setup of the AFQMC
            parameters](applications/python/afqmc.html#Setup-of-the-AFQMC-parameters){.reference
            .internal}
    -   [Factoring Integers With Shor's
        Algorithm](applications/python/shors.html){.reference .internal}
        -   [Shor's
            algorithm](applications/python/shors.html#Shor's-algorithm){.reference
            .internal}
            -   [Solving the order-finding problem
                classically](applications/python/shors.html#Solving-the-order-finding-problem-classically){.reference
                .internal}
            -   [Solving the order-finding problem with a quantum
                algorithm](applications/python/shors.html#Solving-the-order-finding-problem-with-a-quantum-algorithm){.reference
                .internal}
            -   [Determining the order from the measurement results of
                the phase
                kernel](applications/python/shors.html#Determining-the-order-from-the-measurement-results-of-the-phase-kernel){.reference
                .internal}
            -   [Postscript](applications/python/shors.html#Postscript){.reference
                .internal}
    -   [Generating the electronic
        Hamiltonian](applications/python/generate_fermionic_ham.html){.reference
        .internal}
        -   [Second Quantized
            formulation.](applications/python/generate_fermionic_ham.html#Second-Quantized-formulation.){.reference
            .internal}
            -   [Computational
                Implementation](applications/python/generate_fermionic_ham.html#Computational-Implementation){.reference
                .internal}
            -   [(a) Generate the molecular Hamiltonian using Restricted
                Hartree Fock molecular
                orbitals](applications/python/generate_fermionic_ham.html#(a)-Generate-the-molecular-Hamiltonian-using-Restricted-Hartree-Fock-molecular-orbitals){.reference
                .internal}
            -   [(b) Generate the molecular Hamiltonian using
                Unrestricted Hartree Fock molecular
                orbitals](applications/python/generate_fermionic_ham.html#(b)-Generate-the-molecular-Hamiltonian-using-Unrestricted-Hartree-Fock-molecular-orbitals){.reference
                .internal}
            -   [(a) Generate the active space hamiltonian using RHF
                molecular
                orbitals.](applications/python/generate_fermionic_ham.html#(a)-Generate-the-active-space-hamiltonian-using-RHF-molecular-orbitals.){.reference
                .internal}
            -   [(b) Generate the active space Hamiltonian using the
                natural orbitals computed from MP2
                simulation](applications/python/generate_fermionic_ham.html#(b)-Generate-the-active-space-Hamiltonian-using-the-natural-orbitals-computed-from-MP2-simulation){.reference
                .internal}
            -   [(c) Generate the active space Hamiltonian computed from
                the CASSCF molecular
                orbitals](applications/python/generate_fermionic_ham.html#(c)-Generate-the-active-space-Hamiltonian-computed-from-the-CASSCF-molecular-orbitals){.reference
                .internal}
            -   [(d) Generate the electronic Hamiltonian using
                ROHF](applications/python/generate_fermionic_ham.html#(d)-Generate-the-electronic-Hamiltonian-using-ROHF){.reference
                .internal}
            -   [(e) Generate electronic Hamiltonian using
                UHF](applications/python/generate_fermionic_ham.html#(e)-Generate-electronic-Hamiltonian-using-UHF){.reference
                .internal}
    -   [The UCCSD Wavefunction
        ansatz](applications/python/uccsd_wf_ansatz.html){.reference
        .internal}
        -   [What is
            UCCSD?](applications/python/uccsd_wf_ansatz.html#What-is-UCCSD?){.reference
            .internal}
        -   [Implementation in Quantum
            Computing](applications/python/uccsd_wf_ansatz.html#Implementation-in-Quantum-Computing){.reference
            .internal}
        -   [Run
            VQE](applications/python/uccsd_wf_ansatz.html#Run-VQE){.reference
            .internal}
        -   [Challenges and
            consideration](applications/python/uccsd_wf_ansatz.html#Challenges-and-consideration){.reference
            .internal}
    -   [Approximate State Preparation using MPS Sequential
        Encoding](applications/python/mps_encoding.html){.reference
        .internal}
        -   [Ran's
            approach](applications/python/mps_encoding.html#Ran's-approach){.reference
            .internal}
    -   [Sample-Based Krylov Quantum Diagonalization
        (SKQD)](applications/python/skqd.html){.reference .internal}
        -   [Why
            SKQD?](applications/python/skqd.html#Why-SKQD?){.reference
            .internal}
        -   [Understanding Krylov
            Subspaces](applications/python/skqd.html#Understanding-Krylov-Subspaces){.reference
            .internal}
            -   [What is a Krylov
                Subspace?](applications/python/skqd.html#What-is-a-Krylov-Subspace?){.reference
                .internal}
            -   [The SKQD
                Algorithm](applications/python/skqd.html#The-SKQD-Algorithm){.reference
                .internal}
        -   [Problem Setup: 22-Qubit Heisenberg
            Model](applications/python/skqd.html#Problem-Setup:-22-Qubit-Heisenberg-Model){.reference
            .internal}
        -   [Krylov State Generation via Repeated
            Evolution](applications/python/skqd.html#Krylov-State-Generation-via-Repeated-Evolution){.reference
            .internal}
        -   [Quantum Measurements and
            Sampling](applications/python/skqd.html#Quantum-Measurements-and-Sampling){.reference
            .internal}
            -   [The Sampling
                Process](applications/python/skqd.html#The-Sampling-Process){.reference
                .internal}
        -   [Classical Post-Processing and
            Diagonalization](applications/python/skqd.html#Classical-Post-Processing-and-Diagonalization){.reference
            .internal}
            -   [Matrix Construction
                Details](applications/python/skqd.html#Matrix-Construction-Details){.reference
                .internal}
            -   [Approach 1: GPU-Vectorized CSR Sparse
                Matrix](applications/python/skqd.html#Approach-1:-GPU-Vectorized-CSR-Sparse-Matrix){.reference
                .internal}
            -   [Approach 2: Matrix-Free Lanczos via
                [`distributed_eigsh`{.docutils .literal
                .notranslate}]{.pre}](applications/python/skqd.html#Approach-2:-Matrix-Free-Lanczos-via-distributed_eigsh){.reference
                .internal}
        -   [Results Analysis and
            Convergence](applications/python/skqd.html#Results-Analysis-and-Convergence){.reference
            .internal}
            -   [What to
                Expect:](applications/python/skqd.html#What-to-Expect:){.reference
                .internal}
        -   [Postprocessing Acceleration: CSR matrix approach, single
            GPU vs
            CPU](applications/python/skqd.html#Postprocessing-Acceleration:-CSR-matrix-approach,-single-GPU-vs-CPU){.reference
            .internal}
        -   [Postprocessing Scale-Up and Scale-Out: Linear Operator
            Approach, Multi-GPU
            Multi-Node](applications/python/skqd.html#Postprocessing-Scale-Up-and-Scale-Out:-Linear-Operator-Approach,-Multi-GPU-Multi-Node){.reference
            .internal}
            -   [Saving Hamiltonian
                Data](applications/python/skqd.html#Saving-Hamiltonian-Data){.reference
                .internal}
            -   [Running the Distributed
                Solver](applications/python/skqd.html#Running-the-Distributed-Solver){.reference
                .internal}
        -   [Summary](applications/python/skqd.html#Summary){.reference
            .internal}
    -   [Entanglement Accelerates Quantum
        Simulation](applications/python/entanglement_acc_hamiltonian_simulation.html){.reference
        .internal}
        -   [2. Model
            Definition](applications/python/entanglement_acc_hamiltonian_simulation.html#2.-Model-Definition){.reference
            .internal}
            -   [2.1 Initial product
                state](applications/python/entanglement_acc_hamiltonian_simulation.html#2.1-Initial-product-state){.reference
                .internal}
            -   [2.2 QIMF
                Hamiltonian](applications/python/entanglement_acc_hamiltonian_simulation.html#2.2-QIMF-Hamiltonian){.reference
                .internal}
            -   [2.3 First-Order Trotter Formula
                (PF1)](applications/python/entanglement_acc_hamiltonian_simulation.html#2.3-First-Order-Trotter-Formula-(PF1)){.reference
                .internal}
            -   [2.4 PF1 step for the QIMF
                partition](applications/python/entanglement_acc_hamiltonian_simulation.html#2.4-PF1-step-for-the-QIMF-partition){.reference
                .internal}
            -   [2.5 Hamiltonian
                helpers](applications/python/entanglement_acc_hamiltonian_simulation.html#2.5-Hamiltonian-helpers){.reference
                .internal}
        -   [3. Entanglement
            metrics](applications/python/entanglement_acc_hamiltonian_simulation.html#3.-Entanglement-metrics){.reference
            .internal}
        -   [4. Simulation
            workflow](applications/python/entanglement_acc_hamiltonian_simulation.html#4.-Simulation-workflow){.reference
            .internal}
            -   [4.1 Single-step Trotter
                error](applications/python/entanglement_acc_hamiltonian_simulation.html#4.1-Single-step-Trotter-error){.reference
                .internal}
            -   [4.2 Dual trajectory
                update](applications/python/entanglement_acc_hamiltonian_simulation.html#4.2-Dual-trajectory-update){.reference
                .internal}
        -   [5. Reproducing the paper's Figure
            1a](applications/python/entanglement_acc_hamiltonian_simulation.html#5.-Reproducing-the-paper’s-Figure-1a){.reference
            .internal}
            -   [5.1 Visualising the joint
                behaviour](applications/python/entanglement_acc_hamiltonian_simulation.html#5.1-Visualising-the-joint-behaviour){.reference
                .internal}
            -   [5.2 Interpreting the
                result](applications/python/entanglement_acc_hamiltonian_simulation.html#5.2-Interpreting-the-result){.reference
                .internal}
        -   [6. References and further
            reading](applications/python/entanglement_acc_hamiltonian_simulation.html#6.-References-and-further-reading){.reference
            .internal}
    -   [Pre-Trajectory Sampling with Batch Execution
        (PTSBE)](applications/python/ptsbe.html){.reference .internal}
        -   [Set up the
            environment](applications/python/ptsbe.html#Set-up-the-environment){.reference
            .internal}
        -   [Define the circuit and noise
            model](applications/python/ptsbe.html#Define-the-circuit-and-noise-model){.reference
            .internal}
            -   [Inline noise with [`apply_noise`{.docutils .literal
                .notranslate}]{.pre}](applications/python/ptsbe.html#Inline-noise-with-apply_noise){.reference
                .internal}
        -   [Run PTSBE
            sampling](applications/python/ptsbe.html#Run-PTSBE-sampling){.reference
            .internal}
            -   [Larger circuit for execution
                data](applications/python/ptsbe.html#Larger-circuit-for-execution-data){.reference
                .internal}
        -   [Inspecting trajectories with execution
            data](applications/python/ptsbe.html#Inspecting-trajectories-with-execution-data){.reference
            .internal}
        -   [Performance of PTSBE vs standard noisy
            sampling](applications/python/ptsbe.html#Performance-of-PTSBE-vs-standard-noisy-sampling){.reference
            .internal}
-   [Backends](using/backends/backends.html){.reference .internal}
    -   [Circuit Simulation](using/backends/simulators.html){.reference
        .internal}
        -   [State Vector
            Simulators](using/backends/sims/svsims.html){.reference
            .internal}
            -   [CPU](using/backends/sims/svsims.html#cpu){.reference
                .internal}
            -   [Single-GPU](using/backends/sims/svsims.html#single-gpu){.reference
                .internal}
            -   [Multi-GPU
                multi-node](using/backends/sims/svsims.html#multi-gpu-multi-node){.reference
                .internal}
        -   [Tensor Network
            Simulators](using/backends/sims/tnsims.html){.reference
            .internal}
            -   [Multi-GPU
                multi-node](using/backends/sims/tnsims.html#multi-gpu-multi-node){.reference
                .internal}
            -   [Matrix product
                state](using/backends/sims/tnsims.html#matrix-product-state){.reference
                .internal}
            -   [Fermioniq](using/backends/sims/tnsims.html#fermioniq){.reference
                .internal}
        -   [Multi-QPU
            Simulators](using/backends/sims/mqpusims.html){.reference
            .internal}
            -   [Simulate Multiple QPUs in
                Parallel](using/backends/sims/mqpusims.html#simulate-multiple-qpus-in-parallel){.reference
                .internal}
            -   [Multi-QPU with Multi-Node Multi-GPU
                Backends](using/backends/sims/mqpusims.html#multi-qpu-with-multi-node-multi-gpu-backends){.reference
                .internal}
        -   [Noisy
            Simulators](using/backends/sims/noisy.html){.reference
            .internal}
            -   [Trajectory Noisy
                Simulation](using/backends/sims/noisy.html#trajectory-noisy-simulation){.reference
                .internal}
            -   [Density
                Matrix](using/backends/sims/noisy.html#density-matrix){.reference
                .internal}
            -   [Stim](using/backends/sims/noisy.html#stim){.reference
                .internal}
            -   [[`cuStabilizer`{.docutils .literal
                .notranslate}]{.pre}](using/backends/sims/noisy.html#custabilizer){.reference
                .internal}
        -   [Photonics
            Simulators](using/backends/sims/photonics.html){.reference
            .internal}
            -   [orca-photonics](using/backends/sims/photonics.html#orca-photonics){.reference
                .internal}
    -   [Quantum Hardware
        (QPUs)](using/backends/hardware.html){.reference .internal}
        -   [Ion Trap
            QPUs](using/backends/hardware/iontrap.html){.reference
            .internal}
            -   [IonQ](using/backends/hardware/iontrap.html#ionq){.reference
                .internal}
            -   [Quantinuum](using/backends/hardware/iontrap.html#quantinuum){.reference
                .internal}
        -   [Superconducting
            QPUs](using/backends/hardware/superconducting.html){.reference
            .internal}
            -   [Anyon Technologies/Anyon
                Computing](using/backends/hardware/superconducting.html#anyon-technologies-anyon-computing){.reference
                .internal}
            -   [IQM](using/backends/hardware/superconducting.html#iqm){.reference
                .internal}
            -   [OQC](using/backends/hardware/superconducting.html#oqc){.reference
                .internal}
            -   [TII](using/backends/hardware/superconducting.html#tii){.reference
                .internal}
        -   [Neutral Atom
            QPUs](using/backends/hardware/neutralatom.html){.reference
            .internal}
            -   [Infleqtion](using/backends/hardware/neutralatom.html#infleqtion){.reference
                .internal}
            -   [Pasqal](using/backends/hardware/neutralatom.html#pasqal){.reference
                .internal}
            -   [QuEra
                Computing](using/backends/hardware/neutralatom.html#quera-computing){.reference
                .internal}
        -   [Photonic
            QPUs](using/backends/hardware/photonic.html){.reference
            .internal}
            -   [ORCA
                Computing](using/backends/hardware/photonic.html#orca-computing){.reference
                .internal}
        -   [Quantum Control
            Systems](using/backends/hardware/qcontrol.html){.reference
            .internal}
            -   [Quantum
                Machines](using/backends/hardware/qcontrol.html#quantum-machines){.reference
                .internal}
    -   [Dynamics
        Simulation](using/backends/dynamics_backends.html){.reference
        .internal}
    -   [Cloud](using/backends/cloud.html){.reference .internal}
        -   [Amazon Braket
            (braket)](using/backends/cloud/braket.html){.reference
            .internal}
            -   [Setting
                Credentials](using/backends/cloud/braket.html#setting-credentials){.reference
                .internal}
            -   [Submitting](using/backends/cloud/braket.html#submitting){.reference
                .internal}
        -   [Scaleway QaaS
            (scaleway)](using/backends/cloud/scaleway.html){.reference
            .internal}
            -   [Setting
                Credentials](using/backends/cloud/scaleway.html#setting-credentials){.reference
                .internal}
            -   [Submitting](using/backends/cloud/scaleway.html#submitting){.reference
                .internal}
            -   [Manage your QPU
                session](using/backends/cloud/scaleway.html#manage-your-qpu-session){.reference
                .internal}
        -   [qBraid](using/backends/cloud/qbraid.html){.reference
            .internal}
            -   [Setting
                Credentials](using/backends/cloud/qbraid.html#setting-credentials){.reference
                .internal}
            -   [Submitting](using/backends/cloud/qbraid.html#submitting){.reference
                .internal}
-   [Dynamics](using/dynamics.html){.reference .internal}
    -   [Quick Start](using/dynamics.html#quick-start){.reference
        .internal}
    -   [Operator](using/dynamics.html#operator){.reference .internal}
    -   [Time-Dependent
        Dynamics](using/dynamics.html#time-dependent-dynamics){.reference
        .internal}
    -   [Super-operator
        Representation](using/dynamics.html#super-operator-representation){.reference
        .internal}
    -   [Numerical
        Integrators](using/dynamics.html#numerical-integrators){.reference
        .internal}
    -   [Batch
        simulation](using/dynamics.html#batch-simulation){.reference
        .internal}
    -   [Multi-GPU Multi-Node
        Execution](using/dynamics.html#multi-gpu-multi-node-execution){.reference
        .internal}
    -   [Examples](using/dynamics.html#examples){.reference .internal}
-   [Realtime](using/realtime.html){.reference .internal}
    -   [Architecture](using/realtime/architecture.html){.reference
        .internal}
        -   [Vocabulary](using/realtime/architecture.html#vocabulary){.reference
            .internal}
        -   [RPC over
            RDMA](using/realtime/architecture.html#rpc-over-rdma){.reference
            .internal}
        -   [Two data
            paths](using/realtime/architecture.html#two-data-paths){.reference
            .internal}
            -   [From the CPU path to the
                GPU](using/realtime/architecture.html#from-the-cpu-path-to-the-gpu){.reference
                .internal}
        -   [The two Realtime layers and their
            roles](using/realtime/architecture.html#the-two-realtime-layers-and-their-roles){.reference
            .internal}
            -   [RPC protocol and handler
                convention](using/realtime/architecture.html#rpc-protocol-and-handler-convention){.reference
                .internal}
        -   [Worker
            modes](using/realtime/architecture.html#worker-modes){.reference
            .internal}
            -   [When to use
                which](using/realtime/architecture.html#when-to-use-which){.reference
                .internal}
            -   [Three-worker
                model](using/realtime/architecture.html#three-worker-model){.reference
                .internal}
            -   [Unified
                worker](using/realtime/architecture.html#unified-worker){.reference
                .internal}
    -   [Installation](using/realtime/installation.html){.reference
        .internal}
        -   [Prerequisites](using/realtime/installation.html#prerequisites){.reference
            .internal}
        -   [HSB FPGA IP core and RFSoC
            bit-file](using/realtime/installation.html#hsb-fpga-ip-core-and-rfsoc-bit-file){.reference
            .internal}
        -   [Setup](using/realtime/installation.html#setup){.reference
            .internal}
        -   [Building an
            Application](using/realtime/installation.html#building-an-application){.reference
            .internal}
        -   [Latency
            Measurement](using/realtime/installation.html#latency-measurement){.reference
            .internal}
    -   [Host API](using/realtime/host.html){.reference .internal}
        -   [Host API
            Overview](using/realtime/host.html#host-api-overview){.reference
            .internal}
        -   [Manager and Dispatcher
            Topology](using/realtime/host.html#manager-and-dispatcher-topology){.reference
            .internal}
        -   [Wiring bridge and
            dispatcher](using/realtime/host.html#wiring-bridge-and-dispatcher){.reference
            .internal}
        -   [Handlers and Function
            IDs](using/realtime/host.html#handlers-and-function-ids){.reference
            .internal}
            -   [Handler registration
                example](using/realtime/host.html#handler-registration-example){.reference
                .internal}
            -   [Multi-Argument Handler registration
                example](using/realtime/host.html#multi-argument-handler-registration-example){.reference
                .internal}
            -   [Handler calling
                convention](using/realtime/host.html#handler-calling-convention){.reference
                .internal}
        -   [CUDA Graph Dispatch
            Mode](using/realtime/host.html#cuda-graph-dispatch-mode){.reference
            .internal}
            -   [Requirements](using/realtime/host.html#requirements){.reference
                .internal}
            -   [Graph-Based Dispatch
                API](using/realtime/host.html#graph-based-dispatch-api){.reference
                .internal}
            -   [Graph Handler Setup
                Example](using/realtime/host.html#graph-handler-setup-example){.reference
                .internal}
            -   [Graph Capture and
                Instantiation](using/realtime/host.html#graph-capture-and-instantiation){.reference
                .internal}
            -   [When to Use Graph
                Dispatch](using/realtime/host.html#when-to-use-graph-dispatch){.reference
                .internal}
            -   [Graph vs Device Call
                Dispatch](using/realtime/host.html#graph-vs-device-call-dispatch){.reference
                .internal}
        -   [Host Dispatch Path
            (HOST_CALL)](using/realtime/host.html#host-dispatch-path-host-call){.reference
            .internal}
            -   [When to Use the Host
                Path](using/realtime/host.html#when-to-use-the-host-path){.reference
                .internal}
            -   [Host Path
                Architecture](using/realtime/host.html#host-path-architecture){.reference
                .internal}
            -   [TX Flag
                States](using/realtime/host.html#tx-flag-states){.reference
                .internal}
            -   [Ring Buffer Slot
                Helpers](using/realtime/host.html#ring-buffer-slot-helpers){.reference
                .internal}
    -   [Messaging Protocol](using/realtime/protocol.html){.reference
        .internal}
        -   [Scope](using/realtime/protocol.html#scope){.reference
            .internal}
        -   [RPC Header /
            Response](using/realtime/protocol.html#rpc-header-response){.reference
            .internal}
        -   [Request ID
            Semantics](using/realtime/protocol.html#request-id-semantics){.reference
            .internal}
        -   [[`PTP`{.docutils .literal .notranslate}]{.pre} Timestamp
            Semantics](using/realtime/protocol.html#ptp-timestamp-semantics){.reference
            .internal}
        -   [Function ID
            Semantics](using/realtime/protocol.html#function-id-semantics){.reference
            .internal}
        -   [Schema and Payload
            Interpretation](using/realtime/protocol.html#schema-and-payload-interpretation){.reference
            .internal}
            -   [Type
                System](using/realtime/protocol.html#type-system){.reference
                .internal}
        -   [Payload
            Encoding](using/realtime/protocol.html#payload-encoding){.reference
            .internal}
            -   [Single-Argument
                Payloads](using/realtime/protocol.html#single-argument-payloads){.reference
                .internal}
            -   [Multi-Argument
                Payloads](using/realtime/protocol.html#multi-argument-payloads){.reference
                .internal}
            -   [Size
                Constraints](using/realtime/protocol.html#size-constraints){.reference
                .internal}
            -   [Encoding
                Examples](using/realtime/protocol.html#encoding-examples){.reference
                .internal}
            -   [Bit-Packed Data
                Encoding](using/realtime/protocol.html#bit-packed-data-encoding){.reference
                .internal}
            -   [Multi-Bit Measurement
                Encoding](using/realtime/protocol.html#multi-bit-measurement-encoding){.reference
                .internal}
            -   [Building and Sending an RPC
                Message](using/realtime/protocol.html#building-and-sending-an-rpc-message){.reference
                .internal}
        -   [Response
            Encoding](using/realtime/protocol.html#response-encoding){.reference
            .internal}
            -   [Single-Result
                Response](using/realtime/protocol.html#single-result-response){.reference
                .internal}
            -   [Multi-Result
                Response](using/realtime/protocol.html#multi-result-response){.reference
                .internal}
            -   [Status
                Codes](using/realtime/protocol.html#status-codes){.reference
                .internal}
            -   [Reading the
                Response](using/realtime/protocol.html#reading-the-response){.reference
                .internal}
        -   [QEC-Specific
            Usage](using/realtime/protocol.html#qec-specific-usage){.reference
            .internal}
    -   [Device Call
        Channels](using/realtime/device_call.html){.reference .internal}
        -   [The [`device_call`{.docutils .literal .notranslate}]{.pre}
            model](using/realtime/device_call.html#the-device-call-model){.reference
            .internal}
        -   [Selecting a
            channel](using/realtime/device_call.html#selecting-a-channel){.reference
            .internal}
        -   [Extending an in-process
            service](using/realtime/device_call.html#extending-an-in-process-service){.reference
            .internal}
        -   [The [`cpu_roce`{.docutils .literal .notranslate}]{.pre}
            channel](using/realtime/device_call.html#the-cpu-roce-channel){.reference
            .internal}
            -   [Wire pattern
                (FPGA-compatible)](using/realtime/device_call.html#wire-pattern-fpga-compatible){.reference
                .internal}
            -   [Connection
                setup](using/realtime/device_call.html#connection-setup){.reference
                .internal}
            -   [Running
                it](using/realtime/device_call.html#running-it){.reference
                .internal}
            -   [Test
                harness](using/realtime/device_call.html#test-harness){.reference
                .internal}
-   [CUDA-Q QEC](using/cudaq-qec/cudaq-qec.html){.reference .internal}
-   [CUDA-Q
    Algorithms](using/cudaq-algorithms/cudaq-algorithms.html){.reference
    .internal}
-   [Installation](using/install/install.html){.reference .internal}
    -   [Local
        Installation](using/install/local_installation.html){.reference
        .internal}
        -   [Introduction](using/install/local_installation.html#introduction){.reference
            .internal}
            -   [Docker](using/install/local_installation.html#docker){.reference
                .internal}
            -   [Known Blackwell
                Issues](using/install/local_installation.html#known-blackwell-issues){.reference
                .internal}
            -   [Singularity](using/install/local_installation.html#singularity){.reference
                .internal}
            -   [Python
                wheels](using/install/local_installation.html#python-wheels){.reference
                .internal}
            -   [Pre-built
                binaries](using/install/local_installation.html#pre-built-binaries){.reference
                .internal}
        -   [Development with VS
            Code](using/install/local_installation.html#development-with-vs-code){.reference
            .internal}
            -   [Using a Docker
                container](using/install/local_installation.html#using-a-docker-container){.reference
                .internal}
            -   [Using a Singularity
                container](using/install/local_installation.html#using-a-singularity-container){.reference
                .internal}
        -   [Connecting to a Remote
            Host](using/install/local_installation.html#connecting-to-a-remote-host){.reference
            .internal}
            -   [Developing with Remote
                Tunnels](using/install/local_installation.html#developing-with-remote-tunnels){.reference
                .internal}
            -   [Remote Access via
                SSH](using/install/local_installation.html#remote-access-via-ssh){.reference
                .internal}
        -   [DGX
            Cloud](using/install/local_installation.html#dgx-cloud){.reference
            .internal}
            -   [Get
                Started](using/install/local_installation.html#get-started){.reference
                .internal}
            -   [Use
                JupyterLab](using/install/local_installation.html#use-jupyterlab){.reference
                .internal}
            -   [Use VS
                Code](using/install/local_installation.html#use-vs-code){.reference
                .internal}
        -   [Additional CUDA
            Tools](using/install/local_installation.html#additional-cuda-tools){.reference
            .internal}
            -   [Installation via
                PyPI](using/install/local_installation.html#installation-via-pypi){.reference
                .internal}
            -   [Installation In Container
                Images](using/install/local_installation.html#installation-in-container-images){.reference
                .internal}
            -   [Installing Pre-built
                Binaries](using/install/local_installation.html#installing-pre-built-binaries){.reference
                .internal}
        -   [Distributed Computing with
            MPI](using/install/local_installation.html#distributed-computing-with-mpi){.reference
            .internal}
        -   [Updating
            CUDA-Q](using/install/local_installation.html#updating-cuda-q){.reference
            .internal}
        -   [Dependencies and
            Compatibility](using/install/local_installation.html#dependencies-and-compatibility){.reference
            .internal}
            -   [Dynamic linking to GMP and
                MPFR](using/install/local_installation.html#dynamic-linking-to-gmp-and-mpfr){.reference
                .internal}
        -   [Next
            Steps](using/install/local_installation.html#next-steps){.reference
            .internal}
    -   [Data Center
        Installation](using/install/data_center_install.html){.reference
        .internal}
        -   [Prerequisites](using/install/data_center_install.html#prerequisites){.reference
            .internal}
        -   [Build
            Dependencies](using/install/data_center_install.html#build-dependencies){.reference
            .internal}
            -   [CUDA](using/install/data_center_install.html#cuda){.reference
                .internal}
            -   [Toolchain](using/install/data_center_install.html#toolchain){.reference
                .internal}
        -   [Building
            CUDA-Q](using/install/data_center_install.html#building-cuda-q){.reference
            .internal}
        -   [Python
            Support](using/install/data_center_install.html#python-support){.reference
            .internal}
        -   [C++
            Support](using/install/data_center_install.html#c-support){.reference
            .internal}
        -   [Installation on the
            Host](using/install/data_center_install.html#installation-on-the-host){.reference
            .internal}
            -   [CUDA Runtime
                Libraries](using/install/data_center_install.html#cuda-runtime-libraries){.reference
                .internal}
            -   [MPI](using/install/data_center_install.html#mpi){.reference
                .internal}
-   [Integration](using/integration/integration.html){.reference
    .internal}
    -   [Downstream CMake
        Integration](using/integration/cmake_app.html){.reference
        .internal}
        -   [Linking objects compiled with [`nvq++`{.code .docutils
            .literal .notranslate}]{.pre}` `{.code .docutils .literal
            .notranslate}[`-c`{.code .docutils .literal
            .notranslate}]{.pre}](using/integration/cmake_app.html#linking-objects-compiled-with-nvq-c){.reference
            .internal}
    -   [Combining CUDA with
        CUDA-Q](using/integration/cuda_gpu.html){.reference .internal}
    -   [Integrating with Third-Party
        Libraries](using/integration/libraries.html){.reference
        .internal}
        -   [Calling a CUDA-Q library from
            C++](using/integration/libraries.html#calling-a-cuda-q-library-from-c){.reference
            .internal}
        -   [Calling an C++ library from
            CUDA-Q](using/integration/libraries.html#calling-an-c-library-from-cuda-q){.reference
            .internal}
        -   [Interfacing between binaries compiled with a different
            toolchains](using/integration/libraries.html#interfacing-between-binaries-compiled-with-a-different-toolchains){.reference
            .internal}
-   [Extending](using/extending/extending.html){.reference .internal}
    -   [Compiler
        development](using/extending/compiler/index.html){.reference
        .internal}
        -   [Compiler
            IR](using/extending/compiler/cudaq_ir.html){.reference
            .internal}
            -   [CUDA-Q
                dialects](using/extending/compiler/cudaq_ir.html#cuda-q-dialects){.reference
                .internal}
            -   [Source and
                tests](using/extending/compiler/cudaq_ir.html#source-and-tests){.reference
                .internal}
        -   [Value-semantics IR change
            log](using/extending/compiler/ir_changelog.html){.reference
            .internal}
            -   [Producing this
                IR](using/extending/compiler/ir_changelog.html#producing-this-ir){.reference
                .internal}
            -   [Upcoming release ([`main`{.docutils .literal
                .notranslate}]{.pre}
                branch)](using/extending/compiler/ir_changelog.html#upcoming-release-main-branch){.reference
                .internal}
            -   [0.16.0](using/extending/compiler/ir_changelog.html#id5){.reference
                .internal}
        -   [External compiler pass
            plugins](using/extending/compiler/pass_plugins.html){.reference
            .internal}
            -   [Implement and register the
                pass](using/extending/compiler/pass_plugins.html#implement-and-register-the-pass){.reference
                .internal}
            -   [Build the
                plugin](using/extending/compiler/pass_plugins.html#build-the-plugin){.reference
                .internal}
            -   [Load and test the
                plugin](using/extending/compiler/pass_plugins.html#load-and-test-the-plugin){.reference
                .internal}
        -   [Using compile targets to customize
            compilation](using/extending/compiler/compile_targets.html){.reference
            .internal}
            -   [Constructing single-stage compile
                targets](using/extending/compiler/compile_targets.html#constructing-single-stage-compile-targets){.reference
                .internal}
            -   [Setting compile targets with [`set_target`{.docutils
                .literal
                .notranslate}]{.pre}](using/extending/compiler/compile_targets.html#setting-compile-targets-with-set-target){.reference
                .internal}
            -   [Example](using/extending/compiler/compile_targets.html#example){.reference
                .internal}
    -   [Add a hardware
        backend](using/extending/backend.html){.reference .internal}
        -   [Plugin Directory
            Structure](using/extending/backend.html#plugin-directory-structure){.reference
            .internal}
        -   [REST-Style Backends (Server
            Helper)](using/extending/backend.html#rest-style-backends-server-helper){.reference
            .internal}
            -   [Server Helper
                Class](using/extending/backend.html#server-helper-class){.reference
                .internal}
            -   [Target YAML
                Configuration](using/extending/backend.html#target-yaml-configuration){.reference
                .internal}
            -   [CMake Build
                File](using/extending/backend.html#cmake-build-file){.reference
                .internal}
        -   [Auxiliary Files and [`%PLUGIN_ROOT%`{.docutils .literal
            .notranslate}]{.pre}](using/extending/backend.html#auxiliary-files-and-plugin-root){.reference
            .internal}
        -   [Testing Your
            Backend](using/extending/backend.html#testing-your-backend){.reference
            .internal}
        -   [Example
            Usage](using/extending/backend.html#example-usage){.reference
            .internal}
        -   [Next
            Steps](using/extending/backend.html#next-steps){.reference
            .internal}
    -   [Package & distribute a backend
        plugin](using/extending/packaging.html){.reference .internal}
        -   [Plugin Package
            Layout](using/extending/packaging.html#plugin-package-layout){.reference
            .internal}
        -   [How to pre-compile a target config
            YAML](using/extending/packaging.html#how-to-pre-compile-a-target-config-yaml){.reference
            .internal}
        -   [Target YAML Reference (Plugin
            Fields)](using/extending/packaging.html#target-yaml-reference-plugin-fields){.reference
            .internal}
            -   [[`%PLUGIN_ROOT%`{.docutils .literal
                .notranslate}]{.pre}](using/extending/packaging.html#plugin-root){.reference
                .internal}
            -   [[`target-arguments`{.docutils .literal
                .notranslate}]{.pre}](using/extending/packaging.html#target-arguments){.reference
                .internal}
        -   [Building with [`CUDAQ_EXTERNAL_PROJECTS`{.docutils .literal
            .notranslate}]{.pre}](using/extending/packaging.html#building-with-cudaq-external-projects){.reference
            .internal}
            -   [Baking a target into the pre-compiled database instead
                of shipping a
                plugin](using/extending/packaging.html#baking-a-target-into-the-pre-compiled-database-instead-of-shipping-a-plugin){.reference
                .internal}
        -   [Python
            Packaging](using/extending/packaging.html#python-packaging){.reference
            .internal}
            -   [[`pyproject.toml`{.docutils .literal
                .notranslate}]{.pre}](using/extending/packaging.html#pyproject-toml){.reference
                .internal}
            -   [[`__init__.py`{.docutils .literal
                .notranslate}]{.pre}](using/extending/packaging.html#init-py){.reference
                .internal}
            -   [[`__main__.py`{.docutils .literal .notranslate}]{.pre}
                ([`--install-nvqpp`{.docutils .literal
                .notranslate}]{.pre}
                hook)](using/extending/packaging.html#main-py-install-nvqpp-hook){.reference
                .internal}
        -   [Installing the Plugin for End
            Users](using/extending/packaging.html#installing-the-plugin-for-end-users){.reference
            .internal}
            -   [[`pip`{.docutils .literal
                .notranslate}]{.pre}` `{.docutils .literal
                .notranslate}[`install`{.docutils .literal
                .notranslate}]{.pre} (Python --- zero
                config)](using/extending/packaging.html#pip-install-python-zero-config){.reference
                .internal}
            -   [[`--install-nvqpp`{.docutils .literal
                .notranslate}]{.pre} (make visible to [`nvq++`{.docutils
                .literal
                .notranslate}]{.pre})](using/extending/packaging.html#install-nvqpp-make-visible-to-nvq){.reference
                .internal}
            -   [[`cudaq-install-plugin`{.docutils .literal
                .notranslate}]{.pre} (C++-only
                workflows)](using/extending/packaging.html#cudaq-install-plugin-c-only-workflows){.reference
                .internal}
        -   [Discovery
            Mechanics](using/extending/packaging.html#discovery-mechanics){.reference
            .internal}
            -   [[`nvq++`{.docutils .literal .notranslate}]{.pre} target
                resolution](using/extending/packaging.html#nvq-target-resolution){.reference
                .internal}
            -   [Python target
                resolution](using/extending/packaging.html#python-target-resolution){.reference
                .internal}
            -   [Environment
                variables](using/extending/packaging.html#environment-variables){.reference
                .internal}
        -   [Reference
            Plugins](using/extending/packaging.html#reference-plugins){.reference
            .internal}
        -   [Quick-Start
            Checklist](using/extending/packaging.html#quick-start-checklist){.reference
            .internal}
    -   [Create an NVQIR
        simulator](using/extending/nvqir_simulator.html){.reference
        .internal}
        -   [[`CircuitSimulator`{.code .docutils .literal
            .notranslate}]{.pre}](using/extending/nvqir_simulator.html#circuitsimulator){.reference
            .internal}
        -   [Let's see this in
            action](using/extending/nvqir_simulator.html#let-s-see-this-in-action){.reference
            .internal}
-   [Specifications](specification/index.html){.reference .internal}
    -   [Language Specification](specification/cudaq.html){.reference
        .internal}
        -   [1. Machine
            Model](specification/cudaq/machine_model.html){.reference
            .internal}
        -   [2. Namespace and
            Standard](specification/cudaq/namespace.html){.reference
            .internal}
        -   [3. Quantum
            Types](specification/cudaq/types.html){.reference .internal}
            -   [3.1. [`cudaq::qudit<Levels>`{.code .docutils .literal
                .notranslate}]{.pre}](specification/cudaq/types.html#cudaq-qudit-levels){.reference
                .internal}
            -   [3.2. [`cudaq::qubit`{.code .docutils .literal
                .notranslate}]{.pre}](specification/cudaq/types.html#cudaq-qubit){.reference
                .internal}
            -   [3.3. Quantum
                Containers](specification/cudaq/types.html#quantum-containers){.reference
                .internal}
        -   [4. Quantum
            Operators](specification/cudaq/operators.html){.reference
            .internal}
            -   [4.1. [`cudaq::spin_op`{.code .docutils .literal
                .notranslate}]{.pre}](specification/cudaq/operators.html#cudaq-spin-op){.reference
                .internal}
        -   [5. Quantum
            Operations](specification/cudaq/operations.html){.reference
            .internal}
            -   [5.1. Operations on [`cudaq::qubit`{.code .docutils
                .literal
                .notranslate}]{.pre}](specification/cudaq/operations.html#operations-on-cudaq-qubit){.reference
                .internal}
        -   [6. Quantum
            Kernels](specification/cudaq/kernels.html){.reference
            .internal}
            -   [6.1. Atomic quantum
                regions](specification/cudaq/kernels.html#atomic-quantum-regions){.reference
                .internal}
        -   [7. Sub-circuit
            Synthesis](specification/cudaq/synthesis.html){.reference
            .internal}
        -   [8. Control
            Flow](specification/cudaq/control_flow.html){.reference
            .internal}
        -   [9. Just-in-Time Kernel
            Creation](specification/cudaq/dynamic_kernels.html){.reference
            .internal}
        -   [10. Quantum
            Patterns](specification/cudaq/patterns.html){.reference
            .internal}
            -   [10.1.
                Compute-Action-Uncompute](specification/cudaq/patterns.html#compute-action-uncompute){.reference
                .internal}
        -   [11. Platform](specification/cudaq/platform.html){.reference
            .internal}
        -   [12. Algorithmic
            Primitives](specification/cudaq/algorithmic_primitives.html){.reference
            .internal}
            -   [12.1. [`cudaq::sample`{.code .docutils .literal
                .notranslate}]{.pre}](specification/cudaq/algorithmic_primitives.html#cudaq-sample){.reference
                .internal}
            -   [12.2. [`cudaq::run`{.code .docutils .literal
                .notranslate}]{.pre}](specification/cudaq/algorithmic_primitives.html#cudaq-run){.reference
                .internal}
            -   [12.3. [`cudaq::observe`{.code .docutils .literal
                .notranslate}]{.pre}](specification/cudaq/algorithmic_primitives.html#cudaq-observe){.reference
                .internal}
            -   [12.4. [`cudaq::optimizer`{.code .docutils .literal
                .notranslate}]{.pre} (deprecated, functionality moved to
                CUDA-Q
                libraries)](specification/cudaq/algorithmic_primitives.html#cudaq-optimizer-deprecated-functionality-moved-to-cuda-q-libraries){.reference
                .internal}
            -   [12.5. [`cudaq::gradient`{.code .docutils .literal
                .notranslate}]{.pre} (deprecated, functionality moved to
                CUDA-Q
                libraries)](specification/cudaq/algorithmic_primitives.html#cudaq-gradient-deprecated-functionality-moved-to-cuda-q-libraries){.reference
                .internal}
        -   [13. Example
            Programs](specification/cudaq/examples.html){.reference
            .internal}
            -   [13.1. Hello World - Simple Bell
                State](specification/cudaq/examples.html#hello-world-simple-bell-state){.reference
                .internal}
            -   [13.2. GHZ State Preparation and
                Sampling](specification/cudaq/examples.html#ghz-state-preparation-and-sampling){.reference
                .internal}
            -   [13.3. Quantum Phase
                Estimation](specification/cudaq/examples.html#quantum-phase-estimation){.reference
                .internal}
            -   [13.4. Deuteron Binding Energy Parameter
                Sweep](specification/cudaq/examples.html#deuteron-binding-energy-parameter-sweep){.reference
                .internal}
            -   [13.5. Grover's
                Algorithm](specification/cudaq/examples.html#grover-s-algorithm){.reference
                .internal}
            -   [13.6. Iterative Phase
                Estimation](specification/cudaq/examples.html#iterative-phase-estimation){.reference
                .internal}
    -   [Quake
        Specification](specification/quake-dialect.html){.reference
        .internal}
        -   [General
            Introduction](specification/quake-dialect.html#general-introduction){.reference
            .internal}
        -   [Motivation](specification/quake-dialect.html#motivation){.reference
            .internal}
        -   [Calling between reference and value
            forms](specification/quake-dialect.html#calling-between-reference-and-value-forms){.reference
            .internal}
-   [API Reference](api/api.html){.reference .internal}
    -   [C++ API](api/languages/cpp_api.html){.reference .internal}
        -   [Operators](api/languages/cpp_api.html#operators){.reference
            .internal}
        -   [Quantum](api/languages/cpp_api.html#quantum){.reference
            .internal}
        -   [Common](api/languages/cpp_api.html#common){.reference
            .internal}
        -   [Noise
            Modeling](api/languages/cpp_api.html#noise-modeling){.reference
            .internal}
        -   [Kernel
            Builder](api/languages/cpp_api.html#kernel-builder){.reference
            .internal}
        -   [Algorithms](api/languages/cpp_api.html#algorithms){.reference
            .internal}
        -   [Quantum Error
            Correction](api/languages/cpp_api.html#quantum-error-correction){.reference
            .internal}
        -   [Platform](api/languages/cpp_api.html#platform){.reference
            .internal}
        -   [Utilities](api/languages/cpp_api.html#utilities){.reference
            .internal}
        -   [Namespaces](api/languages/cpp_api.html#namespaces){.reference
            .internal}
        -   [PTSBE](api/languages/cpp_api.html#ptsbe){.reference
            .internal}
            -   [Sampling
                Functions](api/languages/cpp_api.html#sampling-functions){.reference
                .internal}
            -   [Options](api/languages/cpp_api.html#options){.reference
                .internal}
            -   [Result
                Type](api/languages/cpp_api.html#result-type){.reference
                .internal}
            -   [Trajectory Sampling
                Strategies](api/languages/cpp_api.html#trajectory-sampling-strategies){.reference
                .internal}
            -   [Shot Allocation
                Strategy](api/languages/cpp_api.html#shot-allocation-strategy){.reference
                .internal}
            -   [Execution
                Data](api/languages/cpp_api.html#execution-data){.reference
                .internal}
            -   [Trajectory and Selection
                Types](api/languages/cpp_api.html#trajectory-and-selection-types){.reference
                .internal}
    -   [Python API](api/languages/python_api.html){.reference
        .internal}
        -   [Program
            Construction](api/languages/python_api.html#program-construction){.reference
            .internal}
            -   [[`make_kernel()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.make_kernel){.reference
                .internal}
            -   [[`PyKernel`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.PyKernel){.reference
                .internal}
            -   [[`Kernel`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.Kernel){.reference
                .internal}
            -   [[`PyKernelDecorator`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.PyKernelDecorator){.reference
                .internal}
            -   [[`kernel()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.kernel){.reference
                .internal}
        -   [Kernel
            Execution](api/languages/python_api.html#kernel-execution){.reference
            .internal}
            -   [[`sample()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.sample){.reference
                .internal}
            -   [[`sample_async()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.sample_async){.reference
                .internal}
            -   [[`run()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.run){.reference
                .internal}
            -   [[`run_async()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.run_async){.reference
                .internal}
            -   [[`observe()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.observe){.reference
                .internal}
            -   [[`observe_async()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.observe_async){.reference
                .internal}
            -   [[`get_state()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.get_state){.reference
                .internal}
            -   [[`get_state_async()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.get_state_async){.reference
                .internal}
            -   [[`vqe()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.vqe){.reference
                .internal}
            -   [[`draw()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.draw){.reference
                .internal}
            -   [[`translate()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.translate){.reference
                .internal}
            -   [[`compile()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.compile){.reference
                .internal}
            -   [[`estimate()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.estimate){.reference
                .internal}
            -   [[`estimate_resources()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.estimate_resources){.reference
                .internal}
            -   [[`dem_from_kernel()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.dem_from_kernel){.reference
                .internal}
        -   [[`cudaq.contrib`{.docutils .literal
            .notranslate}]{.pre}](api/languages/python_api.html#cudaq-contrib){.reference
            .internal}
            -   [Quantum
                Embeddings](api/languages/python_api.html#quantum-embeddings){.reference
                .internal}
            -   [Qiskit and OpenQASM
                Interoperability](api/languages/python_api.html#qiskit-and-openqasm-interoperability){.reference
                .internal}
        -   [Quantum Error
            Correction](api/languages/python_api.html#quantum-error-correction){.reference
            .internal}
            -   [[`detector()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.detector){.reference
                .internal}
            -   [[`detectors()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.detectors){.reference
                .internal}
            -   [[`logical_observable()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.logical_observable){.reference
                .internal}
            -   [[`to_bools()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.to_bools){.reference
                .internal}
        -   [Backend
            Configuration](api/languages/python_api.html#backend-configuration){.reference
            .internal}
            -   [[`parse_args()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.parse_args){.reference
                .internal}
            -   [[`has_target()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.has_target){.reference
                .internal}
            -   [[`get_target()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.get_target){.reference
                .internal}
            -   [[`get_targets()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.get_targets){.reference
                .internal}
            -   [[`set_target()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.set_target){.reference
                .internal}
            -   [[`reset_target()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.reset_target){.reference
                .internal}
            -   [[`set_noise()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.set_noise){.reference
                .internal}
            -   [[`unset_noise()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.unset_noise){.reference
                .internal}
            -   [[`register_set_target_callback()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.register_set_target_callback){.reference
                .internal}
            -   [[`unregister_set_target_callback()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.unregister_set_target_callback){.reference
                .internal}
            -   [[`cudaq.apply_noise()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.cudaq.apply_noise){.reference
                .internal}
            -   [[`initialize_cudaq()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.initialize_cudaq){.reference
                .internal}
            -   [[`num_available_gpus()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.num_available_gpus){.reference
                .internal}
            -   [[`set_random_seed()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.set_random_seed){.reference
                .internal}
        -   [Dynamics](api/languages/python_api.html#dynamics){.reference
            .internal}
            -   [[`evolve()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.evolve){.reference
                .internal}
            -   [[`evolve_async()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.evolve_async){.reference
                .internal}
            -   [[`Schedule`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.Schedule){.reference
                .internal}
            -   [[`BaseIntegrator`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.dynamics.integrator.BaseIntegrator){.reference
                .internal}
            -   [[`InitialState`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.dynamics.helpers.InitialState){.reference
                .internal}
            -   [[`InitialStateType`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.InitialStateType){.reference
                .internal}
            -   [[`IntermediateResultSave`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.IntermediateResultSave){.reference
                .internal}
        -   [Operators](api/languages/python_api.html#operators){.reference
            .internal}
            -   [[`OperatorSum`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.OperatorSum){.reference
                .internal}
            -   [[`ProductOperator`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.ProductOperator){.reference
                .internal}
            -   [[`ElementaryOperator`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.ElementaryOperator){.reference
                .internal}
            -   [[`ScalarOperator`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.ScalarOperator){.reference
                .internal}
            -   [[`RydbergHamiltonian`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.RydbergHamiltonian){.reference
                .internal}
            -   [[`SuperOperator`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.SuperOperator){.reference
                .internal}
            -   [[`operators.define()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.define){.reference
                .internal}
            -   [[`operators.instantiate()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.operators.instantiate){.reference
                .internal}
            -   [Spin
                Operators](api/languages/python_api.html#spin-operators){.reference
                .internal}
            -   [Fermion
                Operators](api/languages/python_api.html#fermion-operators){.reference
                .internal}
            -   [Boson
                Operators](api/languages/python_api.html#boson-operators){.reference
                .internal}
            -   [General
                Operators](api/languages/python_api.html#general-operators){.reference
                .internal}
        -   [Data
            Types](api/languages/python_api.html#data-types){.reference
            .internal}
            -   [[`SimulationPrecision`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.SimulationPrecision){.reference
                .internal}
            -   [[`Target`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.Target){.reference
                .internal}
            -   [[`State`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.State){.reference
                .internal}
            -   [[`Tensor`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.Tensor){.reference
                .internal}
            -   [[`QuakeValue`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.QuakeValue){.reference
                .internal}
            -   [[`qubit`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.qubit){.reference
                .internal}
            -   [[`qreg`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.qreg){.reference
                .internal}
            -   [[`qvector`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.qvector){.reference
                .internal}
            -   [[`measure_handle`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.measure_handle){.reference
                .internal}
            -   [[`ComplexMatrix`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.ComplexMatrix){.reference
                .internal}
            -   [[`SampleResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.SampleResult){.reference
                .internal}
            -   [[`AsyncSampleResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.AsyncSampleResult){.reference
                .internal}
            -   [[`DEMResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.DEMResult){.reference
                .internal}
            -   [[`ObserveResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.ObserveResult){.reference
                .internal}
            -   [[`AsyncObserveResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.AsyncObserveResult){.reference
                .internal}
            -   [[`AsyncStateResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.AsyncStateResult){.reference
                .internal}
            -   [[`OptimizationResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.OptimizationResult){.reference
                .internal}
            -   [[`EvolveResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.EvolveResult){.reference
                .internal}
            -   [[`AsyncEvolveResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.AsyncEvolveResult){.reference
                .internal}
            -   [[`Resources`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.Resources){.reference
                .internal}
            -   [[`EstimateResult`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.EstimateResult){.reference
                .internal}
            -   [Optimizers](api/languages/python_api.html#optimizers){.reference
                .internal}
            -   [Gradients](api/languages/python_api.html#gradients){.reference
                .internal}
            -   [Noisy
                Simulation](api/languages/python_api.html#noisy-simulation){.reference
                .internal}
        -   [MPI
            Submodule](api/languages/python_api.html#mpi-submodule){.reference
            .internal}
            -   [[`initialize()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.initialize){.reference
                .internal}
            -   [[`rank()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.rank){.reference
                .internal}
            -   [[`num_ranks()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.num_ranks){.reference
                .internal}
            -   [[`all_gather()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.all_gather){.reference
                .internal}
            -   [[`broadcast()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.broadcast){.reference
                .internal}
            -   [[`is_initialized()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.is_initialized){.reference
                .internal}
            -   [[`split_communicator()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.split_communicator){.reference
                .internal}
            -   [[`set_communicator()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.set_communicator){.reference
                .internal}
            -   [[`finalize()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.mpi.finalize){.reference
                .internal}
        -   [ORCA
            Submodule](api/languages/python_api.html#orca-submodule){.reference
            .internal}
            -   [[`sample()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.orca.sample){.reference
                .internal}
        -   [PTSBE
            Submodule](api/languages/python_api.html#ptsbe-submodule){.reference
            .internal}
            -   [Sampling
                Functions](api/languages/python_api.html#sampling-functions){.reference
                .internal}
            -   [Result
                Type](api/languages/python_api.html#result-type){.reference
                .internal}
            -   [Trajectory Sampling
                Strategies](api/languages/python_api.html#trajectory-sampling-strategies){.reference
                .internal}
            -   [Shot Allocation
                Strategy](api/languages/python_api.html#shot-allocation-strategy){.reference
                .internal}
            -   [Execution
                Data](api/languages/python_api.html#execution-data){.reference
                .internal}
            -   [Trajectory and Selection
                Types](api/languages/python_api.html#trajectory-and-selection-types){.reference
                .internal}
        -   [Synth
            Submodule](api/languages/python_api.html#synth-submodule){.reference
            .internal}
            -   [[`gridsynth()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.synth.gridsynth){.reference
                .internal}
            -   [[`rz_error()`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.synth.rz_error){.reference
                .internal}
            -   [[`CliffordTSequence`{.docutils .literal
                .notranslate}]{.pre}](api/languages/python_api.html#cudaq.synth.CliffordTSequence){.reference
                .internal}
    -   [Quantum Operations](api/default_ops.html){.reference .internal}
        -   [Unitary Operations on
            Qubits](api/default_ops.html#unitary-operations-on-qubits){.reference
            .internal}
            -   [[`x`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#x){.reference
                .internal}
            -   [[`y`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#y){.reference
                .internal}
            -   [[`z`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#z){.reference
                .internal}
            -   [[`h`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#h){.reference
                .internal}
            -   [[`r1`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#r1){.reference
                .internal}
            -   [[`rx`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#rx){.reference
                .internal}
            -   [[`ry`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#ry){.reference
                .internal}
            -   [[`rz`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#rz){.reference
                .internal}
            -   [[`s`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#s){.reference
                .internal}
            -   [[`t`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#t){.reference
                .internal}
            -   [[`swap`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#swap){.reference
                .internal}
            -   [[`u3`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#u3){.reference
                .internal}
            -   [[`exp_pauli`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#exp-pauli){.reference
                .internal}
        -   [Adjoint and Controlled
            Operations](api/default_ops.html#adjoint-and-controlled-operations){.reference
            .internal}
        -   [Measurements on
            Qubits](api/default_ops.html#measurements-on-qubits){.reference
            .internal}
            -   [[`mz`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#mz){.reference
                .internal}
            -   [[`mx`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#mx){.reference
                .internal}
            -   [[`my`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#my){.reference
                .internal}
        -   [User-Defined Custom
            Operations](api/default_ops.html#user-defined-custom-operations){.reference
            .internal}
        -   [Photonic Operations on
            Qudits](api/default_ops.html#photonic-operations-on-qudits){.reference
            .internal}
            -   [[`create`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#create){.reference
                .internal}
            -   [[`annihilate`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#annihilate){.reference
                .internal}
            -   [[`phase_shift`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#phase-shift){.reference
                .internal}
            -   [[`beam_splitter`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#beam-splitter){.reference
                .internal}
            -   [[`mz`{.code .docutils .literal
                .notranslate}]{.pre}](api/default_ops.html#id1){.reference
                .internal}
-   [Other Versions](versions.html){.reference .internal}

[Preview]{.caption-text}

-   [cudaq-logical](preview/logical/index.html){.reference .external}
-   [cudaq-edem](using/edem.html){.reference .internal}
    -   [Standalone build](using/edem.html#standalone-build){.reference
        .internal}
    -   [Python bindings and
        wheel](using/edem.html#python-bindings-and-wheel){.reference
        .internal}
    -   [CUDA-Q build](using/edem.html#cuda-q-build){.reference
        .internal}
    -   [Installed
        package](using/edem.html#installed-package){.reference
        .internal}
    -   [Packaging checks](using/edem.html#packaging-checks){.reference
        .internal}
    -   [Native interface and
        memory](using/edem.html#native-interface-and-memory){.reference
        .internal}
    -   [C++ ownership
        helper](using/edem.html#c-ownership-helper){.reference
        .internal}
    -   [Component
        boundary](using/edem.html#component-boundary){.reference
        .internal}
    -   [Fault
        distributions](using/edem.html#fault-distributions){.reference
        .internal}
    -   [Python
        construction](using/edem.html#python-construction){.reference
        .internal}
    -   [Packed format](using/edem.html#packed-format){.reference
        .internal}
    -   [Serial composition and DEM
        projection](using/edem.html#serial-composition-and-dem-projection){.reference
        .internal}
    -   [Exact noise conversion and column
        coalescing](using/edem.html#exact-noise-conversion-and-column-coalescing){.reference
        .internal}
:::
:::

::: {.section .wy-nav-content-wrap toggle="wy-nav-shift"}
[NVIDIA CUDA-Q](index.html)

::: wy-nav-content
::: rst-content
::: {role="navigation" aria-label="Page navigation"}
-   [](index.html){.icon .icon-home aria-label="Home"}
-   Index
-   

------------------------------------------------------------------------
:::

::: {.document role="main" itemscope="itemscope" itemtype="http://schema.org/Article"}
::: {itemprop="articleBody"}
# Index

::: genindex-jumpbox
[**\_**](#_) \| [**A**](#A) \| [**B**](#B) \| [**C**](#C) \| [**D**](#D)
\| [**E**](#E) \| [**F**](#F) \| [**G**](#G) \| [**H**](#H) \|
[**I**](#I) \| [**K**](#K) \| [**L**](#L) \| [**M**](#M) \| [**N**](#N)
\| [**O**](#O) \| [**P**](#P) \| [**Q**](#Q) \| [**R**](#R) \|
[**S**](#S) \| [**T**](#T) \| [**U**](#U) \| [**V**](#V) \| [**W**](#W)
\| [**X**](#X) \| [**Y**](#Y) \| [**Z**](#Z)
:::

## \_ {#_}

+-----------------------------------+-----------------------------------+
| -   [\_\_add\_\_()                | -   [\_\_init\_\_()               |
|     (cudaq.QuakeValue             |     (c                            |
|                                   | udaq.operators.RydbergHamiltonian |
|   method)](api/languages/python_a |     method)](api/lang             |
| pi.html#cudaq.QuakeValue.__add__) | uages/python_api.html#cudaq.opera |
| -   [\_\_call\_\_()               | tors.RydbergHamiltonian.__init__) |
|     (cudaq.PyKernelDecorator      | -   [\_\_iter\_\_                 |
|     method                        |     (cudaq.SampleResult           |
| )](api/languages/python_api.html# |     attr                          |
| cudaq.PyKernelDecorator.__call__) | ibute)](api/languages/python_api. |
| -   [\_\_getitem\_\_              | html#cudaq.SampleResult.__iter__) |
|     (cudaq.ComplexMatrix          | -   [\_\_len\_\_                  |
|     attribut                      |     (cudaq.SampleResult           |
| e)](api/languages/python_api.html |     att                           |
| #cudaq.ComplexMatrix.__getitem__) | ribute)](api/languages/python_api |
|     -   [(cudaq.KrausChannel      | .html#cudaq.SampleResult.__len__) |
|         attribu                   | -   [\_\_mul\_\_()                |
| te)](api/languages/python_api.htm |     (cudaq.QuakeValue             |
| l#cudaq.KrausChannel.__getitem__) |                                   |
|     -   [(cudaq.SampleResult      |   method)](api/languages/python_a |
|         attribu                   | pi.html#cudaq.QuakeValue.__mul__) |
| te)](api/languages/python_api.htm | -   [\_\_neg\_\_()                |
| l#cudaq.SampleResult.__getitem__) |     (cudaq.QuakeValue             |
| -   [\_\_getitem\_\_()            |                                   |
|     (cudaq.QuakeValue             |   method)](api/languages/python_a |
|     me                            | pi.html#cudaq.QuakeValue.__neg__) |
| thod)](api/languages/python_api.h | -   [\_\_radd\_\_()               |
| tml#cudaq.QuakeValue.__getitem__) |     (cudaq.QuakeValue             |
| -   [\_\_init\_\_                 |                                   |
|                                   |  method)](api/languages/python_ap |
|    (cudaq.AmplitudeDampingChannel | i.html#cudaq.QuakeValue.__radd__) |
|     attribute)](api               | -   [\_\_rmul\_\_()               |
| /languages/python_api.html#cudaq. |     (cudaq.QuakeValue             |
| AmplitudeDampingChannel.__init__) |                                   |
|     -   [(cudaq.BitFlipChannel    |  method)](api/languages/python_ap |
|         attrib                    | i.html#cudaq.QuakeValue.__rmul__) |
| ute)](api/languages/python_api.ht | -   [\_\_rsub\_\_()               |
| ml#cudaq.BitFlipChannel.__init__) |     (cudaq.QuakeValue             |
|                                   |                                   |
| -   [(cudaq.DepolarizationChannel |  method)](api/languages/python_ap |
|         attribute)](a             | i.html#cudaq.QuakeValue.__rsub__) |
| pi/languages/python_api.html#cuda | -   [\_\_str\_\_                  |
| q.DepolarizationChannel.__init__) |     (cudaq.ComplexMatrix          |
|     -   [(cudaq.NoiseModel        |     attr                          |
|         at                        | ibute)](api/languages/python_api. |
| tribute)](api/languages/python_ap | html#cudaq.ComplexMatrix.__str__) |
| i.html#cudaq.NoiseModel.__init__) | -   [\_\_str\_\_()                |
|     -   [(cudaq.PhaseFlipChannel  |     (cudaq.PyKernelDecorator      |
|         attribut                  |     metho                         |
| e)](api/languages/python_api.html | d)](api/languages/python_api.html |
| #cudaq.PhaseFlipChannel.__init__) | #cudaq.PyKernelDecorator.__str__) |
|                                   | -   [\_\_sub\_\_()                |
|                                   |     (cudaq.QuakeValue             |
|                                   |                                   |
|                                   |   method)](api/languages/python_a |
|                                   | pi.html#cudaq.QuakeValue.__sub__) |
+-----------------------------------+-----------------------------------+

## A {#A}

+-----------------------------------+-----------------------------------+
| -   [Adam (class in               | -   [append (cudaq.KrausChannel   |
|     cudaq                         |     at                            |
| .optimizers)](api/languages/pytho | tribute)](api/languages/python_ap |
| n_api.html#cudaq.optimizers.Adam) | i.html#cudaq.KrausChannel.append) |
| -   [add_all_qubit_channel        | -   [argument_count               |
|     (cudaq.NoiseModel             |     (cudaq.PyKernel               |
|     attribute)](api               |     attrib                        |
| /languages/python_api.html#cudaq. | ute)](api/languages/python_api.ht |
| NoiseModel.add_all_qubit_channel) | ml#cudaq.PyKernel.argument_count) |
| -   [add_channel                  | -   [arguments (cudaq.PyKernel    |
|     (cudaq.NoiseModel             |     a                             |
|     attri                         | ttribute)](api/languages/python_a |
| bute)](api/languages/python_api.h | pi.html#cudaq.PyKernel.arguments) |
| tml#cudaq.NoiseModel.add_channel) | -   [as_pauli                     |
| -   [all_gather() (in module      |     (cudaq.o                      |
|                                   | perators.spin.SpinOperatorElement |
|    cudaq.mpi)](api/languages/pyth |     attribute)](api/languages/    |
| on_api.html#cudaq.mpi.all_gather) | python_api.html#cudaq.operators.s |
| -   [amplitude (cudaq.State       | pin.SpinOperatorElement.as_pauli) |
|                                   | -   [AsyncEvolveResult (class in  |
|   attribute)](api/languages/pytho |     cudaq)](api/languages/python_ |
| n_api.html#cudaq.State.amplitude) | api.html#cudaq.AsyncEvolveResult) |
| -   [amplitude_encode() (in       | -   [AsyncObserveResult (class in |
|     module                        |                                   |
|     cudaq.contr                   |    cudaq)](api/languages/python_a |
| ib)](api/languages/python_api.htm | pi.html#cudaq.AsyncObserveResult) |
| l#cudaq.contrib.amplitude_encode) | -   [AsyncSampleResult (class in  |
| -   [AmplitudeDampingChannel      |     cudaq)](api/languages/python_ |
|     (class in                     | api.html#cudaq.AsyncSampleResult) |
|     cu                            | -   [AsyncStateResult (class in   |
| daq)](api/languages/python_api.ht |     cudaq)](api/languages/python  |
| ml#cudaq.AmplitudeDampingChannel) | _api.html#cudaq.AsyncStateResult) |
| -   [amplitudes (cudaq.State      | -   [atomic_quantum_region        |
|                                   |     (cudaq.PyKernelDecorator      |
|  attribute)](api/languages/python |     property)](api/langua         |
| _api.html#cudaq.State.amplitudes) | ges/python_api.html#cudaq.PyKerne |
| -   [angular_encode() (in module  | lDecorator.atomic_quantum_region) |
|     cudaq.con                     | -   [availability_diagnostic      |
| trib)](api/languages/python_api.h |     (cudaq.Target                 |
| tml#cudaq.contrib.angular_encode) |     property)](a                  |
| -   [annotations (cudaq.DEMResult | pi/languages/python_api.html#cuda |
|     pro                           | q.Target.availability_diagnostic) |
| perty)](api/languages/python_api. |                                   |
| html#cudaq.DEMResult.annotations) |                                   |
|     -   [(cudaq.EstimateResult    |                                   |
|         property                  |                                   |
| )](api/languages/python_api.html# |                                   |
| cudaq.EstimateResult.annotations) |                                   |
|     -   [(cudaq.SampleResult      |                                   |
|         proper                    |                                   |
| ty)](api/languages/python_api.htm |                                   |
| l#cudaq.SampleResult.annotations) |                                   |
+-----------------------------------+-----------------------------------+

## B {#B}

+-----------------------------------+-----------------------------------+
| -   [BaseIntegrator (class in     | -   [bias_strength                |
|                                   |     (c                            |
| cudaq.dynamics.integrator)](api/l | udaq.ptsbe.ShotAllocationStrategy |
| anguages/python_api.html#cudaq.dy |     property)](api/languages      |
| namics.integrator.BaseIntegrator) | /python_api.html#cudaq.ptsbe.Shot |
| -   [batch_size                   | AllocationStrategy.bias_strength) |
|     (cudaq.optimizers.Adam        | -   [BitFlipChannel (class in     |
|     property                      |     cudaq)](api/languages/pyth    |
| )](api/languages/python_api.html# | on_api.html#cudaq.BitFlipChannel) |
| cudaq.optimizers.Adam.batch_size) | -   [BosonOperator (class in      |
|     -   [(cudaq.optimizers.SGD    |     cudaq.operators.boson)](      |
|         propert                   | api/languages/python_api.html#cud |
| y)](api/languages/python_api.html | aq.operators.boson.BosonOperator) |
| #cudaq.optimizers.SGD.batch_size) | -   [BosonOperatorElement (class  |
| -   [beta1 (cudaq.optimizers.Adam |     in                            |
|     pro                           |                                   |
| perty)](api/languages/python_api. |   cudaq.operators.boson)](api/lan |
| html#cudaq.optimizers.Adam.beta1) | guages/python_api.html#cudaq.oper |
| -   [beta2 (cudaq.optimizers.Adam | ators.boson.BosonOperatorElement) |
|     pro                           | -   [BosonOperatorTerm (class in  |
| perty)](api/languages/python_api. |     cudaq.operators.boson)](api/  |
| html#cudaq.optimizers.Adam.beta2) | languages/python_api.html#cudaq.o |
| -   [beta_reduction()             | perators.boson.BosonOperatorTerm) |
|     (cudaq.PyKernelDecorator      | -   [broadcast() (in module       |
|     method)](api                  |     cudaq.mpi)](api/languages/pyt |
| /languages/python_api.html#cudaq. | hon_api.html#cudaq.mpi.broadcast) |
| PyKernelDecorator.beta_reduction) |                                   |
+-----------------------------------+-----------------------------------+

## C {#C}

+-----------------------------------+-----------------------------------+
| -   [canonicalize                 | -   [cudaq::pauli2::pauli2 (C++   |
|     (cu                           |     function)](api/languages/cpp_ |
| daq.operators.boson.BosonOperator | api.html#_CPPv4N5cudaq6pauli26pau |
|     attribute)](api/languages     | li2ERKNSt6vectorIN5cudaq4realEEE) |
| /python_api.html#cudaq.operators. | -   [cudaq::phase_damping (C++    |
| boson.BosonOperator.canonicalize) |                                   |
|     -   [(cudaq.                  |  class)](api/languages/cpp_api.ht |
| operators.boson.BosonOperatorTerm | ml#_CPPv4N5cudaq13phase_dampingE) |
|                                   | -   [cud                          |
|     attribute)](api/languages/pyt | aq::phase_damping::num_parameters |
| hon_api.html#cudaq.operators.boso |     (C++                          |
| n.BosonOperatorTerm.canonicalize) |     member)](api/lan              |
|     -   [(cudaq.                  | guages/cpp_api.html#_CPPv4N5cudaq |
| operators.fermion.FermionOperator | 13phase_damping14num_parametersE) |
|                                   | -   [                             |
|     attribute)](api/languages/pyt | cudaq::phase_damping::num_targets |
| hon_api.html#cudaq.operators.ferm |     (C++                          |
| ion.FermionOperator.canonicalize) |     member)](api/                 |
|     -   [(cudaq.oper              | languages/cpp_api.html#_CPPv4N5cu |
| ators.fermion.FermionOperatorTerm | daq13phase_damping11num_targetsE) |
|                                   | -   [cudaq::phase_flip_channel    |
| attribute)](api/languages/python_ |     (C++                          |
| api.html#cudaq.operators.fermion. |     clas                          |
| FermionOperatorTerm.canonicalize) | s)](api/languages/cpp_api.html#_C |
|     -                             | PPv4N5cudaq18phase_flip_channelE) |
|  [(cudaq.operators.MatrixOperator | -   [cudaq::p                     |
|         attribute)](api/lang      | hase_flip_channel::num_parameters |
| uages/python_api.html#cudaq.opera |     (C++                          |
| tors.MatrixOperator.canonicalize) |     member)](api/language         |
|     -   [(c                       | s/cpp_api.html#_CPPv4N5cudaq18pha |
| udaq.operators.MatrixOperatorTerm | se_flip_channel14num_parametersE) |
|         attribute)](api/language  | -   [cudaq                        |
| s/python_api.html#cudaq.operators | ::phase_flip_channel::num_targets |
| .MatrixOperatorTerm.canonicalize) |     (C++                          |
|     -   [(                        |     member)](api/langu            |
| cudaq.operators.spin.SpinOperator | ages/cpp_api.html#_CPPv4N5cudaq18 |
|         attribute)](api/languag   | phase_flip_channel11num_targetsE) |
| es/python_api.html#cudaq.operator | -   [cudaq::product_op (C++       |
| s.spin.SpinOperator.canonicalize) |                                   |
|     -   [(cuda                    |  class)](api/languages/cpp_api.ht |
| q.operators.spin.SpinOperatorTerm | ml#_CPPv4I0EN5cudaq10product_opE) |
|                                   | -   [cudaq::product_op::begin     |
|       attribute)](api/languages/p |     (C++                          |
| ython_api.html#cudaq.operators.sp |     functio                       |
| in.SpinOperatorTerm.canonicalize) | n)](api/languages/cpp_api.html#_C |
| -   [captured_variables()         | PPv4NK5cudaq10product_op5beginEv) |
|     (cudaq.PyKernelDecorator      | -                                 |
|     method)](api/lan              |  [cudaq::product_op::canonicalize |
| guages/python_api.html#cudaq.PyKe |     (C++                          |
| rnelDecorator.captured_variables) |     func                          |
| -   [CentralDifference (class in  | tion)](api/languages/cpp_api.html |
|     cudaq.gradients)              | #_CPPv4N5cudaq10product_op12canon |
| ](api/languages/python_api.html#c | icalizeERKNSt3setINSt6size_tEEE), |
| udaq.gradients.CentralDifference) |     [\[1\]](api                   |
| -   [channel                      | /languages/cpp_api.html#_CPPv4N5c |
|     (cudaq.ptsbe.TraceInstruction | udaq10product_op12canonicalizeEv) |
|     property)](a                  | -   [                             |
| pi/languages/python_api.html#cuda | cudaq::product_op::const_iterator |
| q.ptsbe.TraceInstruction.channel) |     (C++                          |
| -   [circuit_location             |     struct)](api/                 |
|     (cudaq.ptsbe.KrausSelection   | languages/cpp_api.html#_CPPv4N5cu |
|     property)](api/lang           | daq10product_op14const_iteratorE) |
| uages/python_api.html#cudaq.ptsbe | -   [cudaq::product_o             |
| .KrausSelection.circuit_location) | p::const_iterator::const_iterator |
| -   [clear (cudaq.Resources       |     (C++                          |
|                                   |     fu                            |
|   attribute)](api/languages/pytho | nction)](api/languages/cpp_api.ht |
| n_api.html#cudaq.Resources.clear) | ml#_CPPv4N5cudaq10product_op14con |
|     -   [(cudaq.SampleResult      | st_iterator14const_iteratorEPK10p |
|         a                         | roduct_opI9HandlerTyENSt6size_tE) |
| ttribute)](api/languages/python_a | -   [cudaq::produ                 |
| pi.html#cudaq.SampleResult.clear) | ct_op::const_iterator::operator!= |
| -   [CliffordTSequence (class in  |     (C++                          |
|     cudaq.sy                      |     fun                           |
| nth)](api/languages/python_api.ht | ction)](api/languages/cpp_api.htm |
| ml#cudaq.synth.CliffordTSequence) | l#_CPPv4NK5cudaq10product_op14con |
| -   [COBYLA (class in             | st_iteratorneERK14const_iterator) |
|     cudaq.o                       | -   [cudaq::produ                 |
| ptimizers)](api/languages/python_ | ct_op::const_iterator::operator\* |
| api.html#cudaq.optimizers.COBYLA) |     (C++                          |
| -   [coefficient                  |     function)](api/lang           |
|     (cudaq.                       | uages/cpp_api.html#_CPPv4NK5cudaq |
| operators.boson.BosonOperatorTerm | 10product_op14const_iteratormlEv) |
|     property)](api/languages/py   | -   [cudaq::produ                 |
| thon_api.html#cudaq.operators.bos | ct_op::const_iterator::operator++ |
| on.BosonOperatorTerm.coefficient) |     (C++                          |
|     -   [(cudaq.oper              |     function)](api/lang           |
| ators.fermion.FermionOperatorTerm | uages/cpp_api.html#_CPPv4N5cudaq1 |
|                                   | 0product_op14const_iteratorppEi), |
|   property)](api/languages/python |     [\[1\]](api/lan               |
| _api.html#cudaq.operators.fermion | guages/cpp_api.html#_CPPv4N5cudaq |
| .FermionOperatorTerm.coefficient) | 10product_op14const_iteratorppEv) |
|     -   [(c                       | -   [cudaq::produc                |
| udaq.operators.MatrixOperatorTerm | t_op::const_iterator::operator\-- |
|         property)](api/languag    |     (C++                          |
| es/python_api.html#cudaq.operator |     function)](api/lang           |
| s.MatrixOperatorTerm.coefficient) | uages/cpp_api.html#_CPPv4N5cudaq1 |
|     -   [(cuda                    | 0product_op14const_iteratormmEi), |
| q.operators.spin.SpinOperatorTerm |     [\[1\]](api/lan               |
|         property)](api/languages/ | guages/cpp_api.html#_CPPv4N5cudaq |
| python_api.html#cudaq.operators.s | 10product_op14const_iteratormmEv) |
| pin.SpinOperatorTerm.coefficient) | -   [cudaq::produc                |
| -   [col_count                    | t_op::const_iterator::operator-\> |
|     (cudaq.KrausOperator          |     (C++                          |
|     prope                         |     function)](api/lan            |
| rty)](api/languages/python_api.ht | guages/cpp_api.html#_CPPv4N5cudaq |
| ml#cudaq.KrausOperator.col_count) | 10product_op14const_iteratorptEv) |
| -   [compile()                    | -   [cudaq::produ                 |
|     (cudaq.PyKernelDecorator      | ct_op::const_iterator::operator== |
|     metho                         |     (C++                          |
| d)](api/languages/python_api.html |     fun                           |
| #cudaq.PyKernelDecorator.compile) | ction)](api/languages/cpp_api.htm |
|     -   [(in module               | l#_CPPv4NK5cudaq10product_op14con |
|         cudaq)](api/languag       | st_iteratoreqERK14const_iterator) |
| es/python_api.html#cudaq.compile) | -   [cudaq::product_op::degrees   |
| -   [compiledModuleCache()        |     (C++                          |
|     (cudaq.PyKernelDecorator      |     function)                     |
|     method)](api/lang             | ](api/languages/cpp_api.html#_CPP |
| uages/python_api.html#cudaq.PyKer | v4NK5cudaq10product_op7degreesEv) |
| nelDecorator.compiledModuleCache) | -   [cudaq::product_op::dump (C++ |
| -   [ComplexMatrix (class in      |     functi                        |
|     cudaq)](api/languages/pyt     | on)](api/languages/cpp_api.html#_ |
| hon_api.html#cudaq.ComplexMatrix) | CPPv4NK5cudaq10product_op4dumpEv) |
| -   [compute                      | -   [cudaq::product_op::end (C++  |
|     (                             |     funct                         |
| cudaq.gradients.CentralDifference | ion)](api/languages/cpp_api.html# |
|     attribute)](api/la            | _CPPv4NK5cudaq10product_op3endEv) |
| nguages/python_api.html#cudaq.gra | -   [c                            |
| dients.CentralDifference.compute) | udaq::product_op::get_coefficient |
|     -   [(                        |     (C++                          |
| cudaq.gradients.ForwardDifference |     function)](api/lan            |
|         attribute)](api/la        | guages/cpp_api.html#_CPPv4NK5cuda |
| nguages/python_api.html#cudaq.gra | q10product_op15get_coefficientEv) |
| dients.ForwardDifference.compute) | -                                 |
|     -                             |   [cudaq::product_op::get_term_id |
|  [(cudaq.gradients.ParameterShift |     (C++                          |
|         attribute)](api           |     function)](api                |
| /languages/python_api.html#cudaq. | /languages/cpp_api.html#_CPPv4NK5 |
| gradients.ParameterShift.compute) | cudaq10product_op11get_term_idEv) |
| -   [const()                      | -                                 |
|                                   |   [cudaq::product_op::is_identity |
|   (cudaq.operators.ScalarOperator |     (C++                          |
|     class                         |     function)](api                |
|     method)](a                    | /languages/cpp_api.html#_CPPv4NK5 |
| pi/languages/python_api.html#cuda | cudaq10product_op11is_identityEv) |
| q.operators.ScalarOperator.const) | -   [cudaq::product_op::num_ops   |
| -   [controls                     |     (C++                          |
|     (cudaq.ptsbe.TraceInstruction |     function)                     |
|     property)](ap                 | ](api/languages/cpp_api.html#_CPP |
| i/languages/python_api.html#cudaq | v4NK5cudaq10product_op7num_opsEv) |
| .ptsbe.TraceInstruction.controls) | -                                 |
| -   [copy                         |    [cudaq::product_op::operator\* |
|     (cu                           |     (C++                          |
| daq.operators.boson.BosonOperator |     function)](api/languages/     |
|     attribute)](api/l             | cpp_api.html#_CPPv4I0EN5cudaq10pr |
| anguages/python_api.html#cudaq.op | oduct_opmlE10product_opI1TERK15sc |
| erators.boson.BosonOperator.copy) | alar_operatorRK10product_opI1TE), |
|     -   [(cudaq.                  |     [\[1\]](api/languages/        |
| operators.boson.BosonOperatorTerm | cpp_api.html#_CPPv4I0EN5cudaq10pr |
|         attribute)](api/langu     | oduct_opmlE10product_opI1TERK15sc |
| ages/python_api.html#cudaq.operat | alar_operatorRR10product_opI1TE), |
| ors.boson.BosonOperatorTerm.copy) |     [\[2\]](api/languages/        |
|     -   [(cudaq.                  | cpp_api.html#_CPPv4I0EN5cudaq10pr |
| operators.fermion.FermionOperator | oduct_opmlE10product_opI1TERR15sc |
|         attribute)](api/langu     | alar_operatorRK10product_opI1TE), |
| ages/python_api.html#cudaq.operat |     [\[3\]](api/languages/        |
| ors.fermion.FermionOperator.copy) | cpp_api.html#_CPPv4I0EN5cudaq10pr |
|     -   [(cudaq.oper              | oduct_opmlE10product_opI1TERR15sc |
| ators.fermion.FermionOperatorTerm | alar_operatorRR10product_opI1TE), |
|         attribute)](api/languages |     [\[4\]](api/                  |
| /python_api.html#cudaq.operators. | languages/cpp_api.html#_CPPv4I0EN |
| fermion.FermionOperatorTerm.copy) | 5cudaq10product_opmlE6sum_opI1TER |
|     -                             | K15scalar_operatorRK6sum_opI1TE), |
|  [(cudaq.operators.MatrixOperator |     [\[5\]](api/                  |
|         attribute)](              | languages/cpp_api.html#_CPPv4I0EN |
| api/languages/python_api.html#cud | 5cudaq10product_opmlE6sum_opI1TER |
| aq.operators.MatrixOperator.copy) | K15scalar_operatorRR6sum_opI1TE), |
|     -   [(c                       |     [\[6\]](api/                  |
| udaq.operators.MatrixOperatorTerm | languages/cpp_api.html#_CPPv4I0EN |
|         attribute)](api/          | 5cudaq10product_opmlE6sum_opI1TER |
| languages/python_api.html#cudaq.o | R15scalar_operatorRK6sum_opI1TE), |
| perators.MatrixOperatorTerm.copy) |     [\[7\]](api/                  |
|     -   [(                        | languages/cpp_api.html#_CPPv4I0EN |
| cudaq.operators.spin.SpinOperator | 5cudaq10product_opmlE6sum_opI1TER |
|         attribute)](api           | R15scalar_operatorRR6sum_opI1TE), |
| /languages/python_api.html#cudaq. |     [\[8\]](api/languages         |
| operators.spin.SpinOperator.copy) | /cpp_api.html#_CPPv4NK5cudaq10pro |
|     -   [(cuda                    | duct_opmlERK6sum_opI9HandlerTyE), |
| q.operators.spin.SpinOperatorTerm |     [\[9\]](api/languages/cpp_a   |
|         attribute)](api/lan       | pi.html#_CPPv4NKR5cudaq10product_ |
| guages/python_api.html#cudaq.oper | opmlERK10product_opI9HandlerTyE), |
| ators.spin.SpinOperatorTerm.copy) |     [\[10\]](api/language         |
| -   [count (cudaq.Resources       | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|                                   | roduct_opmlERK15scalar_operator), |
|   attribute)](api/languages/pytho |     [\[11\]](api/languages/cpp_a  |
| n_api.html#cudaq.Resources.count) | pi.html#_CPPv4NKR5cudaq10product_ |
|     -   [(cudaq.SampleResult      | opmlERR10product_opI9HandlerTyE), |
|         a                         |     [\[12\]](api/language         |
| ttribute)](api/languages/python_a | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| pi.html#cudaq.SampleResult.count) | roduct_opmlERR15scalar_operator), |
| -   [count_controls               |     [\[13\]](api/languages/cpp_   |
|     (cudaq.Resources              | api.html#_CPPv4NO5cudaq10product_ |
|     attribu                       | opmlERK10product_opI9HandlerTyE), |
| te)](api/languages/python_api.htm |     [\[14\]](api/languag          |
| l#cudaq.Resources.count_controls) | es/cpp_api.html#_CPPv4NO5cudaq10p |
| -   [count_instructions           | roduct_opmlERK15scalar_operator), |
|                                   |     [\[15\]](api/languages/cpp_   |
|   (cudaq.ptsbe.PTSBEExecutionData | api.html#_CPPv4NO5cudaq10product_ |
|     attribute)](api/languages/    | opmlERR10product_opI9HandlerTyE), |
| python_api.html#cudaq.ptsbe.PTSBE |     [\[16\]](api/langua           |
| ExecutionData.count_instructions) | ges/cpp_api.html#_CPPv4NO5cudaq10 |
| -   [counts (cudaq.ObserveResult  | product_opmlERR15scalar_operator) |
|     att                           | -                                 |
| ribute)](api/languages/python_api |   [cudaq::product_op::operator\*= |
| .html#cudaq.ObserveResult.counts) |     (C++                          |
|     -   [(cudaq.SampleResult      |     function)](api/languages/cpp  |
|         p                         | _api.html#_CPPv4N5cudaq10product_ |
| roperty)](api/languages/python_ap | opmLERK10product_opI9HandlerTyE), |
| i.html#cudaq.SampleResult.counts) |     [\[1\]](api/langua            |
| -   [csr_spmatrix (C++            | ges/cpp_api.html#_CPPv4N5cudaq10p |
|     type)](api/languages/c        | roduct_opmLERK15scalar_operator), |
| pp_api.html#_CPPv412csr_spmatrix) |     [\[2\]](api/languages/cp      |
| -   cudaq                         | p_api.html#_CPPv4N5cudaq10product |
|     -   [module](api/langua       | _opmLERR10product_opI9HandlerTyE) |
| ges/python_api.html#module-cudaq) | -   [cudaq::product_op::operator+ |
| -   [cudaq (C++                   |     (C++                          |
|     type)](api/lan                |     function)](api/langu          |
| guages/cpp_api.html#_CPPv45cudaq) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [cudaq.apply_noise() (in      | q10product_opplE6sum_opI1TERK15sc |
|     module                        | alar_operatorRK10product_opI1TE), |
|     cudaq)](api/languages/python_ |     [\[1\]](api/                  |
| api.html#cudaq.cudaq.apply_noise) | languages/cpp_api.html#_CPPv4I0EN |
| -   cudaq.boson                   | 5cudaq10product_opplE6sum_opI1TER |
|     -   [module](api/languages/py | K15scalar_operatorRK6sum_opI1TE), |
| thon_api.html#module-cudaq.boson) |     [\[2\]](api/langu             |
| -   cudaq.fermion                 | ages/cpp_api.html#_CPPv4I0EN5cuda |
|                                   | q10product_opplE6sum_opI1TERK15sc |
|   -   [module](api/languages/pyth | alar_operatorRR10product_opI1TE), |
| on_api.html#module-cudaq.fermion) |     [\[3\]](api/                  |
| -   cudaq.operators.custom        | languages/cpp_api.html#_CPPv4I0EN |
|     -   [mo                       | 5cudaq10product_opplE6sum_opI1TER |
| dule](api/languages/python_api.ht | K15scalar_operatorRR6sum_opI1TE), |
| ml#module-cudaq.operators.custom) |     [\[4\]](api/langu             |
| -   cudaq.spin                    | ages/cpp_api.html#_CPPv4I0EN5cuda |
|     -   [module](api/languages/p  | q10product_opplE6sum_opI1TERR15sc |
| ython_api.html#module-cudaq.spin) | alar_operatorRK10product_opI1TE), |
| -   [cudaq::amplitude_damping     |     [\[5\]](api/                  |
|     (C++                          | languages/cpp_api.html#_CPPv4I0EN |
|     cla                           | 5cudaq10product_opplE6sum_opI1TER |
| ss)](api/languages/cpp_api.html#_ | R15scalar_operatorRK6sum_opI1TE), |
| CPPv4N5cudaq17amplitude_dampingE) |     [\[6\]](api/langu             |
| -                                 | ages/cpp_api.html#_CPPv4I0EN5cuda |
| [cudaq::amplitude_damping_channel | q10product_opplE6sum_opI1TERR15sc |
|     (C++                          | alar_operatorRR10product_opI1TE), |
|     class)](api                   |     [\[7\]](api/                  |
| /languages/cpp_api.html#_CPPv4N5c | languages/cpp_api.html#_CPPv4I0EN |
| udaq25amplitude_damping_channelE) | 5cudaq10product_opplE6sum_opI1TER |
| -   [cudaq::amplitud              | R15scalar_operatorRR6sum_opI1TE), |
| e_damping_channel::num_parameters |     [\[8\]](api/languages/cpp_a   |
|     (C++                          | pi.html#_CPPv4NKR5cudaq10product_ |
|     member)](api/languages/cpp_a  | opplERK10product_opI9HandlerTyE), |
| pi.html#_CPPv4N5cudaq25amplitude_ |     [\[9\]](api/language          |
| damping_channel14num_parametersE) | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| -   [cudaq::ampli                 | roduct_opplERK15scalar_operator), |
| tude_damping_channel::num_targets |     [\[10\]](api/languages/       |
|     (C++                          | cpp_api.html#_CPPv4NKR5cudaq10pro |
|     member)](api/languages/cp     | duct_opplERK6sum_opI9HandlerTyE), |
| p_api.html#_CPPv4N5cudaq25amplitu |     [\[11\]](api/languages/cpp_a  |
| de_damping_channel11num_targetsE) | pi.html#_CPPv4NKR5cudaq10product_ |
| -   [cudaq::AnalogRemoteRESTQPU   | opplERR10product_opI9HandlerTyE), |
|     (C++                          |     [\[12\]](api/language         |
|     class                         | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| )](api/languages/cpp_api.html#_CP | roduct_opplERR15scalar_operator), |
| Pv4N5cudaq19AnalogRemoteRESTQPUE) |     [\[13\]](api/languages/       |
| -   [cudaq::apply_noise (C++      | cpp_api.html#_CPPv4NKR5cudaq10pro |
|     function)](api/               | duct_opplERR6sum_opI9HandlerTyE), |
| languages/cpp_api.html#_CPPv4I0Dp |     [\[                           |
| EN5cudaq11apply_noiseEvDpRR4Args) | 14\]](api/languages/cpp_api.html# |
| -   [cudaq::async_result (C++     | _CPPv4NKR5cudaq10product_opplEv), |
|     c                             |     [\[15\]](api/languages/cpp_   |
| lass)](api/languages/cpp_api.html | api.html#_CPPv4NO5cudaq10product_ |
| #_CPPv4I0EN5cudaq12async_resultE) | opplERK10product_opI9HandlerTyE), |
| -   [cudaq::async_result::get     |     [\[16\]](api/languag          |
|     (C++                          | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     functi                        | roduct_opplERK15scalar_operator), |
| on)](api/languages/cpp_api.html#_ |     [\[17\]](api/languages        |
| CPPv4N5cudaq12async_result3getEv) | /cpp_api.html#_CPPv4NO5cudaq10pro |
| -   [cudaq::async_sample_result   | duct_opplERK6sum_opI9HandlerTyE), |
|     (C++                          |     [\[18\]](api/languages/cpp_   |
|     type                          | api.html#_CPPv4NO5cudaq10product_ |
| )](api/languages/cpp_api.html#_CP | opplERR10product_opI9HandlerTyE), |
| Pv4N5cudaq19async_sample_resultE) |     [\[19\]](api/languag          |
| -   [cudaq::BaseRemoteRESTQPU     | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     (C++                          | roduct_opplERR15scalar_operator), |
|     cla                           |     [\[20\]](api/languages        |
| ss)](api/languages/cpp_api.html#_ | /cpp_api.html#_CPPv4NO5cudaq10pro |
| CPPv4N5cudaq17BaseRemoteRESTQPUE) | duct_opplERR6sum_opI9HandlerTyE), |
| -   [cudaq::bit_flip_channel (C++ |     [                             |
|     cl                            | \[21\]](api/languages/cpp_api.htm |
| ass)](api/languages/cpp_api.html# | l#_CPPv4NO5cudaq10product_opplEv) |
| _CPPv4N5cudaq16bit_flip_channelE) | -   [cudaq::product_op::operator- |
| -   [cudaq:                       |     (C++                          |
| :bit_flip_channel::num_parameters |     function)](api/langu          |
|     (C++                          | ages/cpp_api.html#_CPPv4I0EN5cuda |
|     member)](api/langua           | q10product_opmiE6sum_opI1TERK15sc |
| ges/cpp_api.html#_CPPv4N5cudaq16b | alar_operatorRK10product_opI1TE), |
| it_flip_channel14num_parametersE) |     [\[1\]](api/                  |
| -   [cud                          | languages/cpp_api.html#_CPPv4I0EN |
| aq::bit_flip_channel::num_targets | 5cudaq10product_opmiE6sum_opI1TER |
|     (C++                          | K15scalar_operatorRK6sum_opI1TE), |
|     member)](api/lan              |     [\[2\]](api/langu             |
| guages/cpp_api.html#_CPPv4N5cudaq | ages/cpp_api.html#_CPPv4I0EN5cuda |
| 16bit_flip_channel11num_targetsE) | q10product_opmiE6sum_opI1TERK15sc |
| -   [cudaq::boson_handler (C++    | alar_operatorRR10product_opI1TE), |
|                                   |     [\[3\]](api/                  |
|  class)](api/languages/cpp_api.ht | languages/cpp_api.html#_CPPv4I0EN |
| ml#_CPPv4N5cudaq13boson_handlerE) | 5cudaq10product_opmiE6sum_opI1TER |
| -   [cudaq::boson_op (C++         | K15scalar_operatorRR6sum_opI1TE), |
|     type)](api/languages/cpp_     |     [\[4\]](api/langu             |
| api.html#_CPPv4N5cudaq8boson_opE) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [cudaq::boson_op_term (C++    | q10product_opmiE6sum_opI1TERR15sc |
|                                   | alar_operatorRK10product_opI1TE), |
|   type)](api/languages/cpp_api.ht |     [\[5\]](api/                  |
| ml#_CPPv4N5cudaq13boson_op_termE) | languages/cpp_api.html#_CPPv4I0EN |
| -   [cudaq::CodeGenConfig (C++    | 5cudaq10product_opmiE6sum_opI1TER |
|                                   | R15scalar_operatorRK6sum_opI1TE), |
| struct)](api/languages/cpp_api.ht |     [\[6\]](api/langu             |
| ml#_CPPv4N5cudaq13CodeGenConfigE) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [cudaq::commutation_relations | q10product_opmiE6sum_opI1TERR15sc |
|     (C++                          | alar_operatorRR10product_opI1TE), |
|     struct)]                      |     [\[7\]](api/                  |
| (api/languages/cpp_api.html#_CPPv | languages/cpp_api.html#_CPPv4I0EN |
| 4N5cudaq21commutation_relationsE) | 5cudaq10product_opmiE6sum_opI1TER |
| -   [cudaq::complex (C++          | R15scalar_operatorRR6sum_opI1TE), |
|     type)](api/languages/cpp      |     [\[8\]](api/languages/cpp_a   |
| _api.html#_CPPv4N5cudaq7complexE) | pi.html#_CPPv4NKR5cudaq10product_ |
| -   [cudaq::complex_matrix (C++   | opmiERK10product_opI9HandlerTyE), |
|                                   |     [\[9\]](api/language          |
| class)](api/languages/cpp_api.htm | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| l#_CPPv4N5cudaq14complex_matrixE) | roduct_opmiERK15scalar_operator), |
| -                                 |     [\[10\]](api/languages/       |
|   [cudaq::complex_matrix::adjoint | cpp_api.html#_CPPv4NKR5cudaq10pro |
|     (C++                          | duct_opmiERK6sum_opI9HandlerTyE), |
|     function)](a                  |     [\[11\]](api/languages/cpp_a  |
| pi/languages/cpp_api.html#_CPPv4N | pi.html#_CPPv4NKR5cudaq10product_ |
| 5cudaq14complex_matrix7adjointEv) | opmiERR10product_opI9HandlerTyE), |
| -   [cudaq::                      |     [\[12\]](api/language         |
| complex_matrix::diagonal_elements | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|     (C++                          | roduct_opmiERR15scalar_operator), |
|     function)](api/languages      |     [\[13\]](api/languages/       |
| /cpp_api.html#_CPPv4NK5cudaq14com | cpp_api.html#_CPPv4NKR5cudaq10pro |
| plex_matrix17diagonal_elementsEi) | duct_opmiERR6sum_opI9HandlerTyE), |
| -   [cudaq::complex_matrix::dump  |     [\[                           |
|     (C++                          | 14\]](api/languages/cpp_api.html# |
|     function)](api/language       | _CPPv4NKR5cudaq10product_opmiEv), |
| s/cpp_api.html#_CPPv4NK5cudaq14co |     [\[15\]](api/languages/cpp_   |
| mplex_matrix4dumpERNSt7ostreamE), | api.html#_CPPv4NO5cudaq10product_ |
|     [\[1\]]                       | opmiERK10product_opI9HandlerTyE), |
| (api/languages/cpp_api.html#_CPPv |     [\[16\]](api/languag          |
| 4NK5cudaq14complex_matrix4dumpEv) | es/cpp_api.html#_CPPv4NO5cudaq10p |
| -   [c                            | roduct_opmiERK15scalar_operator), |
| udaq::complex_matrix::eigenvalues |     [\[17\]](api/languages        |
|     (C++                          | /cpp_api.html#_CPPv4NO5cudaq10pro |
|     function)](api/lan            | duct_opmiERK6sum_opI9HandlerTyE), |
| guages/cpp_api.html#_CPPv4NK5cuda |     [\[18\]](api/languages/cpp_   |
| q14complex_matrix11eigenvaluesEv) | api.html#_CPPv4NO5cudaq10product_ |
| -   [cu                           | opmiERR10product_opI9HandlerTyE), |
| daq::complex_matrix::eigenvectors |     [\[19\]](api/languag          |
|     (C++                          | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     function)](api/lang           | roduct_opmiERR15scalar_operator), |
| uages/cpp_api.html#_CPPv4NK5cudaq |     [\[20\]](api/languages        |
| 14complex_matrix12eigenvectorsEv) | /cpp_api.html#_CPPv4NO5cudaq10pro |
| -   [c                            | duct_opmiERR6sum_opI9HandlerTyE), |
| udaq::complex_matrix::exponential |     [                             |
|     (C++                          | \[21\]](api/languages/cpp_api.htm |
|     function)](api/la             | l#_CPPv4NO5cudaq10product_opmiEv) |
| nguages/cpp_api.html#_CPPv4N5cuda | -   [cudaq::product_op::operator/ |
| q14complex_matrix11exponentialEv) |     (C++                          |
| -                                 |     function)](api/language       |
|  [cudaq::complex_matrix::identity | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|     (C++                          | roduct_opdvERK15scalar_operator), |
|     function)](api/languages      |     [\[1\]](api/language          |
| /cpp_api.html#_CPPv4N5cudaq14comp | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| lex_matrix8identityEKNSt6size_tE) | roduct_opdvERR15scalar_operator), |
| -                                 |     [\[2\]](api/languag           |
| [cudaq::complex_matrix::kronecker | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     (C++                          | roduct_opdvERK15scalar_operator), |
|     function)](api/lang           |     [\[3\]](api/langua            |
| uages/cpp_api.html#_CPPv4I00EN5cu | ges/cpp_api.html#_CPPv4NO5cudaq10 |
| daq14complex_matrix9kroneckerE14c | product_opdvERR15scalar_operator) |
| omplex_matrix8Iterable8Iterable), | -                                 |
|     [\[1\]](api/l                 |    [cudaq::product_op::operator/= |
| anguages/cpp_api.html#_CPPv4N5cud |     (C++                          |
| aq14complex_matrix9kroneckerERK14 |     function)](api/langu          |
| complex_matrixRK14complex_matrix) | ages/cpp_api.html#_CPPv4N5cudaq10 |
| -   [cudaq::c                     | product_opdVERK15scalar_operator) |
| omplex_matrix::minimal_eigenvalue | -   [cudaq::product_op::operator= |
|     (C++                          |     (C++                          |
|     function)](api/languages/     |     function)](api/l              |
| cpp_api.html#_CPPv4NK5cudaq14comp | anguages/cpp_api.html#_CPPv4I00EN |
| lex_matrix18minimal_eigenvalueEv) | 5cudaq10product_opaSER10product_o |
| -   [                             | pI9HandlerTyERK10product_opI1TE), |
| cudaq::complex_matrix::operator() |     [\[1\]](api/languages/cpp     |
|     (C++                          | _api.html#_CPPv4N5cudaq10product_ |
|     function)](api/languages/cpp  | opaSERK10product_opI9HandlerTyE), |
| _api.html#_CPPv4N5cudaq14complex_ |     [\[2\]](api/languages/cp      |
| matrixclENSt6size_tENSt6size_tE), | p_api.html#_CPPv4N5cudaq10product |
|     [\[1\]](api/languages/cpp     | _opaSERR10product_opI9HandlerTyE) |
| _api.html#_CPPv4NK5cudaq14complex | -                                 |
| _matrixclENSt6size_tENSt6size_tE) |    [cudaq::product_op::operator== |
| -   [                             |     (C++                          |
| cudaq::complex_matrix::operator\* |     function)](api/languages/cpp  |
|     (C++                          | _api.html#_CPPv4NK5cudaq10product |
|     function)](api/langua         | _opeqERK10product_opI9HandlerTyE) |
| ges/cpp_api.html#_CPPv4N5cudaq14c | -                                 |
| omplex_matrixmlEN14complex_matrix |  [cudaq::product_op::operator\[\] |
| 10value_typeERK14complex_matrix), |     (C++                          |
|     [\[1\]                        |     function)](ap                 |
| ](api/languages/cpp_api.html#_CPP | i/languages/cpp_api.html#_CPPv4NK |
| v4N5cudaq14complex_matrixmlERK14c | 5cudaq10product_opixENSt6size_tE) |
| omplex_matrixRK14complex_matrix), | -                                 |
|                                   |    [cudaq::product_op::product_op |
|  [\[2\]](api/languages/cpp_api.ht |     (C++                          |
| ml#_CPPv4N5cudaq14complex_matrixm |     f                             |
| lERK14complex_matrixRKNSt6vectorI | unction)](api/languages/cpp_api.h |
| N14complex_matrix10value_typeEEE) | tml#_CPPv4I00EN5cudaq10product_op |
| -                                 | 10product_opERK10product_opI1TE), |
| [cudaq::complex_matrix::operator+ |     [\[1\]]                       |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     function                      | 4I00EN5cudaq10product_op10product |
| )](api/languages/cpp_api.html#_CP | _opERK10product_opI1TERKN14matrix |
| Pv4N5cudaq14complex_matrixplERK14 | _handler20commutation_behaviorE), |
| complex_matrixRK14complex_matrix) |                                   |
| -                                 |   [\[2\]](api/languages/cpp_api.h |
| [cudaq::complex_matrix::operator- | tml#_CPPv4N5cudaq10product_op10pr |
|     (C++                          | oduct_opENSt6size_tENSt6size_tE), |
|     function                      |     [\[3\]](api/languages/cp      |
| )](api/languages/cpp_api.html#_CP | p_api.html#_CPPv4N5cudaq10product |
| Pv4N5cudaq14complex_matrixmiERK14 | _op10product_opENSt7complexIdEE), |
| complex_matrixRK14complex_matrix) |     [\[4\]](api/l                 |
| -   [cu                           | anguages/cpp_api.html#_CPPv4N5cud |
| daq::complex_matrix::operator\[\] | aq10product_op10product_opERK10pr |
|     (C++                          | oduct_opI9HandlerTyENSt6size_tE), |
|                                   |     [\[5\]](api/l                 |
|  function)](api/languages/cpp_api | anguages/cpp_api.html#_CPPv4N5cud |
| .html#_CPPv4N5cudaq14complex_matr | aq10product_op10product_opERR10pr |
| ixixERKNSt6vectorINSt6size_tEEE), | oduct_opI9HandlerTyENSt6size_tE), |
|     [\[1\]](api/languages/cpp_api |     [\[6\]](api/languages         |
| .html#_CPPv4NK5cudaq14complex_mat | /cpp_api.html#_CPPv4N5cudaq10prod |
| rixixERKNSt6vectorINSt6size_tEEE) | uct_op10product_opERR9HandlerTy), |
| -   [cudaq::complex_matrix::power |     [\[7\]](ap                    |
|     (C++                          | i/languages/cpp_api.html#_CPPv4N5 |
|     function)]                    | cudaq10product_op10product_opEd), |
| (api/languages/cpp_api.html#_CPPv |     [\[8\]](a                     |
| 4N5cudaq14complex_matrix5powerEi) | pi/languages/cpp_api.html#_CPPv4N |
| -                                 | 5cudaq10product_op10product_opEv) |
|  [cudaq::complex_matrix::set_zero | -   [cuda                         |
|     (C++                          | q::product_op::to_diagonal_matrix |
|     function)](ap                 |     (C++                          |
| i/languages/cpp_api.html#_CPPv4N5 |     function)](api/               |
| cudaq14complex_matrix8set_zeroEv) | languages/cpp_api.html#_CPPv4NK5c |
| -                                 | udaq10product_op18to_diagonal_mat |
| [cudaq::complex_matrix::to_string | rixENSt13unordered_mapINSt6size_t |
|     (C++                          | ENSt7int64_tEEERKNSt13unordered_m |
|     function)](api/               | apINSt6stringENSt7complexIdEEEEb) |
| languages/cpp_api.html#_CPPv4NK5c | -   [cudaq::product_op::to_matrix |
| udaq14complex_matrix9to_stringEv) |     (C++                          |
| -   [                             |     funct                         |
| cudaq::complex_matrix::value_type | ion)](api/languages/cpp_api.html# |
|     (C++                          | _CPPv4NK5cudaq10product_op9to_mat |
|     type)](api/                   | rixENSt13unordered_mapINSt6size_t |
| languages/cpp_api.html#_CPPv4N5cu | ENSt7int64_tEEERKNSt13unordered_m |
| daq14complex_matrix10value_typeE) | apINSt6stringENSt7complexIdEEEEb) |
| -   [cudaq::contrib (C++          | -   [cu                           |
|     type)](api/languages/cpp      | daq::product_op::to_sparse_matrix |
| _api.html#_CPPv4N5cudaq7contribE) |     (C++                          |
| -                                 |     function)](ap                 |
| [cudaq::contrib::amplitude_encode | i/languages/cpp_api.html#_CPPv4NK |
|     (C++                          | 5cudaq10product_op16to_sparse_mat |
|     function)](api/language       | rixENSt13unordered_mapINSt6size_t |
| s/cpp_api.html#_CPPv4N5cudaq7cont | ENSt7int64_tEEERKNSt13unordered_m |
| rib16amplitude_encodeENSt4spanIKN | apINSt6stringENSt7complexIdEEEEb) |
| St7complexIdEEEENSt7complexIdEE), | -   [cudaq::product_op::to_string |
|     [\[1\]](api/language          |     (C++                          |
| s/cpp_api.html#_CPPv4N5cudaq7cont |     function)](                   |
| rib16amplitude_encodeENSt4spanIKN | api/languages/cpp_api.html#_CPPv4 |
| St7complexIfEEEENSt7complexIdEE), | NK5cudaq10product_op9to_stringEv) |
|     [\[2\]                        | -                                 |
| ](api/languages/cpp_api.html#_CPP |  [cudaq::product_op::\~product_op |
| v4N5cudaq7contrib16amplitude_enco |     (C++                          |
| deENSt4spanIKdEENSt7complexIdEE), |     fu                            |
|     [\[3\]                        | nction)](api/languages/cpp_api.ht |
| ](api/languages/cpp_api.html#_CPP | ml#_CPPv4N5cudaq10product_opD0Ev) |
| v4N5cudaq7contrib16amplitude_enco | -   [cudaq::ptsbe (C++            |
| deENSt4spanIKfEENSt7complexIdEE), |     type)](api/languages/c        |
|                                   | pp_api.html#_CPPv4N5cudaq5ptsbeE) |
| [\[4\]](api/languages/cpp_api.htm | -   [cudaq::p                     |
| l#_CPPv4N5cudaq7contrib16amplitud | tsbe::ConditionalSamplingStrategy |
| e_encodeERK5stateNSt7complexIdEE) |     (C++                          |
| -                                 |     class)](api/languag           |
|   [cudaq::contrib::angular_encode | es/cpp_api.html#_CPPv4N5cudaq5pts |
|     (C++                          | be27ConditionalSamplingStrategyE) |
|                                   | -   [cudaq::ptsbe::C              |
|  function)](api/languages/cpp_api | onditionalSamplingStrategy::clone |
| .html#_CPPv4I0EN5cudaq7contrib14a |     (C++                          |
| ngular_encodeEvRR6KernelR10QuakeV |                                   |
| alueNSt4spanIKdEE12RotationAxis), |    function)](api/languages/cpp_a |
|     [\[1\]](api/languages/cpp_api | pi.html#_CPPv4NK5cudaq5ptsbe27Con |
| .html#_CPPv4I0EN5cudaq7contrib14a | ditionalSamplingStrategy5cloneEv) |
| ngular_encodeEvRR6KernelR10QuakeV | -   [cuda                         |
| alueR10QuakeValue12RotationAxis), | q::ptsbe::ConditionalSamplingStra |
|                                   | tegy::ConditionalSamplingStrategy |
|   [\[2\]](api/languages/cpp_api.h |     (C++                          |
| tml#_CPPv4I0EN5cudaq7contrib14ang |     function)](api/lang           |
| ular_encodeEvRR6KernelR10QuakeVal | uages/cpp_api.html#_CPPv4N5cudaq5 |
| ueRKNSt6vectorIdEE12RotationAxis) | ptsbe27ConditionalSamplingStrateg |
| -   [cudaq::contrib::draw (C++    | y27ConditionalSamplingStrategyE19 |
|     function)                     | TrajectoryPredicateNSt8uint64_tE) |
| ](api/languages/cpp_api.html#_CPP | -                                 |
| v4I0DpEN5cudaq7contrib4drawENSt6s |   [cudaq::ptsbe::ConditionalSampl |
| tringERR13QuantumKernelDpRR4Args) | ingStrategy::generateTrajectories |
| -                                 |     (C++                          |
| [cudaq::contrib::get_unitary_cmat |     function)](api/language       |
|     (C++                          | s/cpp_api.html#_CPPv4NK5cudaq5pts |
|     function)](api/languages/cp   | be27ConditionalSamplingStrategy20 |
| p_api.html#_CPPv4I0DpEN5cudaq7con | generateTrajectoriesENSt4spanIKN6 |
| trib16get_unitary_cmatE14complex_ | detail10NoisePointEEENSt6size_tE) |
| matrixRR13QuantumKernelDpRR4Args) | -   [cudaq::ptsbe::               |
| -   [cudaq::contrib::RotationAxis | ConditionalSamplingStrategy::name |
|     (C++                          |     (C++                          |
|     enum)                         |     function)](api/languages/cpp_ |
| ](api/languages/cpp_api.html#_CPP | api.html#_CPPv4NK5cudaq5ptsbe27Co |
| v4N5cudaq7contrib12RotationAxisE) | nditionalSamplingStrategy4nameEv) |
| -                                 | -   [cudaq:                       |
|  [cudaq::contrib::RotationAxis::X | :ptsbe::ConditionalSamplingStrate |
|     (C++                          | gy::\~ConditionalSamplingStrategy |
|     enumerator)](                 |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     function)](api/languages/     |
| N5cudaq7contrib12RotationAxis1XE) | cpp_api.html#_CPPv4N5cudaq5ptsbe2 |
| -                                 | 7ConditionalSamplingStrategyD0Ev) |
|  [cudaq::contrib::RotationAxis::Y | -                                 |
|     (C++                          | [cudaq::ptsbe::detail::NoisePoint |
|     enumerator)](                 |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     struct)](a                    |
| N5cudaq7contrib12RotationAxis1YE) | pi/languages/cpp_api.html#_CPPv4N |
| -                                 | 5cudaq5ptsbe6detail10NoisePointE) |
|  [cudaq::contrib::RotationAxis::Z | -   [cudaq::p                     |
|     (C++                          | tsbe::detail::NoisePoint::channel |
|     enumerator)](                 |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     member)](api/langu            |
| N5cudaq7contrib12RotationAxis1ZE) | ages/cpp_api.html#_CPPv4N5cudaq5p |
| -   [cudaq::cudaq_json (C++       | tsbe6detail10NoisePoint7channelE) |
|     class)](api/languages/cpp_api | -   [cudaq::ptsbe::det            |
| .html#_CPPv4N5cudaq10cudaq_jsonE) | ail::NoisePoint::circuit_location |
| -   [cudaq::DefaultQPU (C++       |     (C++                          |
|     class)](api/languages/cpp_api |     member)](api/languages/cpp_a  |
| .html#_CPPv4N5cudaq10DefaultQPUE) | pi.html#_CPPv4N5cudaq5ptsbe6detai |
| -   [cudaq::dem_from_kernel (C++  | l10NoisePoint16circuit_locationE) |
|     function)](api                | -   [cudaq::p                     |
| /languages/cpp_api.html#_CPPv4I0D | tsbe::detail::NoisePoint::op_name |
| pEN5cudaq15dem_from_kernelENSt6st |     (C++                          |
| ringERR13QuantumKernelDpRR4Args), |     member)](api/langu            |
|     [                             | ages/cpp_api.html#_CPPv4N5cudaq5p |
| \[1\]](api/languages/cpp_api.html | tsbe6detail10NoisePoint7op_nameE) |
| #_CPPv4I0DpEN5cudaq15dem_from_ker | -   [cudaq::                      |
| nelENSt6stringERR13QuantumKernelP | ptsbe::detail::NoisePoint::qubits |
| KN5cudaq11noise_modelEDpRR4Args), |     (C++                          |
|     [\[2\]](api/languages/cp      |     member)](api/lang             |
| p_api.html#_CPPv4I0DpEN5cudaq15de | uages/cpp_api.html#_CPPv4N5cudaq5 |
| m_from_kernelENSt6stringERR13Quan | ptsbe6detail10NoisePoint6qubitsE) |
| tumKernelPKN5cudaq11noise_modelER | -   [cudaq::                      |
| KN5cudaq11dem_optionsEDpRR4Args), | ptsbe::ExhaustiveSamplingStrategy |
|     [\[3\]](ap                    |     (C++                          |
| i/languages/cpp_api.html#_CPPv4I0 |     class)](api/langua            |
| DpEN5cudaq15dem_from_kernelENSt6s | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| tringERR13QuantumKernelPKN5cudaq1 | sbe26ExhaustiveSamplingStrategyE) |
| 1noise_modelERKN5cudaq11dem_optio | -   [cudaq::ptsbe::               |
| nsERN5cudaq15M2DSparseMatrixERN5c | ExhaustiveSamplingStrategy::clone |
| udaq15M2OSparseMatrixEDpRR4Args), |     (C++                          |
|     [\[4\]](api/language          |     function)](api/languages/cpp_ |
| s/cpp_api.html#_CPPv4I0DpEN5cudaq | api.html#_CPPv4NK5cudaq5ptsbe26Ex |
| 15dem_from_kernelENSt6stringERR13 | haustiveSamplingStrategy5cloneEv) |
| QuantumKernelPKN5cudaq11noise_mod | -   [cu                           |
| elERN5cudaq15M2DSparseMatrixERN5c | daq::ptsbe::ExhaustiveSamplingStr |
| udaq15M2OSparseMatrixEDpRR4Args), | ategy::ExhaustiveSamplingStrategy |
|     [\[5\]](api/languages/cpp_api |     (C++                          |
| .html#_CPPv4I0DpEN5cudaq15dem_fro |     function)](api/la             |
| m_kernelENSt6stringERR13QuantumKe | nguages/cpp_api.html#_CPPv4N5cuda |
| rnelRN5cudaq15M2DSparseMatrixERN5 | q5ptsbe26ExhaustiveSamplingStrate |
| cudaq15M2OSparseMatrixEDpRR4Args) | gy26ExhaustiveSamplingStrategyEv) |
| -   [cudaq::dem_options (C++      | -                                 |
|                                   |    [cudaq::ptsbe::ExhaustiveSampl |
|   struct)](api/languages/cpp_api. | ingStrategy::generateTrajectories |
| html#_CPPv4N5cudaq11dem_optionsE) |     (C++                          |
| -   [cudaq::d                     |     function)](api/languag        |
| em_options::allow_gauge_detectors | es/cpp_api.html#_CPPv4NK5cudaq5pt |
|     (C++                          | sbe26ExhaustiveSamplingStrategy20 |
|     member)](api/language         | generateTrajectoriesENSt4spanIKN6 |
| s/cpp_api.html#_CPPv4N5cudaq11dem | detail10NoisePointEEENSt6size_tE) |
| _options21allow_gauge_detectorsE) | -   [cudaq::ptsbe:                |
| -   [cudaq::dem_options::appr     | :ExhaustiveSamplingStrategy::name |
| oximate_disjoint_errors_threshold |     (C++                          |
|     (C++                          |     function)](api/languages/cpp  |
|     memb                          | _api.html#_CPPv4NK5cudaq5ptsbe26E |
| er)](api/languages/cpp_api.html#_ | xhaustiveSamplingStrategy4nameEv) |
| CPPv4N5cudaq11dem_options37approx | -   [cuda                         |
| imate_disjoint_errors_thresholdE) | q::ptsbe::ExhaustiveSamplingStrat |
| -   [cuda                         | egy::\~ExhaustiveSamplingStrategy |
| q::dem_options::block_decompositi |     (C++                          |
| on_from_introducing_remnant_edges |     function)](api/languages      |
|     (C++                          | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
|     member)](api/lang             | 26ExhaustiveSamplingStrategyD0Ev) |
| uages/cpp_api.html#_CPPv4N5cudaq1 | -   [cuda                         |
| 1dem_options50block_decomposition | q::ptsbe::OrderedSamplingStrategy |
| _from_introducing_remnant_edgesE) |     (C++                          |
| -   [cud                          |     class)](api/lan               |
| aq::dem_options::decompose_errors | guages/cpp_api.html#_CPPv4N5cudaq |
|     (C++                          | 5ptsbe23OrderedSamplingStrategyE) |
|     member)](api/lan              | -   [cudaq::ptsb                  |
| guages/cpp_api.html#_CPPv4N5cudaq | e::OrderedSamplingStrategy::clone |
| 11dem_options16decompose_errorsE) |     (C++                          |
| -                                 |     function)](api/languages/c    |
|   [cudaq::dem_options::fold_loops | pp_api.html#_CPPv4NK5cudaq5ptsbe2 |
|     (C++                          | 3OrderedSamplingStrategy5cloneEv) |
|     member)](a                    | -   [cudaq::ptsbe::OrderedSampl   |
| pi/languages/cpp_api.html#_CPPv4N | ingStrategy::generateTrajectories |
| 5cudaq11dem_options10fold_loopsE) |     (C++                          |
| -   [cudaq::dem_optio             |     function)](api/lang           |
| ns::ignore_decomposition_failures | uages/cpp_api.html#_CPPv4NK5cudaq |
|     (C++                          | 5ptsbe23OrderedSamplingStrategy20 |
|     member)](api/languages/cpp_ap | generateTrajectoriesENSt4spanIKN6 |
| i.html#_CPPv4N5cudaq11dem_options | detail10NoisePointEEENSt6size_tE) |
| 29ignore_decomposition_failuresE) | -   [cudaq::pts                   |
| -   [cudaq::dem_opt               | be::OrderedSamplingStrategy::name |
| ions::return_measurement_matrices |     (C++                          |
|     (C++                          |     function)](api/languages/     |
|     member)](api/languages/cpp_   | cpp_api.html#_CPPv4NK5cudaq5ptsbe |
| api.html#_CPPv4N5cudaq11dem_optio | 23OrderedSamplingStrategy4nameEv) |
| ns27return_measurement_matricesE) | -                                 |
| -   [cudaq::depolarization1 (C++  |    [cudaq::ptsbe::OrderedSampling |
|     c                             | Strategy::OrderedSamplingStrategy |
| lass)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq15depolarization1E) |     function)](                   |
| -   [cudaq::depolarization2 (C++  | api/languages/cpp_api.html#_CPPv4 |
|     c                             | N5cudaq5ptsbe23OrderedSamplingStr |
| lass)](api/languages/cpp_api.html | ategy23OrderedSamplingStrategyEv) |
| #_CPPv4N5cudaq15depolarization2E) | -                                 |
| -   [cudaq:                       |  [cudaq::ptsbe::OrderedSamplingSt |
| :depolarization2::depolarization2 | rategy::\~OrderedSamplingStrategy |
|     (C++                          |     (C++                          |
|     function)](api/languages/cp   |     function)](api/langua         |
| p_api.html#_CPPv4N5cudaq15depolar | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| ization215depolarization2EK4real) | sbe23OrderedSamplingStrategyD0Ev) |
| -   [cudaq                        | -   [cudaq::pts                   |
| ::depolarization2::num_parameters | be::ProbabilisticSamplingStrategy |
|     (C++                          |     (C++                          |
|     member)](api/langu            |     class)](api/languages         |
| ages/cpp_api.html#_CPPv4N5cudaq15 | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
| depolarization214num_parametersE) | 29ProbabilisticSamplingStrategyE) |
| -   [cu                           | -   [cudaq::ptsbe::Pro            |
| daq::depolarization2::num_targets | babilisticSamplingStrategy::clone |
|     (C++                          |     (C++                          |
|     member)](api/la               |                                   |
| nguages/cpp_api.html#_CPPv4N5cuda |  function)](api/languages/cpp_api |
| q15depolarization211num_targetsE) | .html#_CPPv4NK5cudaq5ptsbe29Proba |
| -                                 | bilisticSamplingStrategy5cloneEv) |
|    [cudaq::depolarization_channel | -                                 |
|     (C++                          | [cudaq::ptsbe::ProbabilisticSampl |
|     class)](                      | ingStrategy::generateTrajectories |
| api/languages/cpp_api.html#_CPPv4 |     (C++                          |
| N5cudaq22depolarization_channelE) |     function)](api/languages/     |
| -   [cudaq::depol                 | cpp_api.html#_CPPv4NK5cudaq5ptsbe |
| arization_channel::num_parameters | 29ProbabilisticSamplingStrategy20 |
|     (C++                          | generateTrajectoriesENSt4spanIKN6 |
|     member)](api/languages/cp     | detail10NoisePointEEENSt6size_tE) |
| p_api.html#_CPPv4N5cudaq22depolar | -   [cudaq::ptsbe::Pr             |
| ization_channel14num_parametersE) | obabilisticSamplingStrategy::name |
| -   [cudaq::de                    |     (C++                          |
| polarization_channel::num_targets |                                   |
|     (C++                          |   function)](api/languages/cpp_ap |
|     member)](api/languages        | i.html#_CPPv4NK5cudaq5ptsbe29Prob |
| /cpp_api.html#_CPPv4N5cudaq22depo | abilisticSamplingStrategy4nameEv) |
| larization_channel11num_targetsE) | -   [cudaq::p                     |
| -   [cudaq::detail (C++           | tsbe::ProbabilisticSamplingStrate |
|     type)](api/languages/cp       | gy::ProbabilisticSamplingStrategy |
| p_api.html#_CPPv4N5cudaq6detailE) |     (C++                          |
| -   [cudaq::detail::future (C++   |     function)]                    |
|                                   | (api/languages/cpp_api.html#_CPPv |
|   class)](api/languages/cpp_api.h | 4N5cudaq5ptsbe29ProbabilisticSamp |
| tml#_CPPv4N5cudaq6detail6futureE) | lingStrategy29ProbabilisticSampli |
| -                                 | ngStrategyENSt8optionalINSt8uint6 |
|    [cudaq::detail::future::future | 4_tEEENSt8optionalINSt6size_tEEE) |
|     (C++                          | -   [cudaq::pts                   |
|     functi                        | be::ProbabilisticSamplingStrategy |
| on)](api/languages/cpp_api.html#_ | ::\~ProbabilisticSamplingStrategy |
| CPPv4N5cudaq6detail6future6future |     (C++                          |
| ERNSt6vectorI3JobEERNSt6stringERN |     function)](api/languages/cp   |
| St3mapINSt6stringENSt6stringEEE), | p_api.html#_CPPv4N5cudaq5ptsbe29P |
|     [\[1\]](api/lan               | robabilisticSamplingStrategyD0Ev) |
| guages/cpp_api.html#_CPPv4N5cudaq | -                                 |
| 6detail6future6futureERR6future), | [cudaq::ptsbe::PTSBEExecutionData |
|     [\[2\]                        |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     struct)](ap                   |
| v4N5cudaq6detail6future6futureEv) | i/languages/cpp_api.html#_CPPv4N5 |
| -   [c                            | cudaq5ptsbe18PTSBEExecutionDataE) |
| udaq::detail::kernel_builder_base | -   [cudaq::ptsbe::PTSBE          |
|     (C++                          | ExecutionData::count_instructions |
|     class)](api/                  |     (C++                          |
| languages/cpp_api.html#_CPPv4N5cu |     function)](api/l              |
| daq6detail19kernel_builder_baseE) | anguages/cpp_api.html#_CPPv4NK5cu |
| -   [cudaq::detail::              | daq5ptsbe18PTSBEExecutionData18co |
| kernel_builder_base::operator\<\< | unt_instructionsE20TraceInstructi |
|     (C++                          | onTypeNSt8optionalINSt6stringEEE) |
|     function)](api/langu          | -   [cudaq::ptsbe::P              |
| ages/cpp_api.html#_CPPv4N5cudaq6d | TSBEExecutionData::get_trajectory |
| etail19kernel_builder_baselsERNSt |     (C++                          |
| 7ostreamERK19kernel_builder_base) |     function                      |
| -                                 | )](api/languages/cpp_api.html#_CP |
| [cudaq::detail::KernelBuilderType | Pv4NK5cudaq5ptsbe18PTSBEExecution |
|     (C++                          | Data14get_trajectoryENSt6size_tE) |
|     class)](ap                    | -   [cudaq::ptsbe:                |
| i/languages/cpp_api.html#_CPPv4N5 | :PTSBEExecutionData::instructions |
| cudaq6detail17KernelBuilderTypeE) |     (C++                          |
| -   [cudaq::                      |     member)](api/languages/cp     |
| detail::KernelBuilderType::create | p_api.html#_CPPv4N5cudaq5ptsbe18P |
|     (C++                          | TSBEExecutionData12instructionsE) |
|     function                      | -   [cudaq::ptsbe:                |
| )](api/languages/cpp_api.html#_CP | :PTSBEExecutionData::trajectories |
| Pv4N5cudaq6detail17KernelBuilderT |     (C++                          |
| ype6createEPN4mlir11MLIRContextE) |     member)](api/languages/cp     |
| -   [cudaq::detail::Ker           | p_api.html#_CPPv4N5cudaq5ptsbe18P |
| nelBuilderType::KernelBuilderType | TSBEExecutionData12trajectoriesE) |
|     (C++                          | -   [cudaq::ptsbe::PTSBEOptions   |
|     function)](api/lan            |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     struc                         |
| 6detail17KernelBuilderType17Kerne | t)](api/languages/cpp_api.html#_C |
| lBuilderTypeERRNSt8functionIFN4ml | PPv4N5cudaq5ptsbe12PTSBEOptionsE) |
| ir4TypeEPN4mlir11MLIRContextEEEE) | -   [cudaq::ptsbe::PTSB           |
| -   [cudaq::detector (C++         | EOptions::include_sequential_data |
|     function)](api                |     (C++                          |
| /languages/cpp_api.html#_CPPv4IDp |                                   |
| EN5cudaq8detectorEvDpRR8MeasArgs) |    member)](api/languages/cpp_api |
| -   [cudaq::detectors (C++        | .html#_CPPv4N5cudaq5ptsbe12PTSBEO |
|     function)](api/languages/c    | ptions23include_sequential_dataE) |
| pp_api.html#_CPPv4N5cudaq9detecto | -   [cudaq::ptsb                  |
| rsERKNSt6vectorI14measure_resultE | e::PTSBEOptions::max_trajectories |
| ERKNSt6vectorI14measure_resultEE) |     (C++                          |
| -   [cudaq::diag_matrix_callback  |     member)](api/languages/       |
|     (C++                          | cpp_api.html#_CPPv4N5cudaq5ptsbe1 |
|     class)                        | 2PTSBEOptions16max_trajectoriesE) |
| ](api/languages/cpp_api.html#_CPP | -   [cudaq::ptsbe::PT             |
| v4N5cudaq20diag_matrix_callbackE) | SBEOptions::return_execution_data |
| -   [cudaq::dyn (C++              |     (C++                          |
|     member)](api/languages        |     member)](api/languages/cpp_a  |
| /cpp_api.html#_CPPv4N5cudaq3dynE) | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
| -   [cudaq::ExecutionContext (C++ | EOptions21return_execution_dataE) |
|     cl                            | -   [cudaq::pts                   |
| ass)](api/languages/cpp_api.html# | be::PTSBEOptions::shot_allocation |
| _CPPv4N5cudaq16ExecutionContextE) |     (C++                          |
| -   [c                            |     member)](api/languages        |
| udaq::ExecutionContext::asyncExec | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
|     (C++                          | 12PTSBEOptions15shot_allocationE) |
|     member)](api/                 | -   [cud                          |
| languages/cpp_api.html#_CPPv4N5cu | aq::ptsbe::PTSBEOptions::strategy |
| daq16ExecutionContext9asyncExecE) |     (C++                          |
| -   [cud                          |     member)](api/l                |
| aq::ExecutionContext::asyncResult | anguages/cpp_api.html#_CPPv4N5cud |
|     (C++                          | aq5ptsbe12PTSBEOptions8strategyE) |
|     member)](api/lan              | -   [cudaq::ptsbe::PTSBETrace     |
| guages/cpp_api.html#_CPPv4N5cudaq |     (C++                          |
| 16ExecutionContext11asyncResultE) |     t                             |
| -   [cudaq:                       | ype)](api/languages/cpp_api.html# |
| :ExecutionContext::batchIteration | _CPPv4N5cudaq5ptsbe10PTSBETraceE) |
|     (C++                          | -   [                             |
|     member)](api/langua           | cudaq::ptsbe::PTSSamplingStrategy |
| ges/cpp_api.html#_CPPv4N5cudaq16E |     (C++                          |
| xecutionContext14batchIterationE) |     class)](api                   |
| -   [cudaq::E                     | /languages/cpp_api.html#_CPPv4N5c |
| xecutionContext::canHandleObserve | udaq5ptsbe19PTSSamplingStrategyE) |
|     (C++                          | -   [cudaq::                      |
|     member)](api/language         | ptsbe::PTSSamplingStrategy::clone |
| s/cpp_api.html#_CPPv4N5cudaq16Exe |     (C++                          |
| cutionContext16canHandleObserveE) |     function)](api/languag        |
| -   [cudaq::Executio              | es/cpp_api.html#_CPPv4NK5cudaq5pt |
| nContext::deferredKernelException | sbe19PTSSamplingStrategy5cloneEv) |
|     (C++                          | -   [cudaq::ptsbe::PTSSampl       |
|     member)](api/languages/cpp_a  | ingStrategy::generateTrajectories |
| pi.html#_CPPv4N5cudaq16ExecutionC |     (C++                          |
| ontext23deferredKernelExceptionE) |     function)](api/               |
| -   [cudaq::E                     | languages/cpp_api.html#_CPPv4NK5c |
| xecutionContext::ExecutionContext | udaq5ptsbe19PTSSamplingStrategy20 |
|     (C++                          | generateTrajectoriesENSt4spanIKN6 |
|     func                          | detail10NoisePointEEENSt6size_tE) |
| tion)](api/languages/cpp_api.html | -   [cudaq:                       |
| #_CPPv4N5cudaq16ExecutionContext1 | :ptsbe::PTSSamplingStrategy::name |
| 6ExecutionContextERKNSt6stringE), |     (C++                          |
|     [\[1\]](api/languages/        |     function)](api/langua         |
| cpp_api.html#_CPPv4N5cudaq16Execu | ges/cpp_api.html#_CPPv4NK5cudaq5p |
| tionContext16ExecutionContextERKN | tsbe19PTSSamplingStrategy4nameEv) |
| St6stringENSt6size_tENSt6size_tE) | -   [cudaq::ptsbe::PTSSampli      |
| -   [cudaq::Execu                 | ngStrategy::\~PTSSamplingStrategy |
| tionContext::explicitMeasurements |     (C++                          |
|     (C++                          |     function)](api/la             |
|     member)](api/languages/cp     | nguages/cpp_api.html#_CPPv4N5cuda |
| p_api.html#_CPPv4N5cudaq16Executi | q5ptsbe19PTSSamplingStrategyD0Ev) |
| onContext20explicitMeasurementsE) | -   [cudaq::ptsbe::sample (C++    |
| -   [cuda                         |                                   |
| q::ExecutionContext::futureResult |  function)](api/languages/cpp_api |
|     (C++                          | .html#_CPPv4I0DpEN5cudaq5ptsbe6sa |
|     member)](api/lang             | mpleE13sample_resultRK14sample_op |
| uages/cpp_api.html#_CPPv4N5cudaq1 | tionsRR13QuantumKernelDpRR4Args), |
| 6ExecutionContext12futureResultE) |     [\[1\]](api                   |
| -   [cudaq::ExecutionContext      | /languages/cpp_api.html#_CPPv4I0D |
| ::hasConditionalsOnMeasureResults | pEN5cudaq5ptsbe6sampleE13sample_r |
|     (C++                          | esultRKN5cudaq11noise_modelENSt6s |
|     mem                           | ize_tERR13QuantumKernelDpRR4Args) |
| ber)](api/languages/cpp_api.html# | -   [cudaq::ptsbe::sample_async   |
| _CPPv4N5cudaq16ExecutionContext31 |     (C++                          |
| hasConditionalsOnMeasureResultsE) |     function)](a                  |
| -   [cudaq:                       | pi/languages/cpp_api.html#_CPPv4I |
| :ExecutionContext::inKernelLaunch | 0DpEN5cudaq5ptsbe12sample_asyncE1 |
|     (C++                          | 9async_sample_resultRK14sample_op |
|     member)](api/langua           | tionsRR13QuantumKernelDpRR4Args), |
| ges/cpp_api.html#_CPPv4N5cudaq16E |     [\[1\]](api/languages/cp      |
| xecutionContext14inKernelLaunchE) | p_api.html#_CPPv4I0DpEN5cudaq5pts |
| -   [cu                           | be12sample_asyncE19async_sample_r |
| daq::ExecutionContext::kernelName | esultRKN5cudaq11noise_modelENSt6s |
|     (C++                          | ize_tERR13QuantumKernelDpRR4Args) |
|     member)](api/la               | -   [cudaq::ptsbe::sample_options |
| nguages/cpp_api.html#_CPPv4N5cuda |     (C++                          |
| q16ExecutionContext10kernelNameE) |     struct)                       |
| -   [cud                          | ](api/languages/cpp_api.html#_CPP |
| aq::ExecutionContext::kernelTrace | v4N5cudaq5ptsbe14sample_optionsE) |
|     (C++                          | -   [cudaq::ptsbe::sample_result  |
|     member)](api/lan              |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     class                         |
| 16ExecutionContext11kernelTraceE) | )](api/languages/cpp_api.html#_CP |
| -                                 | Pv4N5cudaq5ptsbe13sample_resultE) |
|    [cudaq::ExecutionContext::name | -   [cudaq::pts                   |
|     (C++                          | be::sample_result::execution_data |
|     member)]                      |     (C++                          |
| (api/languages/cpp_api.html#_CPPv |     function)](api/languages/c    |
| 4N5cudaq16ExecutionContext4nameE) | pp_api.html#_CPPv4NK5cudaq5ptsbe1 |
| -   [cu                           | 3sample_result14execution_dataEv) |
| daq::ExecutionContext::noiseModel | -   [cudaq::ptsbe::               |
|     (C++                          | sample_result::has_execution_data |
|     member)](api/la               |     (C++                          |
| nguages/cpp_api.html#_CPPv4N5cuda |                                   |
| q16ExecutionContext10noiseModelE) |    function)](api/languages/cpp_a |
| -   [cudaq::Exe                   | pi.html#_CPPv4NK5cudaq5ptsbe13sam |
| cutionContext::numberTrajectories | ple_result18has_execution_dataEv) |
|     (C++                          | -   [cudaq::pt                    |
|     member)](api/languages/       | sbe::sample_result::sample_result |
| cpp_api.html#_CPPv4N5cudaq16Execu |     (C++                          |
| tionContext18numberTrajectoriesE) |     function)](api/l              |
| -   [c                            | anguages/cpp_api.html#_CPPv4N5cud |
| udaq::ExecutionContext::optResult | aq5ptsbe13sample_result13sample_r |
|     (C++                          | esultERRN5cudaq13sample_resultE), |
|     member)](api/                 |                                   |
| languages/cpp_api.html#_CPPv4N5cu |  [\[1\]](api/languages/cpp_api.ht |
| daq16ExecutionContext9optResultE) | ml#_CPPv4N5cudaq5ptsbe13sample_re |
| -                                 | sult13sample_resultERRN5cudaq13sa |
|   [cudaq::ExecutionContext::qpuId | mple_resultE18PTSBEExecutionData) |
|     (C++                          | -   [cudaq::ptsbe::               |
|     member)](                     | sample_result::set_execution_data |
| api/languages/cpp_api.html#_CPPv4 |     (C++                          |
| N5cudaq16ExecutionContext5qpuIdE) |     function)](api/               |
| -   [cudaq                        | languages/cpp_api.html#_CPPv4N5cu |
| ::ExecutionContext::registerNames | daq5ptsbe13sample_result18set_exe |
|     (C++                          | cution_dataE18PTSBEExecutionData) |
|     member)](api/langu            | -   [cud                          |
| ages/cpp_api.html#_CPPv4N5cudaq16 | aq::ptsbe::ShotAllocationStrategy |
| ExecutionContext13registerNamesE) |     (C++                          |
| -   [cu                           |     struct)](using                |
| daq::ExecutionContext::reorderIdx | /examples/ptsbe.html#_CPPv4N5cuda |
|     (C++                          | q5ptsbe22ShotAllocationStrategyE) |
|     member)](api/la               | -   [cudaq::ptsbe::ShotAllocatio  |
| nguages/cpp_api.html#_CPPv4N5cuda | nStrategy::ShotAllocationStrategy |
| q16ExecutionContext10reorderIdxE) |     (C++                          |
| -                                 |     function)                     |
|   [cudaq::ExecutionContext::shots | ](using/examples/ptsbe.html#_CPPv |
|     (C++                          | 4N5cudaq5ptsbe22ShotAllocationStr |
|     member)](                     | ategy22ShotAllocationStrategyE4Ty |
| api/languages/cpp_api.html#_CPPv4 | pedNSt8optionalINSt8uint64_tEEE), |
| N5cudaq16ExecutionContext5shotsE) |     [\[1\                         |
| -   [cudaq::                      | ]](using/examples/ptsbe.html#_CPP |
| ExecutionContext::simulationState | v4N5cudaq5ptsbe22ShotAllocationSt |
|     (C++                          | rategy22ShotAllocationStrategyEv) |
|     member)](api/languag          | -   [cudaq::pt                    |
| es/cpp_api.html#_CPPv4N5cudaq16Ex | sbe::ShotAllocationStrategy::Type |
| ecutionContext15simulationStateE) |     (C++                          |
| -                                 |     enum)](using/exam             |
|    [cudaq::ExecutionContext::spin | ples/ptsbe.html#_CPPv4N5cudaq5pts |
|     (C++                          | be22ShotAllocationStrategy4TypeE) |
|     member)]                      | -   [cudaq::ptsbe::ShotAllocatio  |
| (api/languages/cpp_api.html#_CPPv | nStrategy::Type::HIGH_WEIGHT_BIAS |
| 4N5cudaq16ExecutionContext4spinE) |     (C++                          |
| -   [cudaq::                      |     enumerat                      |
| ExecutionContext::totalIterations | or)](using/examples/ptsbe.html#_C |
|     (C++                          | PPv4N5cudaq5ptsbe22ShotAllocation |
|     member)](api/languag          | Strategy4Type16HIGH_WEIGHT_BIASE) |
| es/cpp_api.html#_CPPv4N5cudaq16Ex | -   [cudaq::ptsbe::ShotAllocati   |
| ecutionContext15totalIterationsE) | onStrategy::Type::LOW_WEIGHT_BIAS |
| -   [cudaq::ExecutionResult (C++  |     (C++                          |
|     st                            |     enumera                       |
| ruct)](api/languages/cpp_api.html | tor)](using/examples/ptsbe.html#_ |
| #_CPPv4N5cudaq15ExecutionResultE) | CPPv4N5cudaq5ptsbe22ShotAllocatio |
| -   [cud                          | nStrategy4Type15LOW_WEIGHT_BIASE) |
| aq::ExecutionResult::appendResult | -   [cudaq::ptsbe::ShotAlloc      |
|     (C++                          | ationStrategy::Type::PROPORTIONAL |
|     functio                       |     (C++                          |
| n)](api/languages/cpp_api.html#_C |     enum                          |
| PPv4N5cudaq15ExecutionResult12app | erator)](using/examples/ptsbe.htm |
| endResultENSt6stringENSt6size_tE) | l#_CPPv4N5cudaq5ptsbe22ShotAlloca |
| -   [cu                           | tionStrategy4Type12PROPORTIONALE) |
| daq::ExecutionResult::deserialize | -   [cudaq::ptsbe::Shot           |
|     (C++                          | AllocationStrategy::Type::UNIFORM |
|     function)                     |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |                                   |
| v4N5cudaq15ExecutionResult11deser |   enumerator)](using/examples/pts |
| ializeERNSt6vectorINSt6size_tEEE) | be.html#_CPPv4N5cudaq5ptsbe22Shot |
| -   [cudaq:                       | AllocationStrategy4Type7UNIFORME) |
| :ExecutionResult::ExecutionResult | -                                 |
|     (C++                          |   [cudaq::ptsbe::TraceInstruction |
|     functio                       |     (C++                          |
| n)](api/languages/cpp_api.html#_C |     struct)](                     |
| PPv4N5cudaq15ExecutionResult15Exe | api/languages/cpp_api.html#_CPPv4 |
| cutionResultE16CountsDictionary), | N5cudaq5ptsbe16TraceInstructionE) |
|     [\[1\]](api/lan               | -   [cudaq:                       |
| guages/cpp_api.html#_CPPv4N5cudaq | :ptsbe::TraceInstruction::channel |
| 15ExecutionResult15ExecutionResul |     (C++                          |
| tE16CountsDictionaryNSt6stringE), |     member)](api/lang             |
|     [\[2\                         | uages/cpp_api.html#_CPPv4N5cudaq5 |
| ]](api/languages/cpp_api.html#_CP | ptsbe16TraceInstruction7channelE) |
| Pv4N5cudaq15ExecutionResult15Exec | -   [cudaq::                      |
| utionResultE16CountsDictionaryd), | ptsbe::TraceInstruction::controls |
|                                   |     (C++                          |
|    [\[3\]](api/languages/cpp_api. |     member)](api/langu            |
| html#_CPPv4N5cudaq15ExecutionResu | ages/cpp_api.html#_CPPv4N5cudaq5p |
| lt15ExecutionResultENSt6stringE), | tsbe16TraceInstruction8controlsE) |
|     [\[4\                         | -   [cud                          |
| ]](api/languages/cpp_api.html#_CP | aq::ptsbe::TraceInstruction::name |
| Pv4N5cudaq15ExecutionResult15Exec |     (C++                          |
| utionResultERK15ExecutionResult), |     member)](api/l                |
|     [\[5\                         | anguages/cpp_api.html#_CPPv4N5cud |
| ]](api/languages/cpp_api.html#_CP | aq5ptsbe16TraceInstruction4nameE) |
| Pv4N5cudaq15ExecutionResult15Exec | -   [cudaq                        |
| utionResultERR15ExecutionResult), | ::ptsbe::TraceInstruction::params |
|     [\[6\]](api/language          |     (C++                          |
| s/cpp_api.html#_CPPv4N5cudaq15Exe |     member)](api/lan              |
| cutionResult15ExecutionResultEd), | guages/cpp_api.html#_CPPv4N5cudaq |
|     [\[7\]](api/languag           | 5ptsbe16TraceInstruction6paramsE) |
| es/cpp_api.html#_CPPv4N5cudaq15Ex | -   [cudaq:                       |
| ecutionResult15ExecutionResultEv) | :ptsbe::TraceInstruction::targets |
| -   [                             |     (C++                          |
| cudaq::ExecutionResult::operator= |     member)](api/lang             |
|     (C++                          | uages/cpp_api.html#_CPPv4N5cudaq5 |
|     function)](api/languages/c    | ptsbe16TraceInstruction7targetsE) |
| pp_api.html#_CPPv4N5cudaq15Execut | -   [cudaq::ptsbe::T              |
| ionResultaSERK15ExecutionResult), | raceInstruction::TraceInstruction |
|     [\[1\]](api/languages/        |     (C++                          |
| cpp_api.html#_CPPv4N5cudaq15Execu |                                   |
| tionResultaSERR15ExecutionResult) |   function)](api/languages/cpp_ap |
| -   [c                            | i.html#_CPPv4N5cudaq5ptsbe16Trace |
| udaq::ExecutionResult::operator== | Instruction16TraceInstructionE20T |
|     (C++                          | raceInstructionTypeNSt6stringENSt |
|     function)](api/languages/c    | 6vectorINSt6size_tEEENSt6vectorIN |
| pp_api.html#_CPPv4NK5cudaq15Execu | St6size_tEEENSt6vectorIdEENSt8opt |
| tionResulteqERK15ExecutionResult) | ionalIN5cudaq13kraus_channelEEE), |
| -   [cud                          |     [\[1\]](api/languages/cpp_a   |
| aq::ExecutionResult::registerName | pi.html#_CPPv4N5cudaq5ptsbe16Trac |
|     (C++                          | eInstruction16TraceInstructionEv) |
|     member)](api/lan              | -   [cud                          |
| guages/cpp_api.html#_CPPv4N5cudaq | aq::ptsbe::TraceInstruction::type |
| 15ExecutionResult12registerNameE) |     (C++                          |
| -   [cudaq                        |     member)](api/l                |
| ::ExecutionResult::sequentialData | anguages/cpp_api.html#_CPPv4N5cud |
|     (C++                          | aq5ptsbe16TraceInstruction4typeE) |
|     member)](api/langu            | -   [c                            |
| ages/cpp_api.html#_CPPv4N5cudaq15 | udaq::ptsbe::TraceInstructionType |
| ExecutionResult14sequentialDataE) |     (C++                          |
| -   [                             |     enum)](api/                   |
| cudaq::ExecutionResult::serialize | languages/cpp_api.html#_CPPv4N5cu |
|     (C++                          | daq5ptsbe20TraceInstructionTypeE) |
|     function)](api/l              | -   [cudaq::                      |
| anguages/cpp_api.html#_CPPv4NK5cu | ptsbe::TraceInstructionType::Gate |
| daq15ExecutionResult9serializeEv) |     (C++                          |
| -   [cudaq::fermion_handler (C++  |     enumerator)](api/langu        |
|     c                             | ages/cpp_api.html#_CPPv4N5cudaq5p |
| lass)](api/languages/cpp_api.html | tsbe20TraceInstructionType4GateE) |
| #_CPPv4N5cudaq15fermion_handlerE) | -   [cudaq::ptsbe::               |
| -   [cudaq::fermion_op (C++       | TraceInstructionType::Measurement |
|     type)](api/languages/cpp_api  |     (C++                          |
| .html#_CPPv4N5cudaq10fermion_opE) |                                   |
| -   [cudaq::fermion_op_term (C++  |    enumerator)](api/languages/cpp |
|                                   | _api.html#_CPPv4N5cudaq5ptsbe20Tr |
| type)](api/languages/cpp_api.html | aceInstructionType11MeasurementE) |
| #_CPPv4N5cudaq15fermion_op_termE) | -   [cudaq::p                     |
| -   [cudaq::FermioniqQPU (C++     | tsbe::TraceInstructionType::Noise |
|                                   |     (C++                          |
|   class)](api/languages/cpp_api.h |     enumerator)](api/langua       |
| tml#_CPPv4N5cudaq12FermioniqQPUE) | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| -   [cudaq::get_state (C++        | sbe20TraceInstructionType5NoiseE) |
|                                   | -   [                             |
|    function)](api/languages/cpp_a | cudaq::ptsbe::TrajectoryPredicate |
| pi.html#_CPPv4I0DpEN5cudaq9get_st |     (C++                          |
| ateEDaRR13QuantumKernelDpRR4Args) |     type)](api                    |
| -   [cudaq::GPUEmulatedQPU (C++   | /languages/cpp_api.html#_CPPv4N5c |
|                                   | udaq5ptsbe19TrajectoryPredicateE) |
| class)](api/languages/cpp_api.htm | -   [cudaq::QPU (C++              |
| l#_CPPv4N5cudaq14GPUEmulatedQPUE) |     class)](api/languages         |
| -   [cudaq::gradient (C++         | /cpp_api.html#_CPPv4N5cudaq3QPUE) |
|     class)](api/languages/cpp_    | -   [cudaq::QPU::beginExecution   |
| api.html#_CPPv4N5cudaq8gradientE) |     (C++                          |
| -   [cudaq::gradient::clone (C++  |     function                      |
|     fun                           | )](api/languages/cpp_api.html#_CP |
| ction)](api/languages/cpp_api.htm | Pv4N5cudaq3QPU14beginExecutionEv) |
| l#_CPPv4N5cudaq8gradient5cloneEv) | -   [cuda                         |
| -   [cudaq::gradient::compute     | q::QPU::configureExecutionContext |
|     (C++                          |     (C++                          |
|     function)](api/language       |     funct                         |
| s/cpp_api.html#_CPPv4N5cudaq8grad | ion)](api/languages/cpp_api.html# |
| ient7computeERKNSt6vectorIdEERKNS | _CPPv4NK5cudaq3QPU25configureExec |
| t8functionIFdNSt6vectorIdEEEEEd), | utionContextER16ExecutionContext) |
|     [\[1\]](ap                    | -   [cudaq::QPU::endExecution     |
| i/languages/cpp_api.html#_CPPv4N5 |     (C++                          |
| cudaq8gradient7computeERKNSt6vect |     functi                        |
| orIdEERNSt6vectorIdEERK7spin_opd) | on)](api/languages/cpp_api.html#_ |
| -   [cudaq::gradient::gradient    | CPPv4N5cudaq3QPU12endExecutionEv) |
|     (C++                          | -   [cudaq::QPU::enqueue (C++     |
|     function)](api/lang           |     function)](ap                 |
| uages/cpp_api.html#_CPPv4I00EN5cu | i/languages/cpp_api.html#_CPPv4N5 |
| daq8gradient8gradientER7KernelT), | cudaq3QPU7enqueueER11QuantumTask) |
|                                   | -   [cud                          |
|    [\[1\]](api/languages/cpp_api. | aq::QPU::finalizeExecutionContext |
| html#_CPPv4I00EN5cudaq8gradient8g |     (C++                          |
| radientER7KernelTRR10ArgsMapper), |     func                          |
|     [\[2\                         | tion)](api/languages/cpp_api.html |
| ]](api/languages/cpp_api.html#_CP | #_CPPv4NK5cudaq3QPU24finalizeExec |
| Pv4I00EN5cudaq8gradient8gradientE | utionContextER16ExecutionContext) |
| RR13QuantumKernelRR10ArgsMapper), | -   [cudaq::QPU::getCompileTarget |
|     [\[3                          |     (C++                          |
| \]](api/languages/cpp_api.html#_C |     function)](api/languages/c    |
| PPv4N5cudaq8gradient8gradientERRN | pp_api.html#_CPPv4N5cudaq3QPU16ge |
| St8functionIFvNSt6vectorIdEEEEE), | tCompileTargetEPK13RuntimeTarget) |
|     [\[                           | -                                 |
| 4\]](api/languages/cpp_api.html#_ | [cudaq::QPU::getExecutionThreadId |
| CPPv4N5cudaq8gradient8gradientEv) |     (C++                          |
| -   [cudaq::gradient::setArgs     |     function)](api/               |
|     (C++                          | languages/cpp_api.html#_CPPv4NK5c |
|     fu                            | udaq3QPU20getExecutionThreadIdEv) |
| nction)](api/languages/cpp_api.ht | -   [cudaq::QPU::isEmulated (C++  |
| ml#_CPPv4I0DpEN5cudaq8gradient7se |     func                          |
| tArgsEvR13QuantumKernelDpRR4Args) | tion)](api/languages/cpp_api.html |
| -   [cudaq::gradient::setKernel   | #_CPPv4N5cudaq3QPU10isEmulatedEv) |
|     (C++                          | -   [cudaq::QPU::isSimulator (C++ |
|     function)](api/languages/c    |     funct                         |
| pp_api.html#_CPPv4I0EN5cudaq8grad | ion)](api/languages/cpp_api.html# |
| ient9setKernelEvR13QuantumKernel) | _CPPv4N5cudaq3QPU11isSimulatorEv) |
| -   [cud                          | -   [cudaq::QPU::onRandomSeedSet  |
| aq::gradients::central_difference |     (C++                          |
|     (C++                          |     function)](api/lang           |
|     class)](api/la                | uages/cpp_api.html#_CPPv4N5cudaq3 |
| nguages/cpp_api.html#_CPPv4N5cuda | QPU15onRandomSeedSetENSt6size_tE) |
| q9gradients18central_differenceE) | -   [cudaq::QPU::QPU (C++         |
| -   [cudaq::gra                   |     functio                       |
| dients::central_difference::clone | n)](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq3QPU3QPUENSt6size_tE), |
|     function)](api/languages      |                                   |
| /cpp_api.html#_CPPv4N5cudaq9gradi |  [\[1\]](api/languages/cpp_api.ht |
| ents18central_difference5cloneEv) | ml#_CPPv4N5cudaq3QPU3QPUERR3QPU), |
| -   [cudaq::gradi                 |     [\[2\]](api/languages/cpp_    |
| ents::central_difference::compute | api.html#_CPPv4N5cudaq3QPU3QPUEv) |
|     (C++                          | -   [cudaq::QPU::setId (C++       |
|     function)](                   |     function                      |
| api/languages/cpp_api.html#_CPPv4 | )](api/languages/cpp_api.html#_CP |
| N5cudaq9gradients18central_differ | Pv4N5cudaq3QPU5setIdENSt6size_tE) |
| ence7computeERKNSt6vectorIdEERKNS | -   [cudaq::QPU::setShots (C++    |
| t8functionIFdNSt6vectorIdEEEEEd), |     f                             |
|                                   | unction)](api/languages/cpp_api.h |
|   [\[1\]](api/languages/cpp_api.h | tml#_CPPv4N5cudaq3QPU8setShotsEi) |
| tml#_CPPv4N5cudaq9gradients18cent | -   [c                            |
| ral_difference7computeERKNSt6vect | udaq::QPU::shutdownExecutionQueue |
| orIdEERNSt6vectorIdEERK7spin_opd) |     (C++                          |
| -   [cudaq::gradie                |     function)](api/l              |
| nts::central_difference::gradient | anguages/cpp_api.html#_CPPv4N5cud |
|     (C++                          | aq3QPU22shutdownExecutionQueueEv) |
|     functio                       | -   [cudaq::QPU::\~QPU (C++       |
| n)](api/languages/cpp_api.html#_C |     function)](api/languages/cp   |
| PPv4I00EN5cudaq9gradients18centra | p_api.html#_CPPv4N5cudaq3QPUD0Ev) |
| l_difference8gradientER7KernelT), | -   [cudaq::QPUState (C++         |
|     [\[1\]](api/langua            |     class)](api/languages/cpp_    |
| ges/cpp_api.html#_CPPv4I00EN5cuda | api.html#_CPPv4N5cudaq8QPUStateE) |
| q9gradients18central_difference8g | -   [cudaq::qreg (C++             |
| radientER7KernelTRR10ArgsMapper), |     class)](api/lan               |
|     [\[2\]](api/languages/cpp_    | guages/cpp_api.html#_CPPv4I_NSt6s |
| api.html#_CPPv4I00EN5cudaq9gradie | ize_tE_NSt6size_tEEN5cudaq4qregE) |
| nts18central_difference8gradientE | -   [cudaq::qreg::back (C++       |
| RR13QuantumKernelRR10ArgsMapper), |     function)                     |
|     [\[3\]](api/languages/cpp     | ](api/languages/cpp_api.html#_CPP |
| _api.html#_CPPv4N5cudaq9gradients | v4N5cudaq4qreg4backENSt6size_tE), |
| 18central_difference8gradientERRN |     [\[1\]](api/languages/cpp_ap  |
| St8functionIFvNSt6vectorIdEEEEE), | i.html#_CPPv4N5cudaq4qreg4backEv) |
|     [\[4\]](api/languages/cp      | -   [cudaq::qreg::begin (C++      |
| p_api.html#_CPPv4N5cudaq9gradient |                                   |
| s18central_difference8gradientEv) |  function)](api/languages/cpp_api |
| -   [cud                          | .html#_CPPv4N5cudaq4qreg5beginEv) |
| aq::gradients::forward_difference | -   [cudaq::qreg::clear (C++      |
|     (C++                          |                                   |
|     class)](api/la                |  function)](api/languages/cpp_api |
| nguages/cpp_api.html#_CPPv4N5cuda | .html#_CPPv4N5cudaq4qreg5clearEv) |
| q9gradients18forward_differenceE) | -   [cudaq::qreg::front (C++      |
| -   [cudaq::gra                   |     function)]                    |
| dients::forward_difference::clone | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4N5cudaq4qreg5frontENSt6size_tE), |
|     function)](api/languages      |     [\[1\]](api/languages/cpp_api |
| /cpp_api.html#_CPPv4N5cudaq9gradi | .html#_CPPv4N5cudaq4qreg5frontEv) |
| ents18forward_difference5cloneEv) | -   [cudaq::qreg::operator\[\]    |
| -   [cudaq::gradi                 |     (C++                          |
| ents::forward_difference::compute |     functi                        |
|     (C++                          | on)](api/languages/cpp_api.html#_ |
|     function)](                   | CPPv4N5cudaq4qregixEKNSt6size_tE) |
| api/languages/cpp_api.html#_CPPv4 | -   [cudaq::qreg::qreg (C++       |
| N5cudaq9gradients18forward_differ |     function)                     |
| ence7computeERKNSt6vectorIdEERKNS | ](api/languages/cpp_api.html#_CPP |
| t8functionIFdNSt6vectorIdEEEEEd), | v4N5cudaq4qreg4qregENSt6size_tE), |
|                                   |     [\[1\]](api/languages/cpp_ap  |
|   [\[1\]](api/languages/cpp_api.h | i.html#_CPPv4N5cudaq4qreg4qregEv) |
| tml#_CPPv4N5cudaq9gradients18forw | -   [cudaq::qreg::size (C++       |
| ard_difference7computeERKNSt6vect |                                   |
| orIdEERNSt6vectorIdEERK7spin_opd) |  function)](api/languages/cpp_api |
| -   [cudaq::gradie                | .html#_CPPv4NK5cudaq4qreg4sizeEv) |
| nts::forward_difference::gradient | -   [cudaq::qreg::slice (C++      |
|     (C++                          |     function)](api/langu          |
|     functio                       | ages/cpp_api.html#_CPPv4N5cudaq4q |
| n)](api/languages/cpp_api.html#_C | reg5sliceENSt6size_tENSt6size_tE) |
| PPv4I00EN5cudaq9gradients18forwar | -   [cudaq::qreg::value_type (C++ |
| d_difference8gradientER7KernelT), |                                   |
|     [\[1\]](api/langua            | type)](api/languages/cpp_api.html |
| ges/cpp_api.html#_CPPv4I00EN5cuda | #_CPPv4N5cudaq4qreg10value_typeE) |
| q9gradients18forward_difference8g | -   [cudaq::qspan (C++            |
| radientER7KernelTRR10ArgsMapper), |     class)](api/lang              |
|     [\[2\]](api/languages/cpp_    | uages/cpp_api.html#_CPPv4I_NSt6si |
| api.html#_CPPv4I00EN5cudaq9gradie | ze_tE_NSt6size_tEEN5cudaq5qspanE) |
| nts18forward_difference8gradientE | -   [cudaq::QuakeValue (C++       |
| RR13QuantumKernelRR10ArgsMapper), |     class)](api/languages/cpp_api |
|     [\[3\]](api/languages/cpp     | .html#_CPPv4N5cudaq10QuakeValueE) |
| _api.html#_CPPv4N5cudaq9gradients | -   [cudaq::Q                     |
| 18forward_difference8gradientERRN | uakeValue::canValidateNumElements |
| St8functionIFvNSt6vectorIdEEEEE), |     (C++                          |
|     [\[4\]](api/languages/cp      |     function)](api/languages      |
| p_api.html#_CPPv4N5cudaq9gradient | /cpp_api.html#_CPPv4N5cudaq10Quak |
| s18forward_difference8gradientEv) | eValue22canValidateNumElementsEv) |
| -   [                             | -                                 |
| cudaq::gradients::parameter_shift |  [cudaq::QuakeValue::constantSize |
|     (C++                          |     (C++                          |
|     class)](api                   |     function)](api                |
| /languages/cpp_api.html#_CPPv4N5c | /languages/cpp_api.html#_CPPv4N5c |
| udaq9gradients15parameter_shiftE) | udaq10QuakeValue12constantSizeEv) |
| -   [cudaq::                      | -   [cudaq::QuakeValue::dump (C++ |
| gradients::parameter_shift::clone |     function)](api/lan            |
|     (C++                          | guages/cpp_api.html#_CPPv4N5cudaq |
|     function)](api/langua         | 10QuakeValue4dumpERNSt7ostreamE), |
| ges/cpp_api.html#_CPPv4N5cudaq9gr |     [\                            |
| adients15parameter_shift5cloneEv) | [1\]](api/languages/cpp_api.html# |
| -   [cudaq::gr                    | _CPPv4N5cudaq10QuakeValue4dumpEv) |
| adients::parameter_shift::compute | -   [cudaq                        |
|     (C++                          | ::QuakeValue::getRequiredElements |
|     function                      |     (C++                          |
| )](api/languages/cpp_api.html#_CP |     function)](api/langua         |
| Pv4N5cudaq9gradients15parameter_s | ges/cpp_api.html#_CPPv4N5cudaq10Q |
| hift7computeERKNSt6vectorIdEERKNS | uakeValue19getRequiredElementsEv) |
| t8functionIFdNSt6vectorIdEEEEEd), | -   [cudaq::QuakeValue::getValue  |
|     [\[1\]](api/languages/cpp_ap  |     (C++                          |
| i.html#_CPPv4N5cudaq9gradients15p |     function)]                    |
| arameter_shift7computeERKNSt6vect | (api/languages/cpp_api.html#_CPPv |
| orIdEERNSt6vectorIdEERK7spin_opd) | 4NK5cudaq10QuakeValue8getValueEv) |
| -   [cudaq::gra                   | -   [cudaq::QuakeValue::inverse   |
| dients::parameter_shift::gradient |     (C++                          |
|     (C++                          |     function)                     |
|     func                          | ](api/languages/cpp_api.html#_CPP |
| tion)](api/languages/cpp_api.html | v4NK5cudaq10QuakeValue7inverseEv) |
| #_CPPv4I00EN5cudaq9gradients15par | -                                 |
| ameter_shift8gradientER7KernelT), |    [cudaq::QuakeValue::isSequence |
|     [\[1\]](api/lan               |     (C++                          |
| guages/cpp_api.html#_CPPv4I00EN5c |     function)](a                  |
| udaq9gradients15parameter_shift8g | pi/languages/cpp_api.html#_CPPv4N |
| radientER7KernelTRR10ArgsMapper), | 5cudaq10QuakeValue10isSequenceEv) |
|     [\[2\]](api/languages/c       | -                                 |
| pp_api.html#_CPPv4I00EN5cudaq9gra |    [cudaq::QuakeValue::operator\* |
| dients15parameter_shift8gradientE |     (C++                          |
| RR13QuantumKernelRR10ArgsMapper), |     function)](api                |
|     [\[3\]](api/languages/        | /languages/cpp_api.html#_CPPv4N5c |
| cpp_api.html#_CPPv4N5cudaq9gradie | udaq10QuakeValuemlE10QuakeValue), |
| nts15parameter_shift8gradientERRN |                                   |
| St8functionIFvNSt6vectorIdEEEEE), | [\[1\]](api/languages/cpp_api.htm |
|     [\[4\]](api/languages         | l#_CPPv4N5cudaq10QuakeValuemlEKd) |
| /cpp_api.html#_CPPv4N5cudaq9gradi | -   [cudaq::QuakeValue::operator+ |
| ents15parameter_shift8gradientEv) |     (C++                          |
| -   [cudaq::kernel_builder (C++   |     function)](api                |
|     clas                          | /languages/cpp_api.html#_CPPv4N5c |
| s)](api/languages/cpp_api.html#_C | udaq10QuakeValueplE10QuakeValue), |
| PPv4IDpEN5cudaq14kernel_builderE) |     [                             |
| -   [c                            | \[1\]](api/languages/cpp_api.html |
| udaq::kernel_builder::constantVal | #_CPPv4N5cudaq10QuakeValueplEKd), |
|     (C++                          |                                   |
|     function)](api/la             | [\[2\]](api/languages/cpp_api.htm |
| nguages/cpp_api.html#_CPPv4N5cuda | l#_CPPv4N5cudaq10QuakeValueplEKi) |
| q14kernel_builder11constantValEd) | -   [cudaq::QuakeValue::operator- |
| -                                 |     (C++                          |
|  [cudaq::kernel_builder::detector |     function)](api                |
|     (C++                          | /languages/cpp_api.html#_CPPv4N5c |
|                                   | udaq10QuakeValuemiE10QuakeValue), |
|    function)](api/languages/cpp_a |     [                             |
| pi.html#_CPPv4IDpEN5cudaq14kernel | \[1\]](api/languages/cpp_api.html |
| _builder8detectorEvDpRR8MeasArgs) | #_CPPv4N5cudaq10QuakeValuemiEKd), |
| -                                 |     [                             |
| [cudaq::kernel_builder::detectors | \[2\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq10QuakeValuemiEKi), |
|     func                          |                                   |
| tion)](api/languages/cpp_api.html | [\[3\]](api/languages/cpp_api.htm |
| #_CPPv4N5cudaq14kernel_builder9de | l#_CPPv4NK5cudaq10QuakeValuemiEv) |
| tectorsE10QuakeValue10QuakeValue) | -   [cudaq::QuakeValue::operator/ |
| -   [cu                           |     (C++                          |
| daq::kernel_builder::getArguments |     function)](api                |
|     (C++                          | /languages/cpp_api.html#_CPPv4N5c |
|     function)](api/lan            | udaq10QuakeValuedvE10QuakeValue), |
| guages/cpp_api.html#_CPPv4N5cudaq |                                   |
| 14kernel_builder12getArgumentsEv) | [\[1\]](api/languages/cpp_api.htm |
| -   [cu                           | l#_CPPv4N5cudaq10QuakeValuedvEKd) |
| daq::kernel_builder::getNumParams | -                                 |
|     (C++                          |  [cudaq::QuakeValue::operator\[\] |
|     function)](api/lan            |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](api                |
| 14kernel_builder12getNumParamsEv) | /languages/cpp_api.html#_CPPv4N5c |
| -   [cud                          | udaq10QuakeValueixEKNSt6size_tE), |
| aq::kernel_builder::isArgSequence |     [\[1\]](api/                  |
|     (C++                          | languages/cpp_api.html#_CPPv4N5cu |
|     function)](api/languages/cpp_ | daq10QuakeValueixERK10QuakeValue) |
| api.html#_CPPv4N5cudaq14kernel_bu | -                                 |
| ilder13isArgSequenceENSt6size_tE) |    [cudaq::QuakeValue::QuakeValue |
| -   [cuda                         |     (C++                          |
| q::kernel_builder::kernel_builder |     function)](api/languag        |
|     (C++                          | es/cpp_api.html#_CPPv4N5cudaq10Qu |
|     function)](api/languages/cpp  | akeValue10QuakeValueERN4mlir20Imp |
| _api.html#_CPPv4N5cudaq14kernel_b | licitLocOpBuilderEN4mlir5ValueE), |
| uilder14kernel_builderERNSt6vecto |     [\[1\]                        |
| rIN6detail17KernelBuilderTypeEEE) | ](api/languages/cpp_api.html#_CPP |
| -   [cudaq::k                     | v4N5cudaq10QuakeValue10QuakeValue |
| ernel_builder::logical_observable | ERN4mlir20ImplicitLocOpBuilderEd) |
|     (C++                          | -   [cudaq::QuakeValue::size (C++ |
|     function)                     |     funct                         |
| ](api/languages/cpp_api.html#_CPP | ion)](api/languages/cpp_api.html# |
| v4IDpEN5cudaq14kernel_builder18lo | _CPPv4N5cudaq10QuakeValue4sizeEv) |
| gical_observableEvDpRR8MeasArgs), | -   [cudaq::QuakeValue::slice     |
|     [\[1\]](ap                    |     (C++                          |
| i/languages/cpp_api.html#_CPPv4N5 |     function)](api/languages/cpp_ |
| cudaq14kernel_builder18logical_ob | api.html#_CPPv4N5cudaq10QuakeValu |
| servableE10QuakeValueNSt6size_tE) | e5sliceEKNSt6size_tEKNSt6size_tE) |
| -   [cudaq::kernel_builder::name  | -   [cudaq::quantum_platform (C++ |
|     (C++                          |     cl                            |
|     function)                     | ass)](api/languages/cpp_api.html# |
| ](api/languages/cpp_api.html#_CPP | _CPPv4N5cudaq16quantum_platformE) |
| v4N5cudaq14kernel_builder4nameEv) | -   [cudaq:                       |
| -                                 | :quantum_platform::beginExecution |
|    [cudaq::kernel_builder::qalloc |     (C++                          |
|     (C++                          |     function)](api/languag        |
|     function)](api/language       | es/cpp_api.html#_CPPv4N5cudaq16qu |
| s/cpp_api.html#_CPPv4N5cudaq14ker | antum_platform14beginExecutionEv) |
| nel_builder6qallocE10QuakeValue), | -   [cudaq::quantum_pl            |
|     [\[1\]](api/language          | atform::configureExecutionContext |
| s/cpp_api.html#_CPPv4N5cudaq14ker |     (C++                          |
| nel_builder6qallocEKNSt6size_tE), |     function)](api/lang           |
|     [\[2                          | uages/cpp_api.html#_CPPv4NK5cudaq |
| \]](api/languages/cpp_api.html#_C | 16quantum_platform25configureExec |
| PPv4N5cudaq14kernel_builder6qallo | utionContextER16ExecutionContext) |
| cERNSt6vectorINSt7complexIdEEEE), | -   [cuda                         |
|     [\[3\]](                      | q::quantum_platform::endExecution |
| api/languages/cpp_api.html#_CPPv4 |     (C++                          |
| N5cudaq14kernel_builder6qallocEv) |     function)](api/langu          |
| -   [cudaq::kernel_builder::swap  | ages/cpp_api.html#_CPPv4N5cudaq16 |
|     (C++                          | quantum_platform12endExecutionEv) |
|     function)](api/language       | -   [cudaq::q                     |
| s/cpp_api.html#_CPPv4I00EN5cudaq1 | uantum_platform::enqueueAsyncTask |
| 4kernel_builder4swapEvRK10QuakeVa |     (C++                          |
| lueRK10QuakeValueRK10QuakeValue), |     function)](api/languages/     |
|                                   | cpp_api.html#_CPPv4N5cudaq16quant |
| [\[1\]](api/languages/cpp_api.htm | um_platform16enqueueAsyncTaskEKNS |
| l#_CPPv4I00EN5cudaq14kernel_build | t6size_tER19KernelExecutionTask), |
| er4swapEvRKNSt6vectorI10QuakeValu |     [\[1\]](api/languag           |
| eEERK10QuakeValueRK10QuakeValue), | es/cpp_api.html#_CPPv4N5cudaq16qu |
|                                   | antum_platform16enqueueAsyncTaskE |
| [\[2\]](api/languages/cpp_api.htm | KNSt6size_tERNSt8functionIFvvEEE) |
| l#_CPPv4N5cudaq14kernel_builder4s | -   [cudaq::quantum_p             |
| wapERK10QuakeValueRK10QuakeValue) | latform::finalizeExecutionContext |
| -   [cudaq::KernelExecutionTask   |     (C++                          |
|     (C++                          |     function)](api/languages/c    |
|     type                          | pp_api.html#_CPPv4NK5cudaq16quant |
| )](api/languages/cpp_api.html#_CP | um_platform24finalizeExecutionCon |
| Pv4N5cudaq19KernelExecutionTaskE) | textERN5cudaq16ExecutionContextE) |
| -   [cudaq::KernelThunkResultType | -   [cudaq::qua                   |
|     (C++                          | ntum_platform::get_codegen_config |
|     struct)]                      |     (C++                          |
| (api/languages/cpp_api.html#_CPPv |     function)](api/languages/c    |
| 4N5cudaq21KernelThunkResultTypeE) | pp_api.html#_CPPv4N5cudaq16quantu |
| -   [cudaq::KernelThunkType (C++  | m_platform18get_codegen_configEv) |
|                                   | -   [c                            |
| type)](api/languages/cpp_api.html | udaq::quantum_platform::get_noise |
| #_CPPv4N5cudaq15KernelThunkTypeE) |     (C++                          |
| -   [cudaq::kraus_channel (C++    |     function)](api/languages/c    |
|                                   | pp_api.html#_CPPv4N5cudaq16quantu |
|  class)](api/languages/cpp_api.ht | m_platform9get_noiseENSt6size_tE) |
| ml#_CPPv4N5cudaq13kraus_channelE) | -   [cudaq::qua                   |
| -   [cudaq::kraus_channel::empty  | ntum_platform::get_runtime_target |
|     (C++                          |     (C++                          |
|     function)]                    |     function)](api/languages/cp   |
| (api/languages/cpp_api.html#_CPPv | p_api.html#_CPPv4NK5cudaq16quantu |
| 4NK5cudaq13kraus_channel5emptyEv) | m_platform18get_runtime_targetEv) |
| -   [cudaq::kraus_c               | -   [cud                          |
| hannel::generateUnitaryParameters | aq::quantum_platform::is_emulated |
|     (C++                          |     (C++                          |
|                                   |                                   |
|    function)](api/languages/cpp_a |    function)](api/languages/cpp_a |
| pi.html#_CPPv4N5cudaq13kraus_chan | pi.html#_CPPv4NK5cudaq16quantum_p |
| nel25generateUnitaryParametersEv) | latform11is_emulatedENSt6size_tE) |
| -                                 | -   [cudaq::                      |
|    [cudaq::kraus_channel::get_ops | quantum_platform::is_library_mode |
|     (C++                          |     (C++                          |
|     function)](a                  |     function)](api/languages      |
| pi/languages/cpp_api.html#_CPPv4N | /cpp_api.html#_CPPv4NK5cudaq16qua |
| K5cudaq13kraus_channel7get_opsEv) | ntum_platform15is_library_modeEv) |
| -   [cud                          | -   [c                            |
| aq::kraus_channel::identity_flags | udaq::quantum_platform::is_remote |
|     (C++                          |     (C++                          |
|     member)](api/lan              |     function)](api/languages/cp   |
| guages/cpp_api.html#_CPPv4N5cudaq | p_api.html#_CPPv4NK5cudaq16quantu |
| 13kraus_channel14identity_flagsE) | m_platform9is_remoteENSt6size_tE) |
| -   [cud                          | -   [cuda                         |
| aq::kraus_channel::is_identity_op | q::quantum_platform::is_simulator |
|     (C++                          |     (C++                          |
|                                   |                                   |
|    function)](api/languages/cpp_a |   function)](api/languages/cpp_ap |
| pi.html#_CPPv4NK5cudaq13kraus_cha | i.html#_CPPv4NK5cudaq16quantum_pl |
| nnel14is_identity_opENSt6size_tE) | atform12is_simulatorENSt6size_tE) |
| -   [cudaq::                      | -   [cudaq:                       |
| kraus_channel::is_unitary_mixture | :quantum_platform::list_platforms |
|     (C++                          |     (C++                          |
|     function)](api/languages      |     function)](api/languag        |
| /cpp_api.html#_CPPv4NK5cudaq13kra | es/cpp_api.html#_CPPv4N5cudaq16qu |
| us_channel18is_unitary_mixtureEv) | antum_platform14list_platformsEv) |
| -   [cu                           | -                                 |
| daq::kraus_channel::kraus_channel |    [cudaq::quantum_platform::name |
|     (C++                          |     (C++                          |
|     function)](api/lang           |     function)](a                  |
| uages/cpp_api.html#_CPPv4IDpEN5cu | pi/languages/cpp_api.html#_CPPv4N |
| daq13kraus_channel13kraus_channel | K5cudaq16quantum_platform4nameEv) |
| EDpRRNSt16initializer_listI1TEE), | -   [                             |
|                                   | cudaq::quantum_platform::num_qpus |
|  [\[1\]](api/languages/cpp_api.ht |     (C++                          |
| ml#_CPPv4N5cudaq13kraus_channel13 |     function)](api/l              |
| kraus_channelERK13kraus_channel), | anguages/cpp_api.html#_CPPv4NK5cu |
|     [\[2\]                        | daq16quantum_platform8num_qpusEv) |
| ](api/languages/cpp_api.html#_CPP | -   [cudaq::                      |
| v4N5cudaq13kraus_channel13kraus_c | quantum_platform::onRandomSeedSet |
| hannelERKNSt6vectorI8kraus_opEE), |     (C++                          |
|     [\[3\]                        |                                   |
| ](api/languages/cpp_api.html#_CPP | function)](api/languages/cpp_api. |
| v4N5cudaq13kraus_channel13kraus_c | html#_CPPv4N5cudaq16quantum_platf |
| hannelERRNSt6vectorI8kraus_opEE), | orm15onRandomSeedSetENSt6size_tE) |
|     [\[4\]](api/lan               | -   [cudaq::q                     |
| guages/cpp_api.html#_CPPv4N5cudaq | uantum_platform::prepareExecution |
| 13kraus_channel13kraus_channelEv) |     (C++                          |
| -                                 |     fu                            |
| [cudaq::kraus_channel::noise_type | nction)](api/languages/cpp_api.ht |
|     (C++                          | ml#_CPPv4NK5cudaq16quantum_platfo |
|     member)](api                  | rm16prepareExecutionENSt6size_tE) |
| /languages/cpp_api.html#_CPPv4N5c | -   [cud                          |
| udaq13kraus_channel10noise_typeE) | aq::quantum_platform::reset_noise |
| -                                 |     (C++                          |
|   [cudaq::kraus_channel::op_names |     function)](api/languages/cpp_ |
|     (C++                          | api.html#_CPPv4N5cudaq16quantum_p |
|     member)](                     | latform11reset_noiseENSt6size_tE) |
| api/languages/cpp_api.html#_CPPv4 | -   [c                            |
| N5cudaq13kraus_channel8op_namesE) | udaq::quantum_platform::set_noise |
| -                                 |     (C++                          |
|  [cudaq::kraus_channel::operator= |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     function)](api/langua         | Pv4N5cudaq16quantum_platform9set_ |
| ges/cpp_api.html#_CPPv4N5cudaq13k | noiseEPK11noise_modelNSt6size_tE) |
| raus_channelaSERK13kraus_channel) | -   [cudaq::quantum_platfor       |
| -   [c                            | m::supports_explicit_measurements |
| udaq::kraus_channel::operator\[\] |     (C++                          |
|     (C++                          |     function)](api/l              |
|     function)](api/l              | anguages/cpp_api.html#_CPPv4NK5cu |
| anguages/cpp_api.html#_CPPv4N5cud | daq16quantum_platform30supports_e |
| aq13kraus_channelixEKNSt6size_tE) | xplicit_measurementsENSt6size_tE) |
| -                                 | -   [cuda                         |
| [cudaq::kraus_channel::parameters | q::quantum_platform::supports_jit |
|     (C++                          |     (C++                          |
|     member)](api                  |                                   |
| /languages/cpp_api.html#_CPPv4N5c |   function)](api/languages/cpp_ap |
| udaq13kraus_channel10parametersE) | i.html#_CPPv4NK5cudaq16quantum_pl |
| -   [cudaq::krau                  | atform12supports_jitENSt6size_tE) |
| s_channel::populateDefaultOpNames | -   [cudaq::quantum_pla           |
|     (C++                          | tform::supports_task_distribution |
|     function)](api/languages/cp   |     (C++                          |
| p_api.html#_CPPv4N5cudaq13kraus_c |     fu                            |
| hannel22populateDefaultOpNamesEv) | nction)](api/languages/cpp_api.ht |
| -   [cu                           | ml#_CPPv4NK5cudaq16quantum_platfo |
| daq::kraus_channel::probabilities | rm26supports_task_distributionEv) |
|     (C++                          | -   [cudaq::quantum               |
|     member)](api/la               | _platform::with_execution_context |
| nguages/cpp_api.html#_CPPv4N5cuda |     (C++                          |
| q13kraus_channel13probabilitiesE) |     function)                     |
| -                                 | ](api/languages/cpp_api.html#_CPP |
|  [cudaq::kraus_channel::push_back | v4I0DpEN5cudaq16quantum_platform2 |
|     (C++                          | 2with_execution_contextEDaR16Exec |
|     function)](api                | utionContextRR8CallableDpRR4Args) |
| /languages/cpp_api.html#_CPPv4N5c | -   [cudaq::QuantumTask (C++      |
| udaq13kraus_channel9push_backE8kr |     type)](api/languages/cpp_api. |
| aus_opNSt8optionalINSt6stringEEE) | html#_CPPv4N5cudaq11QuantumTaskE) |
| -   [cudaq::kraus_channel::size   | -   [cudaq::qubit (C++            |
|     (C++                          |     type)](api/languages/c        |
|     function)                     | pp_api.html#_CPPv4N5cudaq5qubitE) |
| ](api/languages/cpp_api.html#_CPP | -   [cudaq::qudit (C++            |
| v4NK5cudaq13kraus_channel4sizeEv) |     clas                          |
| -   [                             | s)](api/languages/cpp_api.html#_C |
| cudaq::kraus_channel::unitary_ops | PPv4I_NSt6size_tEEN5cudaq5quditE) |
|     (C++                          | -   [cudaq::qudit::qudit (C++     |
|     member)](api/                 |                                   |
| languages/cpp_api.html#_CPPv4N5cu | function)](api/languages/cpp_api. |
| daq13kraus_channel11unitary_opsE) | html#_CPPv4N5cudaq5qudit5quditEv) |
| -   [cudaq::kraus_op (C++         | -   [cudaq::QuEraRemoteRESTQPU    |
|     struct)](api/languages/cpp_   |     (C++                          |
| api.html#_CPPv4N5cudaq8kraus_opE) |     clas                          |
| -   [cudaq::kraus_op::adjoint     | s)](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq18QuEraRemoteRESTQPUE) |
|     functi                        | -   [cudaq::qvector (C++          |
| on)](api/languages/cpp_api.html#_ |     class)                        |
| CPPv4NK5cudaq8kraus_op7adjointEv) | ](api/languages/cpp_api.html#_CPP |
| -   [cudaq::kraus_op::data (C++   | v4I_NSt6size_tEEN5cudaq7qvectorE) |
|                                   | -   [cudaq::qvector::back (C++    |
|  member)](api/languages/cpp_api.h |     function)](a                  |
| tml#_CPPv4N5cudaq8kraus_op4dataE) | pi/languages/cpp_api.html#_CPPv4N |
| -   [cudaq::kraus_op::kraus_op    | 5cudaq7qvector4backENSt6size_tE), |
|     (C++                          |                                   |
|     functio                       |   [\[1\]](api/languages/cpp_api.h |
| n)](api/languages/cpp_api.html#_C | tml#_CPPv4N5cudaq7qvector4backEv) |
| PPv4I0EN5cudaq8kraus_op8kraus_opE | -   [cudaq::qvector::begin (C++   |
| RKNSt6vectorINSt7complexI1TEEEE), |     fu                            |
|     [                             | nction)](api/languages/cpp_api.ht |
| \[1\]](api/languages/cpp_api.html | ml#_CPPv4N5cudaq7qvector5beginEv) |
| #_CPPv4I0EN5cudaq8kraus_op8kraus_ | -   [cudaq::qvector::clear (C++   |
| opERRNSt16initializer_listI1TEE), |     fu                            |
|     [\[2\]](api/languages/cpp_a   | nction)](api/languages/cpp_api.ht |
| pi.html#_CPPv4N5cudaq8kraus_op8kr | ml#_CPPv4N5cudaq7qvector5clearEv) |
| aus_opENSt6vectorI10value_typeEE) | -   [cudaq::qvector::end (C++     |
| -   [cudaq::kraus_op::nCols (C++  |                                   |
|                                   | function)](api/languages/cpp_api. |
| member)](api/languages/cpp_api.ht | html#_CPPv4N5cudaq7qvector3endEv) |
| ml#_CPPv4N5cudaq8kraus_op5nColsE) | -   [cudaq::qvector::front (C++   |
| -   [cudaq::kraus_op::nRows (C++  |     function)](ap                 |
|                                   | i/languages/cpp_api.html#_CPPv4N5 |
| member)](api/languages/cpp_api.ht | cudaq7qvector5frontENSt6size_tE), |
| ml#_CPPv4N5cudaq8kraus_op5nRowsE) |                                   |
| -   [cudaq::kraus_op::value_type  |  [\[1\]](api/languages/cpp_api.ht |
|     (C++                          | ml#_CPPv4N5cudaq7qvector5frontEv) |
|     type                          | -   [cudaq::qvector::operator=    |
| )](api/languages/cpp_api.html#_CP |     (C++                          |
| Pv4N5cudaq8kraus_op10value_typeE) |     functio                       |
| -   [cudaq::KrausSelection (C++   | n)](api/languages/cpp_api.html#_C |
|     s                             | PPv4N5cudaq7qvectoraSERK7qvector) |
| truct)](api/languages/cpp_api.htm | -   [cudaq::qvector::operator\[\] |
| l#_CPPv4N5cudaq14KrausSelectionE) |     (C++                          |
| -   [cudaq:                       |     function)                     |
| :KrausSelection::circuit_location | ](api/languages/cpp_api.html#_CPP |
|     (C++                          | v4N5cudaq7qvectorixEKNSt6size_tE) |
|     member)](api/langua           | -   [cudaq::qvector::qvector (C++ |
| ges/cpp_api.html#_CPPv4N5cudaq14K |     function)](api/               |
| rausSelection16circuit_locationE) | languages/cpp_api.html#_CPPv4N5cu |
| -                                 | daq7qvector7qvectorENSt6size_tE), |
|  [cudaq::KrausSelection::is_error |     [\[1\]](a                     |
|     (C++                          | pi/languages/cpp_api.html#_CPPv4N |
|     member)](a                    | 5cudaq7qvector7qvectorERK5state), |
| pi/languages/cpp_api.html#_CPPv4N |     [\[2\]](api                   |
| 5cudaq14KrausSelection8is_errorE) | /languages/cpp_api.html#_CPPv4N5c |
| -   [cudaq::Kra                   | udaq7qvector7qvectorERK7qvector), |
| usSelection::kraus_operator_index |     [\[3\]](ap                    |
|     (C++                          | i/languages/cpp_api.html#_CPPv4N5 |
|     member)](api/languages/       | cudaq7qvector7qvectorERR7qvector) |
| cpp_api.html#_CPPv4N5cudaq14Kraus | -   [cudaq::qvector::size (C++    |
| Selection20kraus_operator_indexE) |     fu                            |
| -   [cuda                         | nction)](api/languages/cpp_api.ht |
| q::KrausSelection::KrausSelection | ml#_CPPv4NK5cudaq7qvector4sizeEv) |
|     (C++                          | -   [cudaq::qvector::slice (C++   |
|     function)](a                  |     function)](api/language       |
| pi/languages/cpp_api.html#_CPPv4N | s/cpp_api.html#_CPPv4N5cudaq7qvec |
| 5cudaq14KrausSelection14KrausSele | tor5sliceENSt6size_tENSt6size_tE) |
| ctionENSt6size_tENSt6vectorINSt6s | -   [cudaq::qvector::value_type   |
| ize_tEEENSt6stringENSt6size_tEb), |     (C++                          |
|     [\[1\]](api/langu             |     typ                           |
| ages/cpp_api.html#_CPPv4N5cudaq14 | e)](api/languages/cpp_api.html#_C |
| KrausSelection14KrausSelectionEv) | PPv4N5cudaq7qvector10value_typeE) |
| -                                 | -   [cudaq::qview (C++            |
|   [cudaq::KrausSelection::op_name |     clas                          |
|     (C++                          | s)](api/languages/cpp_api.html#_C |
|     member)](                     | PPv4I_NSt6size_tEEN5cudaq5qviewE) |
| api/languages/cpp_api.html#_CPPv4 | -   [cudaq::qview::back (C++      |
| N5cudaq14KrausSelection7op_nameE) |     function)                     |
| -   [                             | ](api/languages/cpp_api.html#_CPP |
| cudaq::KrausSelection::operator== | v4N5cudaq5qview4backENSt6size_tE) |
|     (C++                          | -   [cudaq::qview::begin (C++     |
|     function)](api/languages      |                                   |
| /cpp_api.html#_CPPv4NK5cudaq14Kra | function)](api/languages/cpp_api. |
| usSelectioneqERK14KrausSelection) | html#_CPPv4N5cudaq5qview5beginEv) |
| -                                 | -   [cudaq::qview::end (C++       |
|    [cudaq::KrausSelection::qubits |                                   |
|     (C++                          |   function)](api/languages/cpp_ap |
|     member)]                      | i.html#_CPPv4N5cudaq5qview3endEv) |
| (api/languages/cpp_api.html#_CPPv | -   [cudaq::qview::front (C++     |
| 4N5cudaq14KrausSelection6qubitsE) |     function)](                   |
| -   [cudaq::KrausTrajectory (C++  | api/languages/cpp_api.html#_CPPv4 |
|     st                            | N5cudaq5qview5frontENSt6size_tE), |
| ruct)](api/languages/cpp_api.html |                                   |
| #_CPPv4N5cudaq15KrausTrajectoryE) |    [\[1\]](api/languages/cpp_api. |
| -                                 | html#_CPPv4N5cudaq5qview5frontEv) |
|  [cudaq::KrausTrajectory::builder | -   [cudaq::qview::operator\[\]   |
|     (C++                          |     (C++                          |
|     function)](ap                 |     functio                       |
| i/languages/cpp_api.html#_CPPv4N5 | n)](api/languages/cpp_api.html#_C |
| cudaq15KrausTrajectory7builderEv) | PPv4N5cudaq5qviewixEKNSt6size_tE) |
| -   [cu                           | -   [cudaq::qview::qview (C++     |
| daq::KrausTrajectory::countErrors |     functio                       |
|     (C++                          | n)](api/languages/cpp_api.html#_C |
|     function)](api/lang           | PPv4I0EN5cudaq5qview5qviewERR1R), |
| uages/cpp_api.html#_CPPv4NK5cudaq |     [\[1                          |
| 15KrausTrajectory11countErrorsEv) | \]](api/languages/cpp_api.html#_C |
| -   [                             | PPv4N5cudaq5qview5qviewERK5qview) |
| cudaq::KrausTrajectory::isOrdered | -   [cudaq::qview::size (C++      |
|     (C++                          |                                   |
|     function)](api/l              | function)](api/languages/cpp_api. |
| anguages/cpp_api.html#_CPPv4NK5cu | html#_CPPv4NK5cudaq5qview4sizeEv) |
| daq15KrausTrajectory9isOrderedEv) | -   [cudaq::qview::slice (C++     |
| -   [cudaq::                      |     function)](api/langua         |
| KrausTrajectory::kraus_selections | ges/cpp_api.html#_CPPv4N5cudaq5qv |
|     (C++                          | iew5sliceENSt6size_tENSt6size_tE) |
|     member)](api/languag          | -   [cudaq::qview::value_type     |
| es/cpp_api.html#_CPPv4N5cudaq15Kr |     (C++                          |
| ausTrajectory16kraus_selectionsE) |     t                             |
| -   [cudaq:                       | ype)](api/languages/cpp_api.html# |
| :KrausTrajectory::KrausTrajectory | _CPPv4N5cudaq5qview10value_typeE) |
|     (C++                          | -   [cudaq::range (C++            |
|     function                      |     fun                           |
| )](api/languages/cpp_api.html#_CP | ction)](api/languages/cpp_api.htm |
| Pv4N5cudaq15KrausTrajectory15Krau | l#_CPPv4I0EN5cudaq5rangeENSt6vect |
| sTrajectoryENSt6size_tENSt6vector | orI11ElementTypeEE11ElementType), |
| I14KrausSelectionEEdNSt6size_tE), |     [\[1\]](api/languages/cpp_    |
|     [\[1\]](api/languag           | api.html#_CPPv4I0EN5cudaq5rangeEN |
| es/cpp_api.html#_CPPv4N5cudaq15Kr | St6vectorI11ElementTypeEE11Elemen |
| ausTrajectory15KrausTrajectoryEv) | tType11ElementType11ElementType), |
| -   [cudaq::Kr                    |     [                             |
| ausTrajectory::measurement_counts | \[2\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq5rangeENSt6size_tE) |
|     member)](api/languages        | -   [cudaq::real (C++             |
| /cpp_api.html#_CPPv4N5cudaq15Krau |     type)](api/languages/         |
| sTrajectory18measurement_countsE) | cpp_api.html#_CPPv4N5cudaq4realE) |
| -   [cud                          | -   [cudaq::registry (C++         |
| aq::KrausTrajectory::multiplicity |     type)](api/languages/cpp_     |
|     (C++                          | api.html#_CPPv4N5cudaq8registryE) |
|     member)](api/lan              | -                                 |
| guages/cpp_api.html#_CPPv4N5cudaq |  [cudaq::registry::RegisteredType |
| 15KrausTrajectory12multiplicityE) |     (C++                          |
| -   [                             |     class)](api/                  |
| cudaq::KrausTrajectory::num_shots | languages/cpp_api.html#_CPPv4I0EN |
|     (C++                          | 5cudaq8registry14RegisteredTypeE) |
|     member)](api                  | -   [cudaq::RemoteRESTQPU (C++    |
| /languages/cpp_api.html#_CPPv4N5c |                                   |
| udaq15KrausTrajectory9num_shotsE) |  class)](api/languages/cpp_api.ht |
| -   [c                            | ml#_CPPv4N5cudaq13RemoteRESTQPUE) |
| udaq::KrausTrajectory::operator== | -   [cudaq::Resources (C++        |
|     (C++                          |     class)](api/languages/cpp_a   |
|     function)](api/languages/c    | pi.html#_CPPv4N5cudaq9ResourcesE) |
| pp_api.html#_CPPv4NK5cudaq15Kraus | -   [cudaq::run (C++              |
| TrajectoryeqERK15KrausTrajectory) |     function)]                    |
| -   [cu                           | (api/languages/cpp_api.html#_CPPv |
| daq::KrausTrajectory::probability | 4I0DpEN5cudaq3runENSt6vectorINSt1 |
|     (C++                          | 5invoke_result_tINSt7decay_tI13Qu |
|     member)](api/la               | antumKernelEEDpNSt7decay_tI4ARGSE |
| nguages/cpp_api.html#_CPPv4N5cuda | EEEEENSt6size_tERN5cudaq11noise_m |
| q15KrausTrajectory11probabilityE) | odelERR13QuantumKernelDpRR4ARGS), |
| -   [cuda                         |     [\[1\]](api/langu             |
| q::KrausTrajectory::trajectory_id | ages/cpp_api.html#_CPPv4I0DpEN5cu |
|     (C++                          | daq3runENSt6vectorINSt15invoke_re |
|     member)](api/lang             | sult_tINSt7decay_tI13QuantumKerne |
| uages/cpp_api.html#_CPPv4N5cudaq1 | lEEDpNSt7decay_tI4ARGSEEEEEENSt6s |
| 5KrausTrajectory13trajectory_idE) | ize_tERR13QuantumKernelDpRR4ARGS) |
| -                                 | -   [cudaq::run_async (C++        |
|   [cudaq::KrausTrajectory::weight |     functio                       |
|     (C++                          | n)](api/languages/cpp_api.html#_C |
|     member)](                     | PPv4I0DpEN5cudaq9run_asyncENSt6fu |
| api/languages/cpp_api.html#_CPPv4 | tureINSt6vectorINSt15invoke_resul |
| N5cudaq15KrausTrajectory6weightE) | t_tINSt7decay_tI13QuantumKernelEE |
| -                                 | DpNSt7decay_tI4ARGSEEEEEEEENSt6si |
|    [cudaq::KrausTrajectoryBuilder | ze_tENSt6size_tERN5cudaq11noise_m |
|     (C++                          | odelERR13QuantumKernelDpRR4ARGS), |
|     class)](                      |     [\[1\]](api/la                |
| api/languages/cpp_api.html#_CPPv4 | nguages/cpp_api.html#_CPPv4I0DpEN |
| N5cudaq22KrausTrajectoryBuilderE) | 5cudaq9run_asyncENSt6futureINSt6v |
| -   [cud                          | ectorINSt15invoke_result_tINSt7de |
| aq::KrausTrajectoryBuilder::build | cay_tI13QuantumKernelEEDpNSt7deca |
|     (C++                          | y_tI4ARGSEEEEEEEENSt6size_tENSt6s |
|     function)](api/lang           | ize_tERR13QuantumKernelDpRR4ARGS) |
| uages/cpp_api.html#_CPPv4NK5cudaq | -   [cudaq::RuntimeTarget (C++    |
| 22KrausTrajectoryBuilder5buildEv) |                                   |
| -   [cud                          | struct)](api/languages/cpp_api.ht |
| aq::KrausTrajectoryBuilder::setId | ml#_CPPv4N5cudaq13RuntimeTargetE) |
|     (C++                          | -   [cudaq::sample (C++           |
|     function)](api/languages/cpp  |     function)](api/languages/c    |
| _api.html#_CPPv4N5cudaq22KrausTra | pp_api.html#_CPPv4I0DpEN5cudaq6sa |
| jectoryBuilder5setIdENSt6size_tE) | mpleE13sample_resultRK14sample_op |
| -   [cudaq::Kraus                 | tionsRR13QuantumKernelDpRR4Args), |
| TrajectoryBuilder::setProbability |     [\[1\                         |
|     (C++                          | ]](api/languages/cpp_api.html#_CP |
|     function)](api/languages/cpp  | Pv4I0DpEN5cudaq6sampleE13sample_r |
| _api.html#_CPPv4N5cudaq22KrausTra | esultRR13QuantumKernelDpRR4Args), |
| jectoryBuilder14setProbabilityEd) |     [\                            |
| -   [cudaq::Krau                  | [2\]](api/languages/cpp_api.html# |
| sTrajectoryBuilder::setSelections | _CPPv4I0DpEN5cudaq6sampleEDaNSt6s |
|     (C++                          | ize_tERR13QuantumKernelDpRR4Args) |
|     function)](api/languag        | -   [cudaq::sample_options (C++   |
| es/cpp_api.html#_CPPv4N5cudaq22Kr |     s                             |
| ausTrajectoryBuilder13setSelectio | truct)](api/languages/cpp_api.htm |
| nsENSt6vectorI14KrausSelectionEE) | l#_CPPv4N5cudaq14sample_optionsE) |
| -   [cudaq::logical_observable    | -   [cudaq::sample_result (C++    |
|     (C++                          |                                   |
|     function)](api/languages/c    |  class)](api/languages/cpp_api.ht |
| pp_api.html#_CPPv4IDpEN5cudaq18lo | ml#_CPPv4N5cudaq13sample_resultE) |
| gical_observableEvDpRR8MeasArgs), | -   [cudaq::sample_result::append |
|     [\[1\]](api/l                 |     (C++                          |
| anguages/cpp_api.html#_CPPv4N5cud |                                   |
| aq18logical_observableERKNSt6vect |    function)](api/languages/cpp_a |
| orI14measure_resultEENSt6size_tE) | pi.html#_CPPv4N5cudaq13sample_res |
| -   [cudaq::M2DSparseMatrix (C++  | ult6appendERK15ExecutionResultb), |
|     st                            |     [\[1\]](api/languages/cpp_    |
| ruct)](api/languages/cpp_api.html | api.html#_CPPv4N5cudaq13sample_re |
| #_CPPv4N5cudaq15M2DSparseMatrixE) | sult6appendERR15ExecutionResultb) |
| -   [cudaq::M2OSparseMatrix (C++  | -   [cudaq::sample_result::begin  |
|     st                            |     (C++                          |
| ruct)](api/languages/cpp_api.html |     function)]                    |
| #_CPPv4N5cudaq15M2OSparseMatrixE) | (api/languages/cpp_api.html#_CPPv |
| -   [cudaq::matrix_callback (C++  | 4N5cudaq13sample_result5beginEv), |
|     c                             |     [\[1\]]                       |
| lass)](api/languages/cpp_api.html | (api/languages/cpp_api.html#_CPPv |
| #_CPPv4N5cudaq15matrix_callbackE) | 4NK5cudaq13sample_result5beginEv) |
| -   [cudaq::matrix_handler (C++   | -   [cudaq::sample_result::cbegin |
|                                   |     (C++                          |
| class)](api/languages/cpp_api.htm |     function)](                   |
| l#_CPPv4N5cudaq14matrix_handlerE) | api/languages/cpp_api.html#_CPPv4 |
| -   [cudaq::mat                   | NK5cudaq13sample_result6cbeginEv) |
| rix_handler::commutation_behavior | -   [cudaq::sample_result::cend   |
|     (C++                          |     (C++                          |
|     struct)](api/languages/       |     function)                     |
| cpp_api.html#_CPPv4N5cudaq14matri | ](api/languages/cpp_api.html#_CPP |
| x_handler20commutation_behaviorE) | v4NK5cudaq13sample_result4cendEv) |
| -                                 | -   [cudaq::sample_result::clear  |
|    [cudaq::matrix_handler::define |     (C++                          |
|     (C++                          |     function)                     |
|     function)](a                  | ](api/languages/cpp_api.html#_CPP |
| pi/languages/cpp_api.html#_CPPv4N | v4N5cudaq13sample_result5clearEv) |
| 5cudaq14matrix_handler6defineENSt | -   [cudaq::sample_result::count  |
| 6stringENSt6vectorINSt7int64_tEEE |     (C++                          |
| RR15matrix_callbackRKNSt13unorder |     function)](                   |
| ed_mapINSt6stringENSt6stringEEE), | api/languages/cpp_api.html#_CPPv4 |
|                                   | NK5cudaq13sample_result5countENSt |
| [\[1\]](api/languages/cpp_api.htm | 11string_viewEKNSt11string_viewE) |
| l#_CPPv4N5cudaq14matrix_handler6d | -   [                             |
| efineENSt6stringENSt6vectorINSt7i | cudaq::sample_result::deserialize |
| nt64_tEEERR15matrix_callbackRR20d |     (C++                          |
| iag_matrix_callbackRKNSt13unorder |     functio                       |
| ed_mapINSt6stringENSt6stringEEE), | n)](api/languages/cpp_api.html#_C |
|     [\[2\]](                      | PPv4N5cudaq13sample_result11deser |
| api/languages/cpp_api.html#_CPPv4 | ializeERNSt6vectorINSt6size_tEEE) |
| N5cudaq14matrix_handler6defineENS | -   [cudaq::sample_result::dump   |
| t6stringENSt6vectorINSt7int64_tEE |     (C++                          |
| ERR15matrix_callbackRRNSt13unorde |     function)](api/languag        |
| red_mapINSt6stringENSt6stringEEE) | es/cpp_api.html#_CPPv4NK5cudaq13s |
| -                                 | ample_result4dumpERNSt7ostreamE), |
|   [cudaq::matrix_handler::degrees |     [\[1\]                        |
|     (C++                          | ](api/languages/cpp_api.html#_CPP |
|     function)](ap                 | v4NK5cudaq13sample_result4dumpEv) |
| i/languages/cpp_api.html#_CPPv4NK | -   [cudaq::sample_result::end    |
| 5cudaq14matrix_handler7degreesEv) |     (C++                          |
| -                                 |     function                      |
|  [cudaq::matrix_handler::displace | )](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4N5cudaq13sample_result3endEv), |
|     function)](api/language       |     [\[1\                         |
| s/cpp_api.html#_CPPv4N5cudaq14mat | ]](api/languages/cpp_api.html#_CP |
| rix_handler8displaceENSt6size_tE) | Pv4NK5cudaq13sample_result3endEv) |
| -   [cudaq::matrix                | -   [                             |
| _handler::get_expected_dimensions | cudaq::sample_result::expectation |
|     (C++                          |     (C++                          |
|                                   |     f                             |
|    function)](api/languages/cpp_a | unction)](api/languages/cpp_api.h |
| pi.html#_CPPv4NK5cudaq14matrix_ha | tml#_CPPv4NK5cudaq13sample_result |
| ndler23get_expected_dimensionsEv) | 11expectationEKNSt11string_viewE) |
| -   [cudaq::matrix_ha             | -   [cuda                         |
| ndler::get_parameter_descriptions | q::sample_result::get_annotations |
|     (C++                          |     (C++                          |
|                                   |     function)](api/langua         |
| function)](api/languages/cpp_api. | ges/cpp_api.html#_CPPv4NK5cudaq13 |
| html#_CPPv4NK5cudaq14matrix_handl | sample_result15get_annotationsEv) |
| er26get_parameter_descriptionsEv) | -   [c                            |
| -   [c                            | udaq::sample_result::get_marginal |
| udaq::matrix_handler::instantiate |     (C++                          |
|     (C++                          |     function)](api/languages/cpp_ |
|     function)](a                  | api.html#_CPPv4NK5cudaq13sample_r |
| pi/languages/cpp_api.html#_CPPv4N | esult12get_marginalERKNSt6vectorI |
| 5cudaq14matrix_handler11instantia | NSt6size_tEEEKNSt11string_viewE), |
| teENSt6stringERKNSt6vectorINSt6si |     [\[1\]](api/languages/cpp_    |
| ze_tEEERK20commutation_behavior), | api.html#_CPPv4NK5cudaq13sample_r |
|     [\[1\]](                      | esult12get_marginalERRKNSt6vector |
| api/languages/cpp_api.html#_CPPv4 | INSt6size_tEEEKNSt11string_viewE) |
| N5cudaq14matrix_handler11instanti | -   [cuda                         |
| ateENSt6stringERRNSt6vectorINSt6s | q::sample_result::get_total_shots |
| ize_tEEERK20commutation_behavior) |     (C++                          |
| -   [cuda                         |     function)](api/langua         |
| q::matrix_handler::matrix_handler | ges/cpp_api.html#_CPPv4NK5cudaq13 |
|     (C++                          | sample_result15get_total_shotsEv) |
|     function)](api/languag        | -   [cuda                         |
| es/cpp_api.html#_CPPv4I0_NSt11ena | q::sample_result::has_even_parity |
| ble_if_tINSt12is_base_of_vI16oper |     (C++                          |
| ator_handler1TEEbEEEN5cudaq14matr |     fun                           |
| ix_handler14matrix_handlerERK1T), | ction)](api/languages/cpp_api.htm |
|     [\[1\]](ap                    | l#_CPPv4N5cudaq13sample_result15h |
| i/languages/cpp_api.html#_CPPv4I0 | as_even_parityENSt11string_viewE) |
| _NSt11enable_if_tINSt12is_base_of | -   [cuda                         |
| _vI16operator_handler1TEEbEEEN5cu | q::sample_result::has_expectation |
| daq14matrix_handler14matrix_handl |     (C++                          |
| erERK1TRK20commutation_behavior), |     funct                         |
|     [\[2\]](api/languages/cpp_ap  | ion)](api/languages/cpp_api.html# |
| i.html#_CPPv4N5cudaq14matrix_hand | _CPPv4NK5cudaq13sample_result15ha |
| ler14matrix_handlerENSt6size_tE), | s_expectationEKNSt11string_viewE) |
|     [\[3\]](api/                  | -   [cu                           |
| languages/cpp_api.html#_CPPv4N5cu | daq::sample_result::most_probable |
| daq14matrix_handler14matrix_handl |     (C++                          |
| erENSt6stringERKNSt6vectorINSt6si |     fun                           |
| ze_tEEERK20commutation_behavior), | ction)](api/languages/cpp_api.htm |
|     [\[4\]](api/                  | l#_CPPv4NK5cudaq13sample_result13 |
| languages/cpp_api.html#_CPPv4N5cu | most_probableEKNSt11string_viewE) |
| daq14matrix_handler14matrix_handl | -                                 |
| erENSt6stringERRNSt6vectorINSt6si | [cudaq::sample_result::operator+= |
| ze_tEEERK20commutation_behavior), |     (C++                          |
|     [\                            |     function)](api/langua         |
| [5\]](api/languages/cpp_api.html# | ges/cpp_api.html#_CPPv4N5cudaq13s |
| _CPPv4N5cudaq14matrix_handler14ma | ample_resultpLERK13sample_result) |
| trix_handlerERK14matrix_handler), | -                                 |
|     [                             |  [cudaq::sample_result::operator= |
| \[6\]](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq14matrix_handler14m |     function)](api/langua         |
| atrix_handlerERR14matrix_handler) | ges/cpp_api.html#_CPPv4N5cudaq13s |
| -                                 | ample_resultaSERR13sample_result) |
|  [cudaq::matrix_handler::momentum | -                                 |
|     (C++                          | [cudaq::sample_result::operator== |
|     function)](api/language       |     (C++                          |
| s/cpp_api.html#_CPPv4N5cudaq14mat |     function)](api/languag        |
| rix_handler8momentumENSt6size_tE) | es/cpp_api.html#_CPPv4NK5cudaq13s |
| -                                 | ample_resulteqERK13sample_result) |
|    [cudaq::matrix_handler::number | -   [                             |
|     (C++                          | cudaq::sample_result::probability |
|     function)](api/langua         |     (C++                          |
| ges/cpp_api.html#_CPPv4N5cudaq14m |     function)](api/lan            |
| atrix_handler6numberENSt6size_tE) | guages/cpp_api.html#_CPPv4NK5cuda |
| -                                 | q13sample_result11probabilityENSt |
| [cudaq::matrix_handler::operator= | 11string_viewEKNSt11string_viewE) |
|     (C++                          | -   [cud                          |
|     fun                           | aq::sample_result::register_names |
| ction)](api/languages/cpp_api.htm |     (C++                          |
| l#_CPPv4I0_NSt11enable_if_tIXaant |     function)](api/langu          |
| NSt7is_sameI1T14matrix_handlerE5v | ages/cpp_api.html#_CPPv4NK5cudaq1 |
| alueENSt12is_base_of_vI16operator | 3sample_result14register_namesEv) |
| _handler1TEEEbEEEN5cudaq14matrix_ | -                                 |
| handleraSER14matrix_handlerRK1T), |    [cudaq::sample_result::reorder |
|     [\[1\]](api/languages         |     (C++                          |
| /cpp_api.html#_CPPv4N5cudaq14matr |     function)](api/langua         |
| ix_handleraSERK14matrix_handler), | ges/cpp_api.html#_CPPv4N5cudaq13s |
|     [\[2\]](api/language          | ample_result7reorderERKNSt6vector |
| s/cpp_api.html#_CPPv4N5cudaq14mat | INSt6size_tEEEKNSt11string_viewE) |
| rix_handleraSERR14matrix_handler) | -   [cu                           |
| -   [                             | daq::sample_result::sample_result |
| cudaq::matrix_handler::operator== |     (C++                          |
|     (C++                          |     function)](api/               |
|     function)](api/languages      | languages/cpp_api.html#_CPPv4N5cu |
| /cpp_api.html#_CPPv4NK5cudaq14mat | daq13sample_result13sample_result |
| rix_handlereqERK14matrix_handler) | E16CountsDictionary10cudaq_json), |
| -                                 |     [                             |
|    [cudaq::matrix_handler::parity | \[1\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq13sample_result13sa |
|     function)](api/langua         | mple_resultERK15ExecutionResult), |
| ges/cpp_api.html#_CPPv4N5cudaq14m |     [\[2\]](api/la                |
| atrix_handler6parityENSt6size_tE) | nguages/cpp_api.html#_CPPv4N5cuda |
| -                                 | q13sample_result13sample_resultER |
|  [cudaq::matrix_handler::position | KNSt6vectorI15ExecutionResultEE), |
|     (C++                          |                                   |
|     function)](api/language       |  [\[3\]](api/languages/cpp_api.ht |
| s/cpp_api.html#_CPPv4N5cudaq14mat | ml#_CPPv4N5cudaq13sample_result13 |
| rix_handler8positionENSt6size_tE) | sample_resultERR13sample_result), |
| -   [cudaq::                      |     [                             |
| matrix_handler::remove_definition | \[4\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq13sample_result13sa |
|     fu                            | mple_resultERR15ExecutionResult), |
| nction)](api/languages/cpp_api.ht |     [\[5\]](api/lan               |
| ml#_CPPv4N5cudaq14matrix_handler1 | guages/cpp_api.html#_CPPv4N5cudaq |
| 7remove_definitionERKNSt6stringE) | 13sample_result13sample_resultEdR |
| -                                 | KNSt6vectorI15ExecutionResultEE), |
|   [cudaq::matrix_handler::squeeze |     [\[6\]](api/lan               |
|     (C++                          | guages/cpp_api.html#_CPPv4N5cudaq |
|     function)](api/languag        | 13sample_result13sample_resultEv) |
| es/cpp_api.html#_CPPv4N5cudaq14ma | -                                 |
| trix_handler7squeezeENSt6size_tE) |  [cudaq::sample_result::serialize |
| -   [cudaq::m                     |     (C++                          |
| atrix_handler::to_diagonal_matrix |     function)](api                |
|     (C++                          | /languages/cpp_api.html#_CPPv4NK5 |
|     function)](api/lang           | cudaq13sample_result9serializeEv) |
| uages/cpp_api.html#_CPPv4NK5cudaq | -   [cudaq::sample_result::size   |
| 14matrix_handler18to_diagonal_mat |     (C++                          |
| rixERNSt13unordered_mapINSt6size_ |     function)](api/languages/c    |
| tENSt7int64_tEEERKNSt13unordered_ | pp_api.html#_CPPv4NK5cudaq13sampl |
| mapINSt6stringENSt7complexIdEEEE) | e_result4sizeEKNSt11string_viewE) |
| -                                 | -   [cudaq::sample_result::to_map |
| [cudaq::matrix_handler::to_matrix |     (C++                          |
|     (C++                          |     function)](api/languages/cpp  |
|     function)                     | _api.html#_CPPv4NK5cudaq13sample_ |
| ](api/languages/cpp_api.html#_CPP | result6to_mapEKNSt11string_viewE) |
| v4NK5cudaq14matrix_handler9to_mat | -   [cuda                         |
| rixERNSt13unordered_mapINSt6size_ | q::sample_result::\~sample_result |
| tENSt7int64_tEEERKNSt13unordered_ |     (C++                          |
| mapINSt6stringENSt7complexIdEEEE) |     funct                         |
| -                                 | ion)](api/languages/cpp_api.html# |
| [cudaq::matrix_handler::to_string | _CPPv4N5cudaq13sample_resultD0Ev) |
|     (C++                          | -   [cudaq::scalar_callback (C++  |
|     function)](api/               |     c                             |
| languages/cpp_api.html#_CPPv4NK5c | lass)](api/languages/cpp_api.html |
| udaq14matrix_handler9to_stringEb) | #_CPPv4N5cudaq15scalar_callbackE) |
| -                                 | -   [c                            |
| [cudaq::matrix_handler::unique_id | udaq::scalar_callback::operator() |
|     (C++                          |     (C++                          |
|     function)](api/               |     function)](api/language       |
| languages/cpp_api.html#_CPPv4NK5c | s/cpp_api.html#_CPPv4NK5cudaq15sc |
| udaq14matrix_handler9unique_idEv) | alar_callbackclERKNSt13unordered_ |
| -   [cudaq:                       | mapINSt6stringENSt7complexIdEEEE) |
| :matrix_handler::\~matrix_handler | -   [                             |
|     (C++                          | cudaq::scalar_callback::operator= |
|     functi                        |     (C++                          |
| on)](api/languages/cpp_api.html#_ |     function)](api/languages/c    |
| CPPv4N5cudaq14matrix_handlerD0Ev) | pp_api.html#_CPPv4N5cudaq15scalar |
| -   [cudaq::matrix_op (C++        | _callbackaSERK15scalar_callback), |
|     type)](api/languages/cpp_a    |     [\[1\]](api/languages/        |
| pi.html#_CPPv4N5cudaq9matrix_opE) | cpp_api.html#_CPPv4N5cudaq15scala |
| -   [cudaq::matrix_op_term (C++   | r_callbackaSERR15scalar_callback) |
|                                   | -   [cudaq:                       |
|  type)](api/languages/cpp_api.htm | :scalar_callback::scalar_callback |
| l#_CPPv4N5cudaq14matrix_op_termE) |     (C++                          |
| -                                 |     function)](api/languag        |
|    [cudaq::mdiag_operator_handler | es/cpp_api.html#_CPPv4I0_NSt11ena |
|     (C++                          | ble_if_tINSt16is_invocable_r_vINS |
|     class)](                      | t7complexIdEE8CallableRKNSt13unor |
| api/languages/cpp_api.html#_CPPv4 | dered_mapINSt6stringENSt7complexI |
| N5cudaq22mdiag_operator_handlerE) | dEEEEEEbEEEN5cudaq15scalar_callba |
| -   [cudaq::measure_handle (C++   | ck15scalar_callbackERR8Callable), |
|                                   |     [\[1\                         |
| class)](api/languages/cpp_api.htm | ]](api/languages/cpp_api.html#_CP |
| l#_CPPv4N5cudaq14measure_handleE) | Pv4N5cudaq15scalar_callback15scal |
| -   [cudaq::measure_result (C++   | ar_callbackERK15scalar_callback), |
|                                   |     [\[2                          |
|  type)](api/languages/cpp_api.htm | \]](api/languages/cpp_api.html#_C |
| l#_CPPv4N5cudaq14measure_resultE) | PPv4N5cudaq15scalar_callback15sca |
| -   [cudaq::mpi (C++              | lar_callbackERR15scalar_callback) |
|     type)](api/languages          | -   [cudaq::scalar_operator (C++  |
| /cpp_api.html#_CPPv4N5cudaq3mpiE) |     c                             |
| -   [cudaq::mpi::all_gather (C++  | lass)](api/languages/cpp_api.html |
|     fu                            | #_CPPv4N5cudaq15scalar_operatorE) |
| nction)](api/languages/cpp_api.ht | -                                 |
| ml#_CPPv4N5cudaq3mpi10all_gatherE | [cudaq::scalar_operator::evaluate |
| RNSt6vectorIdEERKNSt6vectorIdEE), |     (C++                          |
|                                   |                                   |
|   [\[1\]](api/languages/cpp_api.h |    function)](api/languages/cpp_a |
| tml#_CPPv4N5cudaq3mpi10all_gather | pi.html#_CPPv4NK5cudaq15scalar_op |
| ERNSt6vectorIiEERKNSt6vectorIiEE) | erator8evaluateERKNSt13unordered_ |
| -   [cudaq::mpi::all_reduce (C++  | mapINSt6stringENSt7complexIdEEEE) |
|                                   | -   [cudaq::scalar_ope            |
|  function)](api/languages/cpp_api | rator::get_parameter_descriptions |
| .html#_CPPv4I00EN5cudaq3mpi10all_ |     (C++                          |
| reduceE1TRK1TRK14BinaryFunction), |     f                             |
|     [\[1\]](api/langu             | unction)](api/languages/cpp_api.h |
| ages/cpp_api.html#_CPPv4I00EN5cud | tml#_CPPv4NK5cudaq15scalar_operat |
| aq3mpi10all_reduceE1TRK1TRK4Func) | or26get_parameter_descriptionsEv) |
| -   [cudaq::mpi::broadcast (C++   | -   [cu                           |
|     function)](api/               | daq::scalar_operator::is_constant |
| languages/cpp_api.html#_CPPv4N5cu |     (C++                          |
| daq3mpi9broadcastERNSt6stringEi), |     function)](api/lang           |
|     [\[1\]](api/la                | uages/cpp_api.html#_CPPv4NK5cudaq |
| nguages/cpp_api.html#_CPPv4N5cuda | 15scalar_operator11is_constantEv) |
| q3mpi9broadcastERNSt6vectorIdEEi) | -   [c                            |
| -   [cudaq::mpi::finalize (C++    | udaq::scalar_operator::operator\* |
|     f                             |     (C++                          |
| unction)](api/languages/cpp_api.h |     function                      |
| tml#_CPPv4N5cudaq3mpi8finalizeEv) | )](api/languages/cpp_api.html#_CP |
| -   [cudaq::mpi::initialize (C++  | Pv4N5cudaq15scalar_operatormlENSt |
|     function                      | 7complexIdEERK15scalar_operator), |
| )](api/languages/cpp_api.html#_CP |     [\[1\                         |
| Pv4N5cudaq3mpi10initializeEiPPc), | ]](api/languages/cpp_api.html#_CP |
|     [                             | Pv4N5cudaq15scalar_operatormlENSt |
| \[1\]](api/languages/cpp_api.html | 7complexIdEERR15scalar_operator), |
| #_CPPv4N5cudaq3mpi10initializeEv) |     [\[2\]](api/languages/cp      |
| -   [cudaq::mpi::is_initialized   | p_api.html#_CPPv4N5cudaq15scalar_ |
|     (C++                          | operatormlEdRK15scalar_operator), |
|     function                      |     [\[3\]](api/languages/cp      |
| )](api/languages/cpp_api.html#_CP | p_api.html#_CPPv4N5cudaq15scalar_ |
| Pv4N5cudaq3mpi14is_initializedEv) | operatormlEdRR15scalar_operator), |
| -   [cudaq::mpi::num_ranks (C++   |     [\[4\]](api/languages         |
|     fu                            | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| nction)](api/languages/cpp_api.ht | alar_operatormlENSt7complexIdEE), |
| ml#_CPPv4N5cudaq3mpi9num_ranksEv) |     [\[5\]](api/languages/cpp     |
| -   [cudaq::mpi::rank (C++        | _api.html#_CPPv4NKR5cudaq15scalar |
|                                   | _operatormlERK15scalar_operator), |
|    function)](api/languages/cpp_a |     [\[6\]]                       |
| pi.html#_CPPv4N5cudaq3mpi4rankEv) | (api/languages/cpp_api.html#_CPPv |
| -   [cudaq::noise_model (C++      | 4NKR5cudaq15scalar_operatormlEd), |
|                                   |     [\[7\]](api/language          |
|    class)](api/languages/cpp_api. | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| html#_CPPv4N5cudaq11noise_modelE) | alar_operatormlENSt7complexIdEE), |
| -   [cudaq::n                     |     [\[8\]](api/languages/cp      |
| oise_model::add_all_qubit_channel | p_api.html#_CPPv4NO5cudaq15scalar |
|     (C++                          | _operatormlERK15scalar_operator), |
|     function)](api                |     [\[9\                         |
| /languages/cpp_api.html#_CPPv4IDp | ]](api/languages/cpp_api.html#_CP |
| EN5cudaq11noise_model21add_all_qu | Pv4NO5cudaq15scalar_operatormlEd) |
| bit_channelEvRK13kraus_channeli), | -   [cu                           |
|     [\[1\]](api/langua            | daq::scalar_operator::operator\*= |
| ges/cpp_api.html#_CPPv4N5cudaq11n |     (C++                          |
| oise_model21add_all_qubit_channel |     function)](api/languag        |
| ERKNSt6stringERK13kraus_channeli) | es/cpp_api.html#_CPPv4N5cudaq15sc |
| -                                 | alar_operatormLENSt7complexIdEE), |
|  [cudaq::noise_model::add_channel |     [\[1\]](api/languages/c       |
|     (C++                          | pp_api.html#_CPPv4N5cudaq15scalar |
|     funct                         | _operatormLERK15scalar_operator), |
| ion)](api/languages/cpp_api.html# |     [\[2                          |
| _CPPv4IDpEN5cudaq11noise_model11a | \]](api/languages/cpp_api.html#_C |
| dd_channelEvRK15PredicateFuncTy), | PPv4N5cudaq15scalar_operatormLEd) |
|     [\[1\]](api/languages/cpp_    | -   [                             |
| api.html#_CPPv4IDpEN5cudaq11noise | cudaq::scalar_operator::operator+ |
| _model11add_channelEvRKNSt6vector |     (C++                          |
| INSt6size_tEEERK13kraus_channel), |     function                      |
|     [\[2\]](ap                    | )](api/languages/cpp_api.html#_CP |
| i/languages/cpp_api.html#_CPPv4N5 | Pv4N5cudaq15scalar_operatorplENSt |
| cudaq11noise_model11add_channelER | 7complexIdEERK15scalar_operator), |
| KNSt6stringERK15PredicateFuncTy), |     [\[1\                         |
|                                   | ]](api/languages/cpp_api.html#_CP |
| [\[3\]](api/languages/cpp_api.htm | Pv4N5cudaq15scalar_operatorplENSt |
| l#_CPPv4N5cudaq11noise_model11add | 7complexIdEERR15scalar_operator), |
| _channelERKNSt6stringERKNSt6vecto |     [\[2\]](api/languages/cp      |
| rINSt6size_tEEERK13kraus_channel) | p_api.html#_CPPv4N5cudaq15scalar_ |
| -   [cudaq::noise_model::empty    | operatorplEdRK15scalar_operator), |
|     (C++                          |     [\[3\]](api/languages/cp      |
|     function                      | p_api.html#_CPPv4N5cudaq15scalar_ |
| )](api/languages/cpp_api.html#_CP | operatorplEdRR15scalar_operator), |
| Pv4NK5cudaq11noise_model5emptyEv) |     [\[4\]](api/languages         |
| -                                 | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| [cudaq::noise_model::get_channels | alar_operatorplENSt7complexIdEE), |
|     (C++                          |     [\[5\]](api/languages/cpp     |
|     function)](api/l              | _api.html#_CPPv4NKR5cudaq15scalar |
| anguages/cpp_api.html#_CPPv4I0ENK | _operatorplERK15scalar_operator), |
| 5cudaq11noise_model12get_channels |     [\[6\]]                       |
| ENSt6vectorI13kraus_channelEERKNS | (api/languages/cpp_api.html#_CPPv |
| t6vectorINSt6size_tEEERKNSt6vecto | 4NKR5cudaq15scalar_operatorplEd), |
| rINSt6size_tEEERKNSt6vectorIdEE), |     [\[7\]]                       |
|     [\[1\]](api/languages/cpp_a   | (api/languages/cpp_api.html#_CPPv |
| pi.html#_CPPv4NK5cudaq11noise_mod | 4NKR5cudaq15scalar_operatorplEv), |
| el12get_channelsERKNSt6stringERKN |     [\[8\]](api/language          |
| St6vectorINSt6size_tEEERKNSt6vect | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| orINSt6size_tEEERKNSt6vectorIdEE) | alar_operatorplENSt7complexIdEE), |
| -                                 |     [\[9\]](api/languages/cp      |
|  [cudaq::noise_model::noise_model | p_api.html#_CPPv4NO5cudaq15scalar |
|     (C++                          | _operatorplERK15scalar_operator), |
|     function)](api                |     [\[10\]                       |
| /languages/cpp_api.html#_CPPv4N5c | ](api/languages/cpp_api.html#_CPP |
| udaq11noise_model11noise_modelEv) | v4NO5cudaq15scalar_operatorplEd), |
| -   [cu                           |     [\[11\                        |
| daq::noise_model::PredicateFuncTy | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4NO5cudaq15scalar_operatorplEv) |
|     type)](api/la                 | -   [c                            |
| nguages/cpp_api.html#_CPPv4N5cuda | udaq::scalar_operator::operator+= |
| q11noise_model15PredicateFuncTyE) |     (C++                          |
| -   [cud                          |     function)](api/languag        |
| aq::noise_model::register_channel | es/cpp_api.html#_CPPv4N5cudaq15sc |
|     (C++                          | alar_operatorpLENSt7complexIdEE), |
|     function)](api/languages      |     [\[1\]](api/languages/c       |
| /cpp_api.html#_CPPv4I00EN5cudaq11 | pp_api.html#_CPPv4N5cudaq15scalar |
| noise_model16register_channelEvv) | _operatorpLERK15scalar_operator), |
| -   [cudaq::                      |     [\[2                          |
| noise_model::requires_constructor | \]](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq15scalar_operatorpLEd) |
|     type)](api/languages/cp       | -   [                             |
| p_api.html#_CPPv4I0DpEN5cudaq11no | cudaq::scalar_operator::operator- |
| ise_model20requires_constructorE) |     (C++                          |
| -   [cudaq::noise_model_type (C++ |     function                      |
|     e                             | )](api/languages/cpp_api.html#_CP |
| num)](api/languages/cpp_api.html# | Pv4N5cudaq15scalar_operatormiENSt |
| _CPPv4N5cudaq16noise_model_typeE) | 7complexIdEERK15scalar_operator), |
| -   [cudaq::no                    |     [\[1\                         |
| ise_model_type::amplitude_damping | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4N5cudaq15scalar_operatormiENSt |
|     enumerator)](api/languages    | 7complexIdEERR15scalar_operator), |
| /cpp_api.html#_CPPv4N5cudaq16nois |     [\[2\]](api/languages/cp      |
| e_model_type17amplitude_dampingE) | p_api.html#_CPPv4N5cudaq15scalar_ |
| -   [cudaq::noise_mode            | operatormiEdRK15scalar_operator), |
| l_type::amplitude_damping_channel |     [\[3\]](api/languages/cp      |
|     (C++                          | p_api.html#_CPPv4N5cudaq15scalar_ |
|     e                             | operatormiEdRR15scalar_operator), |
| numerator)](api/languages/cpp_api |     [\[4\]](api/languages         |
| .html#_CPPv4N5cudaq16noise_model_ | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| type25amplitude_damping_channelE) | alar_operatormiENSt7complexIdEE), |
| -   [cudaq::n                     |     [\[5\]](api/languages/cpp     |
| oise_model_type::bit_flip_channel | _api.html#_CPPv4NKR5cudaq15scalar |
|     (C++                          | _operatormiERK15scalar_operator), |
|     enumerator)](api/language     |     [\[6\]]                       |
| s/cpp_api.html#_CPPv4N5cudaq16noi | (api/languages/cpp_api.html#_CPPv |
| se_model_type16bit_flip_channelE) | 4NKR5cudaq15scalar_operatormiEd), |
| -   [cudaq::                      |     [\[7\]]                       |
| noise_model_type::depolarization1 | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4NKR5cudaq15scalar_operatormiEv), |
|     enumerator)](api/languag      |     [\[8\]](api/language          |
| es/cpp_api.html#_CPPv4N5cudaq16no | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| ise_model_type15depolarization1E) | alar_operatormiENSt7complexIdEE), |
| -   [cudaq::                      |     [\[9\]](api/languages/cp      |
| noise_model_type::depolarization2 | p_api.html#_CPPv4NO5cudaq15scalar |
|     (C++                          | _operatormiERK15scalar_operator), |
|     enumerator)](api/languag      |     [\[10\]                       |
| es/cpp_api.html#_CPPv4N5cudaq16no | ](api/languages/cpp_api.html#_CPP |
| ise_model_type15depolarization2E) | v4NO5cudaq15scalar_operatormiEd), |
| -   [cudaq::noise_m               |     [\[11\                        |
| odel_type::depolarization_channel | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4NO5cudaq15scalar_operatormiEv) |
|                                   | -   [c                            |
|   enumerator)](api/languages/cpp_ | udaq::scalar_operator::operator-= |
| api.html#_CPPv4N5cudaq16noise_mod |     (C++                          |
| el_type22depolarization_channelE) |     function)](api/languag        |
| -                                 | es/cpp_api.html#_CPPv4N5cudaq15sc |
|  [cudaq::noise_model_type::pauli1 | alar_operatormIENSt7complexIdEE), |
|     (C++                          |     [\[1\]](api/languages/c       |
|     enumerator)](a                | pp_api.html#_CPPv4N5cudaq15scalar |
| pi/languages/cpp_api.html#_CPPv4N | _operatormIERK15scalar_operator), |
| 5cudaq16noise_model_type6pauli1E) |     [\[2                          |
| -                                 | \]](api/languages/cpp_api.html#_C |
|  [cudaq::noise_model_type::pauli2 | PPv4N5cudaq15scalar_operatormIEd) |
|     (C++                          | -   [                             |
|     enumerator)](a                | cudaq::scalar_operator::operator/ |
| pi/languages/cpp_api.html#_CPPv4N |     (C++                          |
| 5cudaq16noise_model_type6pauli2E) |     function                      |
| -   [cudaq                        | )](api/languages/cpp_api.html#_CP |
| ::noise_model_type::phase_damping | Pv4N5cudaq15scalar_operatordvENSt |
|     (C++                          | 7complexIdEERK15scalar_operator), |
|     enumerator)](api/langu        |     [\[1\                         |
| ages/cpp_api.html#_CPPv4N5cudaq16 | ]](api/languages/cpp_api.html#_CP |
| noise_model_type13phase_dampingE) | Pv4N5cudaq15scalar_operatordvENSt |
| -   [cudaq::noi                   | 7complexIdEERR15scalar_operator), |
| se_model_type::phase_flip_channel |     [\[2\]](api/languages/cp      |
|     (C++                          | p_api.html#_CPPv4N5cudaq15scalar_ |
|     enumerator)](api/languages/   | operatordvEdRK15scalar_operator), |
| cpp_api.html#_CPPv4N5cudaq16noise |     [\[3\]](api/languages/cp      |
| _model_type18phase_flip_channelE) | p_api.html#_CPPv4N5cudaq15scalar_ |
| -                                 | operatordvEdRR15scalar_operator), |
| [cudaq::noise_model_type::unknown |     [\[4\]](api/languages         |
|     (C++                          | /cpp_api.html#_CPPv4NKR5cudaq15sc |
|     enumerator)](ap               | alar_operatordvENSt7complexIdEE), |
| i/languages/cpp_api.html#_CPPv4N5 |     [\[5\]](api/languages/cpp     |
| cudaq16noise_model_type7unknownE) | _api.html#_CPPv4NKR5cudaq15scalar |
| -                                 | _operatordvERK15scalar_operator), |
| [cudaq::noise_model_type::x_error |     [\[6\]]                       |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     enumerator)](ap               | 4NKR5cudaq15scalar_operatordvEd), |
| i/languages/cpp_api.html#_CPPv4N5 |     [\[7\]](api/language          |
| cudaq16noise_model_type7x_errorE) | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| -                                 | alar_operatordvENSt7complexIdEE), |
| [cudaq::noise_model_type::y_error |     [\[8\]](api/languages/cp      |
|     (C++                          | p_api.html#_CPPv4NO5cudaq15scalar |
|     enumerator)](ap               | _operatordvERK15scalar_operator), |
| i/languages/cpp_api.html#_CPPv4N5 |     [\[9\                         |
| cudaq16noise_model_type7y_errorE) | ]](api/languages/cpp_api.html#_CP |
| -                                 | Pv4NO5cudaq15scalar_operatordvEd) |
| [cudaq::noise_model_type::z_error | -   [c                            |
|     (C++                          | udaq::scalar_operator::operator/= |
|     enumerator)](ap               |     (C++                          |
| i/languages/cpp_api.html#_CPPv4N5 |     function)](api/languag        |
| cudaq16noise_model_type7z_errorE) | es/cpp_api.html#_CPPv4N5cudaq15sc |
| -   [cudaq::num_available_gpus    | alar_operatordVENSt7complexIdEE), |
|     (C++                          |     [\[1\]](api/languages/c       |
|     function                      | pp_api.html#_CPPv4N5cudaq15scalar |
| )](api/languages/cpp_api.html#_CP | _operatordVERK15scalar_operator), |
| Pv4N5cudaq18num_available_gpusEv) |     [\[2                          |
| -   [cudaq::observe (C++          | \]](api/languages/cpp_api.html#_C |
|     function)]                    | PPv4N5cudaq15scalar_operatordVEd) |
| (api/languages/cpp_api.html#_CPPv | -   [                             |
| 4I00DpEN5cudaq7observeENSt6vector | cudaq::scalar_operator::operator= |
| I14observe_resultEERR13QuantumKer |     (C++                          |
| nelRK15SpinOpContainerDpRR4Args), |     function)](api/languages/c    |
|     [\[1\]](api/languages/cpp_ap  | pp_api.html#_CPPv4N5cudaq15scalar |
| i.html#_CPPv4I0DpEN5cudaq7observe | _operatoraSERK15scalar_operator), |
| E14observe_resultNSt6size_tERR13Q |     [\[1\]](api/languages/        |
| uantumKernelRK7spin_opDpRR4Args), | cpp_api.html#_CPPv4N5cudaq15scala |
|     [\[                           | r_operatoraSERR15scalar_operator) |
| 2\]](api/languages/cpp_api.html#_ | -   [c                            |
| CPPv4I0DpEN5cudaq7observeE14obser | udaq::scalar_operator::operator== |
| ve_resultRK15observe_optionsRR13Q |     (C++                          |
| uantumKernelRK7spin_opDpRR4Args), |     function)](api/languages/c    |
|     [\[3\]](api/lang              | pp_api.html#_CPPv4NK5cudaq15scala |
| uages/cpp_api.html#_CPPv4I0DpEN5c | r_operatoreqERK15scalar_operator) |
| udaq7observeE14observe_resultRR13 | -   [cudaq:                       |
| QuantumKernelRK7spin_opDpRR4Args) | :scalar_operator::scalar_operator |
| -   [cudaq::observe_options (C++  |     (C++                          |
|     st                            |     func                          |
| ruct)](api/languages/cpp_api.html | tion)](api/languages/cpp_api.html |
| #_CPPv4N5cudaq15observe_optionsE) | #_CPPv4N5cudaq15scalar_operator15 |
| -   [cudaq::observe_result (C++   | scalar_operatorENSt7complexIdEE), |
|                                   |     [\[1\]](api/langu             |
| class)](api/languages/cpp_api.htm | ages/cpp_api.html#_CPPv4N5cudaq15 |
| l#_CPPv4N5cudaq14observe_resultE) | scalar_operator15scalar_operatorE |
| -                                 | RK15scalar_callbackRRNSt13unorder |
|    [cudaq::observe_result::counts | ed_mapINSt6stringENSt6stringEEE), |
|     (C++                          |     [\[2\                         |
|     function)](api/languages/c    | ]](api/languages/cpp_api.html#_CP |
| pp_api.html#_CPPv4N5cudaq14observ | Pv4N5cudaq15scalar_operator15scal |
| e_result6countsERK12spin_op_term) | ar_operatorERK15scalar_operator), |
| -   [cudaq::observe_result::dump  |     [\[3\]](api/langu             |
|     (C++                          | ages/cpp_api.html#_CPPv4N5cudaq15 |
|     function)                     | scalar_operator15scalar_operatorE |
| ](api/languages/cpp_api.html#_CPP | RR15scalar_callbackRRNSt13unorder |
| v4N5cudaq14observe_result4dumpEv) | ed_mapINSt6stringENSt6stringEEE), |
| -   [c                            |     [\[4\                         |
| udaq::observe_result::expectation | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4N5cudaq15scalar_operator15scal |
|                                   | ar_operatorERR15scalar_operator), |
| function)](api/languages/cpp_api. |     [\[5\]](api/language          |
| html#_CPPv4N5cudaq14observe_resul | s/cpp_api.html#_CPPv4N5cudaq15sca |
| t11expectationERK12spin_op_term), | lar_operator15scalar_operatorEd), |
|     [\[1\]](api/la                |     [\[6\]](api/languag           |
| nguages/cpp_api.html#_CPPv4N5cuda | es/cpp_api.html#_CPPv4N5cudaq15sc |
| q14observe_result11expectationEv) | alar_operator15scalar_operatorEv) |
| -   [cuda                         | -   [                             |
| q::observe_result::id_coefficient | cudaq::scalar_operator::to_matrix |
|     (C++                          |     (C++                          |
|     function)](api/langu          |                                   |
| ages/cpp_api.html#_CPPv4N5cudaq14 |   function)](api/languages/cpp_ap |
| observe_result14id_coefficientEv) | i.html#_CPPv4NK5cudaq15scalar_ope |
| -   [cuda                         | rator9to_matrixERKNSt13unordered_ |
| q::observe_result::observe_result | mapINSt6stringENSt7complexIdEEEE) |
|     (C++                          | -   [                             |
|                                   | cudaq::scalar_operator::to_string |
|   function)](api/languages/cpp_ap |     (C++                          |
| i.html#_CPPv4N5cudaq14observe_res |     function)](api/l              |
| ult14observe_resultEdRK7spin_op), | anguages/cpp_api.html#_CPPv4NK5cu |
|     [\[1\]](a                     | daq15scalar_operator9to_stringEv) |
| pi/languages/cpp_api.html#_CPPv4N | -   [cudaq::s                     |
| 5cudaq14observe_result14observe_r | calar_operator::\~scalar_operator |
| esultEdRK7spin_op13sample_result) |     (C++                          |
| -                                 |     functio                       |
|  [cudaq::observe_result::operator | n)](api/languages/cpp_api.html#_C |
|     double (C++                   | PPv4N5cudaq15scalar_operatorD0Ev) |
|     functio                       | -   [cudaq::set_noise (C++        |
| n)](api/languages/cpp_api.html#_C |     function)](api/langu          |
| PPv4N5cudaq14observe_resultcvdEv) | ages/cpp_api.html#_CPPv4N5cudaq9s |
| -                                 | et_noiseERKN5cudaq11noise_modelE) |
|  [cudaq::observe_result::raw_data | -   [cudaq::set_random_seed (C++  |
|     (C++                          |     function)](api/               |
|     function)](ap                 | languages/cpp_api.html#_CPPv4N5cu |
| i/languages/cpp_api.html#_CPPv4N5 | daq15set_random_seedENSt6size_tE) |
| cudaq14observe_result8raw_dataEv) | -   [cudaq::simulation_precision  |
| -   [cudaq::operator_handler (C++ |     (C++                          |
|     cl                            |     enum)                         |
| ass)](api/languages/cpp_api.html# | ](api/languages/cpp_api.html#_CPP |
| _CPPv4N5cudaq16operator_handlerE) | v4N5cudaq20simulation_precisionE) |
| -   [cudaq::optimizable_function  | -   [                             |
|     (C++                          | cudaq::simulation_precision::fp32 |
|     class)                        |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     enumerator)](api              |
| v4N5cudaq20optimizable_functionE) | /languages/cpp_api.html#_CPPv4N5c |
| -   [cudaq::optimization_result   | udaq20simulation_precision4fp32E) |
|     (C++                          | -   [                             |
|     type                          | cudaq::simulation_precision::fp64 |
| )](api/languages/cpp_api.html#_CP |     (C++                          |
| Pv4N5cudaq19optimization_resultE) |     enumerator)](api              |
| -   [cudaq::optimizer (C++        | /languages/cpp_api.html#_CPPv4N5c |
|     class)](api/languages/cpp_a   | udaq20simulation_precision4fp64E) |
| pi.html#_CPPv4N5cudaq9optimizerE) | -   [cudaq::SimulationState (C++  |
| -   [cudaq::optimizer::optimize   |     c                             |
|     (C++                          | lass)](api/languages/cpp_api.html |
|                                   | #_CPPv4N5cudaq15SimulationStateE) |
|  function)](api/languages/cpp_api | -   [                             |
| .html#_CPPv4N5cudaq9optimizer8opt | cudaq::SimulationState::precision |
| imizeEKiRR20optimizable_function) |     (C++                          |
| -   [cu                           |     enum)](api                    |
| daq::optimizer::requiresGradients | /languages/cpp_api.html#_CPPv4N5c |
|     (C++                          | udaq15SimulationState9precisionE) |
|     function)](api/la             | -   [cudaq:                       |
| nguages/cpp_api.html#_CPPv4N5cuda | :SimulationState::precision::fp32 |
| q9optimizer17requiresGradientsEv) |     (C++                          |
| -   [cudaq::orca (C++             |     enumerator)](api/lang         |
|     type)](api/languages/         | uages/cpp_api.html#_CPPv4N5cudaq1 |
| cpp_api.html#_CPPv4N5cudaq4orcaE) | 5SimulationState9precision4fp32E) |
| -   [cudaq::orca::sample (C++     | -   [cudaq:                       |
|     function)](api/languages/c    | :SimulationState::precision::fp64 |
| pp_api.html#_CPPv4N5cudaq4orca6sa |     (C++                          |
| mpleERNSt6vectorINSt6size_tEEERNS |     enumerator)](api/lang         |
| t6vectorINSt6size_tEEERNSt6vector | uages/cpp_api.html#_CPPv4N5cudaq1 |
| IdEERNSt6vectorIdEEiNSt6size_tE), | 5SimulationState9precision4fp64E) |
|     [\[1\]]                       | -                                 |
| (api/languages/cpp_api.html#_CPPv |   [cudaq::SimulationState::Tensor |
| 4N5cudaq4orca6sampleERNSt6vectorI |     (C++                          |
| NSt6size_tEEERNSt6vectorINSt6size |     struct)](                     |
| _tEEERNSt6vectorIdEEiNSt6size_tE) | api/languages/cpp_api.html#_CPPv4 |
| -   [cudaq::orca::sample_async    | N5cudaq15SimulationState6TensorE) |
|     (C++                          | -   [cudaq::spin_handler (C++     |
|                                   |                                   |
| function)](api/languages/cpp_api. |   class)](api/languages/cpp_api.h |
| html#_CPPv4N5cudaq4orca12sample_a | tml#_CPPv4N5cudaq12spin_handlerE) |
| syncERNSt6vectorINSt6size_tEEERNS | -   [cudaq:                       |
| t6vectorINSt6size_tEEERNSt6vector | :spin_handler::to_diagonal_matrix |
| IdEERNSt6vectorIdEEiNSt6size_tE), |     (C++                          |
|     [\[1\]](api/la                |     function)](api/la             |
| nguages/cpp_api.html#_CPPv4N5cuda | nguages/cpp_api.html#_CPPv4NK5cud |
| q4orca12sample_asyncERNSt6vectorI | aq12spin_handler18to_diagonal_mat |
| NSt6size_tEEERNSt6vectorINSt6size | rixERNSt13unordered_mapINSt6size_ |
| _tEEERNSt6vectorIdEEiNSt6size_tE) | tENSt7int64_tEEERKNSt13unordered_ |
| -   [cudaq::OrcaRemoteRESTQPU     | mapINSt6stringENSt7complexIdEEEE) |
|     (C++                          | -                                 |
|     cla                           |   [cudaq::spin_handler::to_matrix |
| ss)](api/languages/cpp_api.html#_ |     (C++                          |
| CPPv4N5cudaq17OrcaRemoteRESTQPUE) |     function                      |
| -   [cudaq::other_policies (C++   | )](api/languages/cpp_api.html#_CP |
|     s                             | Pv4N5cudaq12spin_handler9to_matri |
| truct)](api/languages/cpp_api.htm | xERKNSt6stringENSt7complexIdEEb), |
| l#_CPPv4N5cudaq14other_policiesE) |     [\[1                          |
| -   [cudaq::PasqalRemoteRESTQPU   | \]](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4NK5cudaq12spin_handler9to_mat |
|     class                         | rixERNSt13unordered_mapINSt6size_ |
| )](api/languages/cpp_api.html#_CP | tENSt7int64_tEEERKNSt13unordered_ |
| Pv4N5cudaq19PasqalRemoteRESTQPUE) | mapINSt6stringENSt7complexIdEEEE) |
| -   [cudaq::pauli1 (C++           | -   [cuda                         |
|     class)](api/languages/cp      | q::spin_handler::to_sparse_matrix |
| p_api.html#_CPPv4N5cudaq6pauli1E) |     (C++                          |
| -                                 |     function)](api/               |
|    [cudaq::pauli1::num_parameters | languages/cpp_api.html#_CPPv4N5cu |
|     (C++                          | daq12spin_handler16to_sparse_matr |
|     member)]                      | ixERKNSt6stringENSt7complexIdEEb) |
| (api/languages/cpp_api.html#_CPPv | -                                 |
| 4N5cudaq6pauli114num_parametersE) |   [cudaq::spin_handler::to_string |
| -   [cudaq::pauli1::num_targets   |     (C++                          |
|     (C++                          |     function)](ap                 |
|     membe                         | i/languages/cpp_api.html#_CPPv4NK |
| r)](api/languages/cpp_api.html#_C | 5cudaq12spin_handler9to_stringEb) |
| PPv4N5cudaq6pauli111num_targetsE) | -                                 |
| -   [cudaq::pauli1::pauli1 (C++   |   [cudaq::spin_handler::unique_id |
|     function)](api/languages/cpp_ |     (C++                          |
| api.html#_CPPv4N5cudaq6pauli16pau |     function)](ap                 |
| li1ERKNSt6vectorIN5cudaq4realEEE) | i/languages/cpp_api.html#_CPPv4NK |
| -   [cudaq::pauli2 (C++           | 5cudaq12spin_handler9unique_idEv) |
|     class)](api/languages/cp      | -   [cudaq::spin_op (C++          |
| p_api.html#_CPPv4N5cudaq6pauli2E) |     type)](api/languages/cpp      |
| -                                 | _api.html#_CPPv4N5cudaq7spin_opE) |
|    [cudaq::pauli2::num_parameters | -   [cudaq::spin_op_term (C++     |
|     (C++                          |                                   |
|     member)]                      |    type)](api/languages/cpp_api.h |
| (api/languages/cpp_api.html#_CPPv | tml#_CPPv4N5cudaq12spin_op_termE) |
| 4N5cudaq6pauli214num_parametersE) | -   [cudaq::state (C++            |
| -   [cudaq::pauli2::num_targets   |     class)](api/languages/c       |
|     (C++                          | pp_api.html#_CPPv4N5cudaq5stateE) |
|     membe                         | -   [cudaq::state::amplitude (C++ |
| r)](api/languages/cpp_api.html#_C |     function)](api/lang           |
| PPv4N5cudaq6pauli211num_targetsE) | uages/cpp_api.html#_CPPv4N5cudaq5 |
|                                   | state9amplitudeERKNSt6vectorIiEE) |
|                                   | -   [cudaq::state::amplitudes     |
|                                   |     (C++                          |
|                                   |     f                             |
|                                   | unction)](api/languages/cpp_api.h |
|                                   | tml#_CPPv4N5cudaq5state10amplitud |
|                                   | esERKNSt6vectorINSt6vectorIiEEEE) |
|                                   | -   [cudaq::state::dump (C++      |
|                                   |     function)](ap                 |
|                                   | i/languages/cpp_api.html#_CPPv4NK |
|                                   | 5cudaq5state4dumpERNSt7ostreamE), |
|                                   |                                   |
|                                   |    [\[1\]](api/languages/cpp_api. |
|                                   | html#_CPPv4NK5cudaq5state4dumpEv) |
|                                   | -   [cudaq::state::from_data (C++ |
|                                   |     function)](api/la             |
|                                   | nguages/cpp_api.html#_CPPv4N5cuda |
|                                   | q5state9from_dataERK10state_data) |
|                                   | -   [cudaq::state::get_num_qubits |
|                                   |     (C++                          |
|                                   |     function)](                   |
|                                   | api/languages/cpp_api.html#_CPPv4 |
|                                   | NK5cudaq5state14get_num_qubitsEv) |
|                                   | -                                 |
|                                   |    [cudaq::state::get_num_tensors |
|                                   |     (C++                          |
|                                   |     function)](a                  |
|                                   | pi/languages/cpp_api.html#_CPPv4N |
|                                   | K5cudaq5state15get_num_tensorsEv) |
|                                   | -   [cudaq::state::get_precision  |
|                                   |     (C++                          |
|                                   |     function)]                    |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4NK5cudaq5state13get_precisionEv) |
|                                   | -   [cudaq::state::get_tensor     |
|                                   |     (C++                          |
|                                   |     function)](api/la             |
|                                   | nguages/cpp_api.html#_CPPv4NK5cud |
|                                   | aq5state10get_tensorENSt6size_tE) |
|                                   | -   [cudaq::state::get_tensors    |
|                                   |     (C++                          |
|                                   |     function                      |
|                                   | )](api/languages/cpp_api.html#_CP |
|                                   | Pv4NK5cudaq5state11get_tensorsEv) |
|                                   | -   [cudaq::state::is_on_gpu (C++ |
|                                   |     funct                         |
|                                   | ion)](api/languages/cpp_api.html# |
|                                   | _CPPv4NK5cudaq5state9is_on_gpuEv) |
|                                   | -   [cudaq::state::operator()     |
|                                   |     (C++                          |
|                                   |     function)](api/lang           |
|                                   | uages/cpp_api.html#_CPPv4NK5cudaq |
|                                   | 5stateclENSt6size_tENSt6size_tE), |
|                                   |     [\[1\]](                      |
|                                   | api/languages/cpp_api.html#_CPPv4 |
|                                   | NK5cudaq5stateclERKNSt16initializ |
|                                   | er_listINSt6size_tEEENSt6size_tE) |
|                                   | -   [cudaq::state::operator= (C++ |
|                                   |     fun                           |
|                                   | ction)](api/languages/cpp_api.htm |
|                                   | l#_CPPv4N5cudaq5stateaSERR5state) |
|                                   | -   [cudaq::state::operator\[\]   |
|                                   |     (C++                          |
|                                   |     functio                       |
|                                   | n)](api/languages/cpp_api.html#_C |
|                                   | PPv4NK5cudaq5stateixENSt6size_tE) |
|                                   | -   [cudaq::state::overlap (C++   |
|                                   |     function)                     |
|                                   | ](api/languages/cpp_api.html#_CPP |
|                                   | v4N5cudaq5state7overlapERK5state) |
|                                   | -   [cudaq::state::state (C++     |
|                                   |     function)](api/lan            |
|                                   | guages/cpp_api.html#_CPPv4N5cudaq |
|                                   | 5state5stateEP15SimulationState), |
|                                   |     [\[1\                         |
|                                   | ]](api/languages/cpp_api.html#_CP |
|                                   | Pv4N5cudaq5state5stateERK5state), |
|                                   |     [\[2\]](api/languages/cpp_    |
|                                   | api.html#_CPPv4N5cudaq5state5stat |
|                                   | eERKNSt6vectorINSt7complexIdEEEE) |
|                                   | -   [cudaq::state::to_host (C++   |
|                                   |     function)](                   |
|                                   | api/languages/cpp_api.html#_CPPv4 |
|                                   | I0ENK5cudaq5state7to_hostEvPNSt7c |
|                                   | omplexI10ScalarTypeEENSt6size_tE) |
|                                   | -   [cudaq::state::\~state (C++   |
|                                   |     function)](api/languages/cpp_ |
|                                   | api.html#_CPPv4N5cudaq5stateD0Ev) |
|                                   | -   [cudaq::state_data (C++       |
|                                   |     type)](api/languages/cpp_api  |
|                                   | .html#_CPPv4N5cudaq10state_dataE) |
|                                   | -   [cudaq::sum_op (C++           |
|                                   |     class)](api/languages/cpp_a   |
|                                   | pi.html#_CPPv4I0EN5cudaq6sum_opE) |
|                                   | -   [cudaq::sum_op::begin (C++    |
|                                   |     fu                            |
|                                   | nction)](api/languages/cpp_api.ht |
|                                   | ml#_CPPv4NK5cudaq6sum_op5beginEv) |
|                                   | -   [cudaq::sum_op::canonicalize  |
|                                   |     (C++                          |
|                                   |                                   |
|                                   |  function)](api/languages/cpp_api |
|                                   | .html#_CPPv4N5cudaq6sum_op12canon |
|                                   | icalizeERKNSt3setINSt6size_tEEE), |
|                                   |     [\[1\]                        |
|                                   | ](api/languages/cpp_api.html#_CPP |
|                                   | v4N5cudaq6sum_op12canonicalizeEv) |
|                                   | -                                 |
|                                   |    [cudaq::sum_op::const_iterator |
|                                   |     (C++                          |
|                                   |     struct)]                      |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4N5cudaq6sum_op14const_iteratorE) |
|                                   | -   [cudaq::s                     |
|                                   | um_op::const_iterator::operator!= |
|                                   |     (C++                          |
|                                   |                                   |
|                                   |   function)](api/languages/cpp_ap |
|                                   | i.html#_CPPv4NK5cudaq6sum_op14con |
|                                   | st_iteratorneERK14const_iterator) |
|                                   | -   [cudaq::s                     |
|                                   | um_op::const_iterator::operator\* |
|                                   |     (C++                          |
|                                   |     function)](ap                 |
|                                   | i/languages/cpp_api.html#_CPPv4N5 |
|                                   | cudaq6sum_op14const_iteratormlEv) |
|                                   | -   [cudaq::s                     |
|                                   | um_op::const_iterator::operator++ |
|                                   |     (C++                          |
|                                   |     function)](ap                 |
|                                   | i/languages/cpp_api.html#_CPPv4N5 |
|                                   | cudaq6sum_op14const_iteratorppEv) |
|                                   | -   [cudaq::su                    |
|                                   | m_op::const_iterator::operator-\> |
|                                   |     (C++                          |
|                                   |     function)](ap                 |
|                                   | i/languages/cpp_api.html#_CPPv4N5 |
|                                   | cudaq6sum_op14const_iteratorptEv) |
|                                   | -   [cudaq::s                     |
|                                   | um_op::const_iterator::operator== |
|                                   |     (C++                          |
|                                   |                                   |
|                                   |   function)](api/languages/cpp_ap |
|                                   | i.html#_CPPv4NK5cudaq6sum_op14con |
|                                   | st_iteratoreqERK14const_iterator) |
|                                   | -   [cudaq::sum_op::degrees (C++  |
|                                   |     func                          |
|                                   | tion)](api/languages/cpp_api.html |
|                                   | #_CPPv4NK5cudaq6sum_op7degreesEv) |
|                                   | -                                 |
|                                   |  [cudaq::sum_op::distribute_terms |
|                                   |     (C++                          |
|                                   |     function)](api/languages      |
|                                   | /cpp_api.html#_CPPv4NK5cudaq6sum_ |
|                                   | op16distribute_termsENSt6size_tE) |
|                                   | -   [cudaq::sum_op::dump (C++     |
|                                   |     f                             |
|                                   | unction)](api/languages/cpp_api.h |
|                                   | tml#_CPPv4NK5cudaq6sum_op4dumpEv) |
|                                   | -   [cudaq::sum_op::empty (C++    |
|                                   |     f                             |
|                                   | unction)](api/languages/cpp_api.h |
|                                   | tml#_CPPv4N5cudaq6sum_op5emptyEv) |
|                                   | -   [cudaq::sum_op::end (C++      |
|                                   |                                   |
|                                   | function)](api/languages/cpp_api. |
|                                   | html#_CPPv4NK5cudaq6sum_op3endEv) |
|                                   | -   [cudaq::sum_op::identity (C++ |
|                                   |     function)](api/               |
|                                   | languages/cpp_api.html#_CPPv4N5cu |
|                                   | daq6sum_op8identityENSt6size_tE), |
|                                   |     [                             |
|                                   | \[1\]](api/languages/cpp_api.html |
|                                   | #_CPPv4N5cudaq6sum_op8identityEv) |
|                                   | -   [cudaq::sum_op::num_terms     |
|                                   |     (C++                          |
|                                   |     functi                        |
|                                   | on)](api/languages/cpp_api.html#_ |
|                                   | CPPv4NK5cudaq6sum_op9num_termsEv) |
|                                   | -   [cudaq::sum_op::operator\*    |
|                                   |     (C++                          |
|                                   |     function)]                    |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opmlE6sum_opI1TER |
|                                   | K15scalar_operatorRK6sum_opI1TE), |
|                                   |     [\[1\]]                       |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opmlE6sum_opI1TER |
|                                   | K15scalar_operatorRR6sum_opI1TE), |
|                                   |     [\[2\]](api/languages         |
|                                   | /cpp_api.html#_CPPv4NK5cudaq6sum_ |
|                                   | opmlERK10product_opI9HandlerTyE), |
|                                   |     [\[3\]](api/lang              |
|                                   | uages/cpp_api.html#_CPPv4NK5cudaq |
|                                   | 6sum_opmlERK6sum_opI9HandlerTyE), |
|                                   |     [\[4\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4NKR5cud |
|                                   | aq6sum_opmlERK15scalar_operator), |
|                                   |     [\[5\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4NO5cu |
|                                   | daq6sum_opmlERK15scalar_operator) |
|                                   | -   [cudaq::sum_op::operator\*=   |
|                                   |     (C++                          |
|                                   |     function)](api/language       |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | opmLERK10product_opI9HandlerTyE), |
|                                   |     [\[1\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4N5cud |
|                                   | aq6sum_opmLERK15scalar_operator), |
|                                   |     [\[2\]](api/la                |
|                                   | nguages/cpp_api.html#_CPPv4N5cuda |
|                                   | q6sum_opmLERK6sum_opI9HandlerTyE) |
|                                   | -   [cudaq::sum_op::operator+     |
|                                   |     (C++                          |
|                                   |     function)](api/               |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opplE6sum_opI1TERK15sc |
|                                   | alar_operatorRK10product_opI1TE), |
|                                   |     [\[1\]]                       |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opplE6sum_opI1TER |
|                                   | K15scalar_operatorRK6sum_opI1TE), |
|                                   |     [\[2\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opplE6sum_opI1TERK15sc |
|                                   | alar_operatorRR10product_opI1TE), |
|                                   |     [\[3\]]                       |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opplE6sum_opI1TER |
|                                   | K15scalar_operatorRR6sum_opI1TE), |
|                                   |     [\[4\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opplE6sum_opI1TERR15sc |
|                                   | alar_operatorRK10product_opI1TE), |
|                                   |     [\[5\]]                       |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opplE6sum_opI1TER |
|                                   | R15scalar_operatorRK6sum_opI1TE), |
|                                   |     [\[6\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opplE6sum_opI1TERR15sc |
|                                   | alar_operatorRR10product_opI1TE), |
|                                   |     [\[7\]]                       |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opplE6sum_opI1TER |
|                                   | R15scalar_operatorRR6sum_opI1TE), |
|                                   |     [\[8\]](api/languages/        |
|                                   | cpp_api.html#_CPPv4NKR5cudaq6sum_ |
|                                   | opplERK10product_opI9HandlerTyE), |
|                                   |     [\[9\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4NKR5cud |
|                                   | aq6sum_opplERK15scalar_operator), |
|                                   |     [\[10\]](api/langu            |
|                                   | ages/cpp_api.html#_CPPv4NKR5cudaq |
|                                   | 6sum_opplERK6sum_opI9HandlerTyE), |
|                                   |     [\[11\]](api/languages/       |
|                                   | cpp_api.html#_CPPv4NKR5cudaq6sum_ |
|                                   | opplERR10product_opI9HandlerTyE), |
|                                   |     [\[12\]](api/lan              |
|                                   | guages/cpp_api.html#_CPPv4NKR5cud |
|                                   | aq6sum_opplERR15scalar_operator), |
|                                   |     [\[13\]](api/langu            |
|                                   | ages/cpp_api.html#_CPPv4NKR5cudaq |
|                                   | 6sum_opplERR6sum_opI9HandlerTyE), |
|                                   |                                   |
|                                   |   [\[14\]](api/languages/cpp_api. |
|                                   | html#_CPPv4NKR5cudaq6sum_opplEv), |
|                                   |     [\[15\]](api/languages        |
|                                   | /cpp_api.html#_CPPv4NO5cudaq6sum_ |
|                                   | opplERK10product_opI9HandlerTyE), |
|                                   |     [\[16\]](api/la               |
|                                   | nguages/cpp_api.html#_CPPv4NO5cud |
|                                   | aq6sum_opplERK15scalar_operator), |
|                                   |     [\[17\]](api/lang             |
|                                   | uages/cpp_api.html#_CPPv4NO5cudaq |
|                                   | 6sum_opplERK6sum_opI9HandlerTyE), |
|                                   |     [\[18\]](api/languages        |
|                                   | /cpp_api.html#_CPPv4NO5cudaq6sum_ |
|                                   | opplERR10product_opI9HandlerTyE), |
|                                   |     [\[19\]](api/la               |
|                                   | nguages/cpp_api.html#_CPPv4NO5cud |
|                                   | aq6sum_opplERR15scalar_operator), |
|                                   |     [\[20\]](api/lang             |
|                                   | uages/cpp_api.html#_CPPv4NO5cudaq |
|                                   | 6sum_opplERR6sum_opI9HandlerTyE), |
|                                   |     [\[21\]](api/languages/cpp_ap |
|                                   | i.html#_CPPv4NO5cudaq6sum_opplEv) |
|                                   | -   [cudaq::sum_op::operator+=    |
|                                   |     (C++                          |
|                                   |     function)](api/language       |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | oppLERK10product_opI9HandlerTyE), |
|                                   |     [\[1\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4N5cud |
|                                   | aq6sum_oppLERK15scalar_operator), |
|                                   |     [\[2\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4N5cudaq |
|                                   | 6sum_oppLERK6sum_opI9HandlerTyE), |
|                                   |     [\[3\]](api/language          |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | oppLERR10product_opI9HandlerTyE), |
|                                   |     [\[4\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4N5cud |
|                                   | aq6sum_oppLERR15scalar_operator), |
|                                   |     [\[5\]](api/la                |
|                                   | nguages/cpp_api.html#_CPPv4N5cuda |
|                                   | q6sum_oppLERR6sum_opI9HandlerTyE) |
|                                   | -   [cudaq::sum_op::operator-     |
|                                   |     (C++                          |
|                                   |     function)](api/               |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opmiE6sum_opI1TERK15sc |
|                                   | alar_operatorRK10product_opI1TE), |
|                                   |     [\[1\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opmiE6sum_opI1TERK15sc |
|                                   | alar_operatorRR10product_opI1TE), |
|                                   |     [\[2\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opmiE6sum_opI1TERR15sc |
|                                   | alar_operatorRK10product_opI1TE), |
|                                   |     [\[3\]]                       |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4I0EN5cudaq6sum_opmiE6sum_opI1TER |
|                                   | R15scalar_operatorRK6sum_opI1TE), |
|                                   |     [\[4\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq6sum_opmiE6sum_opI1TERR15sc |
|                                   | alar_operatorRR10product_opI1TE), |
|                                   |     [\[5\]](api/languages/        |
|                                   | cpp_api.html#_CPPv4NKR5cudaq6sum_ |
|                                   | opmiERK10product_opI9HandlerTyE), |
|                                   |     [\[6\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4NKR5cud |
|                                   | aq6sum_opmiERK15scalar_operator), |
|                                   |     [\[7\]](api/langu             |
|                                   | ages/cpp_api.html#_CPPv4NKR5cudaq |
|                                   | 6sum_opmiERK6sum_opI9HandlerTyE), |
|                                   |     [\[8\]](api/languages/        |
|                                   | cpp_api.html#_CPPv4NKR5cudaq6sum_ |
|                                   | opmiERR10product_opI9HandlerTyE), |
|                                   |     [\[9\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4NKR5cud |
|                                   | aq6sum_opmiERR15scalar_operator), |
|                                   |     [\[10\]](api/langu            |
|                                   | ages/cpp_api.html#_CPPv4NKR5cudaq |
|                                   | 6sum_opmiERR6sum_opI9HandlerTyE), |
|                                   |                                   |
|                                   |   [\[11\]](api/languages/cpp_api. |
|                                   | html#_CPPv4NKR5cudaq6sum_opmiEv), |
|                                   |     [\[12\]](api/languages        |
|                                   | /cpp_api.html#_CPPv4NO5cudaq6sum_ |
|                                   | opmiERK10product_opI9HandlerTyE), |
|                                   |     [\[13\]](api/la               |
|                                   | nguages/cpp_api.html#_CPPv4NO5cud |
|                                   | aq6sum_opmiERK15scalar_operator), |
|                                   |     [\[14\]](api/lang             |
|                                   | uages/cpp_api.html#_CPPv4NO5cudaq |
|                                   | 6sum_opmiERK6sum_opI9HandlerTyE), |
|                                   |     [\[15\]](api/languages        |
|                                   | /cpp_api.html#_CPPv4NO5cudaq6sum_ |
|                                   | opmiERR10product_opI9HandlerTyE), |
|                                   |     [\[16\]](api/la               |
|                                   | nguages/cpp_api.html#_CPPv4NO5cud |
|                                   | aq6sum_opmiERR15scalar_operator), |
|                                   |     [\[17\]](api/lang             |
|                                   | uages/cpp_api.html#_CPPv4NO5cudaq |
|                                   | 6sum_opmiERR6sum_opI9HandlerTyE), |
|                                   |     [\[18\]](api/languages/cpp_ap |
|                                   | i.html#_CPPv4NO5cudaq6sum_opmiEv) |
|                                   | -   [cudaq::sum_op::operator-=    |
|                                   |     (C++                          |
|                                   |     function)](api/language       |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | opmIERK10product_opI9HandlerTyE), |
|                                   |     [\[1\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4N5cud |
|                                   | aq6sum_opmIERK15scalar_operator), |
|                                   |     [\[2\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4N5cudaq |
|                                   | 6sum_opmIERK6sum_opI9HandlerTyE), |
|                                   |     [\[3\]](api/language          |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | opmIERR10product_opI9HandlerTyE), |
|                                   |     [\[4\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4N5cud |
|                                   | aq6sum_opmIERR15scalar_operator), |
|                                   |     [\[5\]](api/la                |
|                                   | nguages/cpp_api.html#_CPPv4N5cuda |
|                                   | q6sum_opmIERR6sum_opI9HandlerTyE) |
|                                   | -   [cudaq::sum_op::operator/     |
|                                   |     (C++                          |
|                                   |     function)](api/lan            |
|                                   | guages/cpp_api.html#_CPPv4NKR5cud |
|                                   | aq6sum_opdvERK15scalar_operator), |
|                                   |     [\[1\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4NO5cu |
|                                   | daq6sum_opdvERK15scalar_operator) |
|                                   | -   [cudaq::sum_op::operator/=    |
|                                   |     (C++                          |
|                                   |     function)](api/               |
|                                   | languages/cpp_api.html#_CPPv4N5cu |
|                                   | daq6sum_opdVERK15scalar_operator) |
|                                   | -   [cudaq::sum_op::operator=     |
|                                   |     (C++                          |
|                                   |     functi                        |
|                                   | on)](api/languages/cpp_api.html#_ |
|                                   | CPPv4I00EN5cudaq6sum_opaSER6sum_o |
|                                   | pI9HandlerTyERK10product_opI1TE), |
|                                   |                                   |
|                                   |   [\[1\]](api/languages/cpp_api.h |
|                                   | tml#_CPPv4I00EN5cudaq6sum_opaSER6 |
|                                   | sum_opI9HandlerTyERK6sum_opI1TE), |
|                                   |     [\[2\]](api/language          |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | opaSERK10product_opI9HandlerTyE), |
|                                   |     [\[3\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4N5cudaq |
|                                   | 6sum_opaSERK6sum_opI9HandlerTyE), |
|                                   |     [\[4\]](api/language          |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | opaSERR10product_opI9HandlerTyE), |
|                                   |     [\[5\]](api/la                |
|                                   | nguages/cpp_api.html#_CPPv4N5cuda |
|                                   | q6sum_opaSERR6sum_opI9HandlerTyE) |
|                                   | -   [cudaq::sum_op::operator==    |
|                                   |     (C++                          |
|                                   |     function)](api/lan            |
|                                   | guages/cpp_api.html#_CPPv4NK5cuda |
|                                   | q6sum_opeqERK6sum_opI9HandlerTyE) |
|                                   | -   [cudaq::sum_op::operator\[\]  |
|                                   |     (C++                          |
|                                   |     function                      |
|                                   | )](api/languages/cpp_api.html#_CP |
|                                   | Pv4NK5cudaq6sum_opixENSt6size_tE) |
|                                   | -   [cudaq::sum_op::sum_op (C++   |
|                                   |     function)](api/lang           |
|                                   | uages/cpp_api.html#_CPPv4I00EN5cu |
|                                   | daq6sum_op6sum_opERK6sum_opI1TE), |
|                                   |     [\[1\]](api/languages/cpp     |
|                                   | _api.html#_CPPv4I00EN5cudaq6sum_o |
|                                   | p6sum_opERK6sum_opI1TERKN14matrix |
|                                   | _handler20commutation_behaviorE), |
|                                   |     [\[2\]](api/l                 |
|                                   | anguages/cpp_api.html#_CPPv4IDp0E |
|                                   | N5cudaq6sum_op6sum_opEDpRR4Args), |
|                                   |     [\[3\]](api/languages/cpp     |
|                                   | _api.html#_CPPv4N5cudaq6sum_op6su |
|                                   | m_opERK10product_opI9HandlerTyE), |
|                                   |     [\[4\]](api/language          |
|                                   | s/cpp_api.html#_CPPv4N5cudaq6sum_ |
|                                   | op6sum_opERK6sum_opI9HandlerTyE), |
|                                   |     [\[5\]](api/languag           |
|                                   | es/cpp_api.html#_CPPv4N5cudaq6sum |
|                                   | _op6sum_opERR6sum_opI9HandlerTyE) |
|                                   | -   [                             |
|                                   | cudaq::sum_op::to_diagonal_matrix |
|                                   |     (C++                          |
|                                   |     function)]                    |
|                                   | (api/languages/cpp_api.html#_CPPv |
|                                   | 4NK5cudaq6sum_op18to_diagonal_mat |
|                                   | rixENSt13unordered_mapINSt6size_t |
|                                   | ENSt7int64_tEEERKNSt13unordered_m |
|                                   | apINSt6stringENSt7complexIdEEEEb) |
|                                   | -   [cudaq::sum_op::to_matrix     |
|                                   |     (C++                          |
|                                   |                                   |
|                                   | function)](api/languages/cpp_api. |
|                                   | html#_CPPv4NK5cudaq6sum_op9to_mat |
|                                   | rixENSt13unordered_mapINSt6size_t |
|                                   | ENSt7int64_tEEERKNSt13unordered_m |
|                                   | apINSt6stringENSt7complexIdEEEEb) |
|                                   | -                                 |
|                                   |  [cudaq::sum_op::to_sparse_matrix |
|                                   |     (C++                          |
|                                   |     function                      |
|                                   | )](api/languages/cpp_api.html#_CP |
|                                   | Pv4NK5cudaq6sum_op16to_sparse_mat |
|                                   | rixENSt13unordered_mapINSt6size_t |
|                                   | ENSt7int64_tEEERKNSt13unordered_m |
|                                   | apINSt6stringENSt7complexIdEEEEb) |
|                                   | -   [cudaq::sum_op::to_string     |
|                                   |     (C++                          |
|                                   |     functi                        |
|                                   | on)](api/languages/cpp_api.html#_ |
|                                   | CPPv4NK5cudaq6sum_op9to_stringEv) |
|                                   | -   [cudaq::sum_op::trim (C++     |
|                                   |     function)](api/l              |
|                                   | anguages/cpp_api.html#_CPPv4N5cud |
|                                   | aq6sum_op4trimEdRKNSt13unordered_ |
|                                   | mapINSt6stringENSt7complexIdEEEE) |
|                                   | -   [cudaq::sum_op::\~sum_op (C++ |
|                                   |                                   |
|                                   |    function)](api/languages/cpp_a |
|                                   | pi.html#_CPPv4N5cudaq6sum_opD0Ev) |
|                                   | -   [cudaq::tensor (C++           |
|                                   |     type)](api/languages/cp       |
|                                   | p_api.html#_CPPv4N5cudaq6tensorE) |
|                                   | -   [cudaq::TensorStateData (C++  |
|                                   |                                   |
|                                   | type)](api/languages/cpp_api.html |
|                                   | #_CPPv4N5cudaq15TensorStateDataE) |
|                                   | -   [cudaq::to_bools (C++         |
|                                   |     function)](api/languages/cp   |
|                                   | p_api.html#_CPPv4N5cudaq8to_bools |
|                                   | ERKNSt6vectorI14measure_resultEE) |
|                                   | -   [cudaq::to_integer (C++       |
|                                   |     function)](ap                 |
|                                   | i/languages/cpp_api.html#_CPPv4N5 |
|                                   | cudaq10to_integerERKNSt6stringE), |
|                                   |     [\[1\]](api/languages/cpp_ap  |
|                                   | i.html#_CPPv4N5cudaq10to_integerE |
|                                   | RKNSt6vectorI14measure_resultEE), |
|                                   |     [\[2\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4N5cu |
|                                   | daq10to_integerERKNSt6vectorIbEE) |
|                                   | -   [cudaq::Trace (C++            |
|                                   |     class)](api/languages/c       |
|                                   | pp_api.html#_CPPv4N5cudaq5TraceE) |
|                                   | -   [cudaq::unset_noise (C++      |
|                                   |     f                             |
|                                   | unction)](api/languages/cpp_api.h |
|                                   | tml#_CPPv4N5cudaq11unset_noiseEv) |
|                                   | -   [cudaq::x_error (C++          |
|                                   |     class)](api/languages/cpp     |
|                                   | _api.html#_CPPv4N5cudaq7x_errorE) |
|                                   | -   [cudaq::y_error (C++          |
|                                   |     class)](api/languages/cpp     |
|                                   | _api.html#_CPPv4N5cudaq7y_errorE) |
|                                   | -                                 |
|                                   |   [cudaq::y_error::num_parameters |
|                                   |     (C++                          |
|                                   |     member)](                     |
|                                   | api/languages/cpp_api.html#_CPPv4 |
|                                   | N5cudaq7y_error14num_parametersE) |
|                                   | -   [cudaq::y_error::num_targets  |
|                                   |     (C++                          |
|                                   |     member                        |
|                                   | )](api/languages/cpp_api.html#_CP |
|                                   | Pv4N5cudaq7y_error11num_targetsE) |
|                                   | -   [cudaq::z_error (C++          |
|                                   |     class)](api/languages/cpp     |
|                                   | _api.html#_CPPv4N5cudaq7z_errorE) |
+-----------------------------------+-----------------------------------+

## D {#D}

+-----------------------------------+-----------------------------------+
| -   [define() (cudaq.operators    | -   [depth_for_arity              |
|     method)](api/languages/python |     (cudaq.Resources              |
| _api.html#cudaq.operators.define) |     attribut                      |
|     -   [(cuda                    | e)](api/languages/python_api.html |
| q.operators.MatrixOperatorElement | #cudaq.Resources.depth_for_arity) |
|         class                     | -   [description (cudaq.Target    |
|         method)](api/langu        |                                   |
| ages/python_api.html#cudaq.operat | property)](api/languages/python_a |
| ors.MatrixOperatorElement.define) | pi.html#cudaq.Target.description) |
|     -   [(in module               | -   [deserialize                  |
|         cudaq.operators.cus       |     (cudaq.SampleResult           |
| tom)](api/languages/python_api.ht |     attribu                       |
| ml#cudaq.operators.custom.define) | te)](api/languages/python_api.htm |
| -   [degrees                      | l#cudaq.SampleResult.deserialize) |
|     (cu                           | -   [detector() (in module        |
| daq.operators.boson.BosonOperator |     cudaq)](api/language          |
|     property)](api/lang           | s/python_api.html#cudaq.detector) |
| uages/python_api.html#cudaq.opera | -   [detectors() (in module       |
| tors.boson.BosonOperator.degrees) |     cudaq)](api/languages         |
|     -   [(cudaq.ope               | /python_api.html#cudaq.detectors) |
| rators.boson.BosonOperatorElement | -   [distribute_terms             |
|                                   |     (cu                           |
|        property)](api/languages/p | daq.operators.boson.BosonOperator |
| ython_api.html#cudaq.operators.bo |     attribute)](api/languages/pyt |
| son.BosonOperatorElement.degrees) | hon_api.html#cudaq.operators.boso |
|     -   [(cudaq.                  | n.BosonOperator.distribute_terms) |
| operators.boson.BosonOperatorTerm |     -   [(cudaq.                  |
|         property)](api/language   | operators.fermion.FermionOperator |
| s/python_api.html#cudaq.operators |                                   |
| .boson.BosonOperatorTerm.degrees) | attribute)](api/languages/python_ |
|     -   [(cudaq.                  | api.html#cudaq.operators.fermion. |
| operators.fermion.FermionOperator | FermionOperator.distribute_terms) |
|         property)](api/language   |     -                             |
| s/python_api.html#cudaq.operators |  [(cudaq.operators.MatrixOperator |
| .fermion.FermionOperator.degrees) |         attribute)](api/language  |
|     -   [(cudaq.operato           | s/python_api.html#cudaq.operators |
| rs.fermion.FermionOperatorElement | .MatrixOperator.distribute_terms) |
|                                   |     -   [(                        |
|    property)](api/languages/pytho | cudaq.operators.spin.SpinOperator |
| n_api.html#cudaq.operators.fermio |                                   |
| n.FermionOperatorElement.degrees) |       attribute)](api/languages/p |
|     -   [(cudaq.oper              | ython_api.html#cudaq.operators.sp |
| ators.fermion.FermionOperatorTerm | in.SpinOperator.distribute_terms) |
|                                   | -   [draw() (in module            |
|       property)](api/languages/py |     cudaq)](api/lang              |
| thon_api.html#cudaq.operators.fer | uages/python_api.html#cudaq.draw) |
| mion.FermionOperatorTerm.degrees) | -   [dump (cudaq.ComplexMatrix    |
|     -                             |     a                             |
|  [(cudaq.operators.MatrixOperator | ttribute)](api/languages/python_a |
|         property)](api            | pi.html#cudaq.ComplexMatrix.dump) |
| /languages/python_api.html#cudaq. |     -   [(cudaq.ObserveResult     |
| operators.MatrixOperator.degrees) |         a                         |
|     -   [(cuda                    | ttribute)](api/languages/python_a |
| q.operators.MatrixOperatorElement | pi.html#cudaq.ObserveResult.dump) |
|         property)](api/langua     |     -   [(cu                      |
| ges/python_api.html#cudaq.operato | daq.operators.boson.BosonOperator |
| rs.MatrixOperatorElement.degrees) |         attribute)](api/l         |
|     -   [(c                       | anguages/python_api.html#cudaq.op |
| udaq.operators.MatrixOperatorTerm | erators.boson.BosonOperator.dump) |
|         property)](api/lan        |     -   [(cudaq.                  |
| guages/python_api.html#cudaq.oper | operators.boson.BosonOperatorTerm |
| ators.MatrixOperatorTerm.degrees) |         attribute)](api/langu     |
|     -   [(                        | ages/python_api.html#cudaq.operat |
| cudaq.operators.spin.SpinOperator | ors.boson.BosonOperatorTerm.dump) |
|         property)](api/la         |     -   [(cudaq.                  |
| nguages/python_api.html#cudaq.ope | operators.fermion.FermionOperator |
| rators.spin.SpinOperator.degrees) |         attribute)](api/langu     |
|     -   [(cudaq.o                 | ages/python_api.html#cudaq.operat |
| perators.spin.SpinOperatorElement | ors.fermion.FermionOperator.dump) |
|         property)](api/languages  |     -   [(cudaq.oper              |
| /python_api.html#cudaq.operators. | ators.fermion.FermionOperatorTerm |
| spin.SpinOperatorElement.degrees) |         attribute)](api/languages |
|     -   [(cuda                    | /python_api.html#cudaq.operators. |
| q.operators.spin.SpinOperatorTerm | fermion.FermionOperatorTerm.dump) |
|         property)](api/langua     |     -                             |
| ges/python_api.html#cudaq.operato |  [(cudaq.operators.MatrixOperator |
| rs.spin.SpinOperatorTerm.degrees) |         attribute)](              |
| -   [dem (cudaq.DEMResult         | api/languages/python_api.html#cud |
|     property)](api/languages/pyt  | aq.operators.MatrixOperator.dump) |
| hon_api.html#cudaq.DEMResult.dem) |     -   [(c                       |
| -   [dem_from_kernel() (in module | udaq.operators.MatrixOperatorTerm |
|     cudaq)](api/languages/pytho   |         attribute)](api/          |
| n_api.html#cudaq.dem_from_kernel) | languages/python_api.html#cudaq.o |
| -   [DEMResult (class in          | perators.MatrixOperatorTerm.dump) |
|     cudaq)](api/languages         |     -   [(                        |
| /python_api.html#cudaq.DEMResult) | cudaq.operators.spin.SpinOperator |
| -   [Depolarization1 (class in    |         attribute)](api           |
|     cudaq)](api/languages/pytho   | /languages/python_api.html#cudaq. |
| n_api.html#cudaq.Depolarization1) | operators.spin.SpinOperator.dump) |
| -   [Depolarization2 (class in    |     -   [(cuda                    |
|     cudaq)](api/languages/pytho   | q.operators.spin.SpinOperatorTerm |
| n_api.html#cudaq.Depolarization2) |         attribute)](api/lan       |
| -   [DepolarizationChannel (class | guages/python_api.html#cudaq.oper |
|     in                            | ators.spin.SpinOperatorTerm.dump) |
|                                   |     -   [(cudaq.Resources         |
| cudaq)](api/languages/python_api. |                                   |
| html#cudaq.DepolarizationChannel) |    attribute)](api/languages/pyth |
| -   [depth (cudaq.Resources       | on_api.html#cudaq.Resources.dump) |
|                                   |     -   [(cudaq.SampleResult      |
|    property)](api/languages/pytho |                                   |
| n_api.html#cudaq.Resources.depth) | attribute)](api/languages/python_ |
|                                   | api.html#cudaq.SampleResult.dump) |
|                                   |     -   [(cudaq.State             |
|                                   |                                   |
|                                   |        attribute)](api/languages/ |
|                                   | python_api.html#cudaq.State.dump) |
+-----------------------------------+-----------------------------------+

## E {#E}

+-----------------------------------+-----------------------------------+
| -   [ElementaryOperator (in       | -   [evolve() (in module          |
|     module                        |     cudaq)](api/langua            |
|     cudaq.operators)]             | ges/python_api.html#cudaq.evolve) |
| (api/languages/python_api.html#cu | -   [evolve_async() (in module    |
| daq.operators.ElementaryOperator) |     cudaq)](api/languages/py      |
| -   [empty                        | thon_api.html#cudaq.evolve_async) |
|     (cu                           | -   [EvolveResult (class in       |
| daq.operators.boson.BosonOperator |     cudaq)](api/languages/py      |
|     attribute)](api/la            | thon_api.html#cudaq.EvolveResult) |
| nguages/python_api.html#cudaq.ope | -   [ExhaustiveSamplingStrategy   |
| rators.boson.BosonOperator.empty) |     (class in                     |
|     -   [(cudaq.                  |     cudaq.ptsbe)](api             |
| operators.fermion.FermionOperator | /languages/python_api.html#cudaq. |
|         attribute)](api/langua    | ptsbe.ExhaustiveSamplingStrategy) |
| ges/python_api.html#cudaq.operato | -   [expectation                  |
| rs.fermion.FermionOperator.empty) |     (cudaq.ObserveResult          |
|     -                             |     attribut                      |
|  [(cudaq.operators.MatrixOperator | e)](api/languages/python_api.html |
|         attribute)](a             | #cudaq.ObserveResult.expectation) |
| pi/languages/python_api.html#cuda |     -   [(cudaq.SampleResult      |
| q.operators.MatrixOperator.empty) |         attribu                   |
|     -   [(                        | te)](api/languages/python_api.htm |
| cudaq.operators.spin.SpinOperator | l#cudaq.SampleResult.expectation) |
|         attribute)](api/          | -   [expectation_values           |
| languages/python_api.html#cudaq.o |     (cudaq.EvolveResult           |
| perators.spin.SpinOperator.empty) |     attribute)](ap                |
| -   [enable_return_to_log()       | i/languages/python_api.html#cudaq |
|     (cudaq.PyKernelDecorator      | .EvolveResult.expectation_values) |
|     method)](api/langu            | -   [expectation_z                |
| ages/python_api.html#cudaq.PyKern |     (cudaq.SampleResult           |
| elDecorator.enable_return_to_log) |     attribute                     |
| -   [epsilon                      | )](api/languages/python_api.html# |
|     (cudaq.optimizers.Adam        | cudaq.SampleResult.expectation_z) |
|     prope                         | -   [expected_dimensions          |
| rty)](api/languages/python_api.ht |     (cuda                         |
| ml#cudaq.optimizers.Adam.epsilon) | q.operators.MatrixOperatorElement |
| -   [estimate() (in module        |                                   |
|     cudaq)](api/language          | property)](api/languages/python_a |
| s/python_api.html#cudaq.estimate) | pi.html#cudaq.operators.MatrixOpe |
| -   [estimate_resources() (in     | ratorElement.expected_dimensions) |
|     module                        |                                   |
|                                   |                                   |
|    cudaq)](api/languages/python_a |                                   |
| pi.html#cudaq.estimate_resources) |                                   |
| -   [EstimateResult (class in     |                                   |
|     cudaq)](api/languages/pyth    |                                   |
| on_api.html#cudaq.EstimateResult) |                                   |
| -   [evaluate                     |                                   |
|                                   |                                   |
|   (cudaq.operators.ScalarOperator |                                   |
|     attribute)](api/              |                                   |
| languages/python_api.html#cudaq.o |                                   |
| perators.ScalarOperator.evaluate) |                                   |
| -   [evaluate_coefficient         |                                   |
|     (cudaq.                       |                                   |
| operators.boson.BosonOperatorTerm |                                   |
|     attr                          |                                   |
| ibute)](api/languages/python_api. |                                   |
| html#cudaq.operators.boson.BosonO |                                   |
| peratorTerm.evaluate_coefficient) |                                   |
|     -   [(cudaq.oper              |                                   |
| ators.fermion.FermionOperatorTerm |                                   |
|         attribut                  |                                   |
| e)](api/languages/python_api.html |                                   |
| #cudaq.operators.fermion.FermionO |                                   |
| peratorTerm.evaluate_coefficient) |                                   |
|     -   [(c                       |                                   |
| udaq.operators.MatrixOperatorTerm |                                   |
|                                   |                                   |
|  attribute)](api/languages/python |                                   |
| _api.html#cudaq.operators.MatrixO |                                   |
| peratorTerm.evaluate_coefficient) |                                   |
|     -   [(cuda                    |                                   |
| q.operators.spin.SpinOperatorTerm |                                   |
|         at                        |                                   |
| tribute)](api/languages/python_ap |                                   |
| i.html#cudaq.operators.spin.SpinO |                                   |
| peratorTerm.evaluate_coefficient) |                                   |
+-----------------------------------+-----------------------------------+

## F {#F}

+-----------------------------------+-----------------------------------+
| -   [f_tol (cudaq.optimizers.Adam | -   [finalize() (in module        |
|     pro                           |     cudaq.mpi)](api/languages/py  |
| perty)](api/languages/python_api. | thon_api.html#cudaq.mpi.finalize) |
| html#cudaq.optimizers.Adam.f_tol) | -   [ForwardDifference (class in  |
|     -   [(cudaq.optimizers.SGD    |     cudaq.gradients)              |
|         pr                        | ](api/languages/python_api.html#c |
| operty)](api/languages/python_api | udaq.gradients.ForwardDifference) |
| .html#cudaq.optimizers.SGD.f_tol) | -   [from_data (cudaq.State       |
| -   [FermionOperator (class in    |                                   |
|                                   |   attribute)](api/languages/pytho |
|    cudaq.operators.fermion)](api/ | n_api.html#cudaq.State.from_data) |
| languages/python_api.html#cudaq.o | -   [from_json                    |
| perators.fermion.FermionOperator) |     (                             |
| -   [FermionOperatorElement       | cudaq.operators.spin.SpinOperator |
|     (class in                     |     attribute)](api/lang          |
|     cuda                          | uages/python_api.html#cudaq.opera |
| q.operators.fermion)](api/languag | tors.spin.SpinOperator.from_json) |
| es/python_api.html#cudaq.operator |     -   [(cuda                    |
| s.fermion.FermionOperatorElement) | q.operators.spin.SpinOperatorTerm |
| -   [FermionOperatorTerm (class   |         attribute)](api/language  |
|     in                            | s/python_api.html#cudaq.operators |
|     c                             | .spin.SpinOperatorTerm.from_json) |
| udaq.operators.fermion)](api/lang | -   [from_matrices                |
| uages/python_api.html#cudaq.opera |     (cudaq.DEMResult              |
| tors.fermion.FermionOperatorTerm) |     attrib                        |
| -   [final_expectation_values     | ute)](api/languages/python_api.ht |
|     (cudaq.EvolveResult           | ml#cudaq.DEMResult.from_matrices) |
|     attribute)](api/lang          | -   [from_word                    |
| uages/python_api.html#cudaq.Evolv |     (                             |
| eResult.final_expectation_values) | cudaq.operators.spin.SpinOperator |
| -   [final_state                  |     attribute)](api/lang          |
|     (cudaq.EvolveResult           | uages/python_api.html#cudaq.opera |
|     attribu                       | tors.spin.SpinOperator.from_word) |
| te)](api/languages/python_api.htm |                                   |
| l#cudaq.EvolveResult.final_state) |                                   |
+-----------------------------------+-----------------------------------+

## G {#G}

+-----------------------------------+-----------------------------------+
| -   [gamma (cudaq.optimizers.SPSA | -   [get_sequential_data          |
|     pro                           |     (cudaq.SampleResult           |
| perty)](api/languages/python_api. |     attribute)](api               |
| html#cudaq.optimizers.SPSA.gamma) | /languages/python_api.html#cudaq. |
| -   [gate_count_by_arity          | SampleResult.get_sequential_data) |
|     (cudaq.Resources              | -   [get_spin                     |
|     property)](                   |     (cudaq.ObserveResult          |
| api/languages/python_api.html#cud |     attri                         |
| aq.Resources.gate_count_by_arity) | bute)](api/languages/python_api.h |
| -   [gate_count_for_arity         | tml#cudaq.ObserveResult.get_spin) |
|     (cudaq.Resources              | -   [get_state() (in module       |
|     attribute)](a                 |     cudaq)](api/languages         |
| pi/languages/python_api.html#cuda | /python_api.html#cudaq.get_state) |
| q.Resources.gate_count_for_arity) | -   [get_state_async() (in module |
| -   [get (cudaq.AsyncEvolveResult |     cudaq)](api/languages/pytho   |
|     attr                          | n_api.html#cudaq.get_state_async) |
| ibute)](api/languages/python_api. | -   [get_state_refval             |
| html#cudaq.AsyncEvolveResult.get) |     (cudaq.State                  |
|                                   |     attri                         |
|    -   [(cudaq.AsyncObserveResult | bute)](api/languages/python_api.h |
|         attri                     | tml#cudaq.State.get_state_refval) |
| bute)](api/languages/python_api.h | -   [get_target() (in module      |
| tml#cudaq.AsyncObserveResult.get) |     cudaq)](api/languages/        |
|     -   [(cudaq.AsyncStateResult  | python_api.html#cudaq.get_target) |
|         att                       | -   [get_targets() (in module     |
| ribute)](api/languages/python_api |     cudaq)](api/languages/p       |
| .html#cudaq.AsyncStateResult.get) | ython_api.html#cudaq.get_targets) |
| -   [get_binary_symplectic_form   | -   [get_total_shots              |
|     (cuda                         |     (cudaq.SampleResult           |
| q.operators.spin.SpinOperatorTerm |     attribute)]                   |
|     attribut                      | (api/languages/python_api.html#cu |
| e)](api/languages/python_api.html | daq.SampleResult.get_total_shots) |
| #cudaq.operators.spin.SpinOperato | -   [get_trajectory               |
| rTerm.get_binary_symplectic_form) |                                   |
| -   [get_channels                 |   (cudaq.ptsbe.PTSBEExecutionData |
|     (cudaq.NoiseModel             |     attribute)](api/langua        |
|     attrib                        | ges/python_api.html#cudaq.ptsbe.P |
| ute)](api/languages/python_api.ht | TSBEExecutionData.get_trajectory) |
| ml#cudaq.NoiseModel.get_channels) | -   [getTensor (cudaq.State       |
| -   [get_marginal_counts          |                                   |
|     (cudaq.SampleResult           |   attribute)](api/languages/pytho |
|     attribute)](api               | n_api.html#cudaq.State.getTensor) |
| /languages/python_api.html#cudaq. | -   [getTensors (cudaq.State      |
| SampleResult.get_marginal_counts) |                                   |
| -   [get_ops (cudaq.KrausChannel  |  attribute)](api/languages/python |
|     att                           | _api.html#cudaq.State.getTensors) |
| ribute)](api/languages/python_api | -   [gradient (class in           |
| .html#cudaq.KrausChannel.get_ops) |     cudaq.g                       |
| -   [get_pauli_word               | radients)](api/languages/python_a |
|     (cuda                         | pi.html#cudaq.gradients.gradient) |
| q.operators.spin.SpinOperatorTerm | -   [GradientDescent (class in    |
|     attribute)](api/languages/pyt |     cudaq.optimizers              |
| hon_api.html#cudaq.operators.spin | )](api/languages/python_api.html# |
| .SpinOperatorTerm.get_pauli_word) | cudaq.optimizers.GradientDescent) |
| -   [get_precision (cudaq.Target  | -   [gridsynth() (in module       |
|     att                           |                                   |
| ribute)](api/languages/python_api | cudaq.synth)](api/languages/pytho |
| .html#cudaq.Target.get_precision) | n_api.html#cudaq.synth.gridsynth) |
| -   [get_register_counts          |                                   |
|     (cudaq.SampleResult           |                                   |
|     attribute)](api               |                                   |
| /languages/python_api.html#cudaq. |                                   |
| SampleResult.get_register_counts) |                                   |
+-----------------------------------+-----------------------------------+

## H {#H}

+-----------------------------------+-----------------------------------+
| -   [has_execution_data           | -   [has_target() (in module      |
|                                   |     cudaq)](api/languages/        |
|    (cudaq.ptsbe.PTSBESampleResult | python_api.html#cudaq.has_target) |
|     attribute)](api/languages     | -   [HIGH_WEIGHT_BIAS             |
| /python_api.html#cudaq.ptsbe.PTSB |                                   |
| ESampleResult.has_execution_data) |   (cudaq.ptsbe.ShotAllocationType |
|                                   |     attribute)](api/language      |
|                                   | s/python_api.html#cudaq.ptsbe.Sho |
|                                   | tAllocationType.HIGH_WEIGHT_BIAS) |
+-----------------------------------+-----------------------------------+

## I {#I}

+-----------------------------------+-----------------------------------+
| -   [I (cudaq.spin.Pauli          | -   [instantiate()                |
|     attribute)](api/languages/py  |     (cudaq.operators              |
| thon_api.html#cudaq.spin.Pauli.I) |     m                             |
| -   [id                           | ethod)](api/languages/python_api. |
|     (cuda                         | html#cudaq.operators.instantiate) |
| q.operators.MatrixOperatorElement |     -   [(in module               |
|     property)](api/l              |         cudaq.operators.custom)]  |
| anguages/python_api.html#cudaq.op | (api/languages/python_api.html#cu |
| erators.MatrixOperatorElement.id) | daq.operators.custom.instantiate) |
| -   [identity                     | -   [instructions                 |
|     (cu                           |                                   |
| daq.operators.boson.BosonOperator |   (cudaq.ptsbe.PTSBEExecutionData |
|     attribute)](api/langu         |     property)](api/lang           |
| ages/python_api.html#cudaq.operat | uages/python_api.html#cudaq.ptsbe |
| ors.boson.BosonOperator.identity) | .PTSBEExecutionData.instructions) |
|     -   [(cudaq.                  | -   [intermediate_states          |
| operators.fermion.FermionOperator |     (cudaq.EvolveResult           |
|         attribute)](api/languages |     attribute)](api               |
| /python_api.html#cudaq.operators. | /languages/python_api.html#cudaq. |
| fermion.FermionOperator.identity) | EvolveResult.intermediate_states) |
|     -                             | -   [IntermediateResultSave       |
|  [(cudaq.operators.MatrixOperator |     (class in                     |
|         attribute)](api/          |     c                             |
| languages/python_api.html#cudaq.o | udaq)](api/languages/python_api.h |
| perators.MatrixOperator.identity) | tml#cudaq.IntermediateResultSave) |
|     -   [(                        | -   [is_compiled()                |
| cudaq.operators.spin.SpinOperator |     (cudaq.PyKernelDecorator      |
|         attribute)](api/lan       |     method)](                     |
| guages/python_api.html#cudaq.oper | api/languages/python_api.html#cud |
| ators.spin.SpinOperator.identity) | aq.PyKernelDecorator.is_compiled) |
| -   [initial_parameters           | -   [is_constant                  |
|     (cudaq.optimizers.Adam        |                                   |
|     property)](api/l              |   (cudaq.operators.ScalarOperator |
| anguages/python_api.html#cudaq.op |     attribute)](api/lan           |
| timizers.Adam.initial_parameters) | guages/python_api.html#cudaq.oper |
|     -   [(cudaq.optimizers.COBYLA | ators.ScalarOperator.is_constant) |
|         property)](api/lan        | -   [is_emulated (cudaq.Target    |
| guages/python_api.html#cudaq.opti |     a                             |
| mizers.COBYLA.initial_parameters) | ttribute)](api/languages/python_a |
|     -   [                         | pi.html#cudaq.Target.is_emulated) |
| (cudaq.optimizers.GradientDescent | -   [is_error                     |
|                                   |     (cudaq.ptsbe.KrausSelection   |
|       property)](api/languages/py |     property)](                   |
| thon_api.html#cudaq.optimizers.Gr | api/languages/python_api.html#cud |
| adientDescent.initial_parameters) | aq.ptsbe.KrausSelection.is_error) |
|     -   [(cudaq.optimizers.LBFGS  | -   [is_identity                  |
|         property)](api/la         |     (cudaq.                       |
| nguages/python_api.html#cudaq.opt | operators.boson.BosonOperatorTerm |
| imizers.LBFGS.initial_parameters) |     attribute)](api/languages/py  |
|                                   | thon_api.html#cudaq.operators.bos |
| -   [(cudaq.optimizers.NelderMead | on.BosonOperatorTerm.is_identity) |
|         property)](api/languag    |     -   [(cudaq.oper              |
| es/python_api.html#cudaq.optimize | ators.fermion.FermionOperatorTerm |
| rs.NelderMead.initial_parameters) |                                   |
|     -   [(cudaq.optimizers.SGD    |  attribute)](api/languages/python |
|         property)](api/           | _api.html#cudaq.operators.fermion |
| languages/python_api.html#cudaq.o | .FermionOperatorTerm.is_identity) |
| ptimizers.SGD.initial_parameters) |     -   [(c                       |
|     -   [(cudaq.optimizers.SPSA   | udaq.operators.MatrixOperatorTerm |
|         property)](api/l          |         attribute)](api/languag   |
| anguages/python_api.html#cudaq.op | es/python_api.html#cudaq.operator |
| timizers.SPSA.initial_parameters) | s.MatrixOperatorTerm.is_identity) |
| -   [initialize() (in module      |     -   [(cuda                    |
|                                   | q.operators.spin.SpinOperatorTerm |
|    cudaq.mpi)](api/languages/pyth |                                   |
| on_api.html#cudaq.mpi.initialize) |        attribute)](api/languages/ |
| -   [initialize_cudaq() (in       | python_api.html#cudaq.operators.s |
|     module                        | pin.SpinOperatorTerm.is_identity) |
|     cudaq)](api/languages/python  | -   [is_initialized() (in module  |
| _api.html#cudaq.initialize_cudaq) |     c                             |
| -   [InitialState (in module      | udaq.mpi)](api/languages/python_a |
|     cudaq.dynamics.helpers)](     | pi.html#cudaq.mpi.is_initialized) |
| api/languages/python_api.html#cud | -   [is_on_gpu (cudaq.State       |
| aq.dynamics.helpers.InitialState) |                                   |
| -   [InitialStateType (class in   |   attribute)](api/languages/pytho |
|     cudaq)](api/languages/python  | n_api.html#cudaq.State.is_on_gpu) |
| _api.html#cudaq.InitialStateType) | -   [is_remote (cudaq.Target      |
|                                   |                                   |
|                                   |  attribute)](api/languages/python |
|                                   | _api.html#cudaq.Target.is_remote) |
|                                   | -   [items (cudaq.SampleResult    |
|                                   |     a                             |
|                                   | ttribute)](api/languages/python_a |
|                                   | pi.html#cudaq.SampleResult.items) |
+-----------------------------------+-----------------------------------+

## K {#K}

+-----------------------------------+-----------------------------------+
| -   [Kernel (in module            | -   [KrausChannel (class in       |
|     cudaq)](api/langua            |     cudaq)](api/languages/py      |
| ges/python_api.html#cudaq.Kernel) | thon_api.html#cudaq.KrausChannel) |
| -   [kernel() (in module          | -   [KrausOperator (class in      |
|     cudaq)](api/langua            |     cudaq)](api/languages/pyt     |
| ges/python_api.html#cudaq.kernel) | hon_api.html#cudaq.KrausOperator) |
| -   [kraus_operator_index         | -   [KrausSelection (class in     |
|     (cudaq.ptsbe.KrausSelection   |     cudaq                         |
|     property)](api/language       | .ptsbe)](api/languages/python_api |
| s/python_api.html#cudaq.ptsbe.Kra | .html#cudaq.ptsbe.KrausSelection) |
| usSelection.kraus_operator_index) | -   [KrausTrajectory (class in    |
| -   [kraus_selections             |     cudaq.                        |
|     (cudaq.ptsbe.KrausTrajectory  | ptsbe)](api/languages/python_api. |
|     property)](api/langu          | html#cudaq.ptsbe.KrausTrajectory) |
| ages/python_api.html#cudaq.ptsbe. |                                   |
| KrausTrajectory.kraus_selections) |                                   |
+-----------------------------------+-----------------------------------+

## L {#L}

+-----------------------------------+-----------------------------------+
| -   [launch_args_required()       | -   [lower_bounds                 |
|     (cudaq.PyKernelDecorator      |     (cudaq.optimizers.Adam        |
|     method)](api/langu            |     property)]                    |
| ages/python_api.html#cudaq.PyKern | (api/languages/python_api.html#cu |
| elDecorator.launch_args_required) | daq.optimizers.Adam.lower_bounds) |
| -   [LBFGS (class in              |     -   [(cudaq.optimizers.COBYLA |
|     cudaq.                        |         property)](a              |
| optimizers)](api/languages/python | pi/languages/python_api.html#cuda |
| _api.html#cudaq.optimizers.LBFGS) | q.optimizers.COBYLA.lower_bounds) |
| -   [left_multiply                |     -   [                         |
|     (cudaq.SuperOperator          | (cudaq.optimizers.GradientDescent |
|     attribute)                    |         property)](api/langua     |
| ](api/languages/python_api.html#c | ges/python_api.html#cudaq.optimiz |
| udaq.SuperOperator.left_multiply) | ers.GradientDescent.lower_bounds) |
| -   [left_right_multiply          |     -   [(cudaq.optimizers.LBFGS  |
|     (cudaq.SuperOperator          |         property)](               |
|     attribute)](api/              | api/languages/python_api.html#cud |
| languages/python_api.html#cudaq.S | aq.optimizers.LBFGS.lower_bounds) |
| uperOperator.left_right_multiply) |                                   |
| -   [logical_observable() (in     | -   [(cudaq.optimizers.NelderMead |
|     module                        |         property)](api/l          |
|                                   | anguages/python_api.html#cudaq.op |
|    cudaq)](api/languages/python_a | timizers.NelderMead.lower_bounds) |
| pi.html#cudaq.logical_observable) |     -   [(cudaq.optimizers.SGD    |
| -   [LOW_WEIGHT_BIAS              |         property)                 |
|                                   | ](api/languages/python_api.html#c |
|   (cudaq.ptsbe.ShotAllocationType | udaq.optimizers.SGD.lower_bounds) |
|     attribute)](api/languag       |     -   [(cudaq.optimizers.SPSA   |
| es/python_api.html#cudaq.ptsbe.Sh |         property)]                |
| otAllocationType.LOW_WEIGHT_BIAS) | (api/languages/python_api.html#cu |
|                                   | daq.optimizers.SPSA.lower_bounds) |
+-----------------------------------+-----------------------------------+

## M {#M}

+-----------------------------------+-----------------------------------+
| -   [m2d (cudaq.DEMResult         | -   [mdiag_sparse_matrix (C++     |
|     property)](api/languages/pyt  |     type)](api/languages/cpp_api. |
| hon_api.html#cudaq.DEMResult.m2d) | html#_CPPv419mdiag_sparse_matrix) |
| -   [m2d_matrix (cudaq.DEMResult  | -   [measure_handle (class in     |
|     pr                            |     cudaq)](api/languages/pyth    |
| operty)](api/languages/python_api | on_api.html#cudaq.measure_handle) |
| .html#cudaq.DEMResult.m2d_matrix) | -   [measurement_counts           |
| -   [m2o (cudaq.DEMResult         |     (cudaq.ptsbe.KrausTrajectory  |
|     property)](api/languages/pyt  |     property)](api/languag        |
| hon_api.html#cudaq.DEMResult.m2o) | es/python_api.html#cudaq.ptsbe.Kr |
| -   [m2o_matrix (cudaq.DEMResult  | ausTrajectory.measurement_counts) |
|     pr                            | -   [merge_kernel()               |
| operty)](api/languages/python_api |     (cudaq.PyKernelDecorator      |
| .html#cudaq.DEMResult.m2o_matrix) |     method)](a                    |
| -   [make_kernel() (in module     | pi/languages/python_api.html#cuda |
|     cudaq)](api/languages/p       | q.PyKernelDecorator.merge_kernel) |
| ython_api.html#cudaq.make_kernel) | -   [merge_quake_source()         |
| -   [matrices_computed            |     (cudaq.PyKernelDecorator      |
|     (cudaq.DEMResult              |     method)](api/lan              |
|     property)                     | guages/python_api.html#cudaq.PyKe |
| ](api/languages/python_api.html#c | rnelDecorator.merge_quake_source) |
| udaq.DEMResult.matrices_computed) | -   [min_degree                   |
| -   [MatrixOperator (class in     |     (cu                           |
|     cudaq.operato                 | daq.operators.boson.BosonOperator |
| rs)](api/languages/python_api.htm |     property)](api/languag        |
| l#cudaq.operators.MatrixOperator) | es/python_api.html#cudaq.operator |
| -   [MatrixOperatorElement (class | s.boson.BosonOperator.min_degree) |
|     in                            |     -   [(cudaq.                  |
|     cudaq.operators)](ap          | operators.boson.BosonOperatorTerm |
| i/languages/python_api.html#cudaq |                                   |
| .operators.MatrixOperatorElement) |        property)](api/languages/p |
| -   [MatrixOperatorTerm (class in | ython_api.html#cudaq.operators.bo |
|     cudaq.operators)]             | son.BosonOperatorTerm.min_degree) |
| (api/languages/python_api.html#cu |     -   [(cudaq.                  |
| daq.operators.MatrixOperatorTerm) | operators.fermion.FermionOperator |
| -   [max_degree                   |                                   |
|     (cu                           |        property)](api/languages/p |
| daq.operators.boson.BosonOperator | ython_api.html#cudaq.operators.fe |
|     property)](api/languag        | rmion.FermionOperator.min_degree) |
| es/python_api.html#cudaq.operator |     -   [(cudaq.oper              |
| s.boson.BosonOperator.max_degree) | ators.fermion.FermionOperatorTerm |
|     -   [(cudaq.                  |                                   |
| operators.boson.BosonOperatorTerm |    property)](api/languages/pytho |
|                                   | n_api.html#cudaq.operators.fermio |
|        property)](api/languages/p | n.FermionOperatorTerm.min_degree) |
| ython_api.html#cudaq.operators.bo |     -                             |
| son.BosonOperatorTerm.max_degree) |  [(cudaq.operators.MatrixOperator |
|     -   [(cudaq.                  |         property)](api/la         |
| operators.fermion.FermionOperator | nguages/python_api.html#cudaq.ope |
|                                   | rators.MatrixOperator.min_degree) |
|        property)](api/languages/p |     -   [(c                       |
| ython_api.html#cudaq.operators.fe | udaq.operators.MatrixOperatorTerm |
| rmion.FermionOperator.max_degree) |         property)](api/langua     |
|     -   [(cudaq.oper              | ges/python_api.html#cudaq.operato |
| ators.fermion.FermionOperatorTerm | rs.MatrixOperatorTerm.min_degree) |
|                                   |     -   [(                        |
|    property)](api/languages/pytho | cudaq.operators.spin.SpinOperator |
| n_api.html#cudaq.operators.fermio |         property)](api/langu      |
| n.FermionOperatorTerm.max_degree) | ages/python_api.html#cudaq.operat |
|     -                             | ors.spin.SpinOperator.min_degree) |
|  [(cudaq.operators.MatrixOperator |     -   [(cuda                    |
|         property)](api/la         | q.operators.spin.SpinOperatorTerm |
| nguages/python_api.html#cudaq.ope |         property)](api/languages  |
| rators.MatrixOperator.max_degree) | /python_api.html#cudaq.operators. |
|     -   [(c                       | spin.SpinOperatorTerm.min_degree) |
| udaq.operators.MatrixOperatorTerm | -   [minimal_eigenvalue           |
|         property)](api/langua     |     (cudaq.ComplexMatrix          |
| ges/python_api.html#cudaq.operato |     attribute)](api               |
| rs.MatrixOperatorTerm.max_degree) | /languages/python_api.html#cudaq. |
|     -   [(                        | ComplexMatrix.minimal_eigenvalue) |
| cudaq.operators.spin.SpinOperator | -   module                        |
|         property)](api/langu      |     -   [cudaq](api/langua        |
| ages/python_api.html#cudaq.operat | ges/python_api.html#module-cudaq) |
| ors.spin.SpinOperator.max_degree) |     -                             |
|     -   [(cuda                    |    [cudaq.boson](api/languages/py |
| q.operators.spin.SpinOperatorTerm | thon_api.html#module-cudaq.boson) |
|         property)](api/languages  |     -   [                         |
| /python_api.html#cudaq.operators. | cudaq.fermion](api/languages/pyth |
| spin.SpinOperatorTerm.max_degree) | on_api.html#module-cudaq.fermion) |
| -   [max_iterations               |     -   [cudaq.operators.cu       |
|     (cudaq.optimizers.Adam        | stom](api/languages/python_api.ht |
|     property)](a                  | ml#module-cudaq.operators.custom) |
| pi/languages/python_api.html#cuda |                                   |
| q.optimizers.Adam.max_iterations) |  -   [cudaq.spin](api/languages/p |
|     -   [(cudaq.optimizers.COBYLA | ython_api.html#module-cudaq.spin) |
|         property)](api            | -   [most_probable                |
| /languages/python_api.html#cudaq. |     (cudaq.SampleResult           |
| optimizers.COBYLA.max_iterations) |     attribute                     |
|     -   [                         | )](api/languages/python_api.html# |
| (cudaq.optimizers.GradientDescent | cudaq.SampleResult.most_probable) |
|         property)](api/language   | -   [multi_qubit_depth            |
| s/python_api.html#cudaq.optimizer |     (cudaq.Resources              |
| s.GradientDescent.max_iterations) |     property)                     |
|     -   [(cudaq.optimizers.LBFGS  | ](api/languages/python_api.html#c |
|         property)](ap             | udaq.Resources.multi_qubit_depth) |
| i/languages/python_api.html#cudaq | -   [multi_qubit_gate_count       |
| .optimizers.LBFGS.max_iterations) |     (cudaq.Resources              |
|                                   |     property)](api                |
| -   [(cudaq.optimizers.NelderMead | /languages/python_api.html#cudaq. |
|         property)](api/lan        | Resources.multi_qubit_gate_count) |
| guages/python_api.html#cudaq.opti | -   [multiplicity                 |
| mizers.NelderMead.max_iterations) |     (cudaq.ptsbe.KrausTrajectory  |
|     -   [(cudaq.optimizers.SGD    |     property)](api/l              |
|         property)](               | anguages/python_api.html#cudaq.pt |
| api/languages/python_api.html#cud | sbe.KrausTrajectory.multiplicity) |
| aq.optimizers.SGD.max_iterations) |                                   |
|     -   [(cudaq.optimizers.SPSA   |                                   |
|         property)](a              |                                   |
| pi/languages/python_api.html#cuda |                                   |
| q.optimizers.SPSA.max_iterations) |                                   |
+-----------------------------------+-----------------------------------+

## N {#N}

+-----------------------------------+-----------------------------------+
| -   [name                         | -   [num_measurements             |
|                                   |     (cudaq.DEMResult              |
|  (cudaq.ptsbe.PTSSamplingStrategy |     property                      |
|     attribute)](a                 | )](api/languages/python_api.html# |
| pi/languages/python_api.html#cuda | cudaq.DEMResult.num_measurements) |
| q.ptsbe.PTSSamplingStrategy.name) | -   [num_observables              |
|     -                             |     (cudaq.DEMResult              |
|    [(cudaq.ptsbe.TraceInstruction |     propert                       |
|         property)                 | y)](api/languages/python_api.html |
| ](api/languages/python_api.html#c | #cudaq.DEMResult.num_observables) |
| udaq.ptsbe.TraceInstruction.name) | -   [num_qpus (cudaq.Target       |
|     -   [(cudaq.PyKernel          |                                   |
|                                   |   attribute)](api/languages/pytho |
|     attribute)](api/languages/pyt | n_api.html#cudaq.Target.num_qpus) |
| hon_api.html#cudaq.PyKernel.name) | -   [num_qubits (cudaq.Resources  |
|     -   [(cudaq.Target            |     pr                            |
|                                   | operty)](api/languages/python_api |
|        property)](api/languages/p | .html#cudaq.Resources.num_qubits) |
| ython_api.html#cudaq.Target.name) |     -   [(cudaq.State             |
| -   [NelderMead (class in         |                                   |
|     cudaq.optim                   |  attribute)](api/languages/python |
| izers)](api/languages/python_api. | _api.html#cudaq.State.num_qubits) |
| html#cudaq.optimizers.NelderMead) | -   [num_ranks() (in module       |
| -   [noise_type                   |     cudaq.mpi)](api/languages/pyt |
|     (cudaq.KrausChannel           | hon_api.html#cudaq.mpi.num_ranks) |
|     prope                         | -   [num_rows                     |
| rty)](api/languages/python_api.ht |     (cudaq.ComplexMatrix          |
| ml#cudaq.KrausChannel.noise_type) |     attri                         |
| -   [NoiseModel (class in         | bute)](api/languages/python_api.h |
|     cudaq)](api/languages/        | tml#cudaq.ComplexMatrix.num_rows) |
| python_api.html#cudaq.NoiseModel) | -   [num_shots                    |
| -   [normalized()                 |     (cudaq.ptsbe.KrausTrajectory  |
|                                   |     property)](ap                 |
|    (cudaq.synth.CliffordTSequence | i/languages/python_api.html#cudaq |
|     method)](api/l                | .ptsbe.KrausTrajectory.num_shots) |
| anguages/python_api.html#cudaq.sy | -   [num_used_qubits              |
| nth.CliffordTSequence.normalized) |     (cudaq.Resources              |
| -   [num_available_gpus() (in     |     propert                       |
|     module                        | y)](api/languages/python_api.html |
|                                   | #cudaq.Resources.num_used_qubits) |
|    cudaq)](api/languages/python_a | -   [nvqir::MPSSimulationState    |
| pi.html#cudaq.num_available_gpus) |     (C++                          |
| -   [num_columns                  |     class)]                       |
|     (cudaq.ComplexMatrix          | (api/languages/cpp_api.html#_CPPv |
|     attribut                      | 4I0EN5nvqir18MPSSimulationStateE) |
| e)](api/languages/python_api.html | -                                 |
| #cudaq.ComplexMatrix.num_columns) |  [nvqir::TensorNetSimulationState |
| -   [num_detectors                |     (C++                          |
|     (cudaq.DEMResult              |     class)](api/l                 |
|     prope                         | anguages/cpp_api.html#_CPPv4I0EN5 |
| rty)](api/languages/python_api.ht | nvqir24TensorNetSimulationStateE) |
| ml#cudaq.DEMResult.num_detectors) |                                   |
+-----------------------------------+-----------------------------------+

## O {#O}

+-----------------------------------+-----------------------------------+
| -   [observe() (in module         | -   [opt_value                    |
|     cudaq)](api/languag           |     (cudaq.OptimizationResult     |
| es/python_api.html#cudaq.observe) |     property)]                    |
| -   [observe_async() (in module   | (api/languages/python_api.html#cu |
|     cudaq)](api/languages/pyt     | daq.OptimizationResult.opt_value) |
| hon_api.html#cudaq.observe_async) | -   [optimal_parameters           |
| -   [ObserveResult (class in      |     (cudaq.OptimizationResult     |
|     cudaq)](api/languages/pyt     |     property)](api/lang           |
| hon_api.html#cudaq.ObserveResult) | uages/python_api.html#cudaq.Optim |
| -   [op_name                      | izationResult.optimal_parameters) |
|     (cudaq.ptsbe.KrausSelection   | -   [OptimizationResult (class in |
|     property)]                    |                                   |
| (api/languages/python_api.html#cu |    cudaq)](api/languages/python_a |
| daq.ptsbe.KrausSelection.op_name) | pi.html#cudaq.OptimizationResult) |
| -   [OperatorSum (in module       | -   [OrderedSamplingStrategy      |
|     cudaq.oper                    |     (class in                     |
| ators)](api/languages/python_api. |     cudaq.ptsbe)](                |
| html#cudaq.operators.OperatorSum) | api/languages/python_api.html#cud |
| -   [ops_count                    | aq.ptsbe.OrderedSamplingStrategy) |
|     (cudaq.                       | -   [overlap (cudaq.State         |
| operators.boson.BosonOperatorTerm |     attribute)](api/languages/pyt |
|     property)](api/languages/     | hon_api.html#cudaq.State.overlap) |
| python_api.html#cudaq.operators.b |                                   |
| oson.BosonOperatorTerm.ops_count) |                                   |
|     -   [(cudaq.oper              |                                   |
| ators.fermion.FermionOperatorTerm |                                   |
|                                   |                                   |
|     property)](api/languages/pyth |                                   |
| on_api.html#cudaq.operators.fermi |                                   |
| on.FermionOperatorTerm.ops_count) |                                   |
|     -   [(c                       |                                   |
| udaq.operators.MatrixOperatorTerm |                                   |
|         property)](api/langu      |                                   |
| ages/python_api.html#cudaq.operat |                                   |
| ors.MatrixOperatorTerm.ops_count) |                                   |
|     -   [(cuda                    |                                   |
| q.operators.spin.SpinOperatorTerm |                                   |
|         property)](api/language   |                                   |
| s/python_api.html#cudaq.operators |                                   |
| .spin.SpinOperatorTerm.ops_count) |                                   |
+-----------------------------------+-----------------------------------+

## P {#P}

+-----------------------------------+-----------------------------------+
| -   [parameters                   | -   [per_qubit_depth              |
|     (cudaq.KrausChannel           |     (cudaq.Resources              |
|     prope                         |     propert                       |
| rty)](api/languages/python_api.ht | y)](api/languages/python_api.html |
| ml#cudaq.KrausChannel.parameters) | #cudaq.Resources.per_qubit_depth) |
|     -   [(cu                      | -   [PhaseDamping (class in       |
| daq.operators.boson.BosonOperator |     cudaq)](api/languages/py      |
|         property)](api/languag    | thon_api.html#cudaq.PhaseDamping) |
| es/python_api.html#cudaq.operator | -   [PhaseFlipChannel (class in   |
| s.boson.BosonOperator.parameters) |     cudaq)](api/languages/python  |
|     -   [(cudaq.                  | _api.html#cudaq.PhaseFlipChannel) |
| operators.boson.BosonOperatorTerm | -   [platform (cudaq.Target       |
|                                   |                                   |
|        property)](api/languages/p |    property)](api/languages/pytho |
| ython_api.html#cudaq.operators.bo | n_api.html#cudaq.Target.platform) |
| son.BosonOperatorTerm.parameters) | -   [prepare_call()               |
|     -   [(cudaq.                  |     (cudaq.PyKernelDecorator      |
| operators.fermion.FermionOperator |     method)](a                    |
|                                   | pi/languages/python_api.html#cuda |
|        property)](api/languages/p | q.PyKernelDecorator.prepare_call) |
| ython_api.html#cudaq.operators.fe | -                                 |
| rmion.FermionOperator.parameters) |    [ProbabilisticSamplingStrategy |
|     -   [(cudaq.oper              |     (class in                     |
| ators.fermion.FermionOperatorTerm |     cudaq.ptsbe)](api/la          |
|                                   | nguages/python_api.html#cudaq.pts |
|    property)](api/languages/pytho | be.ProbabilisticSamplingStrategy) |
| n_api.html#cudaq.operators.fermio | -   [probability                  |
| n.FermionOperatorTerm.parameters) |     (cudaq.ptsbe.KrausTrajectory  |
|     -                             |     property)](api/               |
|  [(cudaq.operators.MatrixOperator | languages/python_api.html#cudaq.p |
|         property)](api/la         | tsbe.KrausTrajectory.probability) |
| nguages/python_api.html#cudaq.ope |     -   [(cudaq.SampleResult      |
| rators.MatrixOperator.parameters) |         attribu                   |
|     -   [(cuda                    | te)](api/languages/python_api.htm |
| q.operators.MatrixOperatorElement | l#cudaq.SampleResult.probability) |
|         property)](api/languages  | -   [process_call_arguments()     |
| /python_api.html#cudaq.operators. |     (cudaq.PyKernelDecorator      |
| MatrixOperatorElement.parameters) |     method)](api/languag          |
|     -   [(c                       | es/python_api.html#cudaq.PyKernel |
| udaq.operators.MatrixOperatorTerm | Decorator.process_call_arguments) |
|         property)](api/langua     | -   [ProductOperator (in module   |
| ges/python_api.html#cudaq.operato |     cudaq.operator                |
| rs.MatrixOperatorTerm.parameters) | s)](api/languages/python_api.html |
|     -                             | #cudaq.operators.ProductOperator) |
|  [(cudaq.operators.ScalarOperator | -   [PROPORTIONAL                 |
|         property)](api/la         |                                   |
| nguages/python_api.html#cudaq.ope |   (cudaq.ptsbe.ShotAllocationType |
| rators.ScalarOperator.parameters) |     attribute)](api/lang          |
|     -   [(                        | uages/python_api.html#cudaq.ptsbe |
| cudaq.operators.spin.SpinOperator | .ShotAllocationType.PROPORTIONAL) |
|         property)](api/langu      | -   [ptsbe_execution_data         |
| ages/python_api.html#cudaq.operat |                                   |
| ors.spin.SpinOperator.parameters) |    (cudaq.ptsbe.PTSBESampleResult |
|     -   [(cuda                    |     property)](api/languages/p    |
| q.operators.spin.SpinOperatorTerm | ython_api.html#cudaq.ptsbe.PTSBES |
|         property)](api/languages  | ampleResult.ptsbe_execution_data) |
| /python_api.html#cudaq.operators. | -   [PTSBEExecutionData (class in |
| spin.SpinOperatorTerm.parameters) |     cudaq.pts                     |
| -   [ParameterShift (class in     | be)](api/languages/python_api.htm |
|     cudaq.gradien                 | l#cudaq.ptsbe.PTSBEExecutionData) |
| ts)](api/languages/python_api.htm | -   [PTSBESampleResult (class in  |
| l#cudaq.gradients.ParameterShift) |     cudaq.pt                      |
| -   [params                       | sbe)](api/languages/python_api.ht |
|     (cudaq.ptsbe.TraceInstruction | ml#cudaq.ptsbe.PTSBESampleResult) |
|     property)](                   | -   [PTSSamplingStrategy (class   |
| api/languages/python_api.html#cud |     in                            |
| aq.ptsbe.TraceInstruction.params) |     cudaq.ptsb                    |
| -   [parse_args() (in module      | e)](api/languages/python_api.html |
|     cudaq)](api/languages/        | #cudaq.ptsbe.PTSSamplingStrategy) |
| python_api.html#cudaq.parse_args) | -   [PyKernel (class in           |
| -   [Pauli1 (class in             |     cudaq)](api/language          |
|     cudaq)](api/langua            | s/python_api.html#cudaq.PyKernel) |
| ges/python_api.html#cudaq.Pauli1) | -   [PyKernelDecorator (class in  |
| -   [Pauli2 (class in             |     cudaq)](api/languages/python_ |
|     cudaq)](api/langua            | api.html#cudaq.PyKernelDecorator) |
| ges/python_api.html#cudaq.Pauli2) |                                   |
+-----------------------------------+-----------------------------------+

## Q {#Q}

+-----------------------------------+-----------------------------------+
| -   [qkeModule                    | -   [qubit_count                  |
|     (cudaq.PyKernelDecorator      |     (                             |
|     property)                     | cudaq.operators.spin.SpinOperator |
| ](api/languages/python_api.html#c |     property)](api/langua         |
| udaq.PyKernelDecorator.qkeModule) | ges/python_api.html#cudaq.operato |
| -   [qreg (in module              | rs.spin.SpinOperator.qubit_count) |
|     cudaq)](api/lang              |     -   [(cuda                    |
| uages/python_api.html#cudaq.qreg) | q.operators.spin.SpinOperatorTerm |
| -   [QuakeValue (class in         |         property)](api/languages/ |
|     cudaq)](api/languages/        | python_api.html#cudaq.operators.s |
| python_api.html#cudaq.QuakeValue) | pin.SpinOperatorTerm.qubit_count) |
| -   [qubit (class in              | -   [qubits                       |
|     cudaq)](api/langu             |     (cudaq.ptsbe.KrausSelection   |
| ages/python_api.html#cudaq.qubit) |     property)                     |
|                                   | ](api/languages/python_api.html#c |
|                                   | udaq.ptsbe.KrausSelection.qubits) |
|                                   | -   [qvector (class in            |
|                                   |     cudaq)](api/languag           |
|                                   | es/python_api.html#cudaq.qvector) |
+-----------------------------------+-----------------------------------+

## R {#R}

+-----------------------------------+-----------------------------------+
| -   [random                       | -   [resources                    |
|     (                             |     (cudaq.EstimateResult         |
| cudaq.operators.spin.SpinOperator |     proper                        |
|     attribute)](api/l             | ty)](api/languages/python_api.htm |
| anguages/python_api.html#cudaq.op | l#cudaq.EstimateResult.resources) |
| erators.spin.SpinOperator.random) | -   [right_multiply               |
| -   [rank() (in module            |     (cudaq.SuperOperator          |
|     cudaq.mpi)](api/language      |     attribute)]                   |
| s/python_api.html#cudaq.mpi.rank) | (api/languages/python_api.html#cu |
| -   [register_names               | daq.SuperOperator.right_multiply) |
|     (cudaq.SampleResult           | -   [row_count                    |
|     property)                     |     (cudaq.KrausOperator          |
| ](api/languages/python_api.html#c |     prope                         |
| udaq.SampleResult.register_names) | rty)](api/languages/python_api.ht |
| -                                 | ml#cudaq.KrausOperator.row_count) |
|   [register_set_target_callback() | -   [run() (in module             |
|     (in module                    |     cudaq)](api/lan               |
|     cudaq)]                       | guages/python_api.html#cudaq.run) |
| (api/languages/python_api.html#cu | -   [run_async() (in module       |
| daq.register_set_target_callback) |     cudaq)](api/languages         |
| -   [reset_target() (in module    | /python_api.html#cudaq.run_async) |
|     cudaq)](api/languages/py      | -   [RydbergHamiltonian (class in |
| thon_api.html#cudaq.reset_target) |     cudaq.operators)]             |
| -   [resolve_captured_arguments() | (api/languages/python_api.html#cu |
|     (cudaq.PyKernelDecorator      | daq.operators.RydbergHamiltonian) |
|     method)](api/languages/p      | -   [rz_error() (in module        |
| ython_api.html#cudaq.PyKernelDeco |                                   |
| rator.resolve_captured_arguments) |  cudaq.synth)](api/languages/pyth |
| -   [Resources (class in          | on_api.html#cudaq.synth.rz_error) |
|     cudaq)](api/languages         |                                   |
| /python_api.html#cudaq.Resources) |                                   |
+-----------------------------------+-----------------------------------+

## S {#S}

+-----------------------------------+-----------------------------------+
| -   [sample() (in module          | -   [ShotAllocationStrategy       |
|     cudaq)](api/langua            |     (class in                     |
| ges/python_api.html#cudaq.sample) |     cudaq.ptsbe)]                 |
|     -   [(in module               | (api/languages/python_api.html#cu |
|                                   | daq.ptsbe.ShotAllocationStrategy) |
|      cudaq.orca)](api/languages/p | -   [ShotAllocationType (class in |
| ython_api.html#cudaq.orca.sample) |     cudaq.pts                     |
|     -   [(in module               | be)](api/languages/python_api.htm |
|                                   | l#cudaq.ptsbe.ShotAllocationType) |
|    cudaq.ptsbe)](api/languages/py | -   [signatureWithCallables()     |
| thon_api.html#cudaq.ptsbe.sample) |     (cudaq.PyKernelDecorator      |
| -   [sample_async() (in module    |     method)](api/languag          |
|     cudaq)](api/languages/py      | es/python_api.html#cudaq.PyKernel |
| thon_api.html#cudaq.sample_async) | Decorator.signatureWithCallables) |
|     -   [(in module               | -   [SimulationPrecision (class   |
|         cud                       |     in                            |
| aq.ptsbe)](api/languages/python_a |                                   |
| pi.html#cudaq.ptsbe.sample_async) |   cudaq)](api/languages/python_ap |
| -   [SampleResult (class in       | i.html#cudaq.SimulationPrecision) |
|     cudaq)](api/languages/py      | -   [simulator (cudaq.Target      |
| thon_api.html#cudaq.SampleResult) |                                   |
| -   [scalarCaster()               |   property)](api/languages/python |
|     (cudaq.PyKernelDecorator      | _api.html#cudaq.Target.simulator) |
|     method)](a                    | -   [slice() (cudaq.QuakeValue    |
| pi/languages/python_api.html#cuda |     method)](api/languages/python |
| q.PyKernelDecorator.scalarCaster) | _api.html#cudaq.QuakeValue.slice) |
| -   [ScalarOperator (class in     | -   [SpinOperator (class in       |
|     cudaq.operato                 |     cudaq.operators.spin)         |
| rs)](api/languages/python_api.htm | ](api/languages/python_api.html#c |
| l#cudaq.operators.ScalarOperator) | udaq.operators.spin.SpinOperator) |
| -   [Schedule (class in           | -   [SpinOperatorElement (class   |
|     cudaq)](api/language          |     in                            |
| s/python_api.html#cudaq.Schedule) |     cudaq.operators.spin)](api/l  |
| -   [serialize                    | anguages/python_api.html#cudaq.op |
|     (                             | erators.spin.SpinOperatorElement) |
| cudaq.operators.spin.SpinOperator | -   [SpinOperatorTerm (class in   |
|     attribute)](api/lang          |     cudaq.operators.spin)](ap     |
| uages/python_api.html#cudaq.opera | i/languages/python_api.html#cudaq |
| tors.spin.SpinOperator.serialize) | .operators.spin.SpinOperatorTerm) |
|     -   [(cuda                    | -   [split_communicator() (in     |
| q.operators.spin.SpinOperatorTerm |     module                        |
|         attribute)](api/language  |     cudaq                         |
| s/python_api.html#cudaq.operators | .mpi)](api/languages/python_api.h |
| .spin.SpinOperatorTerm.serialize) | tml#cudaq.mpi.split_communicator) |
|     -   [(cudaq.SampleResult      | -   [SPSA (class in               |
|         attri                     |     cudaq                         |
| bute)](api/languages/python_api.h | .optimizers)](api/languages/pytho |
| tml#cudaq.SampleResult.serialize) | n_api.html#cudaq.optimizers.SPSA) |
| -   [set_communicator() (in       | -   [State (class in              |
|     module                        |     cudaq)](api/langu             |
|     cud                           | ages/python_api.html#cudaq.State) |
| aq.mpi)](api/languages/python_api | -   [step_size                    |
| .html#cudaq.mpi.set_communicator) |     (cudaq.optimizers.Adam        |
| -   [set_noise() (in module       |     propert                       |
|     cudaq)](api/languages         | y)](api/languages/python_api.html |
| /python_api.html#cudaq.set_noise) | #cudaq.optimizers.Adam.step_size) |
| -   [set_random_seed() (in module |     -   [(cudaq.optimizers.SGD    |
|     cudaq)](api/languages/pytho   |         proper                    |
| n_api.html#cudaq.set_random_seed) | ty)](api/languages/python_api.htm |
| -   [set_target() (in module      | l#cudaq.optimizers.SGD.step_size) |
|     cudaq)](api/languages/        |     -   [(cudaq.optimizers.SPSA   |
| python_api.html#cudaq.set_target) |         propert                   |
| -   [SGD (class in                | y)](api/languages/python_api.html |
|     cuda                          | #cudaq.optimizers.SPSA.step_size) |
| q.optimizers)](api/languages/pyth | -   [SuperOperator (class in      |
| on_api.html#cudaq.optimizers.SGD) |     cudaq)](api/languages/pyt     |
|                                   | hon_api.html#cudaq.SuperOperator) |
|                                   | -   [supports_compilation()       |
|                                   |     (cudaq.PyKernelDecorator      |
|                                   |     method)](api/langu            |
|                                   | ages/python_api.html#cudaq.PyKern |
|                                   | elDecorator.supports_compilation) |
+-----------------------------------+-----------------------------------+

## T {#T}

+-----------------------------------+-----------------------------------+
| -   [t_count                      | -   [to_matrix()                  |
|                                   |                                   |
|    (cudaq.synth.CliffordTSequence |   (cudaq.operators.ScalarOperator |
|     property)](ap                 |     method)](api/l                |
| i/languages/python_api.html#cudaq | anguages/python_api.html#cudaq.op |
| .synth.CliffordTSequence.t_count) | erators.ScalarOperator.to_matrix) |
| -   [t_depth (cudaq.Resources     | -   [to_numpy                     |
|                                   |     (cudaq.ComplexMatrix          |
|  property)](api/languages/python_ |     attri                         |
| api.html#cudaq.Resources.t_depth) | bute)](api/languages/python_api.h |
| -   [Target (class in             | tml#cudaq.ComplexMatrix.to_numpy) |
|     cudaq)](api/langua            |     -   [(cudaq.State             |
| ges/python_api.html#cudaq.Target) |                                   |
| -   [target                       |    attribute)](api/languages/pyth |
|     (cudaq.ope                    | on_api.html#cudaq.State.to_numpy) |
| rators.boson.BosonOperatorElement | -   [to_sparse_matrix             |
|     property)](api/languages/     |     (cu                           |
| python_api.html#cudaq.operators.b | daq.operators.boson.BosonOperator |
| oson.BosonOperatorElement.target) |     attribute)](api/languages/pyt |
|     -   [(cudaq.operato           | hon_api.html#cudaq.operators.boso |
| rs.fermion.FermionOperatorElement | n.BosonOperator.to_sparse_matrix) |
|                                   |     -   [(cudaq.                  |
|     property)](api/languages/pyth | operators.boson.BosonOperatorTerm |
| on_api.html#cudaq.operators.fermi |                                   |
| on.FermionOperatorElement.target) | attribute)](api/languages/python_ |
|     -   [(cudaq.o                 | api.html#cudaq.operators.boson.Bo |
| perators.spin.SpinOperatorElement | sonOperatorTerm.to_sparse_matrix) |
|         property)](api/language   |     -   [(cudaq.                  |
| s/python_api.html#cudaq.operators | operators.fermion.FermionOperator |
| .spin.SpinOperatorElement.target) |                                   |
| -   [targets                      | attribute)](api/languages/python_ |
|     (cudaq.ptsbe.TraceInstruction | api.html#cudaq.operators.fermion. |
|     property)](a                  | FermionOperator.to_sparse_matrix) |
| pi/languages/python_api.html#cuda |     -   [(cudaq.oper              |
| q.ptsbe.TraceInstruction.targets) | ators.fermion.FermionOperatorTerm |
| -   [Tensor (class in             |         attr                      |
|     cudaq)](api/langua            | ibute)](api/languages/python_api. |
| ges/python_api.html#cudaq.Tensor) | html#cudaq.operators.fermion.Ferm |
| -   [term_count                   | ionOperatorTerm.to_sparse_matrix) |
|     (cu                           |     -   [(                        |
| daq.operators.boson.BosonOperator | cudaq.operators.spin.SpinOperator |
|     property)](api/languag        |                                   |
| es/python_api.html#cudaq.operator |       attribute)](api/languages/p |
| s.boson.BosonOperator.term_count) | ython_api.html#cudaq.operators.sp |
|     -   [(cudaq.                  | in.SpinOperator.to_sparse_matrix) |
| operators.fermion.FermionOperator |     -   [(cuda                    |
|                                   | q.operators.spin.SpinOperatorTerm |
|        property)](api/languages/p |                                   |
| ython_api.html#cudaq.operators.fe |   attribute)](api/languages/pytho |
| rmion.FermionOperator.term_count) | n_api.html#cudaq.operators.spin.S |
|     -                             | pinOperatorTerm.to_sparse_matrix) |
|  [(cudaq.operators.MatrixOperator | -   [to_string                    |
|         property)](api/la         |     (cudaq.ope                    |
| nguages/python_api.html#cudaq.ope | rators.boson.BosonOperatorElement |
| rators.MatrixOperator.term_count) |     attribute)](api/languages/pyt |
|     -   [(                        | hon_api.html#cudaq.operators.boso |
| cudaq.operators.spin.SpinOperator | n.BosonOperatorElement.to_string) |
|         property)](api/langu      |     -   [(cudaq.operato           |
| ages/python_api.html#cudaq.operat | rs.fermion.FermionOperatorElement |
| ors.spin.SpinOperator.term_count) |                                   |
|     -   [(cuda                    | attribute)](api/languages/python_ |
| q.operators.spin.SpinOperatorTerm | api.html#cudaq.operators.fermion. |
|         property)](api/languages  | FermionOperatorElement.to_string) |
| /python_api.html#cudaq.operators. |     -   [(cuda                    |
| spin.SpinOperatorTerm.term_count) | q.operators.MatrixOperatorElement |
| -   [term_id                      |         attribute)](api/language  |
|     (cudaq.                       | s/python_api.html#cudaq.operators |
| operators.boson.BosonOperatorTerm | .MatrixOperatorElement.to_string) |
|     property)](api/language       |     -   [(cudaq.o                 |
| s/python_api.html#cudaq.operators | perators.spin.SpinOperatorElement |
| .boson.BosonOperatorTerm.term_id) |                                   |
|     -   [(cudaq.oper              |       attribute)](api/languages/p |
| ators.fermion.FermionOperatorTerm | ython_api.html#cudaq.operators.sp |
|                                   | in.SpinOperatorElement.to_string) |
|       property)](api/languages/py | -   [TraceInstruction (class in   |
| thon_api.html#cudaq.operators.fer |     cudaq.p                       |
| mion.FermionOperatorTerm.term_id) | tsbe)](api/languages/python_api.h |
|     -   [(c                       | tml#cudaq.ptsbe.TraceInstruction) |
| udaq.operators.MatrixOperatorTerm | -   [TraceInstructionType (class  |
|         property)](api/lan        |     in                            |
| guages/python_api.html#cudaq.oper |     cudaq.ptsbe                   |
| ators.MatrixOperatorTerm.term_id) | )](api/languages/python_api.html# |
|     -   [(cuda                    | cudaq.ptsbe.TraceInstructionType) |
| q.operators.spin.SpinOperatorTerm | -   [trajectories                 |
|         property)](api/langua     |                                   |
| ges/python_api.html#cudaq.operato |   (cudaq.ptsbe.PTSBEExecutionData |
| rs.spin.SpinOperatorTerm.term_id) |     property)](api/lang           |
| -   [to_bools() (in module        | uages/python_api.html#cudaq.ptsbe |
|     cudaq)](api/language          | .PTSBEExecutionData.trajectories) |
| s/python_api.html#cudaq.to_bools) | -   [trajectory_id                |
| -   [to_dict (cudaq.Resources     |     (cudaq.ptsbe.KrausTrajectory  |
|                                   |     property)](api/la             |
| attribute)](api/languages/python_ | nguages/python_api.html#cudaq.pts |
| api.html#cudaq.Resources.to_dict) | be.KrausTrajectory.trajectory_id) |
| -   [to_json                      | -   [translate() (in module       |
|     (                             |     cudaq)](api/languages         |
| cudaq.operators.spin.SpinOperator | /python_api.html#cudaq.translate) |
|     attribute)](api/la            | -   [trim                         |
| nguages/python_api.html#cudaq.ope |     (cu                           |
| rators.spin.SpinOperator.to_json) | daq.operators.boson.BosonOperator |
|     -   [(cuda                    |     attribute)](api/l             |
| q.operators.spin.SpinOperatorTerm | anguages/python_api.html#cudaq.op |
|         attribute)](api/langua    | erators.boson.BosonOperator.trim) |
| ges/python_api.html#cudaq.operato |     -   [(cudaq.                  |
| rs.spin.SpinOperatorTerm.to_json) | operators.fermion.FermionOperator |
| -   [to_kernel()                  |         attribute)](api/langu     |
|                                   | ages/python_api.html#cudaq.operat |
|    (cudaq.synth.CliffordTSequence | ors.fermion.FermionOperator.trim) |
|     method)](api/                 |     -                             |
| languages/python_api.html#cudaq.s |  [(cudaq.operators.MatrixOperator |
| ynth.CliffordTSequence.to_kernel) |         attribute)](              |
| -   [to_matrix                    | api/languages/python_api.html#cud |
|     (cu                           | aq.operators.MatrixOperator.trim) |
| daq.operators.boson.BosonOperator |     -   [(                        |
|     attribute)](api/langua        | cudaq.operators.spin.SpinOperator |
| ges/python_api.html#cudaq.operato |         attribute)](api           |
| rs.boson.BosonOperator.to_matrix) | /languages/python_api.html#cudaq. |
|     -   [(cudaq.ope               | operators.spin.SpinOperator.trim) |
| rators.boson.BosonOperatorElement | -   [type                         |
|                                   |     (c                            |
|     attribute)](api/languages/pyt | udaq.ptsbe.ShotAllocationStrategy |
| hon_api.html#cudaq.operators.boso |     property)](api/               |
| n.BosonOperatorElement.to_matrix) | languages/python_api.html#cudaq.p |
|     -   [(cudaq.                  | tsbe.ShotAllocationStrategy.type) |
| operators.boson.BosonOperatorTerm |     -                             |
|                                   |    [(cudaq.ptsbe.TraceInstruction |
|        attribute)](api/languages/ |         property)                 |
| python_api.html#cudaq.operators.b | ](api/languages/python_api.html#c |
| oson.BosonOperatorTerm.to_matrix) | udaq.ptsbe.TraceInstruction.type) |
|     -   [(cudaq.                  |                                   |
| operators.fermion.FermionOperator |                                   |
|                                   |                                   |
|        attribute)](api/languages/ |                                   |
| python_api.html#cudaq.operators.f |                                   |
| ermion.FermionOperator.to_matrix) |                                   |
|     -   [(cudaq.operato           |                                   |
| rs.fermion.FermionOperatorElement |                                   |
|                                   |                                   |
| attribute)](api/languages/python_ |                                   |
| api.html#cudaq.operators.fermion. |                                   |
| FermionOperatorElement.to_matrix) |                                   |
|     -   [(cudaq.oper              |                                   |
| ators.fermion.FermionOperatorTerm |                                   |
|                                   |                                   |
|    attribute)](api/languages/pyth |                                   |
| on_api.html#cudaq.operators.fermi |                                   |
| on.FermionOperatorTerm.to_matrix) |                                   |
|     -                             |                                   |
|  [(cudaq.operators.MatrixOperator |                                   |
|         attribute)](api/l         |                                   |
| anguages/python_api.html#cudaq.op |                                   |
| erators.MatrixOperator.to_matrix) |                                   |
|     -   [(cuda                    |                                   |
| q.operators.MatrixOperatorElement |                                   |
|         attribute)](api/language  |                                   |
| s/python_api.html#cudaq.operators |                                   |
| .MatrixOperatorElement.to_matrix) |                                   |
|     -   [(c                       |                                   |
| udaq.operators.MatrixOperatorTerm |                                   |
|         attribute)](api/langu     |                                   |
| ages/python_api.html#cudaq.operat |                                   |
| ors.MatrixOperatorTerm.to_matrix) |                                   |
|     -   [(                        |                                   |
| cudaq.operators.spin.SpinOperator |                                   |
|         attribute)](api/lang      |                                   |
| uages/python_api.html#cudaq.opera |                                   |
| tors.spin.SpinOperator.to_matrix) |                                   |
|     -   [(cudaq.o                 |                                   |
| perators.spin.SpinOperatorElement |                                   |
|                                   |                                   |
|       attribute)](api/languages/p |                                   |
| ython_api.html#cudaq.operators.sp |                                   |
| in.SpinOperatorElement.to_matrix) |                                   |
|     -   [(cuda                    |                                   |
| q.operators.spin.SpinOperatorTerm |                                   |
|         attribute)](api/language  |                                   |
| s/python_api.html#cudaq.operators |                                   |
| .spin.SpinOperatorTerm.to_matrix) |                                   |
+-----------------------------------+-----------------------------------+

## U {#U}

+-----------------------------------------------------------------------+
| -   [UNIFORM (cudaq.ptsbe.ShotAllocationType                          |
|     attribute)](                                                      |
| api/languages/python_api.html#cudaq.ptsbe.ShotAllocationType.UNIFORM) |
| -   [unregister_set_target_callback() (in module                      |
|     cudaq)                                                            |
| ](api/languages/python_api.html#cudaq.unregister_set_target_callback) |
| -   [unset_noise() (in module                                         |
|     cudaq)](api/languages/python_api.html#cudaq.unset_noise)          |
| -   [upper_bounds (cudaq.optimizers.Adam                              |
|     propert                                                           |
| y)](api/languages/python_api.html#cudaq.optimizers.Adam.upper_bounds) |
|     -   [(cudaq.optimizers.COBYLA                                     |
|         property)                                                     |
| ](api/languages/python_api.html#cudaq.optimizers.COBYLA.upper_bounds) |
|     -   [(cudaq.optimizers.GradientDescent                            |
|         property)](api/lan                                            |
| guages/python_api.html#cudaq.optimizers.GradientDescent.upper_bounds) |
|     -   [(cudaq.optimizers.LBFGS                                      |
|         property                                                      |
| )](api/languages/python_api.html#cudaq.optimizers.LBFGS.upper_bounds) |
|     -   [(cudaq.optimizers.NelderMead                                 |
|         property)](ap                                                 |
| i/languages/python_api.html#cudaq.optimizers.NelderMead.upper_bounds) |
|     -   [(cudaq.optimizers.SGD                                        |
|         proper                                                        |
| ty)](api/languages/python_api.html#cudaq.optimizers.SGD.upper_bounds) |
|     -   [(cudaq.optimizers.SPSA                                       |
|         propert                                                       |
| y)](api/languages/python_api.html#cudaq.optimizers.SPSA.upper_bounds) |
+-----------------------------------------------------------------------+

## V {#V}

+-----------------------------------+-----------------------------------+
| -   [values (cudaq.SampleResult   | -   [vqe() (in module             |
|     at                            |     cudaq)](api/lan               |
| tribute)](api/languages/python_ap | guages/python_api.html#cudaq.vqe) |
| i.html#cudaq.SampleResult.values) |                                   |
+-----------------------------------+-----------------------------------+

## W {#W}

+-----------------------------------------------------------------------+
| -   [weight (cudaq.ptsbe.KrausTrajectory                              |
|     propert                                                           |
| y)](api/languages/python_api.html#cudaq.ptsbe.KrausTrajectory.weight) |
+-----------------------------------------------------------------------+

## X {#X}

+-----------------------------------+-----------------------------------+
| -   [X (cudaq.spin.Pauli          | -   [XError (class in             |
|     attribute)](api/languages/py  |     cudaq)](api/langua            |
| thon_api.html#cudaq.spin.Pauli.X) | ges/python_api.html#cudaq.XError) |
+-----------------------------------+-----------------------------------+

## Y {#Y}

+-----------------------------------+-----------------------------------+
| -   [Y (cudaq.spin.Pauli          | -   [YError (class in             |
|     attribute)](api/languages/py  |     cudaq)](api/langua            |
| thon_api.html#cudaq.spin.Pauli.Y) | ges/python_api.html#cudaq.YError) |
+-----------------------------------+-----------------------------------+

## Z {#Z}

+-----------------------------------+-----------------------------------+
| -   [Z (cudaq.spin.Pauli          | -   [ZError (class in             |
|     attribute)](api/languages/py  |     cudaq)](api/langua            |
| thon_api.html#cudaq.spin.Pauli.Z) | ges/python_api.html#cudaq.ZError) |
+-----------------------------------+-----------------------------------+
:::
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
