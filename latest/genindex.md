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
            -   [Sampling the Qubits in
                Batches](using/examples/ptsbe.html#sampling-the-qubits-in-batches){.reference
                .internal}
            -   [Non-Proportional
                Sampling](using/examples/ptsbe.html#non-proportional-sampling){.reference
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
| -   [canonicalize                 | -   [cudaq::p                     |
|     (cu                           | hase_flip_channel::num_parameters |
| daq.operators.boson.BosonOperator |     (C++                          |
|     attribute)](api/languages     |     member)](api/language         |
| /python_api.html#cudaq.operators. | s/cpp_api.html#_CPPv4N5cudaq18pha |
| boson.BosonOperator.canonicalize) | se_flip_channel14num_parametersE) |
|     -   [(cudaq.                  | -   [cudaq                        |
| operators.boson.BosonOperatorTerm | ::phase_flip_channel::num_targets |
|                                   |     (C++                          |
|     attribute)](api/languages/pyt |     member)](api/langu            |
| hon_api.html#cudaq.operators.boso | ages/cpp_api.html#_CPPv4N5cudaq18 |
| n.BosonOperatorTerm.canonicalize) | phase_flip_channel11num_targetsE) |
|     -   [(cudaq.                  | -   [cudaq::product_op (C++       |
| operators.fermion.FermionOperator |                                   |
|                                   |  class)](api/languages/cpp_api.ht |
|     attribute)](api/languages/pyt | ml#_CPPv4I0EN5cudaq10product_opE) |
| hon_api.html#cudaq.operators.ferm | -   [cudaq::product_op::begin     |
| ion.FermionOperator.canonicalize) |     (C++                          |
|     -   [(cudaq.oper              |     functio                       |
| ators.fermion.FermionOperatorTerm | n)](api/languages/cpp_api.html#_C |
|                                   | PPv4NK5cudaq10product_op5beginEv) |
| attribute)](api/languages/python_ | -                                 |
| api.html#cudaq.operators.fermion. |  [cudaq::product_op::canonicalize |
| FermionOperatorTerm.canonicalize) |     (C++                          |
|     -                             |     func                          |
|  [(cudaq.operators.MatrixOperator | tion)](api/languages/cpp_api.html |
|         attribute)](api/lang      | #_CPPv4N5cudaq10product_op12canon |
| uages/python_api.html#cudaq.opera | icalizeERKNSt3setINSt6size_tEEE), |
| tors.MatrixOperator.canonicalize) |     [\[1\]](api                   |
|     -   [(c                       | /languages/cpp_api.html#_CPPv4N5c |
| udaq.operators.MatrixOperatorTerm | udaq10product_op12canonicalizeEv) |
|         attribute)](api/language  | -   [                             |
| s/python_api.html#cudaq.operators | cudaq::product_op::const_iterator |
| .MatrixOperatorTerm.canonicalize) |     (C++                          |
|     -   [(                        |     struct)](api/                 |
| cudaq.operators.spin.SpinOperator | languages/cpp_api.html#_CPPv4N5cu |
|         attribute)](api/languag   | daq10product_op14const_iteratorE) |
| es/python_api.html#cudaq.operator | -   [cudaq::product_o             |
| s.spin.SpinOperator.canonicalize) | p::const_iterator::const_iterator |
|     -   [(cuda                    |     (C++                          |
| q.operators.spin.SpinOperatorTerm |     fu                            |
|                                   | nction)](api/languages/cpp_api.ht |
|       attribute)](api/languages/p | ml#_CPPv4N5cudaq10product_op14con |
| ython_api.html#cudaq.operators.sp | st_iterator14const_iteratorEPK10p |
| in.SpinOperatorTerm.canonicalize) | roduct_opI9HandlerTyENSt6size_tE) |
| -   [captured_variables()         | -   [cudaq::produ                 |
|     (cudaq.PyKernelDecorator      | ct_op::const_iterator::operator!= |
|     method)](api/lan              |     (C++                          |
| guages/python_api.html#cudaq.PyKe |     fun                           |
| rnelDecorator.captured_variables) | ction)](api/languages/cpp_api.htm |
| -   [CentralDifference (class in  | l#_CPPv4NK5cudaq10product_op14con |
|     cudaq.gradients)              | st_iteratorneERK14const_iterator) |
| ](api/languages/python_api.html#c | -   [cudaq::produ                 |
| udaq.gradients.CentralDifference) | ct_op::const_iterator::operator\* |
| -   [channel                      |     (C++                          |
|     (cudaq.ptsbe.TraceInstruction |     function)](api/lang           |
|     property)](a                  | uages/cpp_api.html#_CPPv4NK5cudaq |
| pi/languages/python_api.html#cuda | 10product_op14const_iteratormlEv) |
| q.ptsbe.TraceInstruction.channel) | -   [cudaq::produ                 |
| -   [circuit_location             | ct_op::const_iterator::operator++ |
|     (cudaq.ptsbe.KrausSelection   |     (C++                          |
|     property)](api/lang           |     function)](api/lang           |
| uages/python_api.html#cudaq.ptsbe | uages/cpp_api.html#_CPPv4N5cudaq1 |
| .KrausSelection.circuit_location) | 0product_op14const_iteratorppEi), |
| -   [clear (cudaq.Resources       |     [\[1\]](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4N5cudaq |
|   attribute)](api/languages/pytho | 10product_op14const_iteratorppEv) |
| n_api.html#cudaq.Resources.clear) | -   [cudaq::produc                |
|     -   [(cudaq.SampleResult      | t_op::const_iterator::operator\-- |
|         a                         |     (C++                          |
| ttribute)](api/languages/python_a |     function)](api/lang           |
| pi.html#cudaq.SampleResult.clear) | uages/cpp_api.html#_CPPv4N5cudaq1 |
| -   [CliffordTSequence (class in  | 0product_op14const_iteratormmEi), |
|     cudaq.sy                      |     [\[1\]](api/lan               |
| nth)](api/languages/python_api.ht | guages/cpp_api.html#_CPPv4N5cudaq |
| ml#cudaq.synth.CliffordTSequence) | 10product_op14const_iteratormmEv) |
| -   [COBYLA (class in             | -   [cudaq::produc                |
|     cudaq.o                       | t_op::const_iterator::operator-\> |
| ptimizers)](api/languages/python_ |     (C++                          |
| api.html#cudaq.optimizers.COBYLA) |     function)](api/lan            |
| -   [coefficient                  | guages/cpp_api.html#_CPPv4N5cudaq |
|     (cudaq.                       | 10product_op14const_iteratorptEv) |
| operators.boson.BosonOperatorTerm | -   [cudaq::produ                 |
|     property)](api/languages/py   | ct_op::const_iterator::operator== |
| thon_api.html#cudaq.operators.bos |     (C++                          |
| on.BosonOperatorTerm.coefficient) |     fun                           |
|     -   [(cudaq.oper              | ction)](api/languages/cpp_api.htm |
| ators.fermion.FermionOperatorTerm | l#_CPPv4NK5cudaq10product_op14con |
|                                   | st_iteratoreqERK14const_iterator) |
|   property)](api/languages/python | -   [cudaq::product_op::degrees   |
| _api.html#cudaq.operators.fermion |     (C++                          |
| .FermionOperatorTerm.coefficient) |     function)                     |
|     -   [(c                       | ](api/languages/cpp_api.html#_CPP |
| udaq.operators.MatrixOperatorTerm | v4NK5cudaq10product_op7degreesEv) |
|         property)](api/languag    | -   [cudaq::product_op::dump (C++ |
| es/python_api.html#cudaq.operator |     functi                        |
| s.MatrixOperatorTerm.coefficient) | on)](api/languages/cpp_api.html#_ |
|     -   [(cuda                    | CPPv4NK5cudaq10product_op4dumpEv) |
| q.operators.spin.SpinOperatorTerm | -   [cudaq::product_op::end (C++  |
|         property)](api/languages/ |     funct                         |
| python_api.html#cudaq.operators.s | ion)](api/languages/cpp_api.html# |
| pin.SpinOperatorTerm.coefficient) | _CPPv4NK5cudaq10product_op3endEv) |
| -   [col_count                    | -   [c                            |
|     (cudaq.KrausOperator          | udaq::product_op::get_coefficient |
|     prope                         |     (C++                          |
| rty)](api/languages/python_api.ht |     function)](api/lan            |
| ml#cudaq.KrausOperator.col_count) | guages/cpp_api.html#_CPPv4NK5cuda |
| -   [compile()                    | q10product_op15get_coefficientEv) |
|     (cudaq.PyKernelDecorator      | -                                 |
|     metho                         |   [cudaq::product_op::get_term_id |
| d)](api/languages/python_api.html |     (C++                          |
| #cudaq.PyKernelDecorator.compile) |     function)](api                |
|     -   [(in module               | /languages/cpp_api.html#_CPPv4NK5 |
|         cudaq)](api/languag       | cudaq10product_op11get_term_idEv) |
| es/python_api.html#cudaq.compile) | -                                 |
| -   [compiledModuleCache()        |   [cudaq::product_op::is_identity |
|     (cudaq.PyKernelDecorator      |     (C++                          |
|     method)](api/lang             |     function)](api                |
| uages/python_api.html#cudaq.PyKer | /languages/cpp_api.html#_CPPv4NK5 |
| nelDecorator.compiledModuleCache) | cudaq10product_op11is_identityEv) |
| -   [ComplexMatrix (class in      | -   [cudaq::product_op::num_ops   |
|     cudaq)](api/languages/pyt     |     (C++                          |
| hon_api.html#cudaq.ComplexMatrix) |     function)                     |
| -   [compute                      | ](api/languages/cpp_api.html#_CPP |
|     (                             | v4NK5cudaq10product_op7num_opsEv) |
| cudaq.gradients.CentralDifference | -                                 |
|     attribute)](api/la            |    [cudaq::product_op::operator\* |
| nguages/python_api.html#cudaq.gra |     (C++                          |
| dients.CentralDifference.compute) |     function)](api/languages/     |
|     -   [(                        | cpp_api.html#_CPPv4I0EN5cudaq10pr |
| cudaq.gradients.ForwardDifference | oduct_opmlE10product_opI1TERK15sc |
|         attribute)](api/la        | alar_operatorRK10product_opI1TE), |
| nguages/python_api.html#cudaq.gra |     [\[1\]](api/languages/        |
| dients.ForwardDifference.compute) | cpp_api.html#_CPPv4I0EN5cudaq10pr |
|     -                             | oduct_opmlE10product_opI1TERK15sc |
|  [(cudaq.gradients.ParameterShift | alar_operatorRR10product_opI1TE), |
|         attribute)](api           |     [\[2\]](api/languages/        |
| /languages/python_api.html#cudaq. | cpp_api.html#_CPPv4I0EN5cudaq10pr |
| gradients.ParameterShift.compute) | oduct_opmlE10product_opI1TERR15sc |
| -   [const()                      | alar_operatorRK10product_opI1TE), |
|                                   |     [\[3\]](api/languages/        |
|   (cudaq.operators.ScalarOperator | cpp_api.html#_CPPv4I0EN5cudaq10pr |
|     class                         | oduct_opmlE10product_opI1TERR15sc |
|     method)](a                    | alar_operatorRR10product_opI1TE), |
| pi/languages/python_api.html#cuda |     [\[4\]](api/                  |
| q.operators.ScalarOperator.const) | languages/cpp_api.html#_CPPv4I0EN |
| -   [controls                     | 5cudaq10product_opmlE6sum_opI1TER |
|     (cudaq.ptsbe.TraceInstruction | K15scalar_operatorRK6sum_opI1TE), |
|     property)](ap                 |     [\[5\]](api/                  |
| i/languages/python_api.html#cudaq | languages/cpp_api.html#_CPPv4I0EN |
| .ptsbe.TraceInstruction.controls) | 5cudaq10product_opmlE6sum_opI1TER |
| -   [copy                         | K15scalar_operatorRR6sum_opI1TE), |
|     (cu                           |     [\[6\]](api/                  |
| daq.operators.boson.BosonOperator | languages/cpp_api.html#_CPPv4I0EN |
|     attribute)](api/l             | 5cudaq10product_opmlE6sum_opI1TER |
| anguages/python_api.html#cudaq.op | R15scalar_operatorRK6sum_opI1TE), |
| erators.boson.BosonOperator.copy) |     [\[7\]](api/                  |
|     -   [(cudaq.                  | languages/cpp_api.html#_CPPv4I0EN |
| operators.boson.BosonOperatorTerm | 5cudaq10product_opmlE6sum_opI1TER |
|         attribute)](api/langu     | R15scalar_operatorRR6sum_opI1TE), |
| ages/python_api.html#cudaq.operat |     [\[8\]](api/languages         |
| ors.boson.BosonOperatorTerm.copy) | /cpp_api.html#_CPPv4NK5cudaq10pro |
|     -   [(cudaq.                  | duct_opmlERK6sum_opI9HandlerTyE), |
| operators.fermion.FermionOperator |     [\[9\]](api/languages/cpp_a   |
|         attribute)](api/langu     | pi.html#_CPPv4NKR5cudaq10product_ |
| ages/python_api.html#cudaq.operat | opmlERK10product_opI9HandlerTyE), |
| ors.fermion.FermionOperator.copy) |     [\[10\]](api/language         |
|     -   [(cudaq.oper              | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| ators.fermion.FermionOperatorTerm | roduct_opmlERK15scalar_operator), |
|         attribute)](api/languages |     [\[11\]](api/languages/cpp_a  |
| /python_api.html#cudaq.operators. | pi.html#_CPPv4NKR5cudaq10product_ |
| fermion.FermionOperatorTerm.copy) | opmlERR10product_opI9HandlerTyE), |
|     -                             |     [\[12\]](api/language         |
|  [(cudaq.operators.MatrixOperator | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|         attribute)](              | roduct_opmlERR15scalar_operator), |
| api/languages/python_api.html#cud |     [\[13\]](api/languages/cpp_   |
| aq.operators.MatrixOperator.copy) | api.html#_CPPv4NO5cudaq10product_ |
|     -   [(c                       | opmlERK10product_opI9HandlerTyE), |
| udaq.operators.MatrixOperatorTerm |     [\[14\]](api/languag          |
|         attribute)](api/          | es/cpp_api.html#_CPPv4NO5cudaq10p |
| languages/python_api.html#cudaq.o | roduct_opmlERK15scalar_operator), |
| perators.MatrixOperatorTerm.copy) |     [\[15\]](api/languages/cpp_   |
|     -   [(                        | api.html#_CPPv4NO5cudaq10product_ |
| cudaq.operators.spin.SpinOperator | opmlERR10product_opI9HandlerTyE), |
|         attribute)](api           |     [\[16\]](api/langua           |
| /languages/python_api.html#cudaq. | ges/cpp_api.html#_CPPv4NO5cudaq10 |
| operators.spin.SpinOperator.copy) | product_opmlERR15scalar_operator) |
|     -   [(cuda                    | -                                 |
| q.operators.spin.SpinOperatorTerm |   [cudaq::product_op::operator\*= |
|         attribute)](api/lan       |     (C++                          |
| guages/python_api.html#cudaq.oper |     function)](api/languages/cpp  |
| ators.spin.SpinOperatorTerm.copy) | _api.html#_CPPv4N5cudaq10product_ |
| -   [count (cudaq.Resources       | opmLERK10product_opI9HandlerTyE), |
|                                   |     [\[1\]](api/langua            |
|   attribute)](api/languages/pytho | ges/cpp_api.html#_CPPv4N5cudaq10p |
| n_api.html#cudaq.Resources.count) | roduct_opmLERK15scalar_operator), |
|     -   [(cudaq.SampleResult      |     [\[2\]](api/languages/cp      |
|         a                         | p_api.html#_CPPv4N5cudaq10product |
| ttribute)](api/languages/python_a | _opmLERR10product_opI9HandlerTyE) |
| pi.html#cudaq.SampleResult.count) | -   [cudaq::product_op::operator+ |
| -   [count_controls               |     (C++                          |
|     (cudaq.Resources              |     function)](api/langu          |
|     attribu                       | ages/cpp_api.html#_CPPv4I0EN5cuda |
| te)](api/languages/python_api.htm | q10product_opplE6sum_opI1TERK15sc |
| l#cudaq.Resources.count_controls) | alar_operatorRK10product_opI1TE), |
| -   [count_instructions           |     [\[1\]](api/                  |
|                                   | languages/cpp_api.html#_CPPv4I0EN |
|   (cudaq.ptsbe.PTSBEExecutionData | 5cudaq10product_opplE6sum_opI1TER |
|     attribute)](api/languages/    | K15scalar_operatorRK6sum_opI1TE), |
| python_api.html#cudaq.ptsbe.PTSBE |     [\[2\]](api/langu             |
| ExecutionData.count_instructions) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [counts (cudaq.ObserveResult  | q10product_opplE6sum_opI1TERK15sc |
|     att                           | alar_operatorRR10product_opI1TE), |
| ribute)](api/languages/python_api |     [\[3\]](api/                  |
| .html#cudaq.ObserveResult.counts) | languages/cpp_api.html#_CPPv4I0EN |
|     -   [(cudaq.SampleResult      | 5cudaq10product_opplE6sum_opI1TER |
|         p                         | K15scalar_operatorRR6sum_opI1TE), |
| roperty)](api/languages/python_ap |     [\[4\]](api/langu             |
| i.html#cudaq.SampleResult.counts) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [csr_spmatrix (C++            | q10product_opplE6sum_opI1TERR15sc |
|     type)](api/languages/c        | alar_operatorRK10product_opI1TE), |
| pp_api.html#_CPPv412csr_spmatrix) |     [\[5\]](api/                  |
| -   cudaq                         | languages/cpp_api.html#_CPPv4I0EN |
|     -   [module](api/langua       | 5cudaq10product_opplE6sum_opI1TER |
| ges/python_api.html#module-cudaq) | R15scalar_operatorRK6sum_opI1TE), |
| -   [cudaq (C++                   |     [\[6\]](api/langu             |
|     type)](api/lan                | ages/cpp_api.html#_CPPv4I0EN5cuda |
| guages/cpp_api.html#_CPPv45cudaq) | q10product_opplE6sum_opI1TERR15sc |
| -   [cudaq.apply_noise() (in      | alar_operatorRR10product_opI1TE), |
|     module                        |     [\[7\]](api/                  |
|     cudaq)](api/languages/python_ | languages/cpp_api.html#_CPPv4I0EN |
| api.html#cudaq.cudaq.apply_noise) | 5cudaq10product_opplE6sum_opI1TER |
| -   cudaq.boson                   | R15scalar_operatorRR6sum_opI1TE), |
|     -   [module](api/languages/py |     [\[8\]](api/languages/cpp_a   |
| thon_api.html#module-cudaq.boson) | pi.html#_CPPv4NKR5cudaq10product_ |
| -   cudaq.fermion                 | opplERK10product_opI9HandlerTyE), |
|                                   |     [\[9\]](api/language          |
|   -   [module](api/languages/pyth | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| on_api.html#module-cudaq.fermion) | roduct_opplERK15scalar_operator), |
| -   cudaq.operators.custom        |     [\[10\]](api/languages/       |
|     -   [mo                       | cpp_api.html#_CPPv4NKR5cudaq10pro |
| dule](api/languages/python_api.ht | duct_opplERK6sum_opI9HandlerTyE), |
| ml#module-cudaq.operators.custom) |     [\[11\]](api/languages/cpp_a  |
| -   cudaq.spin                    | pi.html#_CPPv4NKR5cudaq10product_ |
|     -   [module](api/languages/p  | opplERR10product_opI9HandlerTyE), |
| ython_api.html#module-cudaq.spin) |     [\[12\]](api/language         |
| -   [cudaq::amplitude_damping     | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|     (C++                          | roduct_opplERR15scalar_operator), |
|     cla                           |     [\[13\]](api/languages/       |
| ss)](api/languages/cpp_api.html#_ | cpp_api.html#_CPPv4NKR5cudaq10pro |
| CPPv4N5cudaq17amplitude_dampingE) | duct_opplERR6sum_opI9HandlerTyE), |
| -                                 |     [\[                           |
| [cudaq::amplitude_damping_channel | 14\]](api/languages/cpp_api.html# |
|     (C++                          | _CPPv4NKR5cudaq10product_opplEv), |
|     class)](api                   |     [\[15\]](api/languages/cpp_   |
| /languages/cpp_api.html#_CPPv4N5c | api.html#_CPPv4NO5cudaq10product_ |
| udaq25amplitude_damping_channelE) | opplERK10product_opI9HandlerTyE), |
| -   [cudaq::amplitud              |     [\[16\]](api/languag          |
| e_damping_channel::num_parameters | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     (C++                          | roduct_opplERK15scalar_operator), |
|     member)](api/languages/cpp_a  |     [\[17\]](api/languages        |
| pi.html#_CPPv4N5cudaq25amplitude_ | /cpp_api.html#_CPPv4NO5cudaq10pro |
| damping_channel14num_parametersE) | duct_opplERK6sum_opI9HandlerTyE), |
| -   [cudaq::ampli                 |     [\[18\]](api/languages/cpp_   |
| tude_damping_channel::num_targets | api.html#_CPPv4NO5cudaq10product_ |
|     (C++                          | opplERR10product_opI9HandlerTyE), |
|     member)](api/languages/cp     |     [\[19\]](api/languag          |
| p_api.html#_CPPv4N5cudaq25amplitu | es/cpp_api.html#_CPPv4NO5cudaq10p |
| de_damping_channel11num_targetsE) | roduct_opplERR15scalar_operator), |
| -   [cudaq::AnalogRemoteRESTQPU   |     [\[20\]](api/languages        |
|     (C++                          | /cpp_api.html#_CPPv4NO5cudaq10pro |
|     class                         | duct_opplERR6sum_opI9HandlerTyE), |
| )](api/languages/cpp_api.html#_CP |     [                             |
| Pv4N5cudaq19AnalogRemoteRESTQPUE) | \[21\]](api/languages/cpp_api.htm |
| -   [cudaq::apply_noise (C++      | l#_CPPv4NO5cudaq10product_opplEv) |
|     function)](api/               | -   [cudaq::product_op::operator- |
| languages/cpp_api.html#_CPPv4I0Dp |     (C++                          |
| EN5cudaq11apply_noiseEvDpRR4Args) |     function)](api/langu          |
| -   [cudaq::async_result (C++     | ages/cpp_api.html#_CPPv4I0EN5cuda |
|     c                             | q10product_opmiE6sum_opI1TERK15sc |
| lass)](api/languages/cpp_api.html | alar_operatorRK10product_opI1TE), |
| #_CPPv4I0EN5cudaq12async_resultE) |     [\[1\]](api/                  |
| -   [cudaq::async_result::get     | languages/cpp_api.html#_CPPv4I0EN |
|     (C++                          | 5cudaq10product_opmiE6sum_opI1TER |
|     functi                        | K15scalar_operatorRK6sum_opI1TE), |
| on)](api/languages/cpp_api.html#_ |     [\[2\]](api/langu             |
| CPPv4N5cudaq12async_result3getEv) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [cudaq::async_sample_result   | q10product_opmiE6sum_opI1TERK15sc |
|     (C++                          | alar_operatorRR10product_opI1TE), |
|     type                          |     [\[3\]](api/                  |
| )](api/languages/cpp_api.html#_CP | languages/cpp_api.html#_CPPv4I0EN |
| Pv4N5cudaq19async_sample_resultE) | 5cudaq10product_opmiE6sum_opI1TER |
| -   [cudaq::BaseRemoteRESTQPU     | K15scalar_operatorRR6sum_opI1TE), |
|     (C++                          |     [\[4\]](api/langu             |
|     cla                           | ages/cpp_api.html#_CPPv4I0EN5cuda |
| ss)](api/languages/cpp_api.html#_ | q10product_opmiE6sum_opI1TERR15sc |
| CPPv4N5cudaq17BaseRemoteRESTQPUE) | alar_operatorRK10product_opI1TE), |
| -   [cudaq::bit_flip_channel (C++ |     [\[5\]](api/                  |
|     cl                            | languages/cpp_api.html#_CPPv4I0EN |
| ass)](api/languages/cpp_api.html# | 5cudaq10product_opmiE6sum_opI1TER |
| _CPPv4N5cudaq16bit_flip_channelE) | R15scalar_operatorRK6sum_opI1TE), |
| -   [cudaq:                       |     [\[6\]](api/langu             |
| :bit_flip_channel::num_parameters | ages/cpp_api.html#_CPPv4I0EN5cuda |
|     (C++                          | q10product_opmiE6sum_opI1TERR15sc |
|     member)](api/langua           | alar_operatorRR10product_opI1TE), |
| ges/cpp_api.html#_CPPv4N5cudaq16b |     [\[7\]](api/                  |
| it_flip_channel14num_parametersE) | languages/cpp_api.html#_CPPv4I0EN |
| -   [cud                          | 5cudaq10product_opmiE6sum_opI1TER |
| aq::bit_flip_channel::num_targets | R15scalar_operatorRR6sum_opI1TE), |
|     (C++                          |     [\[8\]](api/languages/cpp_a   |
|     member)](api/lan              | pi.html#_CPPv4NKR5cudaq10product_ |
| guages/cpp_api.html#_CPPv4N5cudaq | opmiERK10product_opI9HandlerTyE), |
| 16bit_flip_channel11num_targetsE) |     [\[9\]](api/language          |
| -   [cudaq::boson_handler (C++    | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|                                   | roduct_opmiERK15scalar_operator), |
|  class)](api/languages/cpp_api.ht |     [\[10\]](api/languages/       |
| ml#_CPPv4N5cudaq13boson_handlerE) | cpp_api.html#_CPPv4NKR5cudaq10pro |
| -   [cudaq::boson_op (C++         | duct_opmiERK6sum_opI9HandlerTyE), |
|     type)](api/languages/cpp_     |     [\[11\]](api/languages/cpp_a  |
| api.html#_CPPv4N5cudaq8boson_opE) | pi.html#_CPPv4NKR5cudaq10product_ |
| -   [cudaq::boson_op_term (C++    | opmiERR10product_opI9HandlerTyE), |
|                                   |     [\[12\]](api/language         |
|   type)](api/languages/cpp_api.ht | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| ml#_CPPv4N5cudaq13boson_op_termE) | roduct_opmiERR15scalar_operator), |
| -   [cudaq::CodeGenConfig (C++    |     [\[13\]](api/languages/       |
|                                   | cpp_api.html#_CPPv4NKR5cudaq10pro |
| struct)](api/languages/cpp_api.ht | duct_opmiERR6sum_opI9HandlerTyE), |
| ml#_CPPv4N5cudaq13CodeGenConfigE) |     [\[                           |
| -   [cudaq::commutation_relations | 14\]](api/languages/cpp_api.html# |
|     (C++                          | _CPPv4NKR5cudaq10product_opmiEv), |
|     struct)]                      |     [\[15\]](api/languages/cpp_   |
| (api/languages/cpp_api.html#_CPPv | api.html#_CPPv4NO5cudaq10product_ |
| 4N5cudaq21commutation_relationsE) | opmiERK10product_opI9HandlerTyE), |
| -   [cudaq::complex (C++          |     [\[16\]](api/languag          |
|     type)](api/languages/cpp      | es/cpp_api.html#_CPPv4NO5cudaq10p |
| _api.html#_CPPv4N5cudaq7complexE) | roduct_opmiERK15scalar_operator), |
| -   [cudaq::complex_matrix (C++   |     [\[17\]](api/languages        |
|                                   | /cpp_api.html#_CPPv4NO5cudaq10pro |
| class)](api/languages/cpp_api.htm | duct_opmiERK6sum_opI9HandlerTyE), |
| l#_CPPv4N5cudaq14complex_matrixE) |     [\[18\]](api/languages/cpp_   |
| -                                 | api.html#_CPPv4NO5cudaq10product_ |
|   [cudaq::complex_matrix::adjoint | opmiERR10product_opI9HandlerTyE), |
|     (C++                          |     [\[19\]](api/languag          |
|     function)](a                  | es/cpp_api.html#_CPPv4NO5cudaq10p |
| pi/languages/cpp_api.html#_CPPv4N | roduct_opmiERR15scalar_operator), |
| 5cudaq14complex_matrix7adjointEv) |     [\[20\]](api/languages        |
| -   [cudaq::                      | /cpp_api.html#_CPPv4NO5cudaq10pro |
| complex_matrix::diagonal_elements | duct_opmiERR6sum_opI9HandlerTyE), |
|     (C++                          |     [                             |
|     function)](api/languages      | \[21\]](api/languages/cpp_api.htm |
| /cpp_api.html#_CPPv4NK5cudaq14com | l#_CPPv4NO5cudaq10product_opmiEv) |
| plex_matrix17diagonal_elementsEi) | -   [cudaq::product_op::operator/ |
| -   [cudaq::complex_matrix::dump  |     (C++                          |
|     (C++                          |     function)](api/language       |
|     function)](api/language       | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| s/cpp_api.html#_CPPv4NK5cudaq14co | roduct_opdvERK15scalar_operator), |
| mplex_matrix4dumpERNSt7ostreamE), |     [\[1\]](api/language          |
|     [\[1\]]                       | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| (api/languages/cpp_api.html#_CPPv | roduct_opdvERR15scalar_operator), |
| 4NK5cudaq14complex_matrix4dumpEv) |     [\[2\]](api/languag           |
| -   [c                            | es/cpp_api.html#_CPPv4NO5cudaq10p |
| udaq::complex_matrix::eigenvalues | roduct_opdvERK15scalar_operator), |
|     (C++                          |     [\[3\]](api/langua            |
|     function)](api/lan            | ges/cpp_api.html#_CPPv4NO5cudaq10 |
| guages/cpp_api.html#_CPPv4NK5cuda | product_opdvERR15scalar_operator) |
| q14complex_matrix11eigenvaluesEv) | -                                 |
| -   [cu                           |    [cudaq::product_op::operator/= |
| daq::complex_matrix::eigenvectors |     (C++                          |
|     (C++                          |     function)](api/langu          |
|     function)](api/lang           | ages/cpp_api.html#_CPPv4N5cudaq10 |
| uages/cpp_api.html#_CPPv4NK5cudaq | product_opdVERK15scalar_operator) |
| 14complex_matrix12eigenvectorsEv) | -   [cudaq::product_op::operator= |
| -   [c                            |     (C++                          |
| udaq::complex_matrix::exponential |     function)](api/l              |
|     (C++                          | anguages/cpp_api.html#_CPPv4I00EN |
|     function)](api/la             | 5cudaq10product_opaSER10product_o |
| nguages/cpp_api.html#_CPPv4N5cuda | pI9HandlerTyERK10product_opI1TE), |
| q14complex_matrix11exponentialEv) |     [\[1\]](api/languages/cpp     |
| -                                 | _api.html#_CPPv4N5cudaq10product_ |
|  [cudaq::complex_matrix::identity | opaSERK10product_opI9HandlerTyE), |
|     (C++                          |     [\[2\]](api/languages/cp      |
|     function)](api/languages      | p_api.html#_CPPv4N5cudaq10product |
| /cpp_api.html#_CPPv4N5cudaq14comp | _opaSERR10product_opI9HandlerTyE) |
| lex_matrix8identityEKNSt6size_tE) | -                                 |
| -                                 |    [cudaq::product_op::operator== |
| [cudaq::complex_matrix::kronecker |     (C++                          |
|     (C++                          |     function)](api/languages/cpp  |
|     function)](api/lang           | _api.html#_CPPv4NK5cudaq10product |
| uages/cpp_api.html#_CPPv4I00EN5cu | _opeqERK10product_opI9HandlerTyE) |
| daq14complex_matrix9kroneckerE14c | -                                 |
| omplex_matrix8Iterable8Iterable), |  [cudaq::product_op::operator\[\] |
|     [\[1\]](api/l                 |     (C++                          |
| anguages/cpp_api.html#_CPPv4N5cud |     function)](ap                 |
| aq14complex_matrix9kroneckerERK14 | i/languages/cpp_api.html#_CPPv4NK |
| complex_matrixRK14complex_matrix) | 5cudaq10product_opixENSt6size_tE) |
| -   [cudaq::c                     | -                                 |
| omplex_matrix::minimal_eigenvalue |    [cudaq::product_op::product_op |
|     (C++                          |     (C++                          |
|     function)](api/languages/     |     f                             |
| cpp_api.html#_CPPv4NK5cudaq14comp | unction)](api/languages/cpp_api.h |
| lex_matrix18minimal_eigenvalueEv) | tml#_CPPv4I00EN5cudaq10product_op |
| -   [                             | 10product_opERK10product_opI1TE), |
| cudaq::complex_matrix::operator() |     [\[1\]]                       |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     function)](api/languages/cpp  | 4I00EN5cudaq10product_op10product |
| _api.html#_CPPv4N5cudaq14complex_ | _opERK10product_opI1TERKN14matrix |
| matrixclENSt6size_tENSt6size_tE), | _handler20commutation_behaviorE), |
|     [\[1\]](api/languages/cpp     |                                   |
| _api.html#_CPPv4NK5cudaq14complex |   [\[2\]](api/languages/cpp_api.h |
| _matrixclENSt6size_tENSt6size_tE) | tml#_CPPv4N5cudaq10product_op10pr |
| -   [                             | oduct_opENSt6size_tENSt6size_tE), |
| cudaq::complex_matrix::operator\* |     [\[3\]](api/languages/cp      |
|     (C++                          | p_api.html#_CPPv4N5cudaq10product |
|     function)](api/langua         | _op10product_opENSt7complexIdEE), |
| ges/cpp_api.html#_CPPv4N5cudaq14c |     [\[4\]](api/l                 |
| omplex_matrixmlEN14complex_matrix | anguages/cpp_api.html#_CPPv4N5cud |
| 10value_typeERK14complex_matrix), | aq10product_op10product_opERK10pr |
|     [\[1\]                        | oduct_opI9HandlerTyENSt6size_tE), |
| ](api/languages/cpp_api.html#_CPP |     [\[5\]](api/l                 |
| v4N5cudaq14complex_matrixmlERK14c | anguages/cpp_api.html#_CPPv4N5cud |
| omplex_matrixRK14complex_matrix), | aq10product_op10product_opERR10pr |
|                                   | oduct_opI9HandlerTyENSt6size_tE), |
|  [\[2\]](api/languages/cpp_api.ht |     [\[6\]](api/languages         |
| ml#_CPPv4N5cudaq14complex_matrixm | /cpp_api.html#_CPPv4N5cudaq10prod |
| lERK14complex_matrixRKNSt6vectorI | uct_op10product_opERR9HandlerTy), |
| N14complex_matrix10value_typeEEE) |     [\[7\]](ap                    |
| -                                 | i/languages/cpp_api.html#_CPPv4N5 |
| [cudaq::complex_matrix::operator+ | cudaq10product_op10product_opEd), |
|     (C++                          |     [\[8\]](a                     |
|     function                      | pi/languages/cpp_api.html#_CPPv4N |
| )](api/languages/cpp_api.html#_CP | 5cudaq10product_op10product_opEv) |
| Pv4N5cudaq14complex_matrixplERK14 | -   [cuda                         |
| complex_matrixRK14complex_matrix) | q::product_op::to_diagonal_matrix |
| -                                 |     (C++                          |
| [cudaq::complex_matrix::operator- |     function)](api/               |
|     (C++                          | languages/cpp_api.html#_CPPv4NK5c |
|     function                      | udaq10product_op18to_diagonal_mat |
| )](api/languages/cpp_api.html#_CP | rixENSt13unordered_mapINSt6size_t |
| Pv4N5cudaq14complex_matrixmiERK14 | ENSt7int64_tEEERKNSt13unordered_m |
| complex_matrixRK14complex_matrix) | apINSt6stringENSt7complexIdEEEEb) |
| -   [cu                           | -   [cudaq::product_op::to_matrix |
| daq::complex_matrix::operator\[\] |     (C++                          |
|     (C++                          |     funct                         |
|                                   | ion)](api/languages/cpp_api.html# |
|  function)](api/languages/cpp_api | _CPPv4NK5cudaq10product_op9to_mat |
| .html#_CPPv4N5cudaq14complex_matr | rixENSt13unordered_mapINSt6size_t |
| ixixERKNSt6vectorINSt6size_tEEE), | ENSt7int64_tEEERKNSt13unordered_m |
|     [\[1\]](api/languages/cpp_api | apINSt6stringENSt7complexIdEEEEb) |
| .html#_CPPv4NK5cudaq14complex_mat | -   [cu                           |
| rixixERKNSt6vectorINSt6size_tEEE) | daq::product_op::to_sparse_matrix |
| -   [cudaq::complex_matrix::power |     (C++                          |
|     (C++                          |     function)](ap                 |
|     function)]                    | i/languages/cpp_api.html#_CPPv4NK |
| (api/languages/cpp_api.html#_CPPv | 5cudaq10product_op16to_sparse_mat |
| 4N5cudaq14complex_matrix5powerEi) | rixENSt13unordered_mapINSt6size_t |
| -                                 | ENSt7int64_tEEERKNSt13unordered_m |
|  [cudaq::complex_matrix::set_zero | apINSt6stringENSt7complexIdEEEEb) |
|     (C++                          | -   [cudaq::product_op::to_string |
|     function)](ap                 |     (C++                          |
| i/languages/cpp_api.html#_CPPv4N5 |     function)](                   |
| cudaq14complex_matrix8set_zeroEv) | api/languages/cpp_api.html#_CPPv4 |
| -                                 | NK5cudaq10product_op9to_stringEv) |
| [cudaq::complex_matrix::to_string | -                                 |
|     (C++                          |  [cudaq::product_op::\~product_op |
|     function)](api/               |     (C++                          |
| languages/cpp_api.html#_CPPv4NK5c |     fu                            |
| udaq14complex_matrix9to_stringEv) | nction)](api/languages/cpp_api.ht |
| -   [                             | ml#_CPPv4N5cudaq10product_opD0Ev) |
| cudaq::complex_matrix::value_type | -   [cudaq::ptsbe (C++            |
|     (C++                          |     type)](api/languages/c        |
|     type)](api/                   | pp_api.html#_CPPv4N5cudaq5ptsbeE) |
| languages/cpp_api.html#_CPPv4N5cu | -   [cudaq::p                     |
| daq14complex_matrix10value_typeE) | tsbe::ConditionalSamplingStrategy |
| -   [cudaq::contrib (C++          |     (C++                          |
|     type)](api/languages/cpp      |     class)](api/languag           |
| _api.html#_CPPv4N5cudaq7contribE) | es/cpp_api.html#_CPPv4N5cudaq5pts |
| -                                 | be27ConditionalSamplingStrategyE) |
| [cudaq::contrib::amplitude_encode | -   [cudaq::ptsbe::C              |
|     (C++                          | onditionalSamplingStrategy::clone |
|     function)](api/language       |     (C++                          |
| s/cpp_api.html#_CPPv4N5cudaq7cont |                                   |
| rib16amplitude_encodeENSt4spanIKN |    function)](api/languages/cpp_a |
| St7complexIdEEEENSt7complexIdEE), | pi.html#_CPPv4NK5cudaq5ptsbe27Con |
|     [\[1\]](api/language          | ditionalSamplingStrategy5cloneEv) |
| s/cpp_api.html#_CPPv4N5cudaq7cont | -   [cuda                         |
| rib16amplitude_encodeENSt4spanIKN | q::ptsbe::ConditionalSamplingStra |
| St7complexIfEEEENSt7complexIdEE), | tegy::ConditionalSamplingStrategy |
|     [\[2\]                        |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     function)](api/lang           |
| v4N5cudaq7contrib16amplitude_enco | uages/cpp_api.html#_CPPv4N5cudaq5 |
| deENSt4spanIKdEENSt7complexIdEE), | ptsbe27ConditionalSamplingStrateg |
|     [\[3\]                        | y27ConditionalSamplingStrategyE19 |
| ](api/languages/cpp_api.html#_CPP | TrajectoryPredicateNSt8uint64_tE) |
| v4N5cudaq7contrib16amplitude_enco | -                                 |
| deENSt4spanIKfEENSt7complexIdEE), |   [cudaq::ptsbe::ConditionalSampl |
|                                   | ingStrategy::generateTrajectories |
| [\[4\]](api/languages/cpp_api.htm |     (C++                          |
| l#_CPPv4N5cudaq7contrib16amplitud |     function)](api/language       |
| e_encodeERK5stateNSt7complexIdEE) | s/cpp_api.html#_CPPv4NK5cudaq5pts |
| -                                 | be27ConditionalSamplingStrategy20 |
|   [cudaq::contrib::angular_encode | generateTrajectoriesENSt4spanIKN6 |
|     (C++                          | detail10NoisePointEEENSt6size_tE) |
|                                   | -   [cudaq::ptsbe::               |
|  function)](api/languages/cpp_api | ConditionalSamplingStrategy::name |
| .html#_CPPv4I0EN5cudaq7contrib14a |     (C++                          |
| ngular_encodeEvRR6KernelR10QuakeV |     function)](api/languages/cpp_ |
| alueNSt4spanIKdEE12RotationAxis), | api.html#_CPPv4NK5cudaq5ptsbe27Co |
|     [\[1\]](api/languages/cpp_api | nditionalSamplingStrategy4nameEv) |
| .html#_CPPv4I0EN5cudaq7contrib14a | -   [cudaq:                       |
| ngular_encodeEvRR6KernelR10QuakeV | :ptsbe::ConditionalSamplingStrate |
| alueR10QuakeValue12RotationAxis), | gy::\~ConditionalSamplingStrategy |
|                                   |     (C++                          |
|   [\[2\]](api/languages/cpp_api.h |     function)](api/languages/     |
| tml#_CPPv4I0EN5cudaq7contrib14ang | cpp_api.html#_CPPv4N5cudaq5ptsbe2 |
| ular_encodeEvRR6KernelR10QuakeVal | 7ConditionalSamplingStrategyD0Ev) |
| ueRKNSt6vectorIdEE12RotationAxis) | -                                 |
| -   [cudaq::contrib::draw (C++    | [cudaq::ptsbe::detail::NoisePoint |
|     function)                     |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     struct)](a                    |
| v4I0DpEN5cudaq7contrib4drawENSt6s | pi/languages/cpp_api.html#_CPPv4N |
| tringERR13QuantumKernelDpRR4Args) | 5cudaq5ptsbe6detail10NoisePointE) |
| -                                 | -   [cudaq::p                     |
| [cudaq::contrib::get_unitary_cmat | tsbe::detail::NoisePoint::channel |
|     (C++                          |     (C++                          |
|     function)](api/languages/cp   |     member)](api/langu            |
| p_api.html#_CPPv4I0DpEN5cudaq7con | ages/cpp_api.html#_CPPv4N5cudaq5p |
| trib16get_unitary_cmatE14complex_ | tsbe6detail10NoisePoint7channelE) |
| matrixRR13QuantumKernelDpRR4Args) | -   [cudaq::ptsbe::det            |
| -   [cudaq::contrib::RotationAxis | ail::NoisePoint::circuit_location |
|     (C++                          |     (C++                          |
|     enum)                         |     member)](api/languages/cpp_a  |
| ](api/languages/cpp_api.html#_CPP | pi.html#_CPPv4N5cudaq5ptsbe6detai |
| v4N5cudaq7contrib12RotationAxisE) | l10NoisePoint16circuit_locationE) |
| -                                 | -   [cudaq::p                     |
|  [cudaq::contrib::RotationAxis::X | tsbe::detail::NoisePoint::op_name |
|     (C++                          |     (C++                          |
|     enumerator)](                 |     member)](api/langu            |
| api/languages/cpp_api.html#_CPPv4 | ages/cpp_api.html#_CPPv4N5cudaq5p |
| N5cudaq7contrib12RotationAxis1XE) | tsbe6detail10NoisePoint7op_nameE) |
| -                                 | -   [cudaq::                      |
|  [cudaq::contrib::RotationAxis::Y | ptsbe::detail::NoisePoint::qubits |
|     (C++                          |     (C++                          |
|     enumerator)](                 |     member)](api/lang             |
| api/languages/cpp_api.html#_CPPv4 | uages/cpp_api.html#_CPPv4N5cudaq5 |
| N5cudaq7contrib12RotationAxis1YE) | ptsbe6detail10NoisePoint6qubitsE) |
| -                                 | -   [cudaq::                      |
|  [cudaq::contrib::RotationAxis::Z | ptsbe::ExhaustiveSamplingStrategy |
|     (C++                          |     (C++                          |
|     enumerator)](                 |     class)](api/langua            |
| api/languages/cpp_api.html#_CPPv4 | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| N5cudaq7contrib12RotationAxis1ZE) | sbe26ExhaustiveSamplingStrategyE) |
| -   [cudaq::cudaq_json (C++       | -   [cudaq::ptsbe::               |
|     class)](api/languages/cpp_api | ExhaustiveSamplingStrategy::clone |
| .html#_CPPv4N5cudaq10cudaq_jsonE) |     (C++                          |
| -   [cudaq::DefaultQPU (C++       |     function)](api/languages/cpp_ |
|     class)](api/languages/cpp_api | api.html#_CPPv4NK5cudaq5ptsbe26Ex |
| .html#_CPPv4N5cudaq10DefaultQPUE) | haustiveSamplingStrategy5cloneEv) |
| -   [cudaq::dem_from_kernel (C++  | -   [cu                           |
|     function)](api                | daq::ptsbe::ExhaustiveSamplingStr |
| /languages/cpp_api.html#_CPPv4I0D | ategy::ExhaustiveSamplingStrategy |
| pEN5cudaq15dem_from_kernelENSt6st |     (C++                          |
| ringERR13QuantumKernelDpRR4Args), |     function)](api/la             |
|     [                             | nguages/cpp_api.html#_CPPv4N5cuda |
| \[1\]](api/languages/cpp_api.html | q5ptsbe26ExhaustiveSamplingStrate |
| #_CPPv4I0DpEN5cudaq15dem_from_ker | gy26ExhaustiveSamplingStrategyEv) |
| nelENSt6stringERR13QuantumKernelP | -                                 |
| KN5cudaq11noise_modelEDpRR4Args), |    [cudaq::ptsbe::ExhaustiveSampl |
|     [\[2\]](api/languages/cp      | ingStrategy::generateTrajectories |
| p_api.html#_CPPv4I0DpEN5cudaq15de |     (C++                          |
| m_from_kernelENSt6stringERR13Quan |     function)](api/languag        |
| tumKernelPKN5cudaq11noise_modelER | es/cpp_api.html#_CPPv4NK5cudaq5pt |
| KN5cudaq11dem_optionsEDpRR4Args), | sbe26ExhaustiveSamplingStrategy20 |
|     [\[3\]](ap                    | generateTrajectoriesENSt4spanIKN6 |
| i/languages/cpp_api.html#_CPPv4I0 | detail10NoisePointEEENSt6size_tE) |
| DpEN5cudaq15dem_from_kernelENSt6s | -   [cudaq::ptsbe:                |
| tringERR13QuantumKernelPKN5cudaq1 | :ExhaustiveSamplingStrategy::name |
| 1noise_modelERKN5cudaq11dem_optio |     (C++                          |
| nsERN5cudaq15M2DSparseMatrixERN5c |     function)](api/languages/cpp  |
| udaq15M2OSparseMatrixEDpRR4Args), | _api.html#_CPPv4NK5cudaq5ptsbe26E |
|     [\[4\]](api/language          | xhaustiveSamplingStrategy4nameEv) |
| s/cpp_api.html#_CPPv4I0DpEN5cudaq | -   [cuda                         |
| 15dem_from_kernelENSt6stringERR13 | q::ptsbe::ExhaustiveSamplingStrat |
| QuantumKernelPKN5cudaq11noise_mod | egy::\~ExhaustiveSamplingStrategy |
| elERN5cudaq15M2DSparseMatrixERN5c |     (C++                          |
| udaq15M2OSparseMatrixEDpRR4Args), |     function)](api/languages      |
|     [\[5\]](api/languages/cpp_api | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
| .html#_CPPv4I0DpEN5cudaq15dem_fro | 26ExhaustiveSamplingStrategyD0Ev) |
| m_kernelENSt6stringERR13QuantumKe | -   [cuda                         |
| rnelRN5cudaq15M2DSparseMatrixERN5 | q::ptsbe::OrderedSamplingStrategy |
| cudaq15M2OSparseMatrixEDpRR4Args) |     (C++                          |
| -   [cudaq::dem_options (C++      |     class)](api/lan               |
|                                   | guages/cpp_api.html#_CPPv4N5cudaq |
|   struct)](api/languages/cpp_api. | 5ptsbe23OrderedSamplingStrategyE) |
| html#_CPPv4N5cudaq11dem_optionsE) | -   [cudaq::ptsb                  |
| -   [cudaq::d                     | e::OrderedSamplingStrategy::clone |
| em_options::allow_gauge_detectors |     (C++                          |
|     (C++                          |     function)](api/languages/c    |
|     member)](api/language         | pp_api.html#_CPPv4NK5cudaq5ptsbe2 |
| s/cpp_api.html#_CPPv4N5cudaq11dem | 3OrderedSamplingStrategy5cloneEv) |
| _options21allow_gauge_detectorsE) | -   [cudaq::ptsbe::OrderedSampl   |
| -   [cudaq::dem_options::appr     | ingStrategy::generateTrajectories |
| oximate_disjoint_errors_threshold |     (C++                          |
|     (C++                          |     function)](api/lang           |
|     memb                          | uages/cpp_api.html#_CPPv4NK5cudaq |
| er)](api/languages/cpp_api.html#_ | 5ptsbe23OrderedSamplingStrategy20 |
| CPPv4N5cudaq11dem_options37approx | generateTrajectoriesENSt4spanIKN6 |
| imate_disjoint_errors_thresholdE) | detail10NoisePointEEENSt6size_tE) |
| -   [cuda                         | -   [cudaq::pts                   |
| q::dem_options::block_decompositi | be::OrderedSamplingStrategy::name |
| on_from_introducing_remnant_edges |     (C++                          |
|     (C++                          |     function)](api/languages/     |
|     member)](api/lang             | cpp_api.html#_CPPv4NK5cudaq5ptsbe |
| uages/cpp_api.html#_CPPv4N5cudaq1 | 23OrderedSamplingStrategy4nameEv) |
| 1dem_options50block_decomposition | -                                 |
| _from_introducing_remnant_edgesE) |    [cudaq::ptsbe::OrderedSampling |
| -   [cud                          | Strategy::OrderedSamplingStrategy |
| aq::dem_options::decompose_errors |     (C++                          |
|     (C++                          |     function)](                   |
|     member)](api/lan              | api/languages/cpp_api.html#_CPPv4 |
| guages/cpp_api.html#_CPPv4N5cudaq | N5cudaq5ptsbe23OrderedSamplingStr |
| 11dem_options16decompose_errorsE) | ategy23OrderedSamplingStrategyEv) |
| -                                 | -                                 |
|   [cudaq::dem_options::fold_loops |  [cudaq::ptsbe::OrderedSamplingSt |
|     (C++                          | rategy::\~OrderedSamplingStrategy |
|     member)](a                    |     (C++                          |
| pi/languages/cpp_api.html#_CPPv4N |     function)](api/langua         |
| 5cudaq11dem_options10fold_loopsE) | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| -   [cudaq::dem_optio             | sbe23OrderedSamplingStrategyD0Ev) |
| ns::ignore_decomposition_failures | -   [cudaq::pts                   |
|     (C++                          | be::ProbabilisticSamplingStrategy |
|     member)](api/languages/cpp_ap |     (C++                          |
| i.html#_CPPv4N5cudaq11dem_options |     class)](api/languages         |
| 29ignore_decomposition_failuresE) | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
| -   [cudaq::dem_opt               | 29ProbabilisticSamplingStrategyE) |
| ions::return_measurement_matrices | -   [cudaq::ptsbe::Pro            |
|     (C++                          | babilisticSamplingStrategy::clone |
|     member)](api/languages/cpp_   |     (C++                          |
| api.html#_CPPv4N5cudaq11dem_optio |                                   |
| ns27return_measurement_matricesE) |  function)](api/languages/cpp_api |
| -   [cudaq::depolarization1 (C++  | .html#_CPPv4NK5cudaq5ptsbe29Proba |
|     c                             | bilisticSamplingStrategy5cloneEv) |
| lass)](api/languages/cpp_api.html | -                                 |
| #_CPPv4N5cudaq15depolarization1E) | [cudaq::ptsbe::ProbabilisticSampl |
| -   [cudaq::depolarization2 (C++  | ingStrategy::generateTrajectories |
|     c                             |     (C++                          |
| lass)](api/languages/cpp_api.html |     function)](api/languages/     |
| #_CPPv4N5cudaq15depolarization2E) | cpp_api.html#_CPPv4NK5cudaq5ptsbe |
| -   [cudaq:                       | 29ProbabilisticSamplingStrategy20 |
| :depolarization2::depolarization2 | generateTrajectoriesENSt4spanIKN6 |
|     (C++                          | detail10NoisePointEEENSt6size_tE) |
|     function)](api/languages/cp   | -   [cudaq::ptsbe::Pr             |
| p_api.html#_CPPv4N5cudaq15depolar | obabilisticSamplingStrategy::name |
| ization215depolarization2EK4real) |     (C++                          |
| -   [cudaq                        |                                   |
| ::depolarization2::num_parameters |   function)](api/languages/cpp_ap |
|     (C++                          | i.html#_CPPv4NK5cudaq5ptsbe29Prob |
|     member)](api/langu            | abilisticSamplingStrategy4nameEv) |
| ages/cpp_api.html#_CPPv4N5cudaq15 | -   [cudaq::p                     |
| depolarization214num_parametersE) | tsbe::ProbabilisticSamplingStrate |
| -   [cu                           | gy::ProbabilisticSamplingStrategy |
| daq::depolarization2::num_targets |     (C++                          |
|     (C++                          |     function)]                    |
|     member)](api/la               | (api/languages/cpp_api.html#_CPPv |
| nguages/cpp_api.html#_CPPv4N5cuda | 4N5cudaq5ptsbe29ProbabilisticSamp |
| q15depolarization211num_targetsE) | lingStrategy29ProbabilisticSampli |
| -                                 | ngStrategyENSt8optionalINSt8uint6 |
|    [cudaq::depolarization_channel | 4_tEEENSt8optionalINSt6size_tEEE) |
|     (C++                          | -   [cudaq::pts                   |
|     class)](                      | be::ProbabilisticSamplingStrategy |
| api/languages/cpp_api.html#_CPPv4 | ::\~ProbabilisticSamplingStrategy |
| N5cudaq22depolarization_channelE) |     (C++                          |
| -   [cudaq::depol                 |     function)](api/languages/cp   |
| arization_channel::num_parameters | p_api.html#_CPPv4N5cudaq5ptsbe29P |
|     (C++                          | robabilisticSamplingStrategyD0Ev) |
|     member)](api/languages/cp     | -                                 |
| p_api.html#_CPPv4N5cudaq22depolar | [cudaq::ptsbe::PTSBEExecutionData |
| ization_channel14num_parametersE) |     (C++                          |
| -   [cudaq::de                    |     struct)](ap                   |
| polarization_channel::num_targets | i/languages/cpp_api.html#_CPPv4N5 |
|     (C++                          | cudaq5ptsbe18PTSBEExecutionDataE) |
|     member)](api/languages        | -   [cudaq::ptsbe::PTSBE          |
| /cpp_api.html#_CPPv4N5cudaq22depo | ExecutionData::count_instructions |
| larization_channel11num_targetsE) |     (C++                          |
| -   [cudaq::detail (C++           |     function)](api/l              |
|     type)](api/languages/cp       | anguages/cpp_api.html#_CPPv4NK5cu |
| p_api.html#_CPPv4N5cudaq6detailE) | daq5ptsbe18PTSBEExecutionData18co |
| -   [cudaq::detail::future (C++   | unt_instructionsE20TraceInstructi |
|                                   | onTypeNSt8optionalINSt6stringEEE) |
|   class)](api/languages/cpp_api.h | -   [cudaq::ptsbe::P              |
| tml#_CPPv4N5cudaq6detail6futureE) | TSBEExecutionData::get_trajectory |
| -                                 |     (C++                          |
|    [cudaq::detail::future::future |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     functi                        | Pv4NK5cudaq5ptsbe18PTSBEExecution |
| on)](api/languages/cpp_api.html#_ | Data14get_trajectoryENSt6size_tE) |
| CPPv4N5cudaq6detail6future6future | -   [cudaq::ptsbe:                |
| ERNSt6vectorI3JobEERNSt6stringERN | :PTSBEExecutionData::instructions |
| St3mapINSt6stringENSt6stringEEE), |     (C++                          |
|     [\[1\]](api/lan               |     member)](api/languages/cp     |
| guages/cpp_api.html#_CPPv4N5cudaq | p_api.html#_CPPv4N5cudaq5ptsbe18P |
| 6detail6future6futureERR6future), | TSBEExecutionData12instructionsE) |
|     [\[2\]                        | -   [cudaq::ptsbe:                |
| ](api/languages/cpp_api.html#_CPP | :PTSBEExecutionData::trajectories |
| v4N5cudaq6detail6future6futureEv) |     (C++                          |
| -   [c                            |     member)](api/languages/cp     |
| udaq::detail::kernel_builder_base | p_api.html#_CPPv4N5cudaq5ptsbe18P |
|     (C++                          | TSBEExecutionData12trajectoriesE) |
|     class)](api/                  | -   [cudaq::ptsbe::PTSBEOptions   |
| languages/cpp_api.html#_CPPv4N5cu |     (C++                          |
| daq6detail19kernel_builder_baseE) |     struc                         |
| -   [cudaq::detail::              | t)](api/languages/cpp_api.html#_C |
| kernel_builder_base::operator\<\< | PPv4N5cudaq5ptsbe12PTSBEOptionsE) |
|     (C++                          | -   [cudaq::ptsbe::PTSB           |
|     function)](api/langu          | EOptions::include_sequential_data |
| ages/cpp_api.html#_CPPv4N5cudaq6d |     (C++                          |
| etail19kernel_builder_baselsERNSt |                                   |
| 7ostreamERK19kernel_builder_base) |    member)](api/languages/cpp_api |
| -                                 | .html#_CPPv4N5cudaq5ptsbe12PTSBEO |
| [cudaq::detail::KernelBuilderType | ptions23include_sequential_dataE) |
|     (C++                          | -   [cudaq::ptsbe::PT             |
|     class)](ap                    | SBEOptions::last_qubit_batch_size |
| i/languages/cpp_api.html#_CPPv4N5 |     (C++                          |
| cudaq6detail17KernelBuilderTypeE) |     member)](api/languages/cpp_a  |
| -   [cudaq::                      | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
| detail::KernelBuilderType::create | EOptions21last_qubit_batch_sizeE) |
|     (C++                          | -   [cudaq::ptsbe::PTSBEOp        |
|     function                      | tions::last_qubit_batch_threshold |
| )](api/languages/cpp_api.html#_CP |     (C++                          |
| Pv4N5cudaq6detail17KernelBuilderT |                                   |
| ype6createEPN4mlir11MLIRContextE) | member)](api/languages/cpp_api.ht |
| -   [cudaq::detail::Ker           | ml#_CPPv4N5cudaq5ptsbe12PTSBEOpti |
| nelBuilderType::KernelBuilderType | ons26last_qubit_batch_thresholdE) |
|     (C++                          | -   [cudaq::ptsb                  |
|     function)](api/lan            | e::PTSBEOptions::max_trajectories |
| guages/cpp_api.html#_CPPv4N5cudaq |     (C++                          |
| 6detail17KernelBuilderType17Kerne |     member)](api/languages/       |
| lBuilderTypeERRNSt8functionIFN4ml | cpp_api.html#_CPPv4N5cudaq5ptsbe1 |
| ir4TypeEPN4mlir11MLIRContextEEEE) | 2PTSBEOptions16max_trajectoriesE) |
| -   [cudaq::detector (C++         | -   [cudaq::                      |
|     function)](api                | ptsbe::PTSBEOptions::proportional |
| /languages/cpp_api.html#_CPPv4IDp |     (C++                          |
| EN5cudaq8detectorEvDpRR8MeasArgs) |     member)](api/langua           |
| -   [cudaq::detectors (C++        | ges/cpp_api.html#_CPPv4N5cudaq5pt |
|     function)](api/languages/c    | sbe12PTSBEOptions12proportionalE) |
| pp_api.html#_CPPv4N5cudaq9detecto | -   [cudaq::ptsbe                 |
| rsERKNSt6vectorI14measure_resultE | ::PTSBEOptions::qubit_batch_sizes |
| ERKNSt6vectorI14measure_resultEE) |     (C++                          |
| -   [cudaq::diag_matrix_callback  |     member)](api/languages/c      |
|     (C++                          | pp_api.html#_CPPv4N5cudaq5ptsbe12 |
|     class)                        | PTSBEOptions17qubit_batch_sizesE) |
| ](api/languages/cpp_api.html#_CPP | -   [cudaq::ptsbe::PT             |
| v4N5cudaq20diag_matrix_callbackE) | SBEOptions::return_execution_data |
| -   [cudaq::dyn (C++              |     (C++                          |
|     member)](api/languages        |     member)](api/languages/cpp_a  |
| /cpp_api.html#_CPPv4N5cudaq3dynE) | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
| -   [cudaq::ExecutionContext (C++ | EOptions21return_execution_dataE) |
|     cl                            | -   [cudaq::pts                   |
| ass)](api/languages/cpp_api.html# | be::PTSBEOptions::shot_allocation |
| _CPPv4N5cudaq16ExecutionContextE) |     (C++                          |
| -   [cudaq:                       |     member)](api/languages        |
| :ExecutionContext::batchIteration | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
|     (C++                          | 12PTSBEOptions15shot_allocationE) |
|     member)](api/langua           | -   [cudaq::ptsbe::PT             |
| ges/cpp_api.html#_CPPv4N5cudaq16E | SBEOptions::shots_per_qubit_batch |
| xecutionContext14batchIterationE) |     (C++                          |
| -   [cudaq::E                     |     member)](api/languages/cpp_a  |
| xecutionContext::canHandleObserve | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
|     (C++                          | EOptions21shots_per_qubit_batchE) |
|     member)](api/language         | -   [cud                          |
| s/cpp_api.html#_CPPv4N5cudaq16Exe | aq::ptsbe::PTSBEOptions::strategy |
| cutionContext16canHandleObserveE) |     (C++                          |
| -   [cudaq::Executio              |     member)](api/l                |
| nContext::deferredKernelException | anguages/cpp_api.html#_CPPv4N5cud |
|     (C++                          | aq5ptsbe12PTSBEOptions8strategyE) |
|     member)](api/languages/cpp_a  | -   [cudaq::ptsbe::PTSBETrace     |
| pi.html#_CPPv4N5cudaq16ExecutionC |     (C++                          |
| ontext23deferredKernelExceptionE) |     t                             |
| -   [cudaq::E                     | ype)](api/languages/cpp_api.html# |
| xecutionContext::ExecutionContext | _CPPv4N5cudaq5ptsbe10PTSBETraceE) |
|     (C++                          | -   [                             |
|     func                          | cudaq::ptsbe::PTSSamplingStrategy |
| tion)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq16ExecutionContext1 |     class)](api                   |
| 6ExecutionContextERKNSt6stringE), | /languages/cpp_api.html#_CPPv4N5c |
|     [\[1\]](api/languages/        | udaq5ptsbe19PTSSamplingStrategyE) |
| cpp_api.html#_CPPv4N5cudaq16Execu | -   [cudaq::                      |
| tionContext16ExecutionContextERKN | ptsbe::PTSSamplingStrategy::clone |
| St6stringENSt6size_tENSt6size_tE) |     (C++                          |
| -   [cudaq::Execu                 |     function)](api/languag        |
| tionContext::explicitMeasurements | es/cpp_api.html#_CPPv4NK5cudaq5pt |
|     (C++                          | sbe19PTSSamplingStrategy5cloneEv) |
|     member)](api/languages/cp     | -   [cudaq::ptsbe::PTSSampl       |
| p_api.html#_CPPv4N5cudaq16Executi | ingStrategy::generateTrajectories |
| onContext20explicitMeasurementsE) |     (C++                          |
| -   [cudaq::ExecutionContext      |     function)](api/               |
| ::hasConditionalsOnMeasureResults | languages/cpp_api.html#_CPPv4NK5c |
|     (C++                          | udaq5ptsbe19PTSSamplingStrategy20 |
|     mem                           | generateTrajectoriesENSt4spanIKN6 |
| ber)](api/languages/cpp_api.html# | detail10NoisePointEEENSt6size_tE) |
| _CPPv4N5cudaq16ExecutionContext31 | -   [cudaq:                       |
| hasConditionalsOnMeasureResultsE) | :ptsbe::PTSSamplingStrategy::name |
| -   [cudaq:                       |     (C++                          |
| :ExecutionContext::inKernelLaunch |     function)](api/langua         |
|     (C++                          | ges/cpp_api.html#_CPPv4NK5cudaq5p |
|     member)](api/langua           | tsbe19PTSSamplingStrategy4nameEv) |
| ges/cpp_api.html#_CPPv4N5cudaq16E | -   [cudaq::ptsbe::PTSSampli      |
| xecutionContext14inKernelLaunchE) | ngStrategy::\~PTSSamplingStrategy |
| -   [cu                           |     (C++                          |
| daq::ExecutionContext::kernelName |     function)](api/la             |
|     (C++                          | nguages/cpp_api.html#_CPPv4N5cuda |
|     member)](api/la               | q5ptsbe19PTSSamplingStrategyD0Ev) |
| nguages/cpp_api.html#_CPPv4N5cuda | -   [cudaq::ptsbe::sample (C++    |
| q16ExecutionContext10kernelNameE) |                                   |
| -   [cud                          |  function)](api/languages/cpp_api |
| aq::ExecutionContext::kernelTrace | .html#_CPPv4I0DpEN5cudaq5ptsbe6sa |
|     (C++                          | mpleE13sample_resultRK14sample_op |
|     member)](api/lan              | tionsRR13QuantumKernelDpRR4Args), |
| guages/cpp_api.html#_CPPv4N5cudaq |     [\[1\]](api                   |
| 16ExecutionContext11kernelTraceE) | /languages/cpp_api.html#_CPPv4I0D |
| -                                 | pEN5cudaq5ptsbe6sampleE13sample_r |
|    [cudaq::ExecutionContext::name | esultRKN5cudaq11noise_modelENSt6s |
|     (C++                          | ize_tERR13QuantumKernelDpRR4Args) |
|     member)]                      | -   [cudaq::ptsbe::sample_async   |
| (api/languages/cpp_api.html#_CPPv |     (C++                          |
| 4N5cudaq16ExecutionContext4nameE) |     function)](a                  |
| -   [cu                           | pi/languages/cpp_api.html#_CPPv4I |
| daq::ExecutionContext::noiseModel | 0DpEN5cudaq5ptsbe12sample_asyncE1 |
|     (C++                          | 9async_sample_resultRK14sample_op |
|     member)](api/la               | tionsRR13QuantumKernelDpRR4Args), |
| nguages/cpp_api.html#_CPPv4N5cuda |     [\[1\]](api/languages/cp      |
| q16ExecutionContext10noiseModelE) | p_api.html#_CPPv4I0DpEN5cudaq5pts |
| -   [cudaq::Exe                   | be12sample_asyncE19async_sample_r |
| cutionContext::numberTrajectories | esultRKN5cudaq11noise_modelENSt6s |
|     (C++                          | ize_tERR13QuantumKernelDpRR4Args) |
|     member)](api/languages/       | -   [cudaq::ptsbe::sample_options |
| cpp_api.html#_CPPv4N5cudaq16Execu |     (C++                          |
| tionContext18numberTrajectoriesE) |     struct)                       |
| -                                 | ](api/languages/cpp_api.html#_CPP |
|   [cudaq::ExecutionContext::qpuId | v4N5cudaq5ptsbe14sample_optionsE) |
|     (C++                          | -   [cudaq::ptsbe::sample_result  |
|     member)](                     |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     class                         |
| N5cudaq16ExecutionContext5qpuIdE) | )](api/languages/cpp_api.html#_CP |
| -   [cudaq                        | Pv4N5cudaq5ptsbe13sample_resultE) |
| ::ExecutionContext::registerNames | -   [cudaq::pts                   |
|     (C++                          | be::sample_result::execution_data |
|     member)](api/langu            |     (C++                          |
| ages/cpp_api.html#_CPPv4N5cudaq16 |     function)](api/languages/c    |
| ExecutionContext13registerNamesE) | pp_api.html#_CPPv4NK5cudaq5ptsbe1 |
| -                                 | 3sample_result14execution_dataEv) |
|   [cudaq::ExecutionContext::shots | -   [cudaq::ptsbe::               |
|     (C++                          | sample_result::has_execution_data |
|     member)](                     |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |                                   |
| N5cudaq16ExecutionContext5shotsE) |    function)](api/languages/cpp_a |
| -   [cudaq::                      | pi.html#_CPPv4NK5cudaq5ptsbe13sam |
| ExecutionContext::simulationState | ple_result18has_execution_dataEv) |
|     (C++                          | -   [cudaq::pt                    |
|     member)](api/languag          | sbe::sample_result::sample_result |
| es/cpp_api.html#_CPPv4N5cudaq16Ex |     (C++                          |
| ecutionContext15simulationStateE) |     function)](api/l              |
| -                                 | anguages/cpp_api.html#_CPPv4N5cud |
|    [cudaq::ExecutionContext::spin | aq5ptsbe13sample_result13sample_r |
|     (C++                          | esultERRN5cudaq13sample_resultE), |
|     member)]                      |                                   |
| (api/languages/cpp_api.html#_CPPv |  [\[1\]](api/languages/cpp_api.ht |
| 4N5cudaq16ExecutionContext4spinE) | ml#_CPPv4N5cudaq5ptsbe13sample_re |
| -   [cudaq::                      | sult13sample_resultERRN5cudaq13sa |
| ExecutionContext::totalIterations | mple_resultE18PTSBEExecutionData) |
|     (C++                          | -   [cudaq::ptsbe::               |
|     member)](api/languag          | sample_result::set_execution_data |
| es/cpp_api.html#_CPPv4N5cudaq16Ex |     (C++                          |
| ecutionContext15totalIterationsE) |     function)](api/               |
| -   [cudaq::ExecutionResult (C++  | languages/cpp_api.html#_CPPv4N5cu |
|     st                            | daq5ptsbe13sample_result18set_exe |
| ruct)](api/languages/cpp_api.html | cution_dataE18PTSBEExecutionData) |
| #_CPPv4N5cudaq15ExecutionResultE) | -   [cud                          |
| -   [cud                          | aq::ptsbe::ShotAllocationStrategy |
| aq::ExecutionResult::appendResult |     (C++                          |
|     (C++                          |     struct)](using                |
|     functio                       | /examples/ptsbe.html#_CPPv4N5cuda |
| n)](api/languages/cpp_api.html#_C | q5ptsbe22ShotAllocationStrategyE) |
| PPv4N5cudaq15ExecutionResult12app | -   [cudaq::ptsbe::ShotAllocatio  |
| endResultENSt6stringENSt6size_tE) | nStrategy::ShotAllocationStrategy |
| -   [cu                           |     (C++                          |
| daq::ExecutionResult::deserialize |     function)                     |
|     (C++                          | ](using/examples/ptsbe.html#_CPPv |
|     function)                     | 4N5cudaq5ptsbe22ShotAllocationStr |
| ](api/languages/cpp_api.html#_CPP | ategy22ShotAllocationStrategyE4Ty |
| v4N5cudaq15ExecutionResult11deser | pedNSt8optionalINSt8uint64_tEEE), |
| ializeERNSt6vectorINSt6size_tEEE) |     [\[1\                         |
| -   [cudaq:                       | ]](using/examples/ptsbe.html#_CPP |
| :ExecutionResult::ExecutionResult | v4N5cudaq5ptsbe22ShotAllocationSt |
|     (C++                          | rategy22ShotAllocationStrategyEv) |
|     functio                       | -   [cudaq::pt                    |
| n)](api/languages/cpp_api.html#_C | sbe::ShotAllocationStrategy::Type |
| PPv4N5cudaq15ExecutionResult15Exe |     (C++                          |
| cutionResultE16CountsDictionary), |     enum)](using/exam             |
|     [\[1\]](api/lan               | ples/ptsbe.html#_CPPv4N5cudaq5pts |
| guages/cpp_api.html#_CPPv4N5cudaq | be22ShotAllocationStrategy4TypeE) |
| 15ExecutionResult15ExecutionResul | -   [cudaq::ptsbe::ShotAllocatio  |
| tE16CountsDictionaryNSt6stringE), | nStrategy::Type::HIGH_WEIGHT_BIAS |
|     [\[2\                         |     (C++                          |
| ]](api/languages/cpp_api.html#_CP |     enumerat                      |
| Pv4N5cudaq15ExecutionResult15Exec | or)](using/examples/ptsbe.html#_C |
| utionResultE16CountsDictionaryd), | PPv4N5cudaq5ptsbe22ShotAllocation |
|                                   | Strategy4Type16HIGH_WEIGHT_BIASE) |
|    [\[3\]](api/languages/cpp_api. | -   [cudaq::ptsbe::ShotAllocati   |
| html#_CPPv4N5cudaq15ExecutionResu | onStrategy::Type::LOW_WEIGHT_BIAS |
| lt15ExecutionResultENSt6stringE), |     (C++                          |
|     [\[4\                         |     enumera                       |
| ]](api/languages/cpp_api.html#_CP | tor)](using/examples/ptsbe.html#_ |
| Pv4N5cudaq15ExecutionResult15Exec | CPPv4N5cudaq5ptsbe22ShotAllocatio |
| utionResultERK15ExecutionResult), | nStrategy4Type15LOW_WEIGHT_BIASE) |
|     [\[5\                         | -   [cudaq::ptsbe::ShotAlloc      |
| ]](api/languages/cpp_api.html#_CP | ationStrategy::Type::PROPORTIONAL |
| Pv4N5cudaq15ExecutionResult15Exec |     (C++                          |
| utionResultERR15ExecutionResult), |     enum                          |
|     [\[6\]](api/language          | erator)](using/examples/ptsbe.htm |
| s/cpp_api.html#_CPPv4N5cudaq15Exe | l#_CPPv4N5cudaq5ptsbe22ShotAlloca |
| cutionResult15ExecutionResultEd), | tionStrategy4Type12PROPORTIONALE) |
|     [\[7\]](api/languag           | -   [cudaq::ptsbe::Shot           |
| es/cpp_api.html#_CPPv4N5cudaq15Ex | AllocationStrategy::Type::UNIFORM |
| ecutionResult15ExecutionResultEv) |     (C++                          |
| -   [                             |                                   |
| cudaq::ExecutionResult::operator= |   enumerator)](using/examples/pts |
|     (C++                          | be.html#_CPPv4N5cudaq5ptsbe22Shot |
|     function)](api/languages/c    | AllocationStrategy4Type7UNIFORME) |
| pp_api.html#_CPPv4N5cudaq15Execut | -                                 |
| ionResultaSERK15ExecutionResult), |   [cudaq::ptsbe::TraceInstruction |
|     [\[1\]](api/languages/        |     (C++                          |
| cpp_api.html#_CPPv4N5cudaq15Execu |     struct)](                     |
| tionResultaSERR15ExecutionResult) | api/languages/cpp_api.html#_CPPv4 |
| -   [c                            | N5cudaq5ptsbe16TraceInstructionE) |
| udaq::ExecutionResult::operator== | -   [cudaq:                       |
|     (C++                          | :ptsbe::TraceInstruction::channel |
|     function)](api/languages/c    |     (C++                          |
| pp_api.html#_CPPv4NK5cudaq15Execu |     member)](api/lang             |
| tionResulteqERK15ExecutionResult) | uages/cpp_api.html#_CPPv4N5cudaq5 |
| -   [cud                          | ptsbe16TraceInstruction7channelE) |
| aq::ExecutionResult::registerName | -   [cudaq::                      |
|     (C++                          | ptsbe::TraceInstruction::controls |
|     member)](api/lan              |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     member)](api/langu            |
| 15ExecutionResult12registerNameE) | ages/cpp_api.html#_CPPv4N5cudaq5p |
| -   [cudaq                        | tsbe16TraceInstruction8controlsE) |
| ::ExecutionResult::sequentialData | -   [cud                          |
|     (C++                          | aq::ptsbe::TraceInstruction::name |
|     member)](api/langu            |     (C++                          |
| ages/cpp_api.html#_CPPv4N5cudaq15 |     member)](api/l                |
| ExecutionResult14sequentialDataE) | anguages/cpp_api.html#_CPPv4N5cud |
| -   [                             | aq5ptsbe16TraceInstruction4nameE) |
| cudaq::ExecutionResult::serialize | -   [cudaq                        |
|     (C++                          | ::ptsbe::TraceInstruction::params |
|     function)](api/l              |     (C++                          |
| anguages/cpp_api.html#_CPPv4NK5cu |     member)](api/lan              |
| daq15ExecutionResult9serializeEv) | guages/cpp_api.html#_CPPv4N5cudaq |
| -   [cudaq::fermion_handler (C++  | 5ptsbe16TraceInstruction6paramsE) |
|     c                             | -   [cudaq:                       |
| lass)](api/languages/cpp_api.html | :ptsbe::TraceInstruction::targets |
| #_CPPv4N5cudaq15fermion_handlerE) |     (C++                          |
| -   [cudaq::fermion_op (C++       |     member)](api/lang             |
|     type)](api/languages/cpp_api  | uages/cpp_api.html#_CPPv4N5cudaq5 |
| .html#_CPPv4N5cudaq10fermion_opE) | ptsbe16TraceInstruction7targetsE) |
| -   [cudaq::fermion_op_term (C++  | -   [cudaq::ptsbe::T              |
|                                   | raceInstruction::TraceInstruction |
| type)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq15fermion_op_termE) |                                   |
| -   [cudaq::FermioniqQPU (C++     |   function)](api/languages/cpp_ap |
|                                   | i.html#_CPPv4N5cudaq5ptsbe16Trace |
|   class)](api/languages/cpp_api.h | Instruction16TraceInstructionE20T |
| tml#_CPPv4N5cudaq12FermioniqQPUE) | raceInstructionTypeNSt6stringENSt |
| -   [cudaq::get_state (C++        | 6vectorINSt6size_tEEENSt6vectorIN |
|                                   | St6size_tEEENSt6vectorIdEENSt8opt |
|    function)](api/languages/cpp_a | ionalIN5cudaq13kraus_channelEEE), |
| pi.html#_CPPv4I0DpEN5cudaq9get_st |     [\[1\]](api/languages/cpp_a   |
| ateEDaRR13QuantumKernelDpRR4Args) | pi.html#_CPPv4N5cudaq5ptsbe16Trac |
| -   [cudaq::GPUEmulatedQPU (C++   | eInstruction16TraceInstructionEv) |
|                                   | -   [cud                          |
| class)](api/languages/cpp_api.htm | aq::ptsbe::TraceInstruction::type |
| l#_CPPv4N5cudaq14GPUEmulatedQPUE) |     (C++                          |
| -   [cudaq::gradient (C++         |     member)](api/l                |
|     class)](api/languages/cpp_    | anguages/cpp_api.html#_CPPv4N5cud |
| api.html#_CPPv4N5cudaq8gradientE) | aq5ptsbe16TraceInstruction4typeE) |
| -   [cudaq::gradient::clone (C++  | -   [c                            |
|     fun                           | udaq::ptsbe::TraceInstructionType |
| ction)](api/languages/cpp_api.htm |     (C++                          |
| l#_CPPv4N5cudaq8gradient5cloneEv) |     enum)](api/                   |
| -   [cudaq::gradient::compute     | languages/cpp_api.html#_CPPv4N5cu |
|     (C++                          | daq5ptsbe20TraceInstructionTypeE) |
|     function)](api/language       | -   [cudaq::                      |
| s/cpp_api.html#_CPPv4N5cudaq8grad | ptsbe::TraceInstructionType::Gate |
| ient7computeERKNSt6vectorIdEERKNS |     (C++                          |
| t8functionIFdNSt6vectorIdEEEEEd), |     enumerator)](api/langu        |
|     [\[1\]](ap                    | ages/cpp_api.html#_CPPv4N5cudaq5p |
| i/languages/cpp_api.html#_CPPv4N5 | tsbe20TraceInstructionType4GateE) |
| cudaq8gradient7computeERKNSt6vect | -   [cudaq::ptsbe::               |
| orIdEERNSt6vectorIdEERK7spin_opd) | TraceInstructionType::Measurement |
| -   [cudaq::gradient::gradient    |     (C++                          |
|     (C++                          |                                   |
|     function)](api/lang           |    enumerator)](api/languages/cpp |
| uages/cpp_api.html#_CPPv4I00EN5cu | _api.html#_CPPv4N5cudaq5ptsbe20Tr |
| daq8gradient8gradientER7KernelT), | aceInstructionType11MeasurementE) |
|                                   | -   [cudaq::p                     |
|    [\[1\]](api/languages/cpp_api. | tsbe::TraceInstructionType::Noise |
| html#_CPPv4I00EN5cudaq8gradient8g |     (C++                          |
| radientER7KernelTRR10ArgsMapper), |     enumerator)](api/langua       |
|     [\[2\                         | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| ]](api/languages/cpp_api.html#_CP | sbe20TraceInstructionType5NoiseE) |
| Pv4I00EN5cudaq8gradient8gradientE | -   [                             |
| RR13QuantumKernelRR10ArgsMapper), | cudaq::ptsbe::TrajectoryPredicate |
|     [\[3                          |     (C++                          |
| \]](api/languages/cpp_api.html#_C |     type)](api                    |
| PPv4N5cudaq8gradient8gradientERRN | /languages/cpp_api.html#_CPPv4N5c |
| St8functionIFvNSt6vectorIdEEEEE), | udaq5ptsbe19TrajectoryPredicateE) |
|     [\[                           | -   [cudaq::QPU (C++              |
| 4\]](api/languages/cpp_api.html#_ |     class)](api/languages         |
| CPPv4N5cudaq8gradient8gradientEv) | /cpp_api.html#_CPPv4N5cudaq3QPUE) |
| -   [cudaq::gradient::setArgs     | -   [cudaq::QPU::beginExecution   |
|     (C++                          |     (C++                          |
|     fu                            |     function                      |
| nction)](api/languages/cpp_api.ht | )](api/languages/cpp_api.html#_CP |
| ml#_CPPv4I0DpEN5cudaq8gradient7se | Pv4N5cudaq3QPU14beginExecutionEv) |
| tArgsEvR13QuantumKernelDpRR4Args) | -   [cuda                         |
| -   [cudaq::gradient::setKernel   | q::QPU::configureExecutionContext |
|     (C++                          |     (C++                          |
|     function)](api/languages/c    |     funct                         |
| pp_api.html#_CPPv4I0EN5cudaq8grad | ion)](api/languages/cpp_api.html# |
| ient9setKernelEvR13QuantumKernel) | _CPPv4NK5cudaq3QPU25configureExec |
| -   [cud                          | utionContextER16ExecutionContext) |
| aq::gradients::central_difference | -   [cudaq::QPU::endExecution     |
|     (C++                          |     (C++                          |
|     class)](api/la                |     functi                        |
| nguages/cpp_api.html#_CPPv4N5cuda | on)](api/languages/cpp_api.html#_ |
| q9gradients18central_differenceE) | CPPv4N5cudaq3QPU12endExecutionEv) |
| -   [cudaq::gra                   | -   [cudaq::QPU::enqueue (C++     |
| dients::central_difference::clone |     function)](ap                 |
|     (C++                          | i/languages/cpp_api.html#_CPPv4N5 |
|     function)](api/languages      | cudaq3QPU7enqueueER11QuantumTask) |
| /cpp_api.html#_CPPv4N5cudaq9gradi | -   [cud                          |
| ents18central_difference5cloneEv) | aq::QPU::finalizeExecutionContext |
| -   [cudaq::gradi                 |     (C++                          |
| ents::central_difference::compute |     func                          |
|     (C++                          | tion)](api/languages/cpp_api.html |
|     function)](                   | #_CPPv4NK5cudaq3QPU24finalizeExec |
| api/languages/cpp_api.html#_CPPv4 | utionContextER16ExecutionContext) |
| N5cudaq9gradients18central_differ | -   [cudaq::QPU::getCompileTarget |
| ence7computeERKNSt6vectorIdEERKNS |     (C++                          |
| t8functionIFdNSt6vectorIdEEEEEd), |     function)](api/languages/c    |
|                                   | pp_api.html#_CPPv4N5cudaq3QPU16ge |
|   [\[1\]](api/languages/cpp_api.h | tCompileTargetEPK13RuntimeTarget) |
| tml#_CPPv4N5cudaq9gradients18cent | -                                 |
| ral_difference7computeERKNSt6vect | [cudaq::QPU::getExecutionThreadId |
| orIdEERNSt6vectorIdEERK7spin_opd) |     (C++                          |
| -   [cudaq::gradie                |     function)](api/               |
| nts::central_difference::gradient | languages/cpp_api.html#_CPPv4NK5c |
|     (C++                          | udaq3QPU20getExecutionThreadIdEv) |
|     functio                       | -   [cudaq::QPU::isEmulated (C++  |
| n)](api/languages/cpp_api.html#_C |     func                          |
| PPv4I00EN5cudaq9gradients18centra | tion)](api/languages/cpp_api.html |
| l_difference8gradientER7KernelT), | #_CPPv4N5cudaq3QPU10isEmulatedEv) |
|     [\[1\]](api/langua            | -   [cudaq::QPU::isSimulator (C++ |
| ges/cpp_api.html#_CPPv4I00EN5cuda |     funct                         |
| q9gradients18central_difference8g | ion)](api/languages/cpp_api.html# |
| radientER7KernelTRR10ArgsMapper), | _CPPv4N5cudaq3QPU11isSimulatorEv) |
|     [\[2\]](api/languages/cpp_    | -   [cudaq::QPU::onRandomSeedSet  |
| api.html#_CPPv4I00EN5cudaq9gradie |     (C++                          |
| nts18central_difference8gradientE |     function)](api/lang           |
| RR13QuantumKernelRR10ArgsMapper), | uages/cpp_api.html#_CPPv4N5cudaq3 |
|     [\[3\]](api/languages/cpp     | QPU15onRandomSeedSetENSt6size_tE) |
| _api.html#_CPPv4N5cudaq9gradients | -   [cudaq::QPU::QPU (C++         |
| 18central_difference8gradientERRN |     functio                       |
| St8functionIFvNSt6vectorIdEEEEE), | n)](api/languages/cpp_api.html#_C |
|     [\[4\]](api/languages/cp      | PPv4N5cudaq3QPU3QPUENSt6size_tE), |
| p_api.html#_CPPv4N5cudaq9gradient |                                   |
| s18central_difference8gradientEv) |  [\[1\]](api/languages/cpp_api.ht |
| -   [cud                          | ml#_CPPv4N5cudaq3QPU3QPUERR3QPU), |
| aq::gradients::forward_difference |     [\[2\]](api/languages/cpp_    |
|     (C++                          | api.html#_CPPv4N5cudaq3QPU3QPUEv) |
|     class)](api/la                | -   [cudaq::QPU::setId (C++       |
| nguages/cpp_api.html#_CPPv4N5cuda |     function                      |
| q9gradients18forward_differenceE) | )](api/languages/cpp_api.html#_CP |
| -   [cudaq::gra                   | Pv4N5cudaq3QPU5setIdENSt6size_tE) |
| dients::forward_difference::clone | -   [cudaq::QPU::setShots (C++    |
|     (C++                          |     f                             |
|     function)](api/languages      | unction)](api/languages/cpp_api.h |
| /cpp_api.html#_CPPv4N5cudaq9gradi | tml#_CPPv4N5cudaq3QPU8setShotsEi) |
| ents18forward_difference5cloneEv) | -   [c                            |
| -   [cudaq::gradi                 | udaq::QPU::shutdownExecutionQueue |
| ents::forward_difference::compute |     (C++                          |
|     (C++                          |     function)](api/l              |
|     function)](                   | anguages/cpp_api.html#_CPPv4N5cud |
| api/languages/cpp_api.html#_CPPv4 | aq3QPU22shutdownExecutionQueueEv) |
| N5cudaq9gradients18forward_differ | -   [cudaq::QPU::\~QPU (C++       |
| ence7computeERKNSt6vectorIdEERKNS |     function)](api/languages/cp   |
| t8functionIFdNSt6vectorIdEEEEEd), | p_api.html#_CPPv4N5cudaq3QPUD0Ev) |
|                                   | -   [cudaq::QPUState (C++         |
|   [\[1\]](api/languages/cpp_api.h |     class)](api/languages/cpp_    |
| tml#_CPPv4N5cudaq9gradients18forw | api.html#_CPPv4N5cudaq8QPUStateE) |
| ard_difference7computeERKNSt6vect | -   [cudaq::qreg (C++             |
| orIdEERNSt6vectorIdEERK7spin_opd) |     class)](api/lan               |
| -   [cudaq::gradie                | guages/cpp_api.html#_CPPv4I_NSt6s |
| nts::forward_difference::gradient | ize_tE_NSt6size_tEEN5cudaq4qregE) |
|     (C++                          | -   [cudaq::qreg::back (C++       |
|     functio                       |     function)                     |
| n)](api/languages/cpp_api.html#_C | ](api/languages/cpp_api.html#_CPP |
| PPv4I00EN5cudaq9gradients18forwar | v4N5cudaq4qreg4backENSt6size_tE), |
| d_difference8gradientER7KernelT), |     [\[1\]](api/languages/cpp_ap  |
|     [\[1\]](api/langua            | i.html#_CPPv4N5cudaq4qreg4backEv) |
| ges/cpp_api.html#_CPPv4I00EN5cuda | -   [cudaq::qreg::begin (C++      |
| q9gradients18forward_difference8g |                                   |
| radientER7KernelTRR10ArgsMapper), |  function)](api/languages/cpp_api |
|     [\[2\]](api/languages/cpp_    | .html#_CPPv4N5cudaq4qreg5beginEv) |
| api.html#_CPPv4I00EN5cudaq9gradie | -   [cudaq::qreg::clear (C++      |
| nts18forward_difference8gradientE |                                   |
| RR13QuantumKernelRR10ArgsMapper), |  function)](api/languages/cpp_api |
|     [\[3\]](api/languages/cpp     | .html#_CPPv4N5cudaq4qreg5clearEv) |
| _api.html#_CPPv4N5cudaq9gradients | -   [cudaq::qreg::front (C++      |
| 18forward_difference8gradientERRN |     function)]                    |
| St8functionIFvNSt6vectorIdEEEEE), | (api/languages/cpp_api.html#_CPPv |
|     [\[4\]](api/languages/cp      | 4N5cudaq4qreg5frontENSt6size_tE), |
| p_api.html#_CPPv4N5cudaq9gradient |     [\[1\]](api/languages/cpp_api |
| s18forward_difference8gradientEv) | .html#_CPPv4N5cudaq4qreg5frontEv) |
| -   [                             | -   [cudaq::qreg::operator\[\]    |
| cudaq::gradients::parameter_shift |     (C++                          |
|     (C++                          |     functi                        |
|     class)](api                   | on)](api/languages/cpp_api.html#_ |
| /languages/cpp_api.html#_CPPv4N5c | CPPv4N5cudaq4qregixEKNSt6size_tE) |
| udaq9gradients15parameter_shiftE) | -   [cudaq::qreg::qreg (C++       |
| -   [cudaq::                      |     function)                     |
| gradients::parameter_shift::clone | ](api/languages/cpp_api.html#_CPP |
|     (C++                          | v4N5cudaq4qreg4qregENSt6size_tE), |
|     function)](api/langua         |     [\[1\]](api/languages/cpp_ap  |
| ges/cpp_api.html#_CPPv4N5cudaq9gr | i.html#_CPPv4N5cudaq4qreg4qregEv) |
| adients15parameter_shift5cloneEv) | -   [cudaq::qreg::size (C++       |
| -   [cudaq::gr                    |                                   |
| adients::parameter_shift::compute |  function)](api/languages/cpp_api |
|     (C++                          | .html#_CPPv4NK5cudaq4qreg4sizeEv) |
|     function                      | -   [cudaq::qreg::slice (C++      |
| )](api/languages/cpp_api.html#_CP |     function)](api/langu          |
| Pv4N5cudaq9gradients15parameter_s | ages/cpp_api.html#_CPPv4N5cudaq4q |
| hift7computeERKNSt6vectorIdEERKNS | reg5sliceENSt6size_tENSt6size_tE) |
| t8functionIFdNSt6vectorIdEEEEEd), | -   [cudaq::qreg::value_type (C++ |
|     [\[1\]](api/languages/cpp_ap  |                                   |
| i.html#_CPPv4N5cudaq9gradients15p | type)](api/languages/cpp_api.html |
| arameter_shift7computeERKNSt6vect | #_CPPv4N5cudaq4qreg10value_typeE) |
| orIdEERNSt6vectorIdEERK7spin_opd) | -   [cudaq::qspan (C++            |
| -   [cudaq::gra                   |     class)](api/lang              |
| dients::parameter_shift::gradient | uages/cpp_api.html#_CPPv4I_NSt6si |
|     (C++                          | ze_tE_NSt6size_tEEN5cudaq5qspanE) |
|     func                          | -   [cudaq::QuakeValue (C++       |
| tion)](api/languages/cpp_api.html |     class)](api/languages/cpp_api |
| #_CPPv4I00EN5cudaq9gradients15par | .html#_CPPv4N5cudaq10QuakeValueE) |
| ameter_shift8gradientER7KernelT), | -   [cudaq::Q                     |
|     [\[1\]](api/lan               | uakeValue::canValidateNumElements |
| guages/cpp_api.html#_CPPv4I00EN5c |     (C++                          |
| udaq9gradients15parameter_shift8g |     function)](api/languages      |
| radientER7KernelTRR10ArgsMapper), | /cpp_api.html#_CPPv4N5cudaq10Quak |
|     [\[2\]](api/languages/c       | eValue22canValidateNumElementsEv) |
| pp_api.html#_CPPv4I00EN5cudaq9gra | -                                 |
| dients15parameter_shift8gradientE |  [cudaq::QuakeValue::constantSize |
| RR13QuantumKernelRR10ArgsMapper), |     (C++                          |
|     [\[3\]](api/languages/        |     function)](api                |
| cpp_api.html#_CPPv4N5cudaq9gradie | /languages/cpp_api.html#_CPPv4N5c |
| nts15parameter_shift8gradientERRN | udaq10QuakeValue12constantSizeEv) |
| St8functionIFvNSt6vectorIdEEEEE), | -   [cudaq::QuakeValue::dump (C++ |
|     [\[4\]](api/languages         |     function)](api/lan            |
| /cpp_api.html#_CPPv4N5cudaq9gradi | guages/cpp_api.html#_CPPv4N5cudaq |
| ents15parameter_shift8gradientEv) | 10QuakeValue4dumpERNSt7ostreamE), |
| -   [cudaq::kernel_builder (C++   |     [\                            |
|     clas                          | [1\]](api/languages/cpp_api.html# |
| s)](api/languages/cpp_api.html#_C | _CPPv4N5cudaq10QuakeValue4dumpEv) |
| PPv4IDpEN5cudaq14kernel_builderE) | -   [cudaq                        |
| -   [c                            | ::QuakeValue::getRequiredElements |
| udaq::kernel_builder::constantVal |     (C++                          |
|     (C++                          |     function)](api/langua         |
|     function)](api/la             | ges/cpp_api.html#_CPPv4N5cudaq10Q |
| nguages/cpp_api.html#_CPPv4N5cuda | uakeValue19getRequiredElementsEv) |
| q14kernel_builder11constantValEd) | -   [cudaq::QuakeValue::getValue  |
| -                                 |     (C++                          |
|  [cudaq::kernel_builder::detector |     function)]                    |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|                                   | 4NK5cudaq10QuakeValue8getValueEv) |
|    function)](api/languages/cpp_a | -   [cudaq::QuakeValue::inverse   |
| pi.html#_CPPv4IDpEN5cudaq14kernel |     (C++                          |
| _builder8detectorEvDpRR8MeasArgs) |     function)                     |
| -                                 | ](api/languages/cpp_api.html#_CPP |
| [cudaq::kernel_builder::detectors | v4NK5cudaq10QuakeValue7inverseEv) |
|     (C++                          | -                                 |
|     func                          |    [cudaq::QuakeValue::isSequence |
| tion)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq14kernel_builder9de |     function)](a                  |
| tectorsE10QuakeValue10QuakeValue) | pi/languages/cpp_api.html#_CPPv4N |
| -   [cu                           | 5cudaq10QuakeValue10isSequenceEv) |
| daq::kernel_builder::getArguments | -                                 |
|     (C++                          |    [cudaq::QuakeValue::operator\* |
|     function)](api/lan            |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](api                |
| 14kernel_builder12getArgumentsEv) | /languages/cpp_api.html#_CPPv4N5c |
| -   [cu                           | udaq10QuakeValuemlE10QuakeValue), |
| daq::kernel_builder::getNumParams |                                   |
|     (C++                          | [\[1\]](api/languages/cpp_api.htm |
|     function)](api/lan            | l#_CPPv4N5cudaq10QuakeValuemlEKd) |
| guages/cpp_api.html#_CPPv4N5cudaq | -   [cudaq::QuakeValue::operator+ |
| 14kernel_builder12getNumParamsEv) |     (C++                          |
| -   [cud                          |     function)](api                |
| aq::kernel_builder::isArgSequence | /languages/cpp_api.html#_CPPv4N5c |
|     (C++                          | udaq10QuakeValueplE10QuakeValue), |
|     function)](api/languages/cpp_ |     [                             |
| api.html#_CPPv4N5cudaq14kernel_bu | \[1\]](api/languages/cpp_api.html |
| ilder13isArgSequenceENSt6size_tE) | #_CPPv4N5cudaq10QuakeValueplEKd), |
| -   [cuda                         |                                   |
| q::kernel_builder::kernel_builder | [\[2\]](api/languages/cpp_api.htm |
|     (C++                          | l#_CPPv4N5cudaq10QuakeValueplEKi) |
|     function)](api/languages/cpp  | -   [cudaq::QuakeValue::operator- |
| _api.html#_CPPv4N5cudaq14kernel_b |     (C++                          |
| uilder14kernel_builderERNSt6vecto |     function)](api                |
| rIN6detail17KernelBuilderTypeEEE) | /languages/cpp_api.html#_CPPv4N5c |
| -   [cudaq::k                     | udaq10QuakeValuemiE10QuakeValue), |
| ernel_builder::logical_observable |     [                             |
|     (C++                          | \[1\]](api/languages/cpp_api.html |
|     function)                     | #_CPPv4N5cudaq10QuakeValuemiEKd), |
| ](api/languages/cpp_api.html#_CPP |     [                             |
| v4IDpEN5cudaq14kernel_builder18lo | \[2\]](api/languages/cpp_api.html |
| gical_observableEvDpRR8MeasArgs), | #_CPPv4N5cudaq10QuakeValuemiEKi), |
|     [\[1\]](ap                    |                                   |
| i/languages/cpp_api.html#_CPPv4N5 | [\[3\]](api/languages/cpp_api.htm |
| cudaq14kernel_builder18logical_ob | l#_CPPv4NK5cudaq10QuakeValuemiEv) |
| servableE10QuakeValueNSt6size_tE) | -   [cudaq::QuakeValue::operator/ |
| -   [cudaq::kernel_builder::name  |     (C++                          |
|     (C++                          |     function)](api                |
|     function)                     | /languages/cpp_api.html#_CPPv4N5c |
| ](api/languages/cpp_api.html#_CPP | udaq10QuakeValuedvE10QuakeValue), |
| v4N5cudaq14kernel_builder4nameEv) |                                   |
| -                                 | [\[1\]](api/languages/cpp_api.htm |
|    [cudaq::kernel_builder::qalloc | l#_CPPv4N5cudaq10QuakeValuedvEKd) |
|     (C++                          | -                                 |
|     function)](api/language       |  [cudaq::QuakeValue::operator\[\] |
| s/cpp_api.html#_CPPv4N5cudaq14ker |     (C++                          |
| nel_builder6qallocE10QuakeValue), |     function)](api                |
|     [\[1\]](api/language          | /languages/cpp_api.html#_CPPv4N5c |
| s/cpp_api.html#_CPPv4N5cudaq14ker | udaq10QuakeValueixEKNSt6size_tE), |
| nel_builder6qallocEKNSt6size_tE), |     [\[1\]](api/                  |
|     [\[2                          | languages/cpp_api.html#_CPPv4N5cu |
| \]](api/languages/cpp_api.html#_C | daq10QuakeValueixERK10QuakeValue) |
| PPv4N5cudaq14kernel_builder6qallo | -                                 |
| cERNSt6vectorINSt7complexIdEEEE), |    [cudaq::QuakeValue::QuakeValue |
|     [\[3\]](                      |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     function)](api/languag        |
| N5cudaq14kernel_builder6qallocEv) | es/cpp_api.html#_CPPv4N5cudaq10Qu |
| -   [cudaq::kernel_builder::swap  | akeValue10QuakeValueERN4mlir20Imp |
|     (C++                          | licitLocOpBuilderEN4mlir5ValueE), |
|     function)](api/language       |     [\[1\]                        |
| s/cpp_api.html#_CPPv4I00EN5cudaq1 | ](api/languages/cpp_api.html#_CPP |
| 4kernel_builder4swapEvRK10QuakeVa | v4N5cudaq10QuakeValue10QuakeValue |
| lueRK10QuakeValueRK10QuakeValue), | ERN4mlir20ImplicitLocOpBuilderEd) |
|                                   | -   [cudaq::QuakeValue::size (C++ |
| [\[1\]](api/languages/cpp_api.htm |     funct                         |
| l#_CPPv4I00EN5cudaq14kernel_build | ion)](api/languages/cpp_api.html# |
| er4swapEvRKNSt6vectorI10QuakeValu | _CPPv4N5cudaq10QuakeValue4sizeEv) |
| eEERK10QuakeValueRK10QuakeValue), | -   [cudaq::QuakeValue::slice     |
|                                   |     (C++                          |
| [\[2\]](api/languages/cpp_api.htm |     function)](api/languages/cpp_ |
| l#_CPPv4N5cudaq14kernel_builder4s | api.html#_CPPv4N5cudaq10QuakeValu |
| wapERK10QuakeValueRK10QuakeValue) | e5sliceEKNSt6size_tEKNSt6size_tE) |
| -   [cudaq::KernelExecutionTask   | -   [cudaq::quantum_platform (C++ |
|     (C++                          |     cl                            |
|     type                          | ass)](api/languages/cpp_api.html# |
| )](api/languages/cpp_api.html#_CP | _CPPv4N5cudaq16quantum_platformE) |
| Pv4N5cudaq19KernelExecutionTaskE) | -   [cudaq:                       |
| -   [cudaq::KernelThunkResultType | :quantum_platform::beginExecution |
|     (C++                          |     (C++                          |
|     struct)]                      |     function)](api/languag        |
| (api/languages/cpp_api.html#_CPPv | es/cpp_api.html#_CPPv4N5cudaq16qu |
| 4N5cudaq21KernelThunkResultTypeE) | antum_platform14beginExecutionEv) |
| -   [cudaq::KernelThunkType (C++  | -   [cudaq::quantum_pl            |
|                                   | atform::configureExecutionContext |
| type)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq15KernelThunkTypeE) |     function)](api/lang           |
| -   [cudaq::kraus_channel (C++    | uages/cpp_api.html#_CPPv4NK5cudaq |
|                                   | 16quantum_platform25configureExec |
|  class)](api/languages/cpp_api.ht | utionContextER16ExecutionContext) |
| ml#_CPPv4N5cudaq13kraus_channelE) | -   [cuda                         |
| -   [cudaq::kraus_channel::empty  | q::quantum_platform::endExecution |
|     (C++                          |     (C++                          |
|     function)]                    |     function)](api/langu          |
| (api/languages/cpp_api.html#_CPPv | ages/cpp_api.html#_CPPv4N5cudaq16 |
| 4NK5cudaq13kraus_channel5emptyEv) | quantum_platform12endExecutionEv) |
| -   [cudaq::kraus_c               | -   [cudaq::q                     |
| hannel::generateUnitaryParameters | uantum_platform::enqueueAsyncTask |
|     (C++                          |     (C++                          |
|                                   |     function)](api/languages/     |
|    function)](api/languages/cpp_a | cpp_api.html#_CPPv4N5cudaq16quant |
| pi.html#_CPPv4N5cudaq13kraus_chan | um_platform16enqueueAsyncTaskEKNS |
| nel25generateUnitaryParametersEv) | t6size_tER19KernelExecutionTask), |
| -                                 |     [\[1\]](api/languag           |
|    [cudaq::kraus_channel::get_ops | es/cpp_api.html#_CPPv4N5cudaq16qu |
|     (C++                          | antum_platform16enqueueAsyncTaskE |
|     function)](a                  | KNSt6size_tERNSt8functionIFvvEEE) |
| pi/languages/cpp_api.html#_CPPv4N | -   [cudaq::quantum_p             |
| K5cudaq13kraus_channel7get_opsEv) | latform::finalizeExecutionContext |
| -   [cud                          |     (C++                          |
| aq::kraus_channel::identity_flags |     function)](api/languages/c    |
|     (C++                          | pp_api.html#_CPPv4NK5cudaq16quant |
|     member)](api/lan              | um_platform24finalizeExecutionCon |
| guages/cpp_api.html#_CPPv4N5cudaq | textERN5cudaq16ExecutionContextE) |
| 13kraus_channel14identity_flagsE) | -   [cudaq::qua                   |
| -   [cud                          | ntum_platform::get_codegen_config |
| aq::kraus_channel::is_identity_op |     (C++                          |
|     (C++                          |     function)](api/languages/c    |
|                                   | pp_api.html#_CPPv4N5cudaq16quantu |
|    function)](api/languages/cpp_a | m_platform18get_codegen_configEv) |
| pi.html#_CPPv4NK5cudaq13kraus_cha | -   [c                            |
| nnel14is_identity_opENSt6size_tE) | udaq::quantum_platform::get_noise |
| -   [cudaq::                      |     (C++                          |
| kraus_channel::is_unitary_mixture |     function)](api/languages/c    |
|     (C++                          | pp_api.html#_CPPv4N5cudaq16quantu |
|     function)](api/languages      | m_platform9get_noiseENSt6size_tE) |
| /cpp_api.html#_CPPv4NK5cudaq13kra | -   [cudaq::qua                   |
| us_channel18is_unitary_mixtureEv) | ntum_platform::get_runtime_target |
| -   [cu                           |     (C++                          |
| daq::kraus_channel::kraus_channel |     function)](api/languages/cp   |
|     (C++                          | p_api.html#_CPPv4NK5cudaq16quantu |
|     function)](api/lang           | m_platform18get_runtime_targetEv) |
| uages/cpp_api.html#_CPPv4IDpEN5cu | -   [cud                          |
| daq13kraus_channel13kraus_channel | aq::quantum_platform::is_emulated |
| EDpRRNSt16initializer_listI1TEE), |     (C++                          |
|                                   |                                   |
|  [\[1\]](api/languages/cpp_api.ht |    function)](api/languages/cpp_a |
| ml#_CPPv4N5cudaq13kraus_channel13 | pi.html#_CPPv4NK5cudaq16quantum_p |
| kraus_channelERK13kraus_channel), | latform11is_emulatedENSt6size_tE) |
|     [\[2\]                        | -   [cudaq::                      |
| ](api/languages/cpp_api.html#_CPP | quantum_platform::is_library_mode |
| v4N5cudaq13kraus_channel13kraus_c |     (C++                          |
| hannelERKNSt6vectorI8kraus_opEE), |     function)](api/languages      |
|     [\[3\]                        | /cpp_api.html#_CPPv4NK5cudaq16qua |
| ](api/languages/cpp_api.html#_CPP | ntum_platform15is_library_modeEv) |
| v4N5cudaq13kraus_channel13kraus_c | -   [c                            |
| hannelERRNSt6vectorI8kraus_opEE), | udaq::quantum_platform::is_remote |
|     [\[4\]](api/lan               |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](api/languages/cp   |
| 13kraus_channel13kraus_channelEv) | p_api.html#_CPPv4NK5cudaq16quantu |
| -                                 | m_platform9is_remoteENSt6size_tE) |
| [cudaq::kraus_channel::noise_type | -   [cuda                         |
|     (C++                          | q::quantum_platform::is_simulator |
|     member)](api                  |     (C++                          |
| /languages/cpp_api.html#_CPPv4N5c |                                   |
| udaq13kraus_channel10noise_typeE) |   function)](api/languages/cpp_ap |
| -                                 | i.html#_CPPv4NK5cudaq16quantum_pl |
|   [cudaq::kraus_channel::op_names | atform12is_simulatorENSt6size_tE) |
|     (C++                          | -   [cudaq:                       |
|     member)](                     | :quantum_platform::list_platforms |
| api/languages/cpp_api.html#_CPPv4 |     (C++                          |
| N5cudaq13kraus_channel8op_namesE) |     function)](api/languag        |
| -                                 | es/cpp_api.html#_CPPv4N5cudaq16qu |
|  [cudaq::kraus_channel::operator= | antum_platform14list_platformsEv) |
|     (C++                          | -                                 |
|     function)](api/langua         |    [cudaq::quantum_platform::name |
| ges/cpp_api.html#_CPPv4N5cudaq13k |     (C++                          |
| raus_channelaSERK13kraus_channel) |     function)](a                  |
| -   [c                            | pi/languages/cpp_api.html#_CPPv4N |
| udaq::kraus_channel::operator\[\] | K5cudaq16quantum_platform4nameEv) |
|     (C++                          | -   [                             |
|     function)](api/l              | cudaq::quantum_platform::num_qpus |
| anguages/cpp_api.html#_CPPv4N5cud |     (C++                          |
| aq13kraus_channelixEKNSt6size_tE) |     function)](api/l              |
| -                                 | anguages/cpp_api.html#_CPPv4NK5cu |
| [cudaq::kraus_channel::parameters | daq16quantum_platform8num_qpusEv) |
|     (C++                          | -   [cudaq::                      |
|     member)](api                  | quantum_platform::onRandomSeedSet |
| /languages/cpp_api.html#_CPPv4N5c |     (C++                          |
| udaq13kraus_channel10parametersE) |                                   |
| -   [cudaq::krau                  | function)](api/languages/cpp_api. |
| s_channel::populateDefaultOpNames | html#_CPPv4N5cudaq16quantum_platf |
|     (C++                          | orm15onRandomSeedSetENSt6size_tE) |
|     function)](api/languages/cp   | -   [cudaq::q                     |
| p_api.html#_CPPv4N5cudaq13kraus_c | uantum_platform::prepareExecution |
| hannel22populateDefaultOpNamesEv) |     (C++                          |
| -   [cu                           |     fu                            |
| daq::kraus_channel::probabilities | nction)](api/languages/cpp_api.ht |
|     (C++                          | ml#_CPPv4NK5cudaq16quantum_platfo |
|     member)](api/la               | rm16prepareExecutionENSt6size_tE) |
| nguages/cpp_api.html#_CPPv4N5cuda | -   [cud                          |
| q13kraus_channel13probabilitiesE) | aq::quantum_platform::reset_noise |
| -                                 |     (C++                          |
|  [cudaq::kraus_channel::push_back |     function)](api/languages/cpp_ |
|     (C++                          | api.html#_CPPv4N5cudaq16quantum_p |
|     function)](api                | latform11reset_noiseENSt6size_tE) |
| /languages/cpp_api.html#_CPPv4N5c | -   [c                            |
| udaq13kraus_channel9push_backE8kr | udaq::quantum_platform::set_noise |
| aus_opNSt8optionalINSt6stringEEE) |     (C++                          |
| -   [cudaq::kraus_channel::size   |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     function)                     | Pv4N5cudaq16quantum_platform9set_ |
| ](api/languages/cpp_api.html#_CPP | noiseEPK11noise_modelNSt6size_tE) |
| v4NK5cudaq13kraus_channel4sizeEv) | -   [cudaq::quant                 |
| -   [                             | um_platform::supports_batched_run |
| cudaq::kraus_channel::unitary_ops |     (C++                          |
|     (C++                          |     functi                        |
|     member)](api/                 | on)](api/languages/cpp_api.html#_ |
| languages/cpp_api.html#_CPPv4N5cu | CPPv4NK5cudaq16quantum_platform20 |
| daq13kraus_channel11unitary_opsE) | supports_batched_runENSt6size_tE) |
| -   [cudaq::kraus_op (C++         | -   [cudaq::quantum_platfor       |
|     struct)](api/languages/cpp_   | m::supports_explicit_measurements |
| api.html#_CPPv4N5cudaq8kraus_opE) |     (C++                          |
| -   [cudaq::kraus_op::adjoint     |     function)](api/l              |
|     (C++                          | anguages/cpp_api.html#_CPPv4NK5cu |
|     functi                        | daq16quantum_platform30supports_e |
| on)](api/languages/cpp_api.html#_ | xplicit_measurementsENSt6size_tE) |
| CPPv4NK5cudaq8kraus_op7adjointEv) | -   [cuda                         |
| -   [cudaq::kraus_op::data (C++   | q::quantum_platform::supports_jit |
|                                   |     (C++                          |
|  member)](api/languages/cpp_api.h |                                   |
| tml#_CPPv4N5cudaq8kraus_op4dataE) |   function)](api/languages/cpp_ap |
| -   [cudaq::kraus_op::kraus_op    | i.html#_CPPv4NK5cudaq16quantum_pl |
|     (C++                          | atform12supports_jitENSt6size_tE) |
|     functio                       | -   [cudaq::quantum_pla           |
| n)](api/languages/cpp_api.html#_C | tform::supports_task_distribution |
| PPv4I0EN5cudaq8kraus_op8kraus_opE |     (C++                          |
| RKNSt6vectorINSt7complexI1TEEEE), |     fu                            |
|     [                             | nction)](api/languages/cpp_api.ht |
| \[1\]](api/languages/cpp_api.html | ml#_CPPv4NK5cudaq16quantum_platfo |
| #_CPPv4I0EN5cudaq8kraus_op8kraus_ | rm26supports_task_distributionEv) |
| opERRNSt16initializer_listI1TEE), | -   [cudaq::quantum               |
|     [\[2\]](api/languages/cpp_a   | _platform::with_execution_context |
| pi.html#_CPPv4N5cudaq8kraus_op8kr |     (C++                          |
| aus_opENSt6vectorI10value_typeEE) |     function)                     |
| -   [cudaq::kraus_op::nCols (C++  | ](api/languages/cpp_api.html#_CPP |
|                                   | v4I0DpEN5cudaq16quantum_platform2 |
| member)](api/languages/cpp_api.ht | 2with_execution_contextEDaR16Exec |
| ml#_CPPv4N5cudaq8kraus_op5nColsE) | utionContextRR8CallableDpRR4Args) |
| -   [cudaq::kraus_op::nRows (C++  | -   [cudaq::QuantumTask (C++      |
|                                   |     type)](api/languages/cpp_api. |
| member)](api/languages/cpp_api.ht | html#_CPPv4N5cudaq11QuantumTaskE) |
| ml#_CPPv4N5cudaq8kraus_op5nRowsE) | -   [cudaq::qubit (C++            |
| -   [cudaq::kraus_op::value_type  |     type)](api/languages/c        |
|     (C++                          | pp_api.html#_CPPv4N5cudaq5qubitE) |
|     type                          | -   [cudaq::qudit (C++            |
| )](api/languages/cpp_api.html#_CP |     clas                          |
| Pv4N5cudaq8kraus_op10value_typeE) | s)](api/languages/cpp_api.html#_C |
| -   [cudaq::KrausSelection (C++   | PPv4I_NSt6size_tEEN5cudaq5quditE) |
|     s                             | -   [cudaq::qudit::qudit (C++     |
| truct)](api/languages/cpp_api.htm |                                   |
| l#_CPPv4N5cudaq14KrausSelectionE) | function)](api/languages/cpp_api. |
| -   [cudaq:                       | html#_CPPv4N5cudaq5qudit5quditEv) |
| :KrausSelection::circuit_location | -   [cudaq::QuEraRemoteRESTQPU    |
|     (C++                          |     (C++                          |
|     member)](api/langua           |     clas                          |
| ges/cpp_api.html#_CPPv4N5cudaq14K | s)](api/languages/cpp_api.html#_C |
| rausSelection16circuit_locationE) | PPv4N5cudaq18QuEraRemoteRESTQPUE) |
| -                                 | -   [cudaq::qvector (C++          |
|  [cudaq::KrausSelection::is_error |     class)                        |
|     (C++                          | ](api/languages/cpp_api.html#_CPP |
|     member)](a                    | v4I_NSt6size_tEEN5cudaq7qvectorE) |
| pi/languages/cpp_api.html#_CPPv4N | -   [cudaq::qvector::back (C++    |
| 5cudaq14KrausSelection8is_errorE) |     function)](a                  |
| -   [cudaq::Kra                   | pi/languages/cpp_api.html#_CPPv4N |
| usSelection::kraus_operator_index | 5cudaq7qvector4backENSt6size_tE), |
|     (C++                          |                                   |
|     member)](api/languages/       |   [\[1\]](api/languages/cpp_api.h |
| cpp_api.html#_CPPv4N5cudaq14Kraus | tml#_CPPv4N5cudaq7qvector4backEv) |
| Selection20kraus_operator_indexE) | -   [cudaq::qvector::begin (C++   |
| -   [cuda                         |     fu                            |
| q::KrausSelection::KrausSelection | nction)](api/languages/cpp_api.ht |
|     (C++                          | ml#_CPPv4N5cudaq7qvector5beginEv) |
|     function)](a                  | -   [cudaq::qvector::clear (C++   |
| pi/languages/cpp_api.html#_CPPv4N |     fu                            |
| 5cudaq14KrausSelection14KrausSele | nction)](api/languages/cpp_api.ht |
| ctionENSt6size_tENSt6vectorINSt6s | ml#_CPPv4N5cudaq7qvector5clearEv) |
| ize_tEEENSt6stringENSt6size_tEb), | -   [cudaq::qvector::end (C++     |
|     [\[1\]](api/langu             |                                   |
| ages/cpp_api.html#_CPPv4N5cudaq14 | function)](api/languages/cpp_api. |
| KrausSelection14KrausSelectionEv) | html#_CPPv4N5cudaq7qvector3endEv) |
| -                                 | -   [cudaq::qvector::front (C++   |
|   [cudaq::KrausSelection::op_name |     function)](ap                 |
|     (C++                          | i/languages/cpp_api.html#_CPPv4N5 |
|     member)](                     | cudaq7qvector5frontENSt6size_tE), |
| api/languages/cpp_api.html#_CPPv4 |                                   |
| N5cudaq14KrausSelection7op_nameE) |  [\[1\]](api/languages/cpp_api.ht |
| -   [                             | ml#_CPPv4N5cudaq7qvector5frontEv) |
| cudaq::KrausSelection::operator== | -   [cudaq::qvector::operator=    |
|     (C++                          |     (C++                          |
|     function)](api/languages      |     functio                       |
| /cpp_api.html#_CPPv4NK5cudaq14Kra | n)](api/languages/cpp_api.html#_C |
| usSelectioneqERK14KrausSelection) | PPv4N5cudaq7qvectoraSERK7qvector) |
| -                                 | -   [cudaq::qvector::operator\[\] |
|    [cudaq::KrausSelection::qubits |     (C++                          |
|     (C++                          |     function)                     |
|     member)]                      | ](api/languages/cpp_api.html#_CPP |
| (api/languages/cpp_api.html#_CPPv | v4N5cudaq7qvectorixEKNSt6size_tE) |
| 4N5cudaq14KrausSelection6qubitsE) | -   [cudaq::qvector::qvector (C++ |
| -   [cudaq::KrausTrajectory (C++  |     function)](api/               |
|     st                            | languages/cpp_api.html#_CPPv4N5cu |
| ruct)](api/languages/cpp_api.html | daq7qvector7qvectorENSt6size_tE), |
| #_CPPv4N5cudaq15KrausTrajectoryE) |     [\[1\]](a                     |
| -                                 | pi/languages/cpp_api.html#_CPPv4N |
|  [cudaq::KrausTrajectory::builder | 5cudaq7qvector7qvectorERK5state), |
|     (C++                          |     [\[2\]](api                   |
|     function)](ap                 | /languages/cpp_api.html#_CPPv4N5c |
| i/languages/cpp_api.html#_CPPv4N5 | udaq7qvector7qvectorERK7qvector), |
| cudaq15KrausTrajectory7builderEv) |     [\[3\]](ap                    |
| -   [cu                           | i/languages/cpp_api.html#_CPPv4N5 |
| daq::KrausTrajectory::countErrors | cudaq7qvector7qvectorERR7qvector) |
|     (C++                          | -   [cudaq::qvector::size (C++    |
|     function)](api/lang           |     fu                            |
| uages/cpp_api.html#_CPPv4NK5cudaq | nction)](api/languages/cpp_api.ht |
| 15KrausTrajectory11countErrorsEv) | ml#_CPPv4NK5cudaq7qvector4sizeEv) |
| -   [                             | -   [cudaq::qvector::slice (C++   |
| cudaq::KrausTrajectory::isOrdered |     function)](api/language       |
|     (C++                          | s/cpp_api.html#_CPPv4N5cudaq7qvec |
|     function)](api/l              | tor5sliceENSt6size_tENSt6size_tE) |
| anguages/cpp_api.html#_CPPv4NK5cu | -   [cudaq::qvector::value_type   |
| daq15KrausTrajectory9isOrderedEv) |     (C++                          |
| -   [cudaq::                      |     typ                           |
| KrausTrajectory::kraus_selections | e)](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq7qvector10value_typeE) |
|     member)](api/languag          | -   [cudaq::qview (C++            |
| es/cpp_api.html#_CPPv4N5cudaq15Kr |     clas                          |
| ausTrajectory16kraus_selectionsE) | s)](api/languages/cpp_api.html#_C |
| -   [cudaq:                       | PPv4I_NSt6size_tEEN5cudaq5qviewE) |
| :KrausTrajectory::KrausTrajectory | -   [cudaq::qview::back (C++      |
|     (C++                          |     function)                     |
|     function                      | ](api/languages/cpp_api.html#_CPP |
| )](api/languages/cpp_api.html#_CP | v4N5cudaq5qview4backENSt6size_tE) |
| Pv4N5cudaq15KrausTrajectory15Krau | -   [cudaq::qview::begin (C++     |
| sTrajectoryENSt6size_tENSt6vector |                                   |
| I14KrausSelectionEEdNSt6size_tE), | function)](api/languages/cpp_api. |
|     [\[1\]](api/languag           | html#_CPPv4N5cudaq5qview5beginEv) |
| es/cpp_api.html#_CPPv4N5cudaq15Kr | -   [cudaq::qview::end (C++       |
| ausTrajectory15KrausTrajectoryEv) |                                   |
| -   [cudaq::Kr                    |   function)](api/languages/cpp_ap |
| ausTrajectory::measurement_counts | i.html#_CPPv4N5cudaq5qview3endEv) |
|     (C++                          | -   [cudaq::qview::front (C++     |
|     member)](api/languages        |     function)](                   |
| /cpp_api.html#_CPPv4N5cudaq15Krau | api/languages/cpp_api.html#_CPPv4 |
| sTrajectory18measurement_countsE) | N5cudaq5qview5frontENSt6size_tE), |
| -   [cudaq::KrausTraj             |                                   |
| ectory::measurement_probabilities |    [\[1\]](api/languages/cpp_api. |
|     (C++                          | html#_CPPv4N5cudaq5qview5frontEv) |
|     member)](api/languages/cpp_ap | -   [cudaq::qview::operator\[\]   |
| i.html#_CPPv4N5cudaq15KrausTrajec |     (C++                          |
| tory25measurement_probabilitiesE) |     functio                       |
| -   [cud                          | n)](api/languages/cpp_api.html#_C |
| aq::KrausTrajectory::multiplicity | PPv4N5cudaq5qviewixEKNSt6size_tE) |
|     (C++                          | -   [cudaq::qview::qview (C++     |
|     member)](api/lan              |     functio                       |
| guages/cpp_api.html#_CPPv4N5cudaq | n)](api/languages/cpp_api.html#_C |
| 15KrausTrajectory12multiplicityE) | PPv4I0EN5cudaq5qview5qviewERR1R), |
| -   [                             |     [\[1                          |
| cudaq::KrausTrajectory::num_shots | \]](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq5qview5qviewERK5qview) |
|     member)](api                  | -   [cudaq::qview::size (C++      |
| /languages/cpp_api.html#_CPPv4N5c |                                   |
| udaq15KrausTrajectory9num_shotsE) | function)](api/languages/cpp_api. |
| -   [c                            | html#_CPPv4NK5cudaq5qview4sizeEv) |
| udaq::KrausTrajectory::operator== | -   [cudaq::qview::slice (C++     |
|     (C++                          |     function)](api/langua         |
|     function)](api/languages/c    | ges/cpp_api.html#_CPPv4N5cudaq5qv |
| pp_api.html#_CPPv4NK5cudaq15Kraus | iew5sliceENSt6size_tENSt6size_tE) |
| TrajectoryeqERK15KrausTrajectory) | -   [cudaq::qview::value_type     |
| -   [cu                           |     (C++                          |
| daq::KrausTrajectory::probability |     t                             |
|     (C++                          | ype)](api/languages/cpp_api.html# |
|     member)](api/la               | _CPPv4N5cudaq5qview10value_typeE) |
| nguages/cpp_api.html#_CPPv4N5cuda | -   [cudaq::range (C++            |
| q15KrausTrajectory11probabilityE) |     fun                           |
| -   [cuda                         | ction)](api/languages/cpp_api.htm |
| q::KrausTrajectory::trajectory_id | l#_CPPv4I0EN5cudaq5rangeENSt6vect |
|     (C++                          | orI11ElementTypeEE11ElementType), |
|     member)](api/lang             |     [\[1\]](api/languages/cpp_    |
| uages/cpp_api.html#_CPPv4N5cudaq1 | api.html#_CPPv4I0EN5cudaq5rangeEN |
| 5KrausTrajectory13trajectory_idE) | St6vectorI11ElementTypeEE11Elemen |
| -                                 | tType11ElementType11ElementType), |
|   [cudaq::KrausTrajectory::weight |     [                             |
|     (C++                          | \[2\]](api/languages/cpp_api.html |
|     member)](                     | #_CPPv4N5cudaq5rangeENSt6size_tE) |
| api/languages/cpp_api.html#_CPPv4 | -   [cudaq::real (C++             |
| N5cudaq15KrausTrajectory6weightE) |     type)](api/languages/         |
| -                                 | cpp_api.html#_CPPv4N5cudaq4realE) |
|    [cudaq::KrausTrajectoryBuilder | -   [cudaq::registry (C++         |
|     (C++                          |     type)](api/languages/cpp_     |
|     class)](                      | api.html#_CPPv4N5cudaq8registryE) |
| api/languages/cpp_api.html#_CPPv4 | -                                 |
| N5cudaq22KrausTrajectoryBuilderE) |  [cudaq::registry::RegisteredType |
| -   [cud                          |     (C++                          |
| aq::KrausTrajectoryBuilder::build |     class)](api/                  |
|     (C++                          | languages/cpp_api.html#_CPPv4I0EN |
|     function)](api/lang           | 5cudaq8registry14RegisteredTypeE) |
| uages/cpp_api.html#_CPPv4NK5cudaq | -   [cudaq::RemoteRESTQPU (C++    |
| 22KrausTrajectoryBuilder5buildEv) |                                   |
| -   [cud                          |  class)](api/languages/cpp_api.ht |
| aq::KrausTrajectoryBuilder::setId | ml#_CPPv4N5cudaq13RemoteRESTQPUE) |
|     (C++                          | -   [cudaq::Resources (C++        |
|     function)](api/languages/cpp  |     class)](api/languages/cpp_a   |
| _api.html#_CPPv4N5cudaq22KrausTra | pi.html#_CPPv4N5cudaq9ResourcesE) |
| jectoryBuilder5setIdENSt6size_tE) | -   [cudaq::run (C++              |
| -   [cudaq::Kraus                 |     function)]                    |
| TrajectoryBuilder::setProbability | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4I0DpEN5cudaq3runENSt6vectorINSt1 |
|     function)](api/languages/cpp  | 5invoke_result_tINSt7decay_tI13Qu |
| _api.html#_CPPv4N5cudaq22KrausTra | antumKernelEEDpNSt7decay_tI4ARGSE |
| jectoryBuilder14setProbabilityEd) | EEEEENSt6size_tERN5cudaq11noise_m |
| -   [cudaq::Krau                  | odelERR13QuantumKernelDpRR4ARGS), |
| sTrajectoryBuilder::setSelections |     [\[1\]](api/langu             |
|     (C++                          | ages/cpp_api.html#_CPPv4I0DpEN5cu |
|     function)](api/languag        | daq3runENSt6vectorINSt15invoke_re |
| es/cpp_api.html#_CPPv4N5cudaq22Kr | sult_tINSt7decay_tI13QuantumKerne |
| ausTrajectoryBuilder13setSelectio | lEEDpNSt7decay_tI4ARGSEEEEEENSt6s |
| nsENSt6vectorI14KrausSelectionEE) | ize_tERR13QuantumKernelDpRR4ARGS) |
| -   [cudaq::logical_observable    | -   [cudaq::run_async (C++        |
|     (C++                          |     functio                       |
|     function)](api/languages/c    | n)](api/languages/cpp_api.html#_C |
| pp_api.html#_CPPv4IDpEN5cudaq18lo | PPv4I0DpEN5cudaq9run_asyncENSt6fu |
| gical_observableEvDpRR8MeasArgs), | tureINSt6vectorINSt15invoke_resul |
|     [\[1\]](api/l                 | t_tINSt7decay_tI13QuantumKernelEE |
| anguages/cpp_api.html#_CPPv4N5cud | DpNSt7decay_tI4ARGSEEEEEEEENSt6si |
| aq18logical_observableERKNSt6vect | ze_tENSt6size_tERN5cudaq11noise_m |
| orI14measure_resultEENSt6size_tE) | odelERR13QuantumKernelDpRR4ARGS), |
| -   [cudaq::M2DSparseMatrix (C++  |     [\[1\]](api/la                |
|     st                            | nguages/cpp_api.html#_CPPv4I0DpEN |
| ruct)](api/languages/cpp_api.html | 5cudaq9run_asyncENSt6futureINSt6v |
| #_CPPv4N5cudaq15M2DSparseMatrixE) | ectorINSt15invoke_result_tINSt7de |
| -   [cudaq::M2OSparseMatrix (C++  | cay_tI13QuantumKernelEEDpNSt7deca |
|     st                            | y_tI4ARGSEEEEEEEENSt6size_tENSt6s |
| ruct)](api/languages/cpp_api.html | ize_tERR13QuantumKernelDpRR4ARGS) |
| #_CPPv4N5cudaq15M2OSparseMatrixE) | -   [cudaq::RuntimeTarget (C++    |
| -   [cudaq::matrix_callback (C++  |                                   |
|     c                             | struct)](api/languages/cpp_api.ht |
| lass)](api/languages/cpp_api.html | ml#_CPPv4N5cudaq13RuntimeTargetE) |
| #_CPPv4N5cudaq15matrix_callbackE) | -   [cudaq::sample (C++           |
| -   [cudaq::matrix_handler (C++   |     function)](api/languages/c    |
|                                   | pp_api.html#_CPPv4I0DpEN5cudaq6sa |
| class)](api/languages/cpp_api.htm | mpleE13sample_resultRK14sample_op |
| l#_CPPv4N5cudaq14matrix_handlerE) | tionsRR13QuantumKernelDpRR4Args), |
| -   [cudaq::mat                   |     [\[1\                         |
| rix_handler::commutation_behavior | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4I0DpEN5cudaq6sampleE13sample_r |
|     struct)](api/languages/       | esultRR13QuantumKernelDpRR4Args), |
| cpp_api.html#_CPPv4N5cudaq14matri |     [\                            |
| x_handler20commutation_behaviorE) | [2\]](api/languages/cpp_api.html# |
| -                                 | _CPPv4I0DpEN5cudaq6sampleEDaNSt6s |
|    [cudaq::matrix_handler::define | ize_tERR13QuantumKernelDpRR4Args) |
|     (C++                          | -   [cudaq::sample_options (C++   |
|     function)](a                  |     s                             |
| pi/languages/cpp_api.html#_CPPv4N | truct)](api/languages/cpp_api.htm |
| 5cudaq14matrix_handler6defineENSt | l#_CPPv4N5cudaq14sample_optionsE) |
| 6stringENSt6vectorINSt7int64_tEEE | -   [cudaq::sample_result (C++    |
| RR15matrix_callbackRKNSt13unorder |                                   |
| ed_mapINSt6stringENSt6stringEEE), |  class)](api/languages/cpp_api.ht |
|                                   | ml#_CPPv4N5cudaq13sample_resultE) |
| [\[1\]](api/languages/cpp_api.htm | -   [cudaq::sample_result::append |
| l#_CPPv4N5cudaq14matrix_handler6d |     (C++                          |
| efineENSt6stringENSt6vectorINSt7i |                                   |
| nt64_tEEERR15matrix_callbackRR20d |    function)](api/languages/cpp_a |
| iag_matrix_callbackRKNSt13unorder | pi.html#_CPPv4N5cudaq13sample_res |
| ed_mapINSt6stringENSt6stringEEE), | ult6appendERK15ExecutionResultb), |
|     [\[2\]](                      |     [\[1\]](api/languages/cpp_    |
| api/languages/cpp_api.html#_CPPv4 | api.html#_CPPv4N5cudaq13sample_re |
| N5cudaq14matrix_handler6defineENS | sult6appendERR15ExecutionResultb) |
| t6stringENSt6vectorINSt7int64_tEE | -   [cudaq::sample_result::begin  |
| ERR15matrix_callbackRRNSt13unorde |     (C++                          |
| red_mapINSt6stringENSt6stringEEE) |     function)]                    |
| -                                 | (api/languages/cpp_api.html#_CPPv |
|   [cudaq::matrix_handler::degrees | 4N5cudaq13sample_result5beginEv), |
|     (C++                          |     [\[1\]]                       |
|     function)](ap                 | (api/languages/cpp_api.html#_CPPv |
| i/languages/cpp_api.html#_CPPv4NK | 4NK5cudaq13sample_result5beginEv) |
| 5cudaq14matrix_handler7degreesEv) | -   [cudaq::sample_result::cbegin |
| -                                 |     (C++                          |
|  [cudaq::matrix_handler::displace |     function)](                   |
|     (C++                          | api/languages/cpp_api.html#_CPPv4 |
|     function)](api/language       | NK5cudaq13sample_result6cbeginEv) |
| s/cpp_api.html#_CPPv4N5cudaq14mat | -   [cudaq::sample_result::cend   |
| rix_handler8displaceENSt6size_tE) |     (C++                          |
| -   [cudaq::matrix                |     function)                     |
| _handler::get_expected_dimensions | ](api/languages/cpp_api.html#_CPP |
|     (C++                          | v4NK5cudaq13sample_result4cendEv) |
|                                   | -   [cudaq::sample_result::clear  |
|    function)](api/languages/cpp_a |     (C++                          |
| pi.html#_CPPv4NK5cudaq14matrix_ha |     function)                     |
| ndler23get_expected_dimensionsEv) | ](api/languages/cpp_api.html#_CPP |
| -   [cudaq::matrix_ha             | v4N5cudaq13sample_result5clearEv) |
| ndler::get_parameter_descriptions | -   [cudaq::sample_result::count  |
|     (C++                          |     (C++                          |
|                                   |     function)](                   |
| function)](api/languages/cpp_api. | api/languages/cpp_api.html#_CPPv4 |
| html#_CPPv4NK5cudaq14matrix_handl | NK5cudaq13sample_result5countENSt |
| er26get_parameter_descriptionsEv) | 11string_viewEKNSt11string_viewE) |
| -   [c                            | -   [                             |
| udaq::matrix_handler::instantiate | cudaq::sample_result::deserialize |
|     (C++                          |     (C++                          |
|     function)](a                  |     functio                       |
| pi/languages/cpp_api.html#_CPPv4N | n)](api/languages/cpp_api.html#_C |
| 5cudaq14matrix_handler11instantia | PPv4N5cudaq13sample_result11deser |
| teENSt6stringERKNSt6vectorINSt6si | ializeERNSt6vectorINSt6size_tEEE) |
| ze_tEEERK20commutation_behavior), | -   [cudaq::sample_result::dump   |
|     [\[1\]](                      |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     function)](api/languag        |
| N5cudaq14matrix_handler11instanti | es/cpp_api.html#_CPPv4NK5cudaq13s |
| ateENSt6stringERRNSt6vectorINSt6s | ample_result4dumpERNSt7ostreamE), |
| ize_tEEERK20commutation_behavior) |     [\[1\]                        |
| -   [cuda                         | ](api/languages/cpp_api.html#_CPP |
| q::matrix_handler::matrix_handler | v4NK5cudaq13sample_result4dumpEv) |
|     (C++                          | -   [cudaq::sample_result::end    |
|     function)](api/languag        |     (C++                          |
| es/cpp_api.html#_CPPv4I0_NSt11ena |     function                      |
| ble_if_tINSt12is_base_of_vI16oper | )](api/languages/cpp_api.html#_CP |
| ator_handler1TEEbEEEN5cudaq14matr | Pv4N5cudaq13sample_result3endEv), |
| ix_handler14matrix_handlerERK1T), |     [\[1\                         |
|     [\[1\]](ap                    | ]](api/languages/cpp_api.html#_CP |
| i/languages/cpp_api.html#_CPPv4I0 | Pv4NK5cudaq13sample_result3endEv) |
| _NSt11enable_if_tINSt12is_base_of | -   [                             |
| _vI16operator_handler1TEEbEEEN5cu | cudaq::sample_result::expectation |
| daq14matrix_handler14matrix_handl |     (C++                          |
| erERK1TRK20commutation_behavior), |     f                             |
|     [\[2\]](api/languages/cpp_ap  | unction)](api/languages/cpp_api.h |
| i.html#_CPPv4N5cudaq14matrix_hand | tml#_CPPv4NK5cudaq13sample_result |
| ler14matrix_handlerENSt6size_tE), | 11expectationEKNSt11string_viewE) |
|     [\[3\]](api/                  | -   [cuda                         |
| languages/cpp_api.html#_CPPv4N5cu | q::sample_result::get_annotations |
| daq14matrix_handler14matrix_handl |     (C++                          |
| erENSt6stringERKNSt6vectorINSt6si |     function)](api/langua         |
| ze_tEEERK20commutation_behavior), | ges/cpp_api.html#_CPPv4NK5cudaq13 |
|     [\[4\]](api/                  | sample_result15get_annotationsEv) |
| languages/cpp_api.html#_CPPv4N5cu | -   [c                            |
| daq14matrix_handler14matrix_handl | udaq::sample_result::get_marginal |
| erENSt6stringERRNSt6vectorINSt6si |     (C++                          |
| ze_tEEERK20commutation_behavior), |     function)](api/languages/cpp_ |
|     [\                            | api.html#_CPPv4NK5cudaq13sample_r |
| [5\]](api/languages/cpp_api.html# | esult12get_marginalERKNSt6vectorI |
| _CPPv4N5cudaq14matrix_handler14ma | NSt6size_tEEEKNSt11string_viewE), |
| trix_handlerERK14matrix_handler), |     [\[1\]](api/languages/cpp_    |
|     [                             | api.html#_CPPv4NK5cudaq13sample_r |
| \[6\]](api/languages/cpp_api.html | esult12get_marginalERRKNSt6vector |
| #_CPPv4N5cudaq14matrix_handler14m | INSt6size_tEEEKNSt11string_viewE) |
| atrix_handlerERR14matrix_handler) | -   [cuda                         |
| -                                 | q::sample_result::get_total_shots |
|  [cudaq::matrix_handler::momentum |     (C++                          |
|     (C++                          |     function)](api/langua         |
|     function)](api/language       | ges/cpp_api.html#_CPPv4NK5cudaq13 |
| s/cpp_api.html#_CPPv4N5cudaq14mat | sample_result15get_total_shotsEv) |
| rix_handler8momentumENSt6size_tE) | -   [cuda                         |
| -                                 | q::sample_result::has_even_parity |
|    [cudaq::matrix_handler::number |     (C++                          |
|     (C++                          |     fun                           |
|     function)](api/langua         | ction)](api/languages/cpp_api.htm |
| ges/cpp_api.html#_CPPv4N5cudaq14m | l#_CPPv4N5cudaq13sample_result15h |
| atrix_handler6numberENSt6size_tE) | as_even_parityENSt11string_viewE) |
| -                                 | -   [cuda                         |
| [cudaq::matrix_handler::operator= | q::sample_result::has_expectation |
|     (C++                          |     (C++                          |
|     fun                           |     funct                         |
| ction)](api/languages/cpp_api.htm | ion)](api/languages/cpp_api.html# |
| l#_CPPv4I0_NSt11enable_if_tIXaant | _CPPv4NK5cudaq13sample_result15ha |
| NSt7is_sameI1T14matrix_handlerE5v | s_expectationEKNSt11string_viewE) |
| alueENSt12is_base_of_vI16operator | -   [cu                           |
| _handler1TEEEbEEEN5cudaq14matrix_ | daq::sample_result::most_probable |
| handleraSER14matrix_handlerRK1T), |     (C++                          |
|     [\[1\]](api/languages         |     fun                           |
| /cpp_api.html#_CPPv4N5cudaq14matr | ction)](api/languages/cpp_api.htm |
| ix_handleraSERK14matrix_handler), | l#_CPPv4NK5cudaq13sample_result13 |
|     [\[2\]](api/language          | most_probableEKNSt11string_viewE) |
| s/cpp_api.html#_CPPv4N5cudaq14mat | -                                 |
| rix_handleraSERR14matrix_handler) | [cudaq::sample_result::operator+= |
| -   [                             |     (C++                          |
| cudaq::matrix_handler::operator== |     function)](api/langua         |
|     (C++                          | ges/cpp_api.html#_CPPv4N5cudaq13s |
|     function)](api/languages      | ample_resultpLERK13sample_result) |
| /cpp_api.html#_CPPv4NK5cudaq14mat | -                                 |
| rix_handlereqERK14matrix_handler) |  [cudaq::sample_result::operator= |
| -                                 |     (C++                          |
|    [cudaq::matrix_handler::parity |     function)](api/langua         |
|     (C++                          | ges/cpp_api.html#_CPPv4N5cudaq13s |
|     function)](api/langua         | ample_resultaSERR13sample_result) |
| ges/cpp_api.html#_CPPv4N5cudaq14m | -                                 |
| atrix_handler6parityENSt6size_tE) | [cudaq::sample_result::operator== |
| -                                 |     (C++                          |
|  [cudaq::matrix_handler::position |     function)](api/languag        |
|     (C++                          | es/cpp_api.html#_CPPv4NK5cudaq13s |
|     function)](api/language       | ample_resulteqERK13sample_result) |
| s/cpp_api.html#_CPPv4N5cudaq14mat | -   [                             |
| rix_handler8positionENSt6size_tE) | cudaq::sample_result::probability |
| -   [cudaq::                      |     (C++                          |
| matrix_handler::remove_definition |     function)](api/lan            |
|     (C++                          | guages/cpp_api.html#_CPPv4NK5cuda |
|     fu                            | q13sample_result11probabilityENSt |
| nction)](api/languages/cpp_api.ht | 11string_viewEKNSt11string_viewE) |
| ml#_CPPv4N5cudaq14matrix_handler1 | -   [cud                          |
| 7remove_definitionERKNSt6stringE) | aq::sample_result::register_names |
| -                                 |     (C++                          |
|   [cudaq::matrix_handler::squeeze |     function)](api/langu          |
|     (C++                          | ages/cpp_api.html#_CPPv4NK5cudaq1 |
|     function)](api/languag        | 3sample_result14register_namesEv) |
| es/cpp_api.html#_CPPv4N5cudaq14ma | -                                 |
| trix_handler7squeezeENSt6size_tE) |    [cudaq::sample_result::reorder |
| -   [cudaq::m                     |     (C++                          |
| atrix_handler::to_diagonal_matrix |     function)](api/langua         |
|     (C++                          | ges/cpp_api.html#_CPPv4N5cudaq13s |
|     function)](api/lang           | ample_result7reorderERKNSt6vector |
| uages/cpp_api.html#_CPPv4NK5cudaq | INSt6size_tEEEKNSt11string_viewE) |
| 14matrix_handler18to_diagonal_mat | -   [cu                           |
| rixERNSt13unordered_mapINSt6size_ | daq::sample_result::sample_result |
| tENSt7int64_tEEERKNSt13unordered_ |     (C++                          |
| mapINSt6stringENSt7complexIdEEEE) |     function)](api/               |
| -                                 | languages/cpp_api.html#_CPPv4N5cu |
| [cudaq::matrix_handler::to_matrix | daq13sample_result13sample_result |
|     (C++                          | E16CountsDictionary10cudaq_json), |
|     function)                     |     [                             |
| ](api/languages/cpp_api.html#_CPP | \[1\]](api/languages/cpp_api.html |
| v4NK5cudaq14matrix_handler9to_mat | #_CPPv4N5cudaq13sample_result13sa |
| rixERNSt13unordered_mapINSt6size_ | mple_resultERK15ExecutionResult), |
| tENSt7int64_tEEERKNSt13unordered_ |     [\[2\]](api/la                |
| mapINSt6stringENSt7complexIdEEEE) | nguages/cpp_api.html#_CPPv4N5cuda |
| -                                 | q13sample_result13sample_resultER |
| [cudaq::matrix_handler::to_string | KNSt6vectorI15ExecutionResultEE), |
|     (C++                          |                                   |
|     function)](api/               |  [\[3\]](api/languages/cpp_api.ht |
| languages/cpp_api.html#_CPPv4NK5c | ml#_CPPv4N5cudaq13sample_result13 |
| udaq14matrix_handler9to_stringEb) | sample_resultERR13sample_result), |
| -                                 |     [                             |
| [cudaq::matrix_handler::unique_id | \[4\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq13sample_result13sa |
|     function)](api/               | mple_resultERR15ExecutionResult), |
| languages/cpp_api.html#_CPPv4NK5c |     [\[5\]](api/lan               |
| udaq14matrix_handler9unique_idEv) | guages/cpp_api.html#_CPPv4N5cudaq |
| -   [cudaq:                       | 13sample_result13sample_resultEdR |
| :matrix_handler::\~matrix_handler | KNSt6vectorI15ExecutionResultEE), |
|     (C++                          |     [\[6\]](api/lan               |
|     functi                        | guages/cpp_api.html#_CPPv4N5cudaq |
| on)](api/languages/cpp_api.html#_ | 13sample_result13sample_resultEv) |
| CPPv4N5cudaq14matrix_handlerD0Ev) | -                                 |
| -   [cudaq::matrix_op (C++        |  [cudaq::sample_result::serialize |
|     type)](api/languages/cpp_a    |     (C++                          |
| pi.html#_CPPv4N5cudaq9matrix_opE) |     function)](api                |
| -   [cudaq::matrix_op_term (C++   | /languages/cpp_api.html#_CPPv4NK5 |
|                                   | cudaq13sample_result9serializeEv) |
|  type)](api/languages/cpp_api.htm | -   [cudaq::sample_result::size   |
| l#_CPPv4N5cudaq14matrix_op_termE) |     (C++                          |
| -                                 |     function)](api/languages/c    |
|    [cudaq::mdiag_operator_handler | pp_api.html#_CPPv4NK5cudaq13sampl |
|     (C++                          | e_result4sizeEKNSt11string_viewE) |
|     class)](                      | -   [cudaq::sample_result::to_map |
| api/languages/cpp_api.html#_CPPv4 |     (C++                          |
| N5cudaq22mdiag_operator_handlerE) |     function)](api/languages/cpp  |
| -   [cudaq::measure_handle (C++   | _api.html#_CPPv4NK5cudaq13sample_ |
|                                   | result6to_mapEKNSt11string_viewE) |
| class)](api/languages/cpp_api.htm | -   [cuda                         |
| l#_CPPv4N5cudaq14measure_handleE) | q::sample_result::\~sample_result |
| -   [cudaq::measure_result (C++   |     (C++                          |
|                                   |     funct                         |
|  type)](api/languages/cpp_api.htm | ion)](api/languages/cpp_api.html# |
| l#_CPPv4N5cudaq14measure_resultE) | _CPPv4N5cudaq13sample_resultD0Ev) |
| -   [cudaq::mpi (C++              | -   [cudaq::scalar_callback (C++  |
|     type)](api/languages          |     c                             |
| /cpp_api.html#_CPPv4N5cudaq3mpiE) | lass)](api/languages/cpp_api.html |
| -   [cudaq::mpi::all_gather (C++  | #_CPPv4N5cudaq15scalar_callbackE) |
|     fu                            | -   [c                            |
| nction)](api/languages/cpp_api.ht | udaq::scalar_callback::operator() |
| ml#_CPPv4N5cudaq3mpi10all_gatherE |     (C++                          |
| RNSt6vectorIdEERKNSt6vectorIdEE), |     function)](api/language       |
|                                   | s/cpp_api.html#_CPPv4NK5cudaq15sc |
|   [\[1\]](api/languages/cpp_api.h | alar_callbackclERKNSt13unordered_ |
| tml#_CPPv4N5cudaq3mpi10all_gather | mapINSt6stringENSt7complexIdEEEE) |
| ERNSt6vectorIiEERKNSt6vectorIiEE) | -   [                             |
| -   [cudaq::mpi::all_reduce (C++  | cudaq::scalar_callback::operator= |
|                                   |     (C++                          |
|  function)](api/languages/cpp_api |     function)](api/languages/c    |
| .html#_CPPv4I00EN5cudaq3mpi10all_ | pp_api.html#_CPPv4N5cudaq15scalar |
| reduceE1TRK1TRK14BinaryFunction), | _callbackaSERK15scalar_callback), |
|     [\[1\]](api/langu             |     [\[1\]](api/languages/        |
| ages/cpp_api.html#_CPPv4I00EN5cud | cpp_api.html#_CPPv4N5cudaq15scala |
| aq3mpi10all_reduceE1TRK1TRK4Func) | r_callbackaSERR15scalar_callback) |
| -   [cudaq::mpi::broadcast (C++   | -   [cudaq:                       |
|     function)](api/               | :scalar_callback::scalar_callback |
| languages/cpp_api.html#_CPPv4N5cu |     (C++                          |
| daq3mpi9broadcastERNSt6stringEi), |     function)](api/languag        |
|     [\[1\]](api/la                | es/cpp_api.html#_CPPv4I0_NSt11ena |
| nguages/cpp_api.html#_CPPv4N5cuda | ble_if_tINSt16is_invocable_r_vINS |
| q3mpi9broadcastERNSt6vectorIdEEi) | t7complexIdEE8CallableRKNSt13unor |
| -   [cudaq::mpi::finalize (C++    | dered_mapINSt6stringENSt7complexI |
|     f                             | dEEEEEEbEEEN5cudaq15scalar_callba |
| unction)](api/languages/cpp_api.h | ck15scalar_callbackERR8Callable), |
| tml#_CPPv4N5cudaq3mpi8finalizeEv) |     [\[1\                         |
| -   [cudaq::mpi::initialize (C++  | ]](api/languages/cpp_api.html#_CP |
|     function                      | Pv4N5cudaq15scalar_callback15scal |
| )](api/languages/cpp_api.html#_CP | ar_callbackERK15scalar_callback), |
| Pv4N5cudaq3mpi10initializeEiPPc), |     [\[2                          |
|     [                             | \]](api/languages/cpp_api.html#_C |
| \[1\]](api/languages/cpp_api.html | PPv4N5cudaq15scalar_callback15sca |
| #_CPPv4N5cudaq3mpi10initializeEv) | lar_callbackERR15scalar_callback) |
| -   [cudaq::mpi::is_initialized   | -   [cudaq::scalar_operator (C++  |
|     (C++                          |     c                             |
|     function                      | lass)](api/languages/cpp_api.html |
| )](api/languages/cpp_api.html#_CP | #_CPPv4N5cudaq15scalar_operatorE) |
| Pv4N5cudaq3mpi14is_initializedEv) | -                                 |
| -   [cudaq::mpi::num_ranks (C++   | [cudaq::scalar_operator::evaluate |
|     fu                            |     (C++                          |
| nction)](api/languages/cpp_api.ht |                                   |
| ml#_CPPv4N5cudaq3mpi9num_ranksEv) |    function)](api/languages/cpp_a |
| -   [cudaq::mpi::rank (C++        | pi.html#_CPPv4NK5cudaq15scalar_op |
|                                   | erator8evaluateERKNSt13unordered_ |
|    function)](api/languages/cpp_a | mapINSt6stringENSt7complexIdEEEE) |
| pi.html#_CPPv4N5cudaq3mpi4rankEv) | -   [cudaq::scalar_ope            |
| -   [cudaq::noise_model (C++      | rator::get_parameter_descriptions |
|                                   |     (C++                          |
|    class)](api/languages/cpp_api. |     f                             |
| html#_CPPv4N5cudaq11noise_modelE) | unction)](api/languages/cpp_api.h |
| -   [cudaq::n                     | tml#_CPPv4NK5cudaq15scalar_operat |
| oise_model::add_all_qubit_channel | or26get_parameter_descriptionsEv) |
|     (C++                          | -   [cu                           |
|     function)](api                | daq::scalar_operator::is_constant |
| /languages/cpp_api.html#_CPPv4IDp |     (C++                          |
| EN5cudaq11noise_model21add_all_qu |     function)](api/lang           |
| bit_channelEvRK13kraus_channeli), | uages/cpp_api.html#_CPPv4NK5cudaq |
|     [\[1\]](api/langua            | 15scalar_operator11is_constantEv) |
| ges/cpp_api.html#_CPPv4N5cudaq11n | -   [c                            |
| oise_model21add_all_qubit_channel | udaq::scalar_operator::operator\* |
| ERKNSt6stringERK13kraus_channeli) |     (C++                          |
| -                                 |     function                      |
|  [cudaq::noise_model::add_channel | )](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4N5cudaq15scalar_operatormlENSt |
|     funct                         | 7complexIdEERK15scalar_operator), |
| ion)](api/languages/cpp_api.html# |     [\[1\                         |
| _CPPv4IDpEN5cudaq11noise_model11a | ]](api/languages/cpp_api.html#_CP |
| dd_channelEvRK15PredicateFuncTy), | Pv4N5cudaq15scalar_operatormlENSt |
|     [\[1\]](api/languages/cpp_    | 7complexIdEERR15scalar_operator), |
| api.html#_CPPv4IDpEN5cudaq11noise |     [\[2\]](api/languages/cp      |
| _model11add_channelEvRKNSt6vector | p_api.html#_CPPv4N5cudaq15scalar_ |
| INSt6size_tEEERK13kraus_channel), | operatormlEdRK15scalar_operator), |
|     [\[2\]](ap                    |     [\[3\]](api/languages/cp      |
| i/languages/cpp_api.html#_CPPv4N5 | p_api.html#_CPPv4N5cudaq15scalar_ |
| cudaq11noise_model11add_channelER | operatormlEdRR15scalar_operator), |
| KNSt6stringERK15PredicateFuncTy), |     [\[4\]](api/languages         |
|                                   | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| [\[3\]](api/languages/cpp_api.htm | alar_operatormlENSt7complexIdEE), |
| l#_CPPv4N5cudaq11noise_model11add |     [\[5\]](api/languages/cpp     |
| _channelERKNSt6stringERKNSt6vecto | _api.html#_CPPv4NKR5cudaq15scalar |
| rINSt6size_tEEERK13kraus_channel) | _operatormlERK15scalar_operator), |
| -   [cudaq::noise_model::empty    |     [\[6\]]                       |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     function                      | 4NKR5cudaq15scalar_operatormlEd), |
| )](api/languages/cpp_api.html#_CP |     [\[7\]](api/language          |
| Pv4NK5cudaq11noise_model5emptyEv) | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| -                                 | alar_operatormlENSt7complexIdEE), |
| [cudaq::noise_model::get_channels |     [\[8\]](api/languages/cp      |
|     (C++                          | p_api.html#_CPPv4NO5cudaq15scalar |
|     function)](api/l              | _operatormlERK15scalar_operator), |
| anguages/cpp_api.html#_CPPv4I0ENK |     [\[9\                         |
| 5cudaq11noise_model12get_channels | ]](api/languages/cpp_api.html#_CP |
| ENSt6vectorI13kraus_channelEERKNS | Pv4NO5cudaq15scalar_operatormlEd) |
| t6vectorINSt6size_tEEERKNSt6vecto | -   [cu                           |
| rINSt6size_tEEERKNSt6vectorIdEE), | daq::scalar_operator::operator\*= |
|     [\[1\]](api/languages/cpp_a   |     (C++                          |
| pi.html#_CPPv4NK5cudaq11noise_mod |     function)](api/languag        |
| el12get_channelsERKNSt6stringERKN | es/cpp_api.html#_CPPv4N5cudaq15sc |
| St6vectorINSt6size_tEEERKNSt6vect | alar_operatormLENSt7complexIdEE), |
| orINSt6size_tEEERKNSt6vectorIdEE) |     [\[1\]](api/languages/c       |
| -                                 | pp_api.html#_CPPv4N5cudaq15scalar |
|  [cudaq::noise_model::noise_model | _operatormLERK15scalar_operator), |
|     (C++                          |     [\[2                          |
|     function)](api                | \]](api/languages/cpp_api.html#_C |
| /languages/cpp_api.html#_CPPv4N5c | PPv4N5cudaq15scalar_operatormLEd) |
| udaq11noise_model11noise_modelEv) | -   [                             |
| -   [cu                           | cudaq::scalar_operator::operator+ |
| daq::noise_model::PredicateFuncTy |     (C++                          |
|     (C++                          |     function                      |
|     type)](api/la                 | )](api/languages/cpp_api.html#_CP |
| nguages/cpp_api.html#_CPPv4N5cuda | Pv4N5cudaq15scalar_operatorplENSt |
| q11noise_model15PredicateFuncTyE) | 7complexIdEERK15scalar_operator), |
| -   [cud                          |     [\[1\                         |
| aq::noise_model::register_channel | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4N5cudaq15scalar_operatorplENSt |
|     function)](api/languages      | 7complexIdEERR15scalar_operator), |
| /cpp_api.html#_CPPv4I00EN5cudaq11 |     [\[2\]](api/languages/cp      |
| noise_model16register_channelEvv) | p_api.html#_CPPv4N5cudaq15scalar_ |
| -   [cudaq::                      | operatorplEdRK15scalar_operator), |
| noise_model::requires_constructor |     [\[3\]](api/languages/cp      |
|     (C++                          | p_api.html#_CPPv4N5cudaq15scalar_ |
|     type)](api/languages/cp       | operatorplEdRR15scalar_operator), |
| p_api.html#_CPPv4I0DpEN5cudaq11no |     [\[4\]](api/languages         |
| ise_model20requires_constructorE) | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| -   [cudaq::noise_model_type (C++ | alar_operatorplENSt7complexIdEE), |
|     e                             |     [\[5\]](api/languages/cpp     |
| num)](api/languages/cpp_api.html# | _api.html#_CPPv4NKR5cudaq15scalar |
| _CPPv4N5cudaq16noise_model_typeE) | _operatorplERK15scalar_operator), |
| -   [cudaq::no                    |     [\[6\]]                       |
| ise_model_type::amplitude_damping | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4NKR5cudaq15scalar_operatorplEd), |
|     enumerator)](api/languages    |     [\[7\]]                       |
| /cpp_api.html#_CPPv4N5cudaq16nois | (api/languages/cpp_api.html#_CPPv |
| e_model_type17amplitude_dampingE) | 4NKR5cudaq15scalar_operatorplEv), |
| -   [cudaq::noise_mode            |     [\[8\]](api/language          |
| l_type::amplitude_damping_channel | s/cpp_api.html#_CPPv4NO5cudaq15sc |
|     (C++                          | alar_operatorplENSt7complexIdEE), |
|     e                             |     [\[9\]](api/languages/cp      |
| numerator)](api/languages/cpp_api | p_api.html#_CPPv4NO5cudaq15scalar |
| .html#_CPPv4N5cudaq16noise_model_ | _operatorplERK15scalar_operator), |
| type25amplitude_damping_channelE) |     [\[10\]                       |
| -   [cudaq::n                     | ](api/languages/cpp_api.html#_CPP |
| oise_model_type::bit_flip_channel | v4NO5cudaq15scalar_operatorplEd), |
|     (C++                          |     [\[11\                        |
|     enumerator)](api/language     | ]](api/languages/cpp_api.html#_CP |
| s/cpp_api.html#_CPPv4N5cudaq16noi | Pv4NO5cudaq15scalar_operatorplEv) |
| se_model_type16bit_flip_channelE) | -   [c                            |
| -   [cudaq::                      | udaq::scalar_operator::operator+= |
| noise_model_type::depolarization1 |     (C++                          |
|     (C++                          |     function)](api/languag        |
|     enumerator)](api/languag      | es/cpp_api.html#_CPPv4N5cudaq15sc |
| es/cpp_api.html#_CPPv4N5cudaq16no | alar_operatorpLENSt7complexIdEE), |
| ise_model_type15depolarization1E) |     [\[1\]](api/languages/c       |
| -   [cudaq::                      | pp_api.html#_CPPv4N5cudaq15scalar |
| noise_model_type::depolarization2 | _operatorpLERK15scalar_operator), |
|     (C++                          |     [\[2                          |
|     enumerator)](api/languag      | \]](api/languages/cpp_api.html#_C |
| es/cpp_api.html#_CPPv4N5cudaq16no | PPv4N5cudaq15scalar_operatorpLEd) |
| ise_model_type15depolarization2E) | -   [                             |
| -   [cudaq::noise_m               | cudaq::scalar_operator::operator- |
| odel_type::depolarization_channel |     (C++                          |
|     (C++                          |     function                      |
|                                   | )](api/languages/cpp_api.html#_CP |
|   enumerator)](api/languages/cpp_ | Pv4N5cudaq15scalar_operatormiENSt |
| api.html#_CPPv4N5cudaq16noise_mod | 7complexIdEERK15scalar_operator), |
| el_type22depolarization_channelE) |     [\[1\                         |
| -                                 | ]](api/languages/cpp_api.html#_CP |
|  [cudaq::noise_model_type::pauli1 | Pv4N5cudaq15scalar_operatormiENSt |
|     (C++                          | 7complexIdEERR15scalar_operator), |
|     enumerator)](a                |     [\[2\]](api/languages/cp      |
| pi/languages/cpp_api.html#_CPPv4N | p_api.html#_CPPv4N5cudaq15scalar_ |
| 5cudaq16noise_model_type6pauli1E) | operatormiEdRK15scalar_operator), |
| -                                 |     [\[3\]](api/languages/cp      |
|  [cudaq::noise_model_type::pauli2 | p_api.html#_CPPv4N5cudaq15scalar_ |
|     (C++                          | operatormiEdRR15scalar_operator), |
|     enumerator)](a                |     [\[4\]](api/languages         |
| pi/languages/cpp_api.html#_CPPv4N | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| 5cudaq16noise_model_type6pauli2E) | alar_operatormiENSt7complexIdEE), |
| -   [cudaq                        |     [\[5\]](api/languages/cpp     |
| ::noise_model_type::phase_damping | _api.html#_CPPv4NKR5cudaq15scalar |
|     (C++                          | _operatormiERK15scalar_operator), |
|     enumerator)](api/langu        |     [\[6\]]                       |
| ages/cpp_api.html#_CPPv4N5cudaq16 | (api/languages/cpp_api.html#_CPPv |
| noise_model_type13phase_dampingE) | 4NKR5cudaq15scalar_operatormiEd), |
| -   [cudaq::noi                   |     [\[7\]]                       |
| se_model_type::phase_flip_channel | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4NKR5cudaq15scalar_operatormiEv), |
|     enumerator)](api/languages/   |     [\[8\]](api/language          |
| cpp_api.html#_CPPv4N5cudaq16noise | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| _model_type18phase_flip_channelE) | alar_operatormiENSt7complexIdEE), |
| -                                 |     [\[9\]](api/languages/cp      |
| [cudaq::noise_model_type::unknown | p_api.html#_CPPv4NO5cudaq15scalar |
|     (C++                          | _operatormiERK15scalar_operator), |
|     enumerator)](ap               |     [\[10\]                       |
| i/languages/cpp_api.html#_CPPv4N5 | ](api/languages/cpp_api.html#_CPP |
| cudaq16noise_model_type7unknownE) | v4NO5cudaq15scalar_operatormiEd), |
| -                                 |     [\[11\                        |
| [cudaq::noise_model_type::x_error | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4NO5cudaq15scalar_operatormiEv) |
|     enumerator)](ap               | -   [c                            |
| i/languages/cpp_api.html#_CPPv4N5 | udaq::scalar_operator::operator-= |
| cudaq16noise_model_type7x_errorE) |     (C++                          |
| -                                 |     function)](api/languag        |
| [cudaq::noise_model_type::y_error | es/cpp_api.html#_CPPv4N5cudaq15sc |
|     (C++                          | alar_operatormIENSt7complexIdEE), |
|     enumerator)](ap               |     [\[1\]](api/languages/c       |
| i/languages/cpp_api.html#_CPPv4N5 | pp_api.html#_CPPv4N5cudaq15scalar |
| cudaq16noise_model_type7y_errorE) | _operatormIERK15scalar_operator), |
| -                                 |     [\[2                          |
| [cudaq::noise_model_type::z_error | \]](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq15scalar_operatormIEd) |
|     enumerator)](ap               | -   [                             |
| i/languages/cpp_api.html#_CPPv4N5 | cudaq::scalar_operator::operator/ |
| cudaq16noise_model_type7z_errorE) |     (C++                          |
| -   [cudaq::num_available_gpus    |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     function                      | Pv4N5cudaq15scalar_operatordvENSt |
| )](api/languages/cpp_api.html#_CP | 7complexIdEERK15scalar_operator), |
| Pv4N5cudaq18num_available_gpusEv) |     [\[1\                         |
| -   [cudaq::observe (C++          | ]](api/languages/cpp_api.html#_CP |
|     function)]                    | Pv4N5cudaq15scalar_operatordvENSt |
| (api/languages/cpp_api.html#_CPPv | 7complexIdEERR15scalar_operator), |
| 4I00DpEN5cudaq7observeENSt6vector |     [\[2\]](api/languages/cp      |
| I14observe_resultEERR13QuantumKer | p_api.html#_CPPv4N5cudaq15scalar_ |
| nelRK15SpinOpContainerDpRR4Args), | operatordvEdRK15scalar_operator), |
|     [\[1\]](api/languages/cpp_ap  |     [\[3\]](api/languages/cp      |
| i.html#_CPPv4I0DpEN5cudaq7observe | p_api.html#_CPPv4N5cudaq15scalar_ |
| E14observe_resultNSt6size_tERR13Q | operatordvEdRR15scalar_operator), |
| uantumKernelRK7spin_opDpRR4Args), |     [\[4\]](api/languages         |
|     [\[                           | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| 2\]](api/languages/cpp_api.html#_ | alar_operatordvENSt7complexIdEE), |
| CPPv4I0DpEN5cudaq7observeE14obser |     [\[5\]](api/languages/cpp     |
| ve_resultRK15observe_optionsRR13Q | _api.html#_CPPv4NKR5cudaq15scalar |
| uantumKernelRK7spin_opDpRR4Args), | _operatordvERK15scalar_operator), |
|     [\[3\]](api/lang              |     [\[6\]]                       |
| uages/cpp_api.html#_CPPv4I0DpEN5c | (api/languages/cpp_api.html#_CPPv |
| udaq7observeE14observe_resultRR13 | 4NKR5cudaq15scalar_operatordvEd), |
| QuantumKernelRK7spin_opDpRR4Args) |     [\[7\]](api/language          |
| -   [cudaq::observe_options (C++  | s/cpp_api.html#_CPPv4NO5cudaq15sc |
|     st                            | alar_operatordvENSt7complexIdEE), |
| ruct)](api/languages/cpp_api.html |     [\[8\]](api/languages/cp      |
| #_CPPv4N5cudaq15observe_optionsE) | p_api.html#_CPPv4NO5cudaq15scalar |
| -   [cudaq::observe_result (C++   | _operatordvERK15scalar_operator), |
|                                   |     [\[9\                         |
| class)](api/languages/cpp_api.htm | ]](api/languages/cpp_api.html#_CP |
| l#_CPPv4N5cudaq14observe_resultE) | Pv4NO5cudaq15scalar_operatordvEd) |
| -                                 | -   [c                            |
|    [cudaq::observe_result::counts | udaq::scalar_operator::operator/= |
|     (C++                          |     (C++                          |
|     function)](api/languages/c    |     function)](api/languag        |
| pp_api.html#_CPPv4N5cudaq14observ | es/cpp_api.html#_CPPv4N5cudaq15sc |
| e_result6countsERK12spin_op_term) | alar_operatordVENSt7complexIdEE), |
| -   [cudaq::observe_result::dump  |     [\[1\]](api/languages/c       |
|     (C++                          | pp_api.html#_CPPv4N5cudaq15scalar |
|     function)                     | _operatordVERK15scalar_operator), |
| ](api/languages/cpp_api.html#_CPP |     [\[2                          |
| v4N5cudaq14observe_result4dumpEv) | \]](api/languages/cpp_api.html#_C |
| -   [c                            | PPv4N5cudaq15scalar_operatordVEd) |
| udaq::observe_result::expectation | -   [                             |
|     (C++                          | cudaq::scalar_operator::operator= |
|                                   |     (C++                          |
| function)](api/languages/cpp_api. |     function)](api/languages/c    |
| html#_CPPv4N5cudaq14observe_resul | pp_api.html#_CPPv4N5cudaq15scalar |
| t11expectationERK12spin_op_term), | _operatoraSERK15scalar_operator), |
|     [\[1\]](api/la                |     [\[1\]](api/languages/        |
| nguages/cpp_api.html#_CPPv4N5cuda | cpp_api.html#_CPPv4N5cudaq15scala |
| q14observe_result11expectationEv) | r_operatoraSERR15scalar_operator) |
| -   [cuda                         | -   [c                            |
| q::observe_result::id_coefficient | udaq::scalar_operator::operator== |
|     (C++                          |     (C++                          |
|     function)](api/langu          |     function)](api/languages/c    |
| ages/cpp_api.html#_CPPv4N5cudaq14 | pp_api.html#_CPPv4NK5cudaq15scala |
| observe_result14id_coefficientEv) | r_operatoreqERK15scalar_operator) |
| -   [cuda                         | -   [cudaq:                       |
| q::observe_result::observe_result | :scalar_operator::scalar_operator |
|     (C++                          |     (C++                          |
|                                   |     func                          |
|   function)](api/languages/cpp_ap | tion)](api/languages/cpp_api.html |
| i.html#_CPPv4N5cudaq14observe_res | #_CPPv4N5cudaq15scalar_operator15 |
| ult14observe_resultEdRK7spin_op), | scalar_operatorENSt7complexIdEE), |
|     [\[1\]](a                     |     [\[1\]](api/langu             |
| pi/languages/cpp_api.html#_CPPv4N | ages/cpp_api.html#_CPPv4N5cudaq15 |
| 5cudaq14observe_result14observe_r | scalar_operator15scalar_operatorE |
| esultEdRK7spin_op13sample_result) | RK15scalar_callbackRRNSt13unorder |
| -                                 | ed_mapINSt6stringENSt6stringEEE), |
|  [cudaq::observe_result::operator |     [\[2\                         |
|     double (C++                   | ]](api/languages/cpp_api.html#_CP |
|     functio                       | Pv4N5cudaq15scalar_operator15scal |
| n)](api/languages/cpp_api.html#_C | ar_operatorERK15scalar_operator), |
| PPv4N5cudaq14observe_resultcvdEv) |     [\[3\]](api/langu             |
| -                                 | ages/cpp_api.html#_CPPv4N5cudaq15 |
|  [cudaq::observe_result::raw_data | scalar_operator15scalar_operatorE |
|     (C++                          | RR15scalar_callbackRRNSt13unorder |
|     function)](ap                 | ed_mapINSt6stringENSt6stringEEE), |
| i/languages/cpp_api.html#_CPPv4N5 |     [\[4\                         |
| cudaq14observe_result8raw_dataEv) | ]](api/languages/cpp_api.html#_CP |
| -   [cudaq::operator_handler (C++ | Pv4N5cudaq15scalar_operator15scal |
|     cl                            | ar_operatorERR15scalar_operator), |
| ass)](api/languages/cpp_api.html# |     [\[5\]](api/language          |
| _CPPv4N5cudaq16operator_handlerE) | s/cpp_api.html#_CPPv4N5cudaq15sca |
| -   [cudaq::optimizable_function  | lar_operator15scalar_operatorEd), |
|     (C++                          |     [\[6\]](api/languag           |
|     class)                        | es/cpp_api.html#_CPPv4N5cudaq15sc |
| ](api/languages/cpp_api.html#_CPP | alar_operator15scalar_operatorEv) |
| v4N5cudaq20optimizable_functionE) | -   [                             |
| -   [cudaq::optimization_result   | cudaq::scalar_operator::to_matrix |
|     (C++                          |     (C++                          |
|     type                          |                                   |
| )](api/languages/cpp_api.html#_CP |   function)](api/languages/cpp_ap |
| Pv4N5cudaq19optimization_resultE) | i.html#_CPPv4NK5cudaq15scalar_ope |
| -   [cudaq::optimizer (C++        | rator9to_matrixERKNSt13unordered_ |
|     class)](api/languages/cpp_a   | mapINSt6stringENSt7complexIdEEEE) |
| pi.html#_CPPv4N5cudaq9optimizerE) | -   [                             |
| -   [cudaq::optimizer::optimize   | cudaq::scalar_operator::to_string |
|     (C++                          |     (C++                          |
|                                   |     function)](api/l              |
|  function)](api/languages/cpp_api | anguages/cpp_api.html#_CPPv4NK5cu |
| .html#_CPPv4N5cudaq9optimizer8opt | daq15scalar_operator9to_stringEv) |
| imizeEKiRR20optimizable_function) | -   [cudaq::s                     |
| -   [cu                           | calar_operator::\~scalar_operator |
| daq::optimizer::requiresGradients |     (C++                          |
|     (C++                          |     functio                       |
|     function)](api/la             | n)](api/languages/cpp_api.html#_C |
| nguages/cpp_api.html#_CPPv4N5cuda | PPv4N5cudaq15scalar_operatorD0Ev) |
| q9optimizer17requiresGradientsEv) | -   [cudaq::set_noise (C++        |
| -   [cudaq::orca (C++             |     function)](api/langu          |
|     type)](api/languages/         | ages/cpp_api.html#_CPPv4N5cudaq9s |
| cpp_api.html#_CPPv4N5cudaq4orcaE) | et_noiseERKN5cudaq11noise_modelE) |
| -   [cudaq::orca::sample (C++     | -   [cudaq::set_random_seed (C++  |
|     function)](api/languages/c    |     function)](api/               |
| pp_api.html#_CPPv4N5cudaq4orca6sa | languages/cpp_api.html#_CPPv4N5cu |
| mpleERNSt6vectorINSt6size_tEEERNS | daq15set_random_seedENSt6size_tE) |
| t6vectorINSt6size_tEEERNSt6vector | -   [cudaq::simulation_precision  |
| IdEERNSt6vectorIdEEiNSt6size_tE), |     (C++                          |
|     [\[1\]]                       |     enum)                         |
| (api/languages/cpp_api.html#_CPPv | ](api/languages/cpp_api.html#_CPP |
| 4N5cudaq4orca6sampleERNSt6vectorI | v4N5cudaq20simulation_precisionE) |
| NSt6size_tEEERNSt6vectorINSt6size | -   [                             |
| _tEEERNSt6vectorIdEEiNSt6size_tE) | cudaq::simulation_precision::fp32 |
| -   [cudaq::orca::sample_async    |     (C++                          |
|     (C++                          |     enumerator)](api              |
|                                   | /languages/cpp_api.html#_CPPv4N5c |
| function)](api/languages/cpp_api. | udaq20simulation_precision4fp32E) |
| html#_CPPv4N5cudaq4orca12sample_a | -   [                             |
| syncERNSt6vectorINSt6size_tEEERNS | cudaq::simulation_precision::fp64 |
| t6vectorINSt6size_tEEERNSt6vector |     (C++                          |
| IdEERNSt6vectorIdEEiNSt6size_tE), |     enumerator)](api              |
|     [\[1\]](api/la                | /languages/cpp_api.html#_CPPv4N5c |
| nguages/cpp_api.html#_CPPv4N5cuda | udaq20simulation_precision4fp64E) |
| q4orca12sample_asyncERNSt6vectorI | -   [cudaq::SimulationState (C++  |
| NSt6size_tEEERNSt6vectorINSt6size |     c                             |
| _tEEERNSt6vectorIdEEiNSt6size_tE) | lass)](api/languages/cpp_api.html |
| -   [cudaq::OrcaRemoteRESTQPU     | #_CPPv4N5cudaq15SimulationStateE) |
|     (C++                          | -   [                             |
|     cla                           | cudaq::SimulationState::precision |
| ss)](api/languages/cpp_api.html#_ |     (C++                          |
| CPPv4N5cudaq17OrcaRemoteRESTQPUE) |     enum)](api                    |
| -   [cudaq::other_policies (C++   | /languages/cpp_api.html#_CPPv4N5c |
|     s                             | udaq15SimulationState9precisionE) |
| truct)](api/languages/cpp_api.htm | -   [cudaq:                       |
| l#_CPPv4N5cudaq14other_policiesE) | :SimulationState::precision::fp32 |
| -   [cudaq::PasqalRemoteRESTQPU   |     (C++                          |
|     (C++                          |     enumerator)](api/lang         |
|     class                         | uages/cpp_api.html#_CPPv4N5cudaq1 |
| )](api/languages/cpp_api.html#_CP | 5SimulationState9precision4fp32E) |
| Pv4N5cudaq19PasqalRemoteRESTQPUE) | -   [cudaq:                       |
| -   [cudaq::pauli1 (C++           | :SimulationState::precision::fp64 |
|     class)](api/languages/cp      |     (C++                          |
| p_api.html#_CPPv4N5cudaq6pauli1E) |     enumerator)](api/lang         |
| -                                 | uages/cpp_api.html#_CPPv4N5cudaq1 |
|    [cudaq::pauli1::num_parameters | 5SimulationState9precision4fp64E) |
|     (C++                          | -                                 |
|     member)]                      |   [cudaq::SimulationState::Tensor |
| (api/languages/cpp_api.html#_CPPv |     (C++                          |
| 4N5cudaq6pauli114num_parametersE) |     struct)](                     |
| -   [cudaq::pauli1::num_targets   | api/languages/cpp_api.html#_CPPv4 |
|     (C++                          | N5cudaq15SimulationState6TensorE) |
|     membe                         | -   [cudaq::spin_handler (C++     |
| r)](api/languages/cpp_api.html#_C |                                   |
| PPv4N5cudaq6pauli111num_targetsE) |   class)](api/languages/cpp_api.h |
| -   [cudaq::pauli1::pauli1 (C++   | tml#_CPPv4N5cudaq12spin_handlerE) |
|     function)](api/languages/cpp_ | -   [cudaq:                       |
| api.html#_CPPv4N5cudaq6pauli16pau | :spin_handler::to_diagonal_matrix |
| li1ERKNSt6vectorIN5cudaq4realEEE) |     (C++                          |
| -   [cudaq::pauli2 (C++           |     function)](api/la             |
|     class)](api/languages/cp      | nguages/cpp_api.html#_CPPv4NK5cud |
| p_api.html#_CPPv4N5cudaq6pauli2E) | aq12spin_handler18to_diagonal_mat |
| -                                 | rixERNSt13unordered_mapINSt6size_ |
|    [cudaq::pauli2::num_parameters | tENSt7int64_tEEERKNSt13unordered_ |
|     (C++                          | mapINSt6stringENSt7complexIdEEEE) |
|     member)]                      | -                                 |
| (api/languages/cpp_api.html#_CPPv |   [cudaq::spin_handler::to_matrix |
| 4N5cudaq6pauli214num_parametersE) |     (C++                          |
| -   [cudaq::pauli2::num_targets   |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     membe                         | Pv4N5cudaq12spin_handler9to_matri |
| r)](api/languages/cpp_api.html#_C | xERKNSt6stringENSt7complexIdEEb), |
| PPv4N5cudaq6pauli211num_targetsE) |     [\[1                          |
| -   [cudaq::pauli2::pauli2 (C++   | \]](api/languages/cpp_api.html#_C |
|     function)](api/languages/cpp_ | PPv4NK5cudaq12spin_handler9to_mat |
| api.html#_CPPv4N5cudaq6pauli26pau | rixERNSt13unordered_mapINSt6size_ |
| li2ERKNSt6vectorIN5cudaq4realEEE) | tENSt7int64_tEEERKNSt13unordered_ |
| -   [cudaq::phase_damping (C++    | mapINSt6stringENSt7complexIdEEEE) |
|                                   | -   [cuda                         |
|  class)](api/languages/cpp_api.ht | q::spin_handler::to_sparse_matrix |
| ml#_CPPv4N5cudaq13phase_dampingE) |     (C++                          |
| -   [cud                          |     function)](api/               |
| aq::phase_damping::num_parameters | languages/cpp_api.html#_CPPv4N5cu |
|     (C++                          | daq12spin_handler16to_sparse_matr |
|     member)](api/lan              | ixERKNSt6stringENSt7complexIdEEb) |
| guages/cpp_api.html#_CPPv4N5cudaq | -                                 |
| 13phase_damping14num_parametersE) |   [cudaq::spin_handler::to_string |
| -   [                             |     (C++                          |
| cudaq::phase_damping::num_targets |     function)](ap                 |
|     (C++                          | i/languages/cpp_api.html#_CPPv4NK |
|     member)](api/                 | 5cudaq12spin_handler9to_stringEb) |
| languages/cpp_api.html#_CPPv4N5cu | -                                 |
| daq13phase_damping11num_targetsE) |   [cudaq::spin_handler::unique_id |
| -   [cudaq::phase_flip_channel    |     (C++                          |
|     (C++                          |     function)](ap                 |
|     clas                          | i/languages/cpp_api.html#_CPPv4NK |
| s)](api/languages/cpp_api.html#_C | 5cudaq12spin_handler9unique_idEv) |
| PPv4N5cudaq18phase_flip_channelE) | -   [cudaq::spin_op (C++          |
|                                   |     type)](api/languages/cpp      |
|                                   | _api.html#_CPPv4N5cudaq7spin_opE) |
|                                   | -   [cudaq::spin_op_term (C++     |
|                                   |                                   |
|                                   |    type)](api/languages/cpp_api.h |
|                                   | tml#_CPPv4N5cudaq12spin_op_termE) |
|                                   | -   [cudaq::state (C++            |
|                                   |     class)](api/languages/c       |
|                                   | pp_api.html#_CPPv4N5cudaq5stateE) |
|                                   | -   [cudaq::state::amplitude (C++ |
|                                   |     function)](api/lang           |
|                                   | uages/cpp_api.html#_CPPv4N5cudaq5 |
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
|     pr                            | -   [measurement_probabilities    |
| operty)](api/languages/python_api |     (cudaq.ptsbe.KrausTrajectory  |
| .html#cudaq.DEMResult.m2o_matrix) |     property)](api/languages/pyth |
| -   [make_kernel() (in module     | on_api.html#cudaq.ptsbe.KrausTraj |
|     cudaq)](api/languages/p       | ectory.measurement_probabilities) |
| ython_api.html#cudaq.make_kernel) | -   [merge_kernel()               |
| -   [matrices_computed            |     (cudaq.PyKernelDecorator      |
|     (cudaq.DEMResult              |     method)](a                    |
|     property)                     | pi/languages/python_api.html#cuda |
| ](api/languages/python_api.html#c | q.PyKernelDecorator.merge_kernel) |
| udaq.DEMResult.matrices_computed) | -   [merge_quake_source()         |
| -   [MatrixOperator (class in     |     (cudaq.PyKernelDecorator      |
|     cudaq.operato                 |     method)](api/lan              |
| rs)](api/languages/python_api.htm | guages/python_api.html#cudaq.PyKe |
| l#cudaq.operators.MatrixOperator) | rnelDecorator.merge_quake_source) |
| -   [MatrixOperatorElement (class | -   [min_degree                   |
|     in                            |     (cu                           |
|     cudaq.operators)](ap          | daq.operators.boson.BosonOperator |
| i/languages/python_api.html#cudaq |     property)](api/languag        |
| .operators.MatrixOperatorElement) | es/python_api.html#cudaq.operator |
| -   [MatrixOperatorTerm (class in | s.boson.BosonOperator.min_degree) |
|     cudaq.operators)]             |     -   [(cudaq.                  |
| (api/languages/python_api.html#cu | operators.boson.BosonOperatorTerm |
| daq.operators.MatrixOperatorTerm) |                                   |
| -   [max_degree                   |        property)](api/languages/p |
|     (cu                           | ython_api.html#cudaq.operators.bo |
| daq.operators.boson.BosonOperator | son.BosonOperatorTerm.min_degree) |
|     property)](api/languag        |     -   [(cudaq.                  |
| es/python_api.html#cudaq.operator | operators.fermion.FermionOperator |
| s.boson.BosonOperator.max_degree) |                                   |
|     -   [(cudaq.                  |        property)](api/languages/p |
| operators.boson.BosonOperatorTerm | ython_api.html#cudaq.operators.fe |
|                                   | rmion.FermionOperator.min_degree) |
|        property)](api/languages/p |     -   [(cudaq.oper              |
| ython_api.html#cudaq.operators.bo | ators.fermion.FermionOperatorTerm |
| son.BosonOperatorTerm.max_degree) |                                   |
|     -   [(cudaq.                  |    property)](api/languages/pytho |
| operators.fermion.FermionOperator | n_api.html#cudaq.operators.fermio |
|                                   | n.FermionOperatorTerm.min_degree) |
|        property)](api/languages/p |     -                             |
| ython_api.html#cudaq.operators.fe |  [(cudaq.operators.MatrixOperator |
| rmion.FermionOperator.max_degree) |         property)](api/la         |
|     -   [(cudaq.oper              | nguages/python_api.html#cudaq.ope |
| ators.fermion.FermionOperatorTerm | rators.MatrixOperator.min_degree) |
|                                   |     -   [(c                       |
|    property)](api/languages/pytho | udaq.operators.MatrixOperatorTerm |
| n_api.html#cudaq.operators.fermio |         property)](api/langua     |
| n.FermionOperatorTerm.max_degree) | ges/python_api.html#cudaq.operato |
|     -                             | rs.MatrixOperatorTerm.min_degree) |
|  [(cudaq.operators.MatrixOperator |     -   [(                        |
|         property)](api/la         | cudaq.operators.spin.SpinOperator |
| nguages/python_api.html#cudaq.ope |         property)](api/langu      |
| rators.MatrixOperator.max_degree) | ages/python_api.html#cudaq.operat |
|     -   [(c                       | ors.spin.SpinOperator.min_degree) |
| udaq.operators.MatrixOperatorTerm |     -   [(cuda                    |
|         property)](api/langua     | q.operators.spin.SpinOperatorTerm |
| ges/python_api.html#cudaq.operato |         property)](api/languages  |
| rs.MatrixOperatorTerm.max_degree) | /python_api.html#cudaq.operators. |
|     -   [(                        | spin.SpinOperatorTerm.min_degree) |
| cudaq.operators.spin.SpinOperator | -   [minimal_eigenvalue           |
|         property)](api/langu      |     (cudaq.ComplexMatrix          |
| ages/python_api.html#cudaq.operat |     attribute)](api               |
| ors.spin.SpinOperator.max_degree) | /languages/python_api.html#cudaq. |
|     -   [(cuda                    | ComplexMatrix.minimal_eigenvalue) |
| q.operators.spin.SpinOperatorTerm | -   module                        |
|         property)](api/languages  |     -   [cudaq](api/langua        |
| /python_api.html#cudaq.operators. | ges/python_api.html#module-cudaq) |
| spin.SpinOperatorTerm.max_degree) |     -                             |
| -   [max_iterations               |    [cudaq.boson](api/languages/py |
|     (cudaq.optimizers.Adam        | thon_api.html#module-cudaq.boson) |
|     property)](a                  |     -   [                         |
| pi/languages/python_api.html#cuda | cudaq.fermion](api/languages/pyth |
| q.optimizers.Adam.max_iterations) | on_api.html#module-cudaq.fermion) |
|     -   [(cudaq.optimizers.COBYLA |     -   [cudaq.operators.cu       |
|         property)](api            | stom](api/languages/python_api.ht |
| /languages/python_api.html#cudaq. | ml#module-cudaq.operators.custom) |
| optimizers.COBYLA.max_iterations) |                                   |
|     -   [                         |  -   [cudaq.spin](api/languages/p |
| (cudaq.optimizers.GradientDescent | ython_api.html#module-cudaq.spin) |
|         property)](api/language   | -   [most_probable                |
| s/python_api.html#cudaq.optimizer |     (cudaq.SampleResult           |
| s.GradientDescent.max_iterations) |     attribute                     |
|     -   [(cudaq.optimizers.LBFGS  | )](api/languages/python_api.html# |
|         property)](ap             | cudaq.SampleResult.most_probable) |
| i/languages/python_api.html#cudaq | -   [multi_qubit_depth            |
| .optimizers.LBFGS.max_iterations) |     (cudaq.Resources              |
|                                   |     property)                     |
| -   [(cudaq.optimizers.NelderMead | ](api/languages/python_api.html#c |
|         property)](api/lan        | udaq.Resources.multi_qubit_depth) |
| guages/python_api.html#cudaq.opti | -   [multi_qubit_gate_count       |
| mizers.NelderMead.max_iterations) |     (cudaq.Resources              |
|     -   [(cudaq.optimizers.SGD    |     property)](api                |
|         property)](               | /languages/python_api.html#cudaq. |
| api/languages/python_api.html#cud | Resources.multi_qubit_gate_count) |
| aq.optimizers.SGD.max_iterations) | -   [multiplicity                 |
|     -   [(cudaq.optimizers.SPSA   |     (cudaq.ptsbe.KrausTrajectory  |
|         property)](a              |     property)](api/l              |
| pi/languages/python_api.html#cuda | anguages/python_api.html#cudaq.pt |
| q.optimizers.SPSA.max_iterations) | sbe.KrausTrajectory.multiplicity) |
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
