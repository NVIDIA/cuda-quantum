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
| -   [canonicalize                 | -   [cudaq                        |
|     (cu                           | ::phase_flip_channel::num_targets |
| daq.operators.boson.BosonOperator |     (C++                          |
|     attribute)](api/languages     |     member)](api/langu            |
| /python_api.html#cudaq.operators. | ages/cpp_api.html#_CPPv4N5cudaq18 |
| boson.BosonOperator.canonicalize) | phase_flip_channel11num_targetsE) |
|     -   [(cudaq.                  | -   [cudaq::product_op (C++       |
| operators.boson.BosonOperatorTerm |                                   |
|                                   |  class)](api/languages/cpp_api.ht |
|     attribute)](api/languages/pyt | ml#_CPPv4I0EN5cudaq10product_opE) |
| hon_api.html#cudaq.operators.boso | -   [cudaq::product_op::begin     |
| n.BosonOperatorTerm.canonicalize) |     (C++                          |
|     -   [(cudaq.                  |     functio                       |
| operators.fermion.FermionOperator | n)](api/languages/cpp_api.html#_C |
|                                   | PPv4NK5cudaq10product_op5beginEv) |
|     attribute)](api/languages/pyt | -                                 |
| hon_api.html#cudaq.operators.ferm |  [cudaq::product_op::canonicalize |
| ion.FermionOperator.canonicalize) |     (C++                          |
|     -   [(cudaq.oper              |     func                          |
| ators.fermion.FermionOperatorTerm | tion)](api/languages/cpp_api.html |
|                                   | #_CPPv4N5cudaq10product_op12canon |
| attribute)](api/languages/python_ | icalizeERKNSt3setINSt6size_tEEE), |
| api.html#cudaq.operators.fermion. |     [\[1\]](api                   |
| FermionOperatorTerm.canonicalize) | /languages/cpp_api.html#_CPPv4N5c |
|     -                             | udaq10product_op12canonicalizeEv) |
|  [(cudaq.operators.MatrixOperator | -   [                             |
|         attribute)](api/lang      | cudaq::product_op::const_iterator |
| uages/python_api.html#cudaq.opera |     (C++                          |
| tors.MatrixOperator.canonicalize) |     struct)](api/                 |
|     -   [(c                       | languages/cpp_api.html#_CPPv4N5cu |
| udaq.operators.MatrixOperatorTerm | daq10product_op14const_iteratorE) |
|         attribute)](api/language  | -   [cudaq::product_o             |
| s/python_api.html#cudaq.operators | p::const_iterator::const_iterator |
| .MatrixOperatorTerm.canonicalize) |     (C++                          |
|     -   [(                        |     fu                            |
| cudaq.operators.spin.SpinOperator | nction)](api/languages/cpp_api.ht |
|         attribute)](api/languag   | ml#_CPPv4N5cudaq10product_op14con |
| es/python_api.html#cudaq.operator | st_iterator14const_iteratorEPK10p |
| s.spin.SpinOperator.canonicalize) | roduct_opI9HandlerTyENSt6size_tE) |
|     -   [(cuda                    | -   [cudaq::produ                 |
| q.operators.spin.SpinOperatorTerm | ct_op::const_iterator::operator!= |
|                                   |     (C++                          |
|       attribute)](api/languages/p |     fun                           |
| ython_api.html#cudaq.operators.sp | ction)](api/languages/cpp_api.htm |
| in.SpinOperatorTerm.canonicalize) | l#_CPPv4NK5cudaq10product_op14con |
| -   [captured_variables()         | st_iteratorneERK14const_iterator) |
|     (cudaq.PyKernelDecorator      | -   [cudaq::produ                 |
|     method)](api/lan              | ct_op::const_iterator::operator\* |
| guages/python_api.html#cudaq.PyKe |     (C++                          |
| rnelDecorator.captured_variables) |     function)](api/lang           |
| -   [CentralDifference (class in  | uages/cpp_api.html#_CPPv4NK5cudaq |
|     cudaq.gradients)              | 10product_op14const_iteratormlEv) |
| ](api/languages/python_api.html#c | -   [cudaq::produ                 |
| udaq.gradients.CentralDifference) | ct_op::const_iterator::operator++ |
| -   [channel                      |     (C++                          |
|     (cudaq.ptsbe.TraceInstruction |     function)](api/lang           |
|     property)](a                  | uages/cpp_api.html#_CPPv4N5cudaq1 |
| pi/languages/python_api.html#cuda | 0product_op14const_iteratorppEi), |
| q.ptsbe.TraceInstruction.channel) |     [\[1\]](api/lan               |
| -   [circuit_location             | guages/cpp_api.html#_CPPv4N5cudaq |
|     (cudaq.ptsbe.KrausSelection   | 10product_op14const_iteratorppEv) |
|     property)](api/lang           | -   [cudaq::produc                |
| uages/python_api.html#cudaq.ptsbe | t_op::const_iterator::operator\-- |
| .KrausSelection.circuit_location) |     (C++                          |
| -   [clear (cudaq.Resources       |     function)](api/lang           |
|                                   | uages/cpp_api.html#_CPPv4N5cudaq1 |
|   attribute)](api/languages/pytho | 0product_op14const_iteratormmEi), |
| n_api.html#cudaq.Resources.clear) |     [\[1\]](api/lan               |
|     -   [(cudaq.SampleResult      | guages/cpp_api.html#_CPPv4N5cudaq |
|         a                         | 10product_op14const_iteratormmEv) |
| ttribute)](api/languages/python_a | -   [cudaq::produc                |
| pi.html#cudaq.SampleResult.clear) | t_op::const_iterator::operator-\> |
| -   [CliffordTSequence (class in  |     (C++                          |
|     cudaq.sy                      |     function)](api/lan            |
| nth)](api/languages/python_api.ht | guages/cpp_api.html#_CPPv4N5cudaq |
| ml#cudaq.synth.CliffordTSequence) | 10product_op14const_iteratorptEv) |
| -   [COBYLA (class in             | -   [cudaq::produ                 |
|     cudaq.o                       | ct_op::const_iterator::operator== |
| ptimizers)](api/languages/python_ |     (C++                          |
| api.html#cudaq.optimizers.COBYLA) |     fun                           |
| -   [coefficient                  | ction)](api/languages/cpp_api.htm |
|     (cudaq.                       | l#_CPPv4NK5cudaq10product_op14con |
| operators.boson.BosonOperatorTerm | st_iteratoreqERK14const_iterator) |
|     property)](api/languages/py   | -   [cudaq::product_op::degrees   |
| thon_api.html#cudaq.operators.bos |     (C++                          |
| on.BosonOperatorTerm.coefficient) |     function)                     |
|     -   [(cudaq.oper              | ](api/languages/cpp_api.html#_CPP |
| ators.fermion.FermionOperatorTerm | v4NK5cudaq10product_op7degreesEv) |
|                                   | -   [cudaq::product_op::dump (C++ |
|   property)](api/languages/python |     functi                        |
| _api.html#cudaq.operators.fermion | on)](api/languages/cpp_api.html#_ |
| .FermionOperatorTerm.coefficient) | CPPv4NK5cudaq10product_op4dumpEv) |
|     -   [(c                       | -   [cudaq::product_op::end (C++  |
| udaq.operators.MatrixOperatorTerm |     funct                         |
|         property)](api/languag    | ion)](api/languages/cpp_api.html# |
| es/python_api.html#cudaq.operator | _CPPv4NK5cudaq10product_op3endEv) |
| s.MatrixOperatorTerm.coefficient) | -   [c                            |
|     -   [(cuda                    | udaq::product_op::get_coefficient |
| q.operators.spin.SpinOperatorTerm |     (C++                          |
|         property)](api/languages/ |     function)](api/lan            |
| python_api.html#cudaq.operators.s | guages/cpp_api.html#_CPPv4NK5cuda |
| pin.SpinOperatorTerm.coefficient) | q10product_op15get_coefficientEv) |
| -   [col_count                    | -                                 |
|     (cudaq.KrausOperator          |   [cudaq::product_op::get_term_id |
|     prope                         |     (C++                          |
| rty)](api/languages/python_api.ht |     function)](api                |
| ml#cudaq.KrausOperator.col_count) | /languages/cpp_api.html#_CPPv4NK5 |
| -   [compile()                    | cudaq10product_op11get_term_idEv) |
|     (cudaq.PyKernelDecorator      | -                                 |
|     metho                         |   [cudaq::product_op::is_identity |
| d)](api/languages/python_api.html |     (C++                          |
| #cudaq.PyKernelDecorator.compile) |     function)](api                |
|     -   [(in module               | /languages/cpp_api.html#_CPPv4NK5 |
|         cudaq)](api/languag       | cudaq10product_op11is_identityEv) |
| es/python_api.html#cudaq.compile) | -   [cudaq::product_op::num_ops   |
| -   [compiledModuleCache()        |     (C++                          |
|     (cudaq.PyKernelDecorator      |     function)                     |
|     method)](api/lang             | ](api/languages/cpp_api.html#_CPP |
| uages/python_api.html#cudaq.PyKer | v4NK5cudaq10product_op7num_opsEv) |
| nelDecorator.compiledModuleCache) | -                                 |
| -   [ComplexMatrix (class in      |    [cudaq::product_op::operator\* |
|     cudaq)](api/languages/pyt     |     (C++                          |
| hon_api.html#cudaq.ComplexMatrix) |     function)](api/languages/     |
| -   [compute                      | cpp_api.html#_CPPv4I0EN5cudaq10pr |
|     (                             | oduct_opmlE10product_opI1TERK15sc |
| cudaq.gradients.CentralDifference | alar_operatorRK10product_opI1TE), |
|     attribute)](api/la            |     [\[1\]](api/languages/        |
| nguages/python_api.html#cudaq.gra | cpp_api.html#_CPPv4I0EN5cudaq10pr |
| dients.CentralDifference.compute) | oduct_opmlE10product_opI1TERK15sc |
|     -   [(                        | alar_operatorRR10product_opI1TE), |
| cudaq.gradients.ForwardDifference |     [\[2\]](api/languages/        |
|         attribute)](api/la        | cpp_api.html#_CPPv4I0EN5cudaq10pr |
| nguages/python_api.html#cudaq.gra | oduct_opmlE10product_opI1TERR15sc |
| dients.ForwardDifference.compute) | alar_operatorRK10product_opI1TE), |
|     -                             |     [\[3\]](api/languages/        |
|  [(cudaq.gradients.ParameterShift | cpp_api.html#_CPPv4I0EN5cudaq10pr |
|         attribute)](api           | oduct_opmlE10product_opI1TERR15sc |
| /languages/python_api.html#cudaq. | alar_operatorRR10product_opI1TE), |
| gradients.ParameterShift.compute) |     [\[4\]](api/                  |
| -   [const()                      | languages/cpp_api.html#_CPPv4I0EN |
|                                   | 5cudaq10product_opmlE6sum_opI1TER |
|   (cudaq.operators.ScalarOperator | K15scalar_operatorRK6sum_opI1TE), |
|     class                         |     [\[5\]](api/                  |
|     method)](a                    | languages/cpp_api.html#_CPPv4I0EN |
| pi/languages/python_api.html#cuda | 5cudaq10product_opmlE6sum_opI1TER |
| q.operators.ScalarOperator.const) | K15scalar_operatorRR6sum_opI1TE), |
| -   [controls                     |     [\[6\]](api/                  |
|     (cudaq.ptsbe.TraceInstruction | languages/cpp_api.html#_CPPv4I0EN |
|     property)](ap                 | 5cudaq10product_opmlE6sum_opI1TER |
| i/languages/python_api.html#cudaq | R15scalar_operatorRK6sum_opI1TE), |
| .ptsbe.TraceInstruction.controls) |     [\[7\]](api/                  |
| -   [copy                         | languages/cpp_api.html#_CPPv4I0EN |
|     (cu                           | 5cudaq10product_opmlE6sum_opI1TER |
| daq.operators.boson.BosonOperator | R15scalar_operatorRR6sum_opI1TE), |
|     attribute)](api/l             |     [\[8\]](api/languages         |
| anguages/python_api.html#cudaq.op | /cpp_api.html#_CPPv4NK5cudaq10pro |
| erators.boson.BosonOperator.copy) | duct_opmlERK6sum_opI9HandlerTyE), |
|     -   [(cudaq.                  |     [\[9\]](api/languages/cpp_a   |
| operators.boson.BosonOperatorTerm | pi.html#_CPPv4NKR5cudaq10product_ |
|         attribute)](api/langu     | opmlERK10product_opI9HandlerTyE), |
| ages/python_api.html#cudaq.operat |     [\[10\]](api/language         |
| ors.boson.BosonOperatorTerm.copy) | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|     -   [(cudaq.                  | roduct_opmlERK15scalar_operator), |
| operators.fermion.FermionOperator |     [\[11\]](api/languages/cpp_a  |
|         attribute)](api/langu     | pi.html#_CPPv4NKR5cudaq10product_ |
| ages/python_api.html#cudaq.operat | opmlERR10product_opI9HandlerTyE), |
| ors.fermion.FermionOperator.copy) |     [\[12\]](api/language         |
|     -   [(cudaq.oper              | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| ators.fermion.FermionOperatorTerm | roduct_opmlERR15scalar_operator), |
|         attribute)](api/languages |     [\[13\]](api/languages/cpp_   |
| /python_api.html#cudaq.operators. | api.html#_CPPv4NO5cudaq10product_ |
| fermion.FermionOperatorTerm.copy) | opmlERK10product_opI9HandlerTyE), |
|     -                             |     [\[14\]](api/languag          |
|  [(cudaq.operators.MatrixOperator | es/cpp_api.html#_CPPv4NO5cudaq10p |
|         attribute)](              | roduct_opmlERK15scalar_operator), |
| api/languages/python_api.html#cud |     [\[15\]](api/languages/cpp_   |
| aq.operators.MatrixOperator.copy) | api.html#_CPPv4NO5cudaq10product_ |
|     -   [(c                       | opmlERR10product_opI9HandlerTyE), |
| udaq.operators.MatrixOperatorTerm |     [\[16\]](api/langua           |
|         attribute)](api/          | ges/cpp_api.html#_CPPv4NO5cudaq10 |
| languages/python_api.html#cudaq.o | product_opmlERR15scalar_operator) |
| perators.MatrixOperatorTerm.copy) | -                                 |
|     -   [(                        |   [cudaq::product_op::operator\*= |
| cudaq.operators.spin.SpinOperator |     (C++                          |
|         attribute)](api           |     function)](api/languages/cpp  |
| /languages/python_api.html#cudaq. | _api.html#_CPPv4N5cudaq10product_ |
| operators.spin.SpinOperator.copy) | opmLERK10product_opI9HandlerTyE), |
|     -   [(cuda                    |     [\[1\]](api/langua            |
| q.operators.spin.SpinOperatorTerm | ges/cpp_api.html#_CPPv4N5cudaq10p |
|         attribute)](api/lan       | roduct_opmLERK15scalar_operator), |
| guages/python_api.html#cudaq.oper |     [\[2\]](api/languages/cp      |
| ators.spin.SpinOperatorTerm.copy) | p_api.html#_CPPv4N5cudaq10product |
| -   [count (cudaq.Resources       | _opmLERR10product_opI9HandlerTyE) |
|                                   | -   [cudaq::product_op::operator+ |
|   attribute)](api/languages/pytho |     (C++                          |
| n_api.html#cudaq.Resources.count) |     function)](api/langu          |
|     -   [(cudaq.SampleResult      | ages/cpp_api.html#_CPPv4I0EN5cuda |
|         a                         | q10product_opplE6sum_opI1TERK15sc |
| ttribute)](api/languages/python_a | alar_operatorRK10product_opI1TE), |
| pi.html#cudaq.SampleResult.count) |     [\[1\]](api/                  |
| -   [count_controls               | languages/cpp_api.html#_CPPv4I0EN |
|     (cudaq.Resources              | 5cudaq10product_opplE6sum_opI1TER |
|     attribu                       | K15scalar_operatorRK6sum_opI1TE), |
| te)](api/languages/python_api.htm |     [\[2\]](api/langu             |
| l#cudaq.Resources.count_controls) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [count_instructions           | q10product_opplE6sum_opI1TERK15sc |
|                                   | alar_operatorRR10product_opI1TE), |
|   (cudaq.ptsbe.PTSBEExecutionData |     [\[3\]](api/                  |
|     attribute)](api/languages/    | languages/cpp_api.html#_CPPv4I0EN |
| python_api.html#cudaq.ptsbe.PTSBE | 5cudaq10product_opplE6sum_opI1TER |
| ExecutionData.count_instructions) | K15scalar_operatorRR6sum_opI1TE), |
| -   [counts (cudaq.ObserveResult  |     [\[4\]](api/langu             |
|     att                           | ages/cpp_api.html#_CPPv4I0EN5cuda |
| ribute)](api/languages/python_api | q10product_opplE6sum_opI1TERR15sc |
| .html#cudaq.ObserveResult.counts) | alar_operatorRK10product_opI1TE), |
|     -   [(cudaq.SampleResult      |     [\[5\]](api/                  |
|         p                         | languages/cpp_api.html#_CPPv4I0EN |
| roperty)](api/languages/python_ap | 5cudaq10product_opplE6sum_opI1TER |
| i.html#cudaq.SampleResult.counts) | R15scalar_operatorRK6sum_opI1TE), |
| -   [csr_spmatrix (C++            |     [\[6\]](api/langu             |
|     type)](api/languages/c        | ages/cpp_api.html#_CPPv4I0EN5cuda |
| pp_api.html#_CPPv412csr_spmatrix) | q10product_opplE6sum_opI1TERR15sc |
| -   cudaq                         | alar_operatorRR10product_opI1TE), |
|     -   [module](api/langua       |     [\[7\]](api/                  |
| ges/python_api.html#module-cudaq) | languages/cpp_api.html#_CPPv4I0EN |
| -   [cudaq (C++                   | 5cudaq10product_opplE6sum_opI1TER |
|     type)](api/lan                | R15scalar_operatorRR6sum_opI1TE), |
| guages/cpp_api.html#_CPPv45cudaq) |     [\[8\]](api/languages/cpp_a   |
| -   [cudaq.apply_noise() (in      | pi.html#_CPPv4NKR5cudaq10product_ |
|     module                        | opplERK10product_opI9HandlerTyE), |
|     cudaq)](api/languages/python_ |     [\[9\]](api/language          |
| api.html#cudaq.cudaq.apply_noise) | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| -   cudaq.boson                   | roduct_opplERK15scalar_operator), |
|     -   [module](api/languages/py |     [\[10\]](api/languages/       |
| thon_api.html#module-cudaq.boson) | cpp_api.html#_CPPv4NKR5cudaq10pro |
| -   cudaq.fermion                 | duct_opplERK6sum_opI9HandlerTyE), |
|                                   |     [\[11\]](api/languages/cpp_a  |
|   -   [module](api/languages/pyth | pi.html#_CPPv4NKR5cudaq10product_ |
| on_api.html#module-cudaq.fermion) | opplERR10product_opI9HandlerTyE), |
| -   cudaq.operators.custom        |     [\[12\]](api/language         |
|     -   [mo                       | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| dule](api/languages/python_api.ht | roduct_opplERR15scalar_operator), |
| ml#module-cudaq.operators.custom) |     [\[13\]](api/languages/       |
| -   cudaq.spin                    | cpp_api.html#_CPPv4NKR5cudaq10pro |
|     -   [module](api/languages/p  | duct_opplERR6sum_opI9HandlerTyE), |
| ython_api.html#module-cudaq.spin) |     [\[                           |
| -   [cudaq::amplitude_damping     | 14\]](api/languages/cpp_api.html# |
|     (C++                          | _CPPv4NKR5cudaq10product_opplEv), |
|     cla                           |     [\[15\]](api/languages/cpp_   |
| ss)](api/languages/cpp_api.html#_ | api.html#_CPPv4NO5cudaq10product_ |
| CPPv4N5cudaq17amplitude_dampingE) | opplERK10product_opI9HandlerTyE), |
| -                                 |     [\[16\]](api/languag          |
| [cudaq::amplitude_damping_channel | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     (C++                          | roduct_opplERK15scalar_operator), |
|     class)](api                   |     [\[17\]](api/languages        |
| /languages/cpp_api.html#_CPPv4N5c | /cpp_api.html#_CPPv4NO5cudaq10pro |
| udaq25amplitude_damping_channelE) | duct_opplERK6sum_opI9HandlerTyE), |
| -   [cudaq::amplitud              |     [\[18\]](api/languages/cpp_   |
| e_damping_channel::num_parameters | api.html#_CPPv4NO5cudaq10product_ |
|     (C++                          | opplERR10product_opI9HandlerTyE), |
|     member)](api/languages/cpp_a  |     [\[19\]](api/languag          |
| pi.html#_CPPv4N5cudaq25amplitude_ | es/cpp_api.html#_CPPv4NO5cudaq10p |
| damping_channel14num_parametersE) | roduct_opplERR15scalar_operator), |
| -   [cudaq::ampli                 |     [\[20\]](api/languages        |
| tude_damping_channel::num_targets | /cpp_api.html#_CPPv4NO5cudaq10pro |
|     (C++                          | duct_opplERR6sum_opI9HandlerTyE), |
|     member)](api/languages/cp     |     [                             |
| p_api.html#_CPPv4N5cudaq25amplitu | \[21\]](api/languages/cpp_api.htm |
| de_damping_channel11num_targetsE) | l#_CPPv4NO5cudaq10product_opplEv) |
| -   [cudaq::AnalogRemoteRESTQPU   | -   [cudaq::product_op::operator- |
|     (C++                          |     (C++                          |
|     class                         |     function)](api/langu          |
| )](api/languages/cpp_api.html#_CP | ages/cpp_api.html#_CPPv4I0EN5cuda |
| Pv4N5cudaq19AnalogRemoteRESTQPUE) | q10product_opmiE6sum_opI1TERK15sc |
| -   [cudaq::apply_noise (C++      | alar_operatorRK10product_opI1TE), |
|     function)](api/               |     [\[1\]](api/                  |
| languages/cpp_api.html#_CPPv4I0Dp | languages/cpp_api.html#_CPPv4I0EN |
| EN5cudaq11apply_noiseEvDpRR4Args) | 5cudaq10product_opmiE6sum_opI1TER |
| -   [cudaq::async_result (C++     | K15scalar_operatorRK6sum_opI1TE), |
|     c                             |     [\[2\]](api/langu             |
| lass)](api/languages/cpp_api.html | ages/cpp_api.html#_CPPv4I0EN5cuda |
| #_CPPv4I0EN5cudaq12async_resultE) | q10product_opmiE6sum_opI1TERK15sc |
| -   [cudaq::async_result::get     | alar_operatorRR10product_opI1TE), |
|     (C++                          |     [\[3\]](api/                  |
|     functi                        | languages/cpp_api.html#_CPPv4I0EN |
| on)](api/languages/cpp_api.html#_ | 5cudaq10product_opmiE6sum_opI1TER |
| CPPv4N5cudaq12async_result3getEv) | K15scalar_operatorRR6sum_opI1TE), |
| -   [cudaq::async_sample_result   |     [\[4\]](api/langu             |
|     (C++                          | ages/cpp_api.html#_CPPv4I0EN5cuda |
|     type                          | q10product_opmiE6sum_opI1TERR15sc |
| )](api/languages/cpp_api.html#_CP | alar_operatorRK10product_opI1TE), |
| Pv4N5cudaq19async_sample_resultE) |     [\[5\]](api/                  |
| -   [cudaq::BaseRemoteRESTQPU     | languages/cpp_api.html#_CPPv4I0EN |
|     (C++                          | 5cudaq10product_opmiE6sum_opI1TER |
|     cla                           | R15scalar_operatorRK6sum_opI1TE), |
| ss)](api/languages/cpp_api.html#_ |     [\[6\]](api/langu             |
| CPPv4N5cudaq17BaseRemoteRESTQPUE) | ages/cpp_api.html#_CPPv4I0EN5cuda |
| -   [cudaq::bit_flip_channel (C++ | q10product_opmiE6sum_opI1TERR15sc |
|     cl                            | alar_operatorRR10product_opI1TE), |
| ass)](api/languages/cpp_api.html# |     [\[7\]](api/                  |
| _CPPv4N5cudaq16bit_flip_channelE) | languages/cpp_api.html#_CPPv4I0EN |
| -   [cudaq:                       | 5cudaq10product_opmiE6sum_opI1TER |
| :bit_flip_channel::num_parameters | R15scalar_operatorRR6sum_opI1TE), |
|     (C++                          |     [\[8\]](api/languages/cpp_a   |
|     member)](api/langua           | pi.html#_CPPv4NKR5cudaq10product_ |
| ges/cpp_api.html#_CPPv4N5cudaq16b | opmiERK10product_opI9HandlerTyE), |
| it_flip_channel14num_parametersE) |     [\[9\]](api/language          |
| -   [cud                          | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| aq::bit_flip_channel::num_targets | roduct_opmiERK15scalar_operator), |
|     (C++                          |     [\[10\]](api/languages/       |
|     member)](api/lan              | cpp_api.html#_CPPv4NKR5cudaq10pro |
| guages/cpp_api.html#_CPPv4N5cudaq | duct_opmiERK6sum_opI9HandlerTyE), |
| 16bit_flip_channel11num_targetsE) |     [\[11\]](api/languages/cpp_a  |
| -   [cudaq::boson_handler (C++    | pi.html#_CPPv4NKR5cudaq10product_ |
|                                   | opmiERR10product_opI9HandlerTyE), |
|  class)](api/languages/cpp_api.ht |     [\[12\]](api/language         |
| ml#_CPPv4N5cudaq13boson_handlerE) | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| -   [cudaq::boson_op (C++         | roduct_opmiERR15scalar_operator), |
|     type)](api/languages/cpp_     |     [\[13\]](api/languages/       |
| api.html#_CPPv4N5cudaq8boson_opE) | cpp_api.html#_CPPv4NKR5cudaq10pro |
| -   [cudaq::boson_op_term (C++    | duct_opmiERR6sum_opI9HandlerTyE), |
|                                   |     [\[                           |
|   type)](api/languages/cpp_api.ht | 14\]](api/languages/cpp_api.html# |
| ml#_CPPv4N5cudaq13boson_op_termE) | _CPPv4NKR5cudaq10product_opmiEv), |
| -   [cudaq::CodeGenConfig (C++    |     [\[15\]](api/languages/cpp_   |
|                                   | api.html#_CPPv4NO5cudaq10product_ |
| struct)](api/languages/cpp_api.ht | opmiERK10product_opI9HandlerTyE), |
| ml#_CPPv4N5cudaq13CodeGenConfigE) |     [\[16\]](api/languag          |
| -   [cudaq::commutation_relations | es/cpp_api.html#_CPPv4NO5cudaq10p |
|     (C++                          | roduct_opmiERK15scalar_operator), |
|     struct)]                      |     [\[17\]](api/languages        |
| (api/languages/cpp_api.html#_CPPv | /cpp_api.html#_CPPv4NO5cudaq10pro |
| 4N5cudaq21commutation_relationsE) | duct_opmiERK6sum_opI9HandlerTyE), |
| -   [cudaq::complex (C++          |     [\[18\]](api/languages/cpp_   |
|     type)](api/languages/cpp      | api.html#_CPPv4NO5cudaq10product_ |
| _api.html#_CPPv4N5cudaq7complexE) | opmiERR10product_opI9HandlerTyE), |
| -   [cudaq::complex_matrix (C++   |     [\[19\]](api/languag          |
|                                   | es/cpp_api.html#_CPPv4NO5cudaq10p |
| class)](api/languages/cpp_api.htm | roduct_opmiERR15scalar_operator), |
| l#_CPPv4N5cudaq14complex_matrixE) |     [\[20\]](api/languages        |
| -                                 | /cpp_api.html#_CPPv4NO5cudaq10pro |
|   [cudaq::complex_matrix::adjoint | duct_opmiERR6sum_opI9HandlerTyE), |
|     (C++                          |     [                             |
|     function)](a                  | \[21\]](api/languages/cpp_api.htm |
| pi/languages/cpp_api.html#_CPPv4N | l#_CPPv4NO5cudaq10product_opmiEv) |
| 5cudaq14complex_matrix7adjointEv) | -   [cudaq::product_op::operator/ |
| -   [cudaq::                      |     (C++                          |
| complex_matrix::diagonal_elements |     function)](api/language       |
|     (C++                          | s/cpp_api.html#_CPPv4NKR5cudaq10p |
|     function)](api/languages      | roduct_opdvERK15scalar_operator), |
| /cpp_api.html#_CPPv4NK5cudaq14com |     [\[1\]](api/language          |
| plex_matrix17diagonal_elementsEi) | s/cpp_api.html#_CPPv4NKR5cudaq10p |
| -   [cudaq::complex_matrix::dump  | roduct_opdvERR15scalar_operator), |
|     (C++                          |     [\[2\]](api/languag           |
|     function)](api/language       | es/cpp_api.html#_CPPv4NO5cudaq10p |
| s/cpp_api.html#_CPPv4NK5cudaq14co | roduct_opdvERK15scalar_operator), |
| mplex_matrix4dumpERNSt7ostreamE), |     [\[3\]](api/langua            |
|     [\[1\]]                       | ges/cpp_api.html#_CPPv4NO5cudaq10 |
| (api/languages/cpp_api.html#_CPPv | product_opdvERR15scalar_operator) |
| 4NK5cudaq14complex_matrix4dumpEv) | -                                 |
| -   [c                            |    [cudaq::product_op::operator/= |
| udaq::complex_matrix::eigenvalues |     (C++                          |
|     (C++                          |     function)](api/langu          |
|     function)](api/lan            | ages/cpp_api.html#_CPPv4N5cudaq10 |
| guages/cpp_api.html#_CPPv4NK5cuda | product_opdVERK15scalar_operator) |
| q14complex_matrix11eigenvaluesEv) | -   [cudaq::product_op::operator= |
| -   [cu                           |     (C++                          |
| daq::complex_matrix::eigenvectors |     function)](api/l              |
|     (C++                          | anguages/cpp_api.html#_CPPv4I00EN |
|     function)](api/lang           | 5cudaq10product_opaSER10product_o |
| uages/cpp_api.html#_CPPv4NK5cudaq | pI9HandlerTyERK10product_opI1TE), |
| 14complex_matrix12eigenvectorsEv) |     [\[1\]](api/languages/cpp     |
| -   [c                            | _api.html#_CPPv4N5cudaq10product_ |
| udaq::complex_matrix::exponential | opaSERK10product_opI9HandlerTyE), |
|     (C++                          |     [\[2\]](api/languages/cp      |
|     function)](api/la             | p_api.html#_CPPv4N5cudaq10product |
| nguages/cpp_api.html#_CPPv4N5cuda | _opaSERR10product_opI9HandlerTyE) |
| q14complex_matrix11exponentialEv) | -                                 |
| -                                 |    [cudaq::product_op::operator== |
|  [cudaq::complex_matrix::identity |     (C++                          |
|     (C++                          |     function)](api/languages/cpp  |
|     function)](api/languages      | _api.html#_CPPv4NK5cudaq10product |
| /cpp_api.html#_CPPv4N5cudaq14comp | _opeqERK10product_opI9HandlerTyE) |
| lex_matrix8identityEKNSt6size_tE) | -                                 |
| -                                 |  [cudaq::product_op::operator\[\] |
| [cudaq::complex_matrix::kronecker |     (C++                          |
|     (C++                          |     function)](ap                 |
|     function)](api/lang           | i/languages/cpp_api.html#_CPPv4NK |
| uages/cpp_api.html#_CPPv4I00EN5cu | 5cudaq10product_opixENSt6size_tE) |
| daq14complex_matrix9kroneckerE14c | -                                 |
| omplex_matrix8Iterable8Iterable), |    [cudaq::product_op::product_op |
|     [\[1\]](api/l                 |     (C++                          |
| anguages/cpp_api.html#_CPPv4N5cud |     f                             |
| aq14complex_matrix9kroneckerERK14 | unction)](api/languages/cpp_api.h |
| complex_matrixRK14complex_matrix) | tml#_CPPv4I00EN5cudaq10product_op |
| -   [cudaq::c                     | 10product_opERK10product_opI1TE), |
| omplex_matrix::minimal_eigenvalue |     [\[1\]]                       |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     function)](api/languages/     | 4I00EN5cudaq10product_op10product |
| cpp_api.html#_CPPv4NK5cudaq14comp | _opERK10product_opI1TERKN14matrix |
| lex_matrix18minimal_eigenvalueEv) | _handler20commutation_behaviorE), |
| -   [                             |                                   |
| cudaq::complex_matrix::operator() |   [\[2\]](api/languages/cpp_api.h |
|     (C++                          | tml#_CPPv4N5cudaq10product_op10pr |
|     function)](api/languages/cpp  | oduct_opENSt6size_tENSt6size_tE), |
| _api.html#_CPPv4N5cudaq14complex_ |     [\[3\]](api/languages/cp      |
| matrixclENSt6size_tENSt6size_tE), | p_api.html#_CPPv4N5cudaq10product |
|     [\[1\]](api/languages/cpp     | _op10product_opENSt7complexIdEE), |
| _api.html#_CPPv4NK5cudaq14complex |     [\[4\]](api/l                 |
| _matrixclENSt6size_tENSt6size_tE) | anguages/cpp_api.html#_CPPv4N5cud |
| -   [                             | aq10product_op10product_opERK10pr |
| cudaq::complex_matrix::operator\* | oduct_opI9HandlerTyENSt6size_tE), |
|     (C++                          |     [\[5\]](api/l                 |
|     function)](api/langua         | anguages/cpp_api.html#_CPPv4N5cud |
| ges/cpp_api.html#_CPPv4N5cudaq14c | aq10product_op10product_opERR10pr |
| omplex_matrixmlEN14complex_matrix | oduct_opI9HandlerTyENSt6size_tE), |
| 10value_typeERK14complex_matrix), |     [\[6\]](api/languages         |
|     [\[1\]                        | /cpp_api.html#_CPPv4N5cudaq10prod |
| ](api/languages/cpp_api.html#_CPP | uct_op10product_opERR9HandlerTy), |
| v4N5cudaq14complex_matrixmlERK14c |     [\[7\]](ap                    |
| omplex_matrixRK14complex_matrix), | i/languages/cpp_api.html#_CPPv4N5 |
|                                   | cudaq10product_op10product_opEd), |
|  [\[2\]](api/languages/cpp_api.ht |     [\[8\]](a                     |
| ml#_CPPv4N5cudaq14complex_matrixm | pi/languages/cpp_api.html#_CPPv4N |
| lERK14complex_matrixRKNSt6vectorI | 5cudaq10product_op10product_opEv) |
| N14complex_matrix10value_typeEEE) | -   [cuda                         |
| -                                 | q::product_op::to_diagonal_matrix |
| [cudaq::complex_matrix::operator+ |     (C++                          |
|     (C++                          |     function)](api/               |
|     function                      | languages/cpp_api.html#_CPPv4NK5c |
| )](api/languages/cpp_api.html#_CP | udaq10product_op18to_diagonal_mat |
| Pv4N5cudaq14complex_matrixplERK14 | rixENSt13unordered_mapINSt6size_t |
| complex_matrixRK14complex_matrix) | ENSt7int64_tEEERKNSt13unordered_m |
| -                                 | apINSt6stringENSt7complexIdEEEEb) |
| [cudaq::complex_matrix::operator- | -   [cudaq::product_op::to_matrix |
|     (C++                          |     (C++                          |
|     function                      |     funct                         |
| )](api/languages/cpp_api.html#_CP | ion)](api/languages/cpp_api.html# |
| Pv4N5cudaq14complex_matrixmiERK14 | _CPPv4NK5cudaq10product_op9to_mat |
| complex_matrixRK14complex_matrix) | rixENSt13unordered_mapINSt6size_t |
| -   [cu                           | ENSt7int64_tEEERKNSt13unordered_m |
| daq::complex_matrix::operator\[\] | apINSt6stringENSt7complexIdEEEEb) |
|     (C++                          | -   [cu                           |
|                                   | daq::product_op::to_sparse_matrix |
|  function)](api/languages/cpp_api |     (C++                          |
| .html#_CPPv4N5cudaq14complex_matr |     function)](ap                 |
| ixixERKNSt6vectorINSt6size_tEEE), | i/languages/cpp_api.html#_CPPv4NK |
|     [\[1\]](api/languages/cpp_api | 5cudaq10product_op16to_sparse_mat |
| .html#_CPPv4NK5cudaq14complex_mat | rixENSt13unordered_mapINSt6size_t |
| rixixERKNSt6vectorINSt6size_tEEE) | ENSt7int64_tEEERKNSt13unordered_m |
| -   [cudaq::complex_matrix::power | apINSt6stringENSt7complexIdEEEEb) |
|     (C++                          | -   [cudaq::product_op::to_string |
|     function)]                    |     (C++                          |
| (api/languages/cpp_api.html#_CPPv |     function)](                   |
| 4N5cudaq14complex_matrix5powerEi) | api/languages/cpp_api.html#_CPPv4 |
| -                                 | NK5cudaq10product_op9to_stringEv) |
|  [cudaq::complex_matrix::set_zero | -                                 |
|     (C++                          |  [cudaq::product_op::\~product_op |
|     function)](ap                 |     (C++                          |
| i/languages/cpp_api.html#_CPPv4N5 |     fu                            |
| cudaq14complex_matrix8set_zeroEv) | nction)](api/languages/cpp_api.ht |
| -                                 | ml#_CPPv4N5cudaq10product_opD0Ev) |
| [cudaq::complex_matrix::to_string | -   [cudaq::ptsbe (C++            |
|     (C++                          |     type)](api/languages/c        |
|     function)](api/               | pp_api.html#_CPPv4N5cudaq5ptsbeE) |
| languages/cpp_api.html#_CPPv4NK5c | -   [cudaq::p                     |
| udaq14complex_matrix9to_stringEv) | tsbe::ConditionalSamplingStrategy |
| -   [                             |     (C++                          |
| cudaq::complex_matrix::value_type |     class)](api/languag           |
|     (C++                          | es/cpp_api.html#_CPPv4N5cudaq5pts |
|     type)](api/                   | be27ConditionalSamplingStrategyE) |
| languages/cpp_api.html#_CPPv4N5cu | -   [cudaq::ptsbe::C              |
| daq14complex_matrix10value_typeE) | onditionalSamplingStrategy::clone |
| -   [cudaq::contrib (C++          |     (C++                          |
|     type)](api/languages/cpp      |                                   |
| _api.html#_CPPv4N5cudaq7contribE) |    function)](api/languages/cpp_a |
| -                                 | pi.html#_CPPv4NK5cudaq5ptsbe27Con |
| [cudaq::contrib::amplitude_encode | ditionalSamplingStrategy5cloneEv) |
|     (C++                          | -   [cuda                         |
|     function)](api/language       | q::ptsbe::ConditionalSamplingStra |
| s/cpp_api.html#_CPPv4N5cudaq7cont | tegy::ConditionalSamplingStrategy |
| rib16amplitude_encodeENSt4spanIKN |     (C++                          |
| St7complexIdEEEENSt7complexIdEE), |     function)](api/lang           |
|     [\[1\]](api/language          | uages/cpp_api.html#_CPPv4N5cudaq5 |
| s/cpp_api.html#_CPPv4N5cudaq7cont | ptsbe27ConditionalSamplingStrateg |
| rib16amplitude_encodeENSt4spanIKN | y27ConditionalSamplingStrategyE19 |
| St7complexIfEEEENSt7complexIdEE), | TrajectoryPredicateNSt8uint64_tE) |
|     [\[2\]                        | -                                 |
| ](api/languages/cpp_api.html#_CPP |   [cudaq::ptsbe::ConditionalSampl |
| v4N5cudaq7contrib16amplitude_enco | ingStrategy::generateTrajectories |
| deENSt4spanIKdEENSt7complexIdEE), |     (C++                          |
|     [\[3\]                        |     function)](api/language       |
| ](api/languages/cpp_api.html#_CPP | s/cpp_api.html#_CPPv4NK5cudaq5pts |
| v4N5cudaq7contrib16amplitude_enco | be27ConditionalSamplingStrategy20 |
| deENSt4spanIKfEENSt7complexIdEE), | generateTrajectoriesENSt4spanIKN6 |
|                                   | detail10NoisePointEEENSt6size_tE) |
| [\[4\]](api/languages/cpp_api.htm | -   [cudaq::ptsbe::               |
| l#_CPPv4N5cudaq7contrib16amplitud | ConditionalSamplingStrategy::name |
| e_encodeERK5stateNSt7complexIdEE) |     (C++                          |
| -                                 |     function)](api/languages/cpp_ |
|   [cudaq::contrib::angular_encode | api.html#_CPPv4NK5cudaq5ptsbe27Co |
|     (C++                          | nditionalSamplingStrategy4nameEv) |
|                                   | -   [cudaq:                       |
|  function)](api/languages/cpp_api | :ptsbe::ConditionalSamplingStrate |
| .html#_CPPv4I0EN5cudaq7contrib14a | gy::\~ConditionalSamplingStrategy |
| ngular_encodeEvRR6KernelR10QuakeV |     (C++                          |
| alueNSt4spanIKdEE12RotationAxis), |     function)](api/languages/     |
|     [\[1\]](api/languages/cpp_api | cpp_api.html#_CPPv4N5cudaq5ptsbe2 |
| .html#_CPPv4I0EN5cudaq7contrib14a | 7ConditionalSamplingStrategyD0Ev) |
| ngular_encodeEvRR6KernelR10QuakeV | -                                 |
| alueR10QuakeValue12RotationAxis), | [cudaq::ptsbe::detail::NoisePoint |
|                                   |     (C++                          |
|   [\[2\]](api/languages/cpp_api.h |     struct)](a                    |
| tml#_CPPv4I0EN5cudaq7contrib14ang | pi/languages/cpp_api.html#_CPPv4N |
| ular_encodeEvRR6KernelR10QuakeVal | 5cudaq5ptsbe6detail10NoisePointE) |
| ueRKNSt6vectorIdEE12RotationAxis) | -   [cudaq::p                     |
| -   [cudaq::contrib::draw (C++    | tsbe::detail::NoisePoint::channel |
|     function)                     |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     member)](api/langu            |
| v4I0DpEN5cudaq7contrib4drawENSt6s | ages/cpp_api.html#_CPPv4N5cudaq5p |
| tringERR13QuantumKernelDpRR4Args) | tsbe6detail10NoisePoint7channelE) |
| -                                 | -   [cudaq::ptsbe::det            |
| [cudaq::contrib::get_unitary_cmat | ail::NoisePoint::circuit_location |
|     (C++                          |     (C++                          |
|     function)](api/languages/cp   |     member)](api/languages/cpp_a  |
| p_api.html#_CPPv4I0DpEN5cudaq7con | pi.html#_CPPv4N5cudaq5ptsbe6detai |
| trib16get_unitary_cmatE14complex_ | l10NoisePoint16circuit_locationE) |
| matrixRR13QuantumKernelDpRR4Args) | -   [cudaq::p                     |
| -   [cudaq::contrib::RotationAxis | tsbe::detail::NoisePoint::op_name |
|     (C++                          |     (C++                          |
|     enum)                         |     member)](api/langu            |
| ](api/languages/cpp_api.html#_CPP | ages/cpp_api.html#_CPPv4N5cudaq5p |
| v4N5cudaq7contrib12RotationAxisE) | tsbe6detail10NoisePoint7op_nameE) |
| -                                 | -   [cudaq::                      |
|  [cudaq::contrib::RotationAxis::X | ptsbe::detail::NoisePoint::qubits |
|     (C++                          |     (C++                          |
|     enumerator)](                 |     member)](api/lang             |
| api/languages/cpp_api.html#_CPPv4 | uages/cpp_api.html#_CPPv4N5cudaq5 |
| N5cudaq7contrib12RotationAxis1XE) | ptsbe6detail10NoisePoint6qubitsE) |
| -                                 | -   [cudaq::                      |
|  [cudaq::contrib::RotationAxis::Y | ptsbe::ExhaustiveSamplingStrategy |
|     (C++                          |     (C++                          |
|     enumerator)](                 |     class)](api/langua            |
| api/languages/cpp_api.html#_CPPv4 | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| N5cudaq7contrib12RotationAxis1YE) | sbe26ExhaustiveSamplingStrategyE) |
| -                                 | -   [cudaq::ptsbe::               |
|  [cudaq::contrib::RotationAxis::Z | ExhaustiveSamplingStrategy::clone |
|     (C++                          |     (C++                          |
|     enumerator)](                 |     function)](api/languages/cpp_ |
| api/languages/cpp_api.html#_CPPv4 | api.html#_CPPv4NK5cudaq5ptsbe26Ex |
| N5cudaq7contrib12RotationAxis1ZE) | haustiveSamplingStrategy5cloneEv) |
| -   [cudaq::cudaq_json (C++       | -   [cu                           |
|     class)](api/languages/cpp_api | daq::ptsbe::ExhaustiveSamplingStr |
| .html#_CPPv4N5cudaq10cudaq_jsonE) | ategy::ExhaustiveSamplingStrategy |
| -   [cudaq::DefaultQPU (C++       |     (C++                          |
|     class)](api/languages/cpp_api |     function)](api/la             |
| .html#_CPPv4N5cudaq10DefaultQPUE) | nguages/cpp_api.html#_CPPv4N5cuda |
| -   [cudaq::dem_from_kernel (C++  | q5ptsbe26ExhaustiveSamplingStrate |
|     function)](api                | gy26ExhaustiveSamplingStrategyEv) |
| /languages/cpp_api.html#_CPPv4I0D | -                                 |
| pEN5cudaq15dem_from_kernelENSt6st |    [cudaq::ptsbe::ExhaustiveSampl |
| ringERR13QuantumKernelDpRR4Args), | ingStrategy::generateTrajectories |
|     [                             |     (C++                          |
| \[1\]](api/languages/cpp_api.html |     function)](api/languag        |
| #_CPPv4I0DpEN5cudaq15dem_from_ker | es/cpp_api.html#_CPPv4NK5cudaq5pt |
| nelENSt6stringERR13QuantumKernelP | sbe26ExhaustiveSamplingStrategy20 |
| KN5cudaq11noise_modelEDpRR4Args), | generateTrajectoriesENSt4spanIKN6 |
|     [\[2\]](api/languages/cp      | detail10NoisePointEEENSt6size_tE) |
| p_api.html#_CPPv4I0DpEN5cudaq15de | -   [cudaq::ptsbe:                |
| m_from_kernelENSt6stringERR13Quan | :ExhaustiveSamplingStrategy::name |
| tumKernelPKN5cudaq11noise_modelER |     (C++                          |
| KN5cudaq11dem_optionsEDpRR4Args), |     function)](api/languages/cpp  |
|     [\[3\]](ap                    | _api.html#_CPPv4NK5cudaq5ptsbe26E |
| i/languages/cpp_api.html#_CPPv4I0 | xhaustiveSamplingStrategy4nameEv) |
| DpEN5cudaq15dem_from_kernelENSt6s | -   [cuda                         |
| tringERR13QuantumKernelPKN5cudaq1 | q::ptsbe::ExhaustiveSamplingStrat |
| 1noise_modelERKN5cudaq11dem_optio | egy::\~ExhaustiveSamplingStrategy |
| nsERN5cudaq15M2DSparseMatrixERN5c |     (C++                          |
| udaq15M2OSparseMatrixEDpRR4Args), |     function)](api/languages      |
|     [\[4\]](api/language          | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
| s/cpp_api.html#_CPPv4I0DpEN5cudaq | 26ExhaustiveSamplingStrategyD0Ev) |
| 15dem_from_kernelENSt6stringERR13 | -   [cuda                         |
| QuantumKernelPKN5cudaq11noise_mod | q::ptsbe::OrderedSamplingStrategy |
| elERN5cudaq15M2DSparseMatrixERN5c |     (C++                          |
| udaq15M2OSparseMatrixEDpRR4Args), |     class)](api/lan               |
|     [\[5\]](api/languages/cpp_api | guages/cpp_api.html#_CPPv4N5cudaq |
| .html#_CPPv4I0DpEN5cudaq15dem_fro | 5ptsbe23OrderedSamplingStrategyE) |
| m_kernelENSt6stringERR13QuantumKe | -   [cudaq::ptsb                  |
| rnelRN5cudaq15M2DSparseMatrixERN5 | e::OrderedSamplingStrategy::clone |
| cudaq15M2OSparseMatrixEDpRR4Args) |     (C++                          |
| -   [cudaq::dem_options (C++      |     function)](api/languages/c    |
|                                   | pp_api.html#_CPPv4NK5cudaq5ptsbe2 |
|   struct)](api/languages/cpp_api. | 3OrderedSamplingStrategy5cloneEv) |
| html#_CPPv4N5cudaq11dem_optionsE) | -   [cudaq::ptsbe::OrderedSampl   |
| -   [cudaq::d                     | ingStrategy::generateTrajectories |
| em_options::allow_gauge_detectors |     (C++                          |
|     (C++                          |     function)](api/lang           |
|     member)](api/language         | uages/cpp_api.html#_CPPv4NK5cudaq |
| s/cpp_api.html#_CPPv4N5cudaq11dem | 5ptsbe23OrderedSamplingStrategy20 |
| _options21allow_gauge_detectorsE) | generateTrajectoriesENSt4spanIKN6 |
| -   [cudaq::dem_options::appr     | detail10NoisePointEEENSt6size_tE) |
| oximate_disjoint_errors_threshold | -   [cudaq::pts                   |
|     (C++                          | be::OrderedSamplingStrategy::name |
|     memb                          |     (C++                          |
| er)](api/languages/cpp_api.html#_ |     function)](api/languages/     |
| CPPv4N5cudaq11dem_options37approx | cpp_api.html#_CPPv4NK5cudaq5ptsbe |
| imate_disjoint_errors_thresholdE) | 23OrderedSamplingStrategy4nameEv) |
| -   [cuda                         | -                                 |
| q::dem_options::block_decompositi |    [cudaq::ptsbe::OrderedSampling |
| on_from_introducing_remnant_edges | Strategy::OrderedSamplingStrategy |
|     (C++                          |     (C++                          |
|     member)](api/lang             |     function)](                   |
| uages/cpp_api.html#_CPPv4N5cudaq1 | api/languages/cpp_api.html#_CPPv4 |
| 1dem_options50block_decomposition | N5cudaq5ptsbe23OrderedSamplingStr |
| _from_introducing_remnant_edgesE) | ategy23OrderedSamplingStrategyEv) |
| -   [cud                          | -                                 |
| aq::dem_options::decompose_errors |  [cudaq::ptsbe::OrderedSamplingSt |
|     (C++                          | rategy::\~OrderedSamplingStrategy |
|     member)](api/lan              |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](api/langua         |
| 11dem_options16decompose_errorsE) | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| -                                 | sbe23OrderedSamplingStrategyD0Ev) |
|   [cudaq::dem_options::fold_loops | -   [cudaq::pts                   |
|     (C++                          | be::ProbabilisticSamplingStrategy |
|     member)](a                    |     (C++                          |
| pi/languages/cpp_api.html#_CPPv4N |     class)](api/languages         |
| 5cudaq11dem_options10fold_loopsE) | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
| -   [cudaq::dem_optio             | 29ProbabilisticSamplingStrategyE) |
| ns::ignore_decomposition_failures | -   [cudaq::ptsbe::Pro            |
|     (C++                          | babilisticSamplingStrategy::clone |
|     member)](api/languages/cpp_ap |     (C++                          |
| i.html#_CPPv4N5cudaq11dem_options |                                   |
| 29ignore_decomposition_failuresE) |  function)](api/languages/cpp_api |
| -   [cudaq::dem_opt               | .html#_CPPv4NK5cudaq5ptsbe29Proba |
| ions::return_measurement_matrices | bilisticSamplingStrategy5cloneEv) |
|     (C++                          | -                                 |
|     member)](api/languages/cpp_   | [cudaq::ptsbe::ProbabilisticSampl |
| api.html#_CPPv4N5cudaq11dem_optio | ingStrategy::generateTrajectories |
| ns27return_measurement_matricesE) |     (C++                          |
| -   [cudaq::depolarization1 (C++  |     function)](api/languages/     |
|     c                             | cpp_api.html#_CPPv4NK5cudaq5ptsbe |
| lass)](api/languages/cpp_api.html | 29ProbabilisticSamplingStrategy20 |
| #_CPPv4N5cudaq15depolarization1E) | generateTrajectoriesENSt4spanIKN6 |
| -   [cudaq::depolarization2 (C++  | detail10NoisePointEEENSt6size_tE) |
|     c                             | -   [cudaq::ptsbe::Pr             |
| lass)](api/languages/cpp_api.html | obabilisticSamplingStrategy::name |
| #_CPPv4N5cudaq15depolarization2E) |     (C++                          |
| -   [cudaq:                       |                                   |
| :depolarization2::depolarization2 |   function)](api/languages/cpp_ap |
|     (C++                          | i.html#_CPPv4NK5cudaq5ptsbe29Prob |
|     function)](api/languages/cp   | abilisticSamplingStrategy4nameEv) |
| p_api.html#_CPPv4N5cudaq15depolar | -   [cudaq::p                     |
| ization215depolarization2EK4real) | tsbe::ProbabilisticSamplingStrate |
| -   [cudaq                        | gy::ProbabilisticSamplingStrategy |
| ::depolarization2::num_parameters |     (C++                          |
|     (C++                          |     function)]                    |
|     member)](api/langu            | (api/languages/cpp_api.html#_CPPv |
| ages/cpp_api.html#_CPPv4N5cudaq15 | 4N5cudaq5ptsbe29ProbabilisticSamp |
| depolarization214num_parametersE) | lingStrategy29ProbabilisticSampli |
| -   [cu                           | ngStrategyENSt8optionalINSt8uint6 |
| daq::depolarization2::num_targets | 4_tEEENSt8optionalINSt6size_tEEE) |
|     (C++                          | -   [cudaq::pts                   |
|     member)](api/la               | be::ProbabilisticSamplingStrategy |
| nguages/cpp_api.html#_CPPv4N5cuda | ::\~ProbabilisticSamplingStrategy |
| q15depolarization211num_targetsE) |     (C++                          |
| -                                 |     function)](api/languages/cp   |
|    [cudaq::depolarization_channel | p_api.html#_CPPv4N5cudaq5ptsbe29P |
|     (C++                          | robabilisticSamplingStrategyD0Ev) |
|     class)](                      | -                                 |
| api/languages/cpp_api.html#_CPPv4 | [cudaq::ptsbe::PTSBEExecutionData |
| N5cudaq22depolarization_channelE) |     (C++                          |
| -   [cudaq::depol                 |     struct)](ap                   |
| arization_channel::num_parameters | i/languages/cpp_api.html#_CPPv4N5 |
|     (C++                          | cudaq5ptsbe18PTSBEExecutionDataE) |
|     member)](api/languages/cp     | -   [cudaq::ptsbe::PTSBE          |
| p_api.html#_CPPv4N5cudaq22depolar | ExecutionData::count_instructions |
| ization_channel14num_parametersE) |     (C++                          |
| -   [cudaq::de                    |     function)](api/l              |
| polarization_channel::num_targets | anguages/cpp_api.html#_CPPv4NK5cu |
|     (C++                          | daq5ptsbe18PTSBEExecutionData18co |
|     member)](api/languages        | unt_instructionsE20TraceInstructi |
| /cpp_api.html#_CPPv4N5cudaq22depo | onTypeNSt8optionalINSt6stringEEE) |
| larization_channel11num_targetsE) | -   [cudaq::ptsbe::P              |
| -   [cudaq::detail (C++           | TSBEExecutionData::get_trajectory |
|     type)](api/languages/cp       |     (C++                          |
| p_api.html#_CPPv4N5cudaq6detailE) |     function                      |
| -   [cudaq::detail::future (C++   | )](api/languages/cpp_api.html#_CP |
|                                   | Pv4NK5cudaq5ptsbe18PTSBEExecution |
|   class)](api/languages/cpp_api.h | Data14get_trajectoryENSt6size_tE) |
| tml#_CPPv4N5cudaq6detail6futureE) | -   [cudaq::ptsbe:                |
| -                                 | :PTSBEExecutionData::instructions |
|    [cudaq::detail::future::future |     (C++                          |
|     (C++                          |     member)](api/languages/cp     |
|     functi                        | p_api.html#_CPPv4N5cudaq5ptsbe18P |
| on)](api/languages/cpp_api.html#_ | TSBEExecutionData12instructionsE) |
| CPPv4N5cudaq6detail6future6future | -   [cudaq::ptsbe:                |
| ERNSt6vectorI3JobEERNSt6stringERN | :PTSBEExecutionData::trajectories |
| St3mapINSt6stringENSt6stringEEE), |     (C++                          |
|     [\[1\]](api/lan               |     member)](api/languages/cp     |
| guages/cpp_api.html#_CPPv4N5cudaq | p_api.html#_CPPv4N5cudaq5ptsbe18P |
| 6detail6future6futureERR6future), | TSBEExecutionData12trajectoriesE) |
|     [\[2\]                        | -   [cudaq::ptsbe::PTSBEOptions   |
| ](api/languages/cpp_api.html#_CPP |     (C++                          |
| v4N5cudaq6detail6future6futureEv) |     struc                         |
| -   [c                            | t)](api/languages/cpp_api.html#_C |
| udaq::detail::kernel_builder_base | PPv4N5cudaq5ptsbe12PTSBEOptionsE) |
|     (C++                          | -   [cudaq::ptsbe::PTSB           |
|     class)](api/                  | EOptions::include_sequential_data |
| languages/cpp_api.html#_CPPv4N5cu |     (C++                          |
| daq6detail19kernel_builder_baseE) |                                   |
| -   [cudaq::detail::              |    member)](api/languages/cpp_api |
| kernel_builder_base::operator\<\< | .html#_CPPv4N5cudaq5ptsbe12PTSBEO |
|     (C++                          | ptions23include_sequential_dataE) |
|     function)](api/langu          | -   [cudaq::ptsbe::PT             |
| ages/cpp_api.html#_CPPv4N5cudaq6d | SBEOptions::last_qubit_batch_size |
| etail19kernel_builder_baselsERNSt |     (C++                          |
| 7ostreamERK19kernel_builder_base) |     member)](api/languages/cpp_a  |
| -                                 | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
| [cudaq::detail::KernelBuilderType | EOptions21last_qubit_batch_sizeE) |
|     (C++                          | -   [cudaq::ptsbe::PTSBEOp        |
|     class)](ap                    | tions::last_qubit_batch_threshold |
| i/languages/cpp_api.html#_CPPv4N5 |     (C++                          |
| cudaq6detail17KernelBuilderTypeE) |                                   |
| -   [cudaq::                      | member)](api/languages/cpp_api.ht |
| detail::KernelBuilderType::create | ml#_CPPv4N5cudaq5ptsbe12PTSBEOpti |
|     (C++                          | ons26last_qubit_batch_thresholdE) |
|     function                      | -   [cudaq::ptsb                  |
| )](api/languages/cpp_api.html#_CP | e::PTSBEOptions::max_trajectories |
| Pv4N5cudaq6detail17KernelBuilderT |     (C++                          |
| ype6createEPN4mlir11MLIRContextE) |     member)](api/languages/       |
| -   [cudaq::detail::Ker           | cpp_api.html#_CPPv4N5cudaq5ptsbe1 |
| nelBuilderType::KernelBuilderType | 2PTSBEOptions16max_trajectoriesE) |
|     (C++                          | -   [cudaq::                      |
|     function)](api/lan            | ptsbe::PTSBEOptions::proportional |
| guages/cpp_api.html#_CPPv4N5cudaq |     (C++                          |
| 6detail17KernelBuilderType17Kerne |     member)](api/langua           |
| lBuilderTypeERRNSt8functionIFN4ml | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| ir4TypeEPN4mlir11MLIRContextEEEE) | sbe12PTSBEOptions12proportionalE) |
| -   [cudaq::detector (C++         | -   [cudaq::ptsbe                 |
|     function)](api                | ::PTSBEOptions::qubit_batch_sizes |
| /languages/cpp_api.html#_CPPv4IDp |     (C++                          |
| EN5cudaq8detectorEvDpRR8MeasArgs) |     member)](api/languages/c      |
| -   [cudaq::detectors (C++        | pp_api.html#_CPPv4N5cudaq5ptsbe12 |
|     function)](api/languages/c    | PTSBEOptions17qubit_batch_sizesE) |
| pp_api.html#_CPPv4N5cudaq9detecto | -   [cudaq::ptsbe::PT             |
| rsERKNSt6vectorI14measure_resultE | SBEOptions::return_execution_data |
| ERKNSt6vectorI14measure_resultEE) |     (C++                          |
| -   [cudaq::diag_matrix_callback  |     member)](api/languages/cpp_a  |
|     (C++                          | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
|     class)                        | EOptions21return_execution_dataE) |
| ](api/languages/cpp_api.html#_CPP | -   [cudaq::pts                   |
| v4N5cudaq20diag_matrix_callbackE) | be::PTSBEOptions::shot_allocation |
| -   [cudaq::dyn (C++              |     (C++                          |
|     member)](api/languages        |     member)](api/languages        |
| /cpp_api.html#_CPPv4N5cudaq3dynE) | /cpp_api.html#_CPPv4N5cudaq5ptsbe |
| -   [cudaq::ExecutionContext (C++ | 12PTSBEOptions15shot_allocationE) |
|     cl                            | -   [cudaq::ptsbe::PT             |
| ass)](api/languages/cpp_api.html# | SBEOptions::shots_per_qubit_batch |
| _CPPv4N5cudaq16ExecutionContextE) |     (C++                          |
| -   [cudaq:                       |     member)](api/languages/cpp_a  |
| :ExecutionContext::batchIteration | pi.html#_CPPv4N5cudaq5ptsbe12PTSB |
|     (C++                          | EOptions21shots_per_qubit_batchE) |
|     member)](api/langua           | -   [cud                          |
| ges/cpp_api.html#_CPPv4N5cudaq16E | aq::ptsbe::PTSBEOptions::strategy |
| xecutionContext14batchIterationE) |     (C++                          |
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
| -                                 | Pv4N5cudaq5ptsbe13sample_resultE) |
|   [cudaq::ExecutionContext::shots | -   [cudaq::pts                   |
|     (C++                          | be::sample_result::execution_data |
|     member)](                     |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     function)](api/languages/c    |
| N5cudaq16ExecutionContext5shotsE) | pp_api.html#_CPPv4NK5cudaq5ptsbe1 |
| -   [cudaq::                      | 3sample_result14execution_dataEv) |
| ExecutionContext::simulationState | -   [cudaq::ptsbe::               |
|     (C++                          | sample_result::has_execution_data |
|     member)](api/languag          |     (C++                          |
| es/cpp_api.html#_CPPv4N5cudaq16Ex |                                   |
| ecutionContext15simulationStateE) |    function)](api/languages/cpp_a |
| -                                 | pi.html#_CPPv4NK5cudaq5ptsbe13sam |
|    [cudaq::ExecutionContext::spin | ple_result18has_execution_dataEv) |
|     (C++                          | -   [cudaq::pt                    |
|     member)]                      | sbe::sample_result::sample_result |
| (api/languages/cpp_api.html#_CPPv |     (C++                          |
| 4N5cudaq16ExecutionContext4spinE) |     function)](api/l              |
| -   [cudaq::                      | anguages/cpp_api.html#_CPPv4N5cud |
| ExecutionContext::totalIterations | aq5ptsbe13sample_result13sample_r |
|     (C++                          | esultERRN5cudaq13sample_resultE), |
|     member)](api/languag          |                                   |
| es/cpp_api.html#_CPPv4N5cudaq16Ex |  [\[1\]](api/languages/cpp_api.ht |
| ecutionContext15totalIterationsE) | ml#_CPPv4N5cudaq5ptsbe13sample_re |
| -   [cudaq::ExecutionResult (C++  | sult13sample_resultERRN5cudaq13sa |
|     st                            | mple_resultE18PTSBEExecutionData) |
| ruct)](api/languages/cpp_api.html | -   [cudaq::ptsbe::               |
| #_CPPv4N5cudaq15ExecutionResultE) | sample_result::set_execution_data |
| -   [cud                          |     (C++                          |
| aq::ExecutionResult::appendResult |     function)](api/               |
|     (C++                          | languages/cpp_api.html#_CPPv4N5cu |
|     functio                       | daq5ptsbe13sample_result18set_exe |
| n)](api/languages/cpp_api.html#_C | cution_dataE18PTSBEExecutionData) |
| PPv4N5cudaq15ExecutionResult12app | -   [cud                          |
| endResultENSt6stringENSt6size_tE) | aq::ptsbe::ShotAllocationStrategy |
| -   [cu                           |     (C++                          |
| daq::ExecutionResult::deserialize |     struct)](using                |
|     (C++                          | /examples/ptsbe.html#_CPPv4N5cuda |
|     function)                     | q5ptsbe22ShotAllocationStrategyE) |
| ](api/languages/cpp_api.html#_CPP | -   [cudaq::ptsbe::ShotAllocatio  |
| v4N5cudaq15ExecutionResult11deser | nStrategy::ShotAllocationStrategy |
| ializeERNSt6vectorINSt6size_tEEE) |     (C++                          |
| -   [cudaq:                       |     function)                     |
| :ExecutionResult::ExecutionResult | ](using/examples/ptsbe.html#_CPPv |
|     (C++                          | 4N5cudaq5ptsbe22ShotAllocationStr |
|     functio                       | ategy22ShotAllocationStrategyE4Ty |
| n)](api/languages/cpp_api.html#_C | pedNSt8optionalINSt8uint64_tEEE), |
| PPv4N5cudaq15ExecutionResult15Exe |     [\[1\                         |
| cutionResultE16CountsDictionary), | ]](using/examples/ptsbe.html#_CPP |
|     [\[1\]](api/lan               | v4N5cudaq5ptsbe22ShotAllocationSt |
| guages/cpp_api.html#_CPPv4N5cudaq | rategy22ShotAllocationStrategyEv) |
| 15ExecutionResult15ExecutionResul | -   [cudaq::pt                    |
| tE16CountsDictionaryNSt6stringE), | sbe::ShotAllocationStrategy::Type |
|     [\[2\                         |     (C++                          |
| ]](api/languages/cpp_api.html#_CP |     enum)](using/exam             |
| Pv4N5cudaq15ExecutionResult15Exec | ples/ptsbe.html#_CPPv4N5cudaq5pts |
| utionResultE16CountsDictionaryd), | be22ShotAllocationStrategy4TypeE) |
|                                   | -   [cudaq::ptsbe::ShotAllocatio  |
|    [\[3\]](api/languages/cpp_api. | nStrategy::Type::HIGH_WEIGHT_BIAS |
| html#_CPPv4N5cudaq15ExecutionResu |     (C++                          |
| lt15ExecutionResultENSt6stringE), |     enumerat                      |
|     [\[4\                         | or)](using/examples/ptsbe.html#_C |
| ]](api/languages/cpp_api.html#_CP | PPv4N5cudaq5ptsbe22ShotAllocation |
| Pv4N5cudaq15ExecutionResult15Exec | Strategy4Type16HIGH_WEIGHT_BIASE) |
| utionResultERK15ExecutionResult), | -   [cudaq::ptsbe::ShotAllocati   |
|     [\[5\                         | onStrategy::Type::LOW_WEIGHT_BIAS |
| ]](api/languages/cpp_api.html#_CP |     (C++                          |
| Pv4N5cudaq15ExecutionResult15Exec |     enumera                       |
| utionResultERR15ExecutionResult), | tor)](using/examples/ptsbe.html#_ |
|     [\[6\]](api/language          | CPPv4N5cudaq5ptsbe22ShotAllocatio |
| s/cpp_api.html#_CPPv4N5cudaq15Exe | nStrategy4Type15LOW_WEIGHT_BIASE) |
| cutionResult15ExecutionResultEd), | -   [cudaq::ptsbe::ShotAlloc      |
|     [\[7\]](api/languag           | ationStrategy::Type::PROPORTIONAL |
| es/cpp_api.html#_CPPv4N5cudaq15Ex |     (C++                          |
| ecutionResult15ExecutionResultEv) |     enum                          |
| -   [                             | erator)](using/examples/ptsbe.htm |
| cudaq::ExecutionResult::operator= | l#_CPPv4N5cudaq5ptsbe22ShotAlloca |
|     (C++                          | tionStrategy4Type12PROPORTIONALE) |
|     function)](api/languages/c    | -   [cudaq::ptsbe::Shot           |
| pp_api.html#_CPPv4N5cudaq15Execut | AllocationStrategy::Type::UNIFORM |
| ionResultaSERK15ExecutionResult), |     (C++                          |
|     [\[1\]](api/languages/        |                                   |
| cpp_api.html#_CPPv4N5cudaq15Execu |   enumerator)](using/examples/pts |
| tionResultaSERR15ExecutionResult) | be.html#_CPPv4N5cudaq5ptsbe22Shot |
| -   [c                            | AllocationStrategy4Type7UNIFORME) |
| udaq::ExecutionResult::operator== | -                                 |
|     (C++                          |   [cudaq::ptsbe::TraceInstruction |
|     function)](api/languages/c    |     (C++                          |
| pp_api.html#_CPPv4NK5cudaq15Execu |     struct)](                     |
| tionResulteqERK15ExecutionResult) | api/languages/cpp_api.html#_CPPv4 |
| -   [cud                          | N5cudaq5ptsbe16TraceInstructionE) |
| aq::ExecutionResult::registerName | -   [cudaq:                       |
|     (C++                          | :ptsbe::TraceInstruction::channel |
|     member)](api/lan              |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     member)](api/lang             |
| 15ExecutionResult12registerNameE) | uages/cpp_api.html#_CPPv4N5cudaq5 |
| -   [cudaq                        | ptsbe16TraceInstruction7channelE) |
| ::ExecutionResult::sequentialData | -   [cudaq::                      |
|     (C++                          | ptsbe::TraceInstruction::controls |
|     member)](api/langu            |     (C++                          |
| ages/cpp_api.html#_CPPv4N5cudaq15 |     member)](api/langu            |
| ExecutionResult14sequentialDataE) | ages/cpp_api.html#_CPPv4N5cudaq5p |
| -   [                             | tsbe16TraceInstruction8controlsE) |
| cudaq::ExecutionResult::serialize | -   [cud                          |
|     (C++                          | aq::ptsbe::TraceInstruction::name |
|     function)](api/l              |     (C++                          |
| anguages/cpp_api.html#_CPPv4NK5cu |     member)](api/l                |
| daq15ExecutionResult9serializeEv) | anguages/cpp_api.html#_CPPv4N5cud |
| -   [cudaq::fermion_handler (C++  | aq5ptsbe16TraceInstruction4nameE) |
|     c                             | -   [cudaq                        |
| lass)](api/languages/cpp_api.html | ::ptsbe::TraceInstruction::params |
| #_CPPv4N5cudaq15fermion_handlerE) |     (C++                          |
| -   [cudaq::fermion_op (C++       |     member)](api/lan              |
|     type)](api/languages/cpp_api  | guages/cpp_api.html#_CPPv4N5cudaq |
| .html#_CPPv4N5cudaq10fermion_opE) | 5ptsbe16TraceInstruction6paramsE) |
| -   [cudaq::fermion_op_term (C++  | -   [cudaq:                       |
|                                   | :ptsbe::TraceInstruction::targets |
| type)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq15fermion_op_termE) |     member)](api/lang             |
| -   [cudaq::FermioniqQPU (C++     | uages/cpp_api.html#_CPPv4N5cudaq5 |
|                                   | ptsbe16TraceInstruction7targetsE) |
|   class)](api/languages/cpp_api.h | -   [cudaq::ptsbe::T              |
| tml#_CPPv4N5cudaq12FermioniqQPUE) | raceInstruction::TraceInstruction |
| -   [cudaq::get_state (C++        |     (C++                          |
|                                   |                                   |
|    function)](api/languages/cpp_a |   function)](api/languages/cpp_ap |
| pi.html#_CPPv4I0DpEN5cudaq9get_st | i.html#_CPPv4N5cudaq5ptsbe16Trace |
| ateEDaRR13QuantumKernelDpRR4Args) | Instruction16TraceInstructionE20T |
| -   [cudaq::GPUEmulatedQPU (C++   | raceInstructionTypeNSt6stringENSt |
|                                   | 6vectorINSt6size_tEEENSt6vectorIN |
| class)](api/languages/cpp_api.htm | St6size_tEEENSt6vectorIdEENSt8opt |
| l#_CPPv4N5cudaq14GPUEmulatedQPUE) | ionalIN5cudaq13kraus_channelEEE), |
| -   [cudaq::gradient (C++         |     [\[1\]](api/languages/cpp_a   |
|     class)](api/languages/cpp_    | pi.html#_CPPv4N5cudaq5ptsbe16Trac |
| api.html#_CPPv4N5cudaq8gradientE) | eInstruction16TraceInstructionEv) |
| -   [cudaq::gradient::clone (C++  | -   [cud                          |
|     fun                           | aq::ptsbe::TraceInstruction::type |
| ction)](api/languages/cpp_api.htm |     (C++                          |
| l#_CPPv4N5cudaq8gradient5cloneEv) |     member)](api/l                |
| -   [cudaq::gradient::compute     | anguages/cpp_api.html#_CPPv4N5cud |
|     (C++                          | aq5ptsbe16TraceInstruction4typeE) |
|     function)](api/language       | -   [c                            |
| s/cpp_api.html#_CPPv4N5cudaq8grad | udaq::ptsbe::TraceInstructionType |
| ient7computeERKNSt6vectorIdEERKNS |     (C++                          |
| t8functionIFdNSt6vectorIdEEEEEd), |     enum)](api/                   |
|     [\[1\]](ap                    | languages/cpp_api.html#_CPPv4N5cu |
| i/languages/cpp_api.html#_CPPv4N5 | daq5ptsbe20TraceInstructionTypeE) |
| cudaq8gradient7computeERKNSt6vect | -   [cudaq::                      |
| orIdEERNSt6vectorIdEERK7spin_opd) | ptsbe::TraceInstructionType::Gate |
| -   [cudaq::gradient::gradient    |     (C++                          |
|     (C++                          |     enumerator)](api/langu        |
|     function)](api/lang           | ages/cpp_api.html#_CPPv4N5cudaq5p |
| uages/cpp_api.html#_CPPv4I00EN5cu | tsbe20TraceInstructionType4GateE) |
| daq8gradient8gradientER7KernelT), | -   [cudaq::ptsbe::               |
|                                   | TraceInstructionType::Measurement |
|    [\[1\]](api/languages/cpp_api. |     (C++                          |
| html#_CPPv4I00EN5cudaq8gradient8g |                                   |
| radientER7KernelTRR10ArgsMapper), |    enumerator)](api/languages/cpp |
|     [\[2\                         | _api.html#_CPPv4N5cudaq5ptsbe20Tr |
| ]](api/languages/cpp_api.html#_CP | aceInstructionType11MeasurementE) |
| Pv4I00EN5cudaq8gradient8gradientE | -   [cudaq::p                     |
| RR13QuantumKernelRR10ArgsMapper), | tsbe::TraceInstructionType::Noise |
|     [\[3                          |     (C++                          |
| \]](api/languages/cpp_api.html#_C |     enumerator)](api/langua       |
| PPv4N5cudaq8gradient8gradientERRN | ges/cpp_api.html#_CPPv4N5cudaq5pt |
| St8functionIFvNSt6vectorIdEEEEE), | sbe20TraceInstructionType5NoiseE) |
|     [\[                           | -   [                             |
| 4\]](api/languages/cpp_api.html#_ | cudaq::ptsbe::TrajectoryPredicate |
| CPPv4N5cudaq8gradient8gradientEv) |     (C++                          |
| -   [cudaq::gradient::setArgs     |     type)](api                    |
|     (C++                          | /languages/cpp_api.html#_CPPv4N5c |
|     fu                            | udaq5ptsbe19TrajectoryPredicateE) |
| nction)](api/languages/cpp_api.ht | -   [cudaq::QPU (C++              |
| ml#_CPPv4I0DpEN5cudaq8gradient7se |     class)](api/languages         |
| tArgsEvR13QuantumKernelDpRR4Args) | /cpp_api.html#_CPPv4N5cudaq3QPUE) |
| -   [cudaq::gradient::setKernel   | -   [cudaq::QPU::beginExecution   |
|     (C++                          |     (C++                          |
|     function)](api/languages/c    |     function                      |
| pp_api.html#_CPPv4I0EN5cudaq8grad | )](api/languages/cpp_api.html#_CP |
| ient9setKernelEvR13QuantumKernel) | Pv4N5cudaq3QPU14beginExecutionEv) |
| -   [cud                          | -   [cuda                         |
| aq::gradients::central_difference | q::QPU::configureExecutionContext |
|     (C++                          |     (C++                          |
|     class)](api/la                |     funct                         |
| nguages/cpp_api.html#_CPPv4N5cuda | ion)](api/languages/cpp_api.html# |
| q9gradients18central_differenceE) | _CPPv4NK5cudaq3QPU25configureExec |
| -   [cudaq::gra                   | utionContextER16ExecutionContext) |
| dients::central_difference::clone | -   [cudaq::QPU::endExecution     |
|     (C++                          |     (C++                          |
|     function)](api/languages      |     functi                        |
| /cpp_api.html#_CPPv4N5cudaq9gradi | on)](api/languages/cpp_api.html#_ |
| ents18central_difference5cloneEv) | CPPv4N5cudaq3QPU12endExecutionEv) |
| -   [cudaq::gradi                 | -   [cudaq::QPU::enqueue (C++     |
| ents::central_difference::compute |     function)](ap                 |
|     (C++                          | i/languages/cpp_api.html#_CPPv4N5 |
|     function)](                   | cudaq3QPU7enqueueER11QuantumTask) |
| api/languages/cpp_api.html#_CPPv4 | -   [cud                          |
| N5cudaq9gradients18central_differ | aq::QPU::finalizeExecutionContext |
| ence7computeERKNSt6vectorIdEERKNS |     (C++                          |
| t8functionIFdNSt6vectorIdEEEEEd), |     func                          |
|                                   | tion)](api/languages/cpp_api.html |
|   [\[1\]](api/languages/cpp_api.h | #_CPPv4NK5cudaq3QPU24finalizeExec |
| tml#_CPPv4N5cudaq9gradients18cent | utionContextER16ExecutionContext) |
| ral_difference7computeERKNSt6vect | -   [cudaq::QPU::getCompileTarget |
| orIdEERNSt6vectorIdEERK7spin_opd) |     (C++                          |
| -   [cudaq::gradie                |     function)](api/languages/c    |
| nts::central_difference::gradient | pp_api.html#_CPPv4N5cudaq3QPU16ge |
|     (C++                          | tCompileTargetEPK13RuntimeTarget) |
|     functio                       | -                                 |
| n)](api/languages/cpp_api.html#_C | [cudaq::QPU::getExecutionThreadId |
| PPv4I00EN5cudaq9gradients18centra |     (C++                          |
| l_difference8gradientER7KernelT), |     function)](api/               |
|     [\[1\]](api/langua            | languages/cpp_api.html#_CPPv4NK5c |
| ges/cpp_api.html#_CPPv4I00EN5cuda | udaq3QPU20getExecutionThreadIdEv) |
| q9gradients18central_difference8g | -   [cudaq::QPU::isEmulated (C++  |
| radientER7KernelTRR10ArgsMapper), |     func                          |
|     [\[2\]](api/languages/cpp_    | tion)](api/languages/cpp_api.html |
| api.html#_CPPv4I00EN5cudaq9gradie | #_CPPv4N5cudaq3QPU10isEmulatedEv) |
| nts18central_difference8gradientE | -   [cudaq::QPU::isSimulator (C++ |
| RR13QuantumKernelRR10ArgsMapper), |     funct                         |
|     [\[3\]](api/languages/cpp     | ion)](api/languages/cpp_api.html# |
| _api.html#_CPPv4N5cudaq9gradients | _CPPv4N5cudaq3QPU11isSimulatorEv) |
| 18central_difference8gradientERRN | -   [cudaq::QPU::onRandomSeedSet  |
| St8functionIFvNSt6vectorIdEEEEE), |     (C++                          |
|     [\[4\]](api/languages/cp      |     function)](api/lang           |
| p_api.html#_CPPv4N5cudaq9gradient | uages/cpp_api.html#_CPPv4N5cudaq3 |
| s18central_difference8gradientEv) | QPU15onRandomSeedSetENSt6size_tE) |
| -   [cud                          | -   [cudaq::QPU::QPU (C++         |
| aq::gradients::forward_difference |     functio                       |
|     (C++                          | n)](api/languages/cpp_api.html#_C |
|     class)](api/la                | PPv4N5cudaq3QPU3QPUENSt6size_tE), |
| nguages/cpp_api.html#_CPPv4N5cuda |                                   |
| q9gradients18forward_differenceE) |  [\[1\]](api/languages/cpp_api.ht |
| -   [cudaq::gra                   | ml#_CPPv4N5cudaq3QPU3QPUERR3QPU), |
| dients::forward_difference::clone |     [\[2\]](api/languages/cpp_    |
|     (C++                          | api.html#_CPPv4N5cudaq3QPU3QPUEv) |
|     function)](api/languages      | -   [cudaq::QPU::setId (C++       |
| /cpp_api.html#_CPPv4N5cudaq9gradi |     function                      |
| ents18forward_difference5cloneEv) | )](api/languages/cpp_api.html#_CP |
| -   [cudaq::gradi                 | Pv4N5cudaq3QPU5setIdENSt6size_tE) |
| ents::forward_difference::compute | -   [cudaq::QPU::setShots (C++    |
|     (C++                          |     f                             |
|     function)](                   | unction)](api/languages/cpp_api.h |
| api/languages/cpp_api.html#_CPPv4 | tml#_CPPv4N5cudaq3QPU8setShotsEi) |
| N5cudaq9gradients18forward_differ | -   [c                            |
| ence7computeERKNSt6vectorIdEERKNS | udaq::QPU::shutdownExecutionQueue |
| t8functionIFdNSt6vectorIdEEEEEd), |     (C++                          |
|                                   |     function)](api/l              |
|   [\[1\]](api/languages/cpp_api.h | anguages/cpp_api.html#_CPPv4N5cud |
| tml#_CPPv4N5cudaq9gradients18forw | aq3QPU22shutdownExecutionQueueEv) |
| ard_difference7computeERKNSt6vect | -   [cudaq::QPU::\~QPU (C++       |
| orIdEERNSt6vectorIdEERK7spin_opd) |     function)](api/languages/cp   |
| -   [cudaq::gradie                | p_api.html#_CPPv4N5cudaq3QPUD0Ev) |
| nts::forward_difference::gradient | -   [cudaq::QPUState (C++         |
|     (C++                          |     class)](api/languages/cpp_    |
|     functio                       | api.html#_CPPv4N5cudaq8QPUStateE) |
| n)](api/languages/cpp_api.html#_C | -   [cudaq::qreg (C++             |
| PPv4I00EN5cudaq9gradients18forwar |     class)](api/lan               |
| d_difference8gradientER7KernelT), | guages/cpp_api.html#_CPPv4I_NSt6s |
|     [\[1\]](api/langua            | ize_tE_NSt6size_tEEN5cudaq4qregE) |
| ges/cpp_api.html#_CPPv4I00EN5cuda | -   [cudaq::qreg::back (C++       |
| q9gradients18forward_difference8g |     function)                     |
| radientER7KernelTRR10ArgsMapper), | ](api/languages/cpp_api.html#_CPP |
|     [\[2\]](api/languages/cpp_    | v4N5cudaq4qreg4backENSt6size_tE), |
| api.html#_CPPv4I00EN5cudaq9gradie |     [\[1\]](api/languages/cpp_ap  |
| nts18forward_difference8gradientE | i.html#_CPPv4N5cudaq4qreg4backEv) |
| RR13QuantumKernelRR10ArgsMapper), | -   [cudaq::qreg::begin (C++      |
|     [\[3\]](api/languages/cpp     |                                   |
| _api.html#_CPPv4N5cudaq9gradients |  function)](api/languages/cpp_api |
| 18forward_difference8gradientERRN | .html#_CPPv4N5cudaq4qreg5beginEv) |
| St8functionIFvNSt6vectorIdEEEEE), | -   [cudaq::qreg::clear (C++      |
|     [\[4\]](api/languages/cp      |                                   |
| p_api.html#_CPPv4N5cudaq9gradient |  function)](api/languages/cpp_api |
| s18forward_difference8gradientEv) | .html#_CPPv4N5cudaq4qreg5clearEv) |
| -   [                             | -   [cudaq::qreg::front (C++      |
| cudaq::gradients::parameter_shift |     function)]                    |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     class)](api                   | 4N5cudaq4qreg5frontENSt6size_tE), |
| /languages/cpp_api.html#_CPPv4N5c |     [\[1\]](api/languages/cpp_api |
| udaq9gradients15parameter_shiftE) | .html#_CPPv4N5cudaq4qreg5frontEv) |
| -   [cudaq::                      | -   [cudaq::qreg::operator\[\]    |
| gradients::parameter_shift::clone |     (C++                          |
|     (C++                          |     functi                        |
|     function)](api/langua         | on)](api/languages/cpp_api.html#_ |
| ges/cpp_api.html#_CPPv4N5cudaq9gr | CPPv4N5cudaq4qregixEKNSt6size_tE) |
| adients15parameter_shift5cloneEv) | -   [cudaq::qreg::qreg (C++       |
| -   [cudaq::gr                    |     function)                     |
| adients::parameter_shift::compute | ](api/languages/cpp_api.html#_CPP |
|     (C++                          | v4N5cudaq4qreg4qregENSt6size_tE), |
|     function                      |     [\[1\]](api/languages/cpp_ap  |
| )](api/languages/cpp_api.html#_CP | i.html#_CPPv4N5cudaq4qreg4qregEv) |
| Pv4N5cudaq9gradients15parameter_s | -   [cudaq::qreg::size (C++       |
| hift7computeERKNSt6vectorIdEERKNS |                                   |
| t8functionIFdNSt6vectorIdEEEEEd), |  function)](api/languages/cpp_api |
|     [\[1\]](api/languages/cpp_ap  | .html#_CPPv4NK5cudaq4qreg4sizeEv) |
| i.html#_CPPv4N5cudaq9gradients15p | -   [cudaq::qreg::slice (C++      |
| arameter_shift7computeERKNSt6vect |     function)](api/langu          |
| orIdEERNSt6vectorIdEERK7spin_opd) | ages/cpp_api.html#_CPPv4N5cudaq4q |
| -   [cudaq::gra                   | reg5sliceENSt6size_tENSt6size_tE) |
| dients::parameter_shift::gradient | -   [cudaq::qreg::value_type (C++ |
|     (C++                          |                                   |
|     func                          | type)](api/languages/cpp_api.html |
| tion)](api/languages/cpp_api.html | #_CPPv4N5cudaq4qreg10value_typeE) |
| #_CPPv4I00EN5cudaq9gradients15par | -   [cudaq::qspan (C++            |
| ameter_shift8gradientER7KernelT), |     class)](api/lang              |
|     [\[1\]](api/lan               | uages/cpp_api.html#_CPPv4I_NSt6si |
| guages/cpp_api.html#_CPPv4I00EN5c | ze_tE_NSt6size_tEEN5cudaq5qspanE) |
| udaq9gradients15parameter_shift8g | -   [cudaq::QuakeValue (C++       |
| radientER7KernelTRR10ArgsMapper), |     class)](api/languages/cpp_api |
|     [\[2\]](api/languages/c       | .html#_CPPv4N5cudaq10QuakeValueE) |
| pp_api.html#_CPPv4I00EN5cudaq9gra | -   [cudaq::Q                     |
| dients15parameter_shift8gradientE | uakeValue::canValidateNumElements |
| RR13QuantumKernelRR10ArgsMapper), |     (C++                          |
|     [\[3\]](api/languages/        |     function)](api/languages      |
| cpp_api.html#_CPPv4N5cudaq9gradie | /cpp_api.html#_CPPv4N5cudaq10Quak |
| nts15parameter_shift8gradientERRN | eValue22canValidateNumElementsEv) |
| St8functionIFvNSt6vectorIdEEEEE), | -                                 |
|     [\[4\]](api/languages         |  [cudaq::QuakeValue::constantSize |
| /cpp_api.html#_CPPv4N5cudaq9gradi |     (C++                          |
| ents15parameter_shift8gradientEv) |     function)](api                |
| -   [cudaq::kernel_builder (C++   | /languages/cpp_api.html#_CPPv4N5c |
|     clas                          | udaq10QuakeValue12constantSizeEv) |
| s)](api/languages/cpp_api.html#_C | -   [cudaq::QuakeValue::dump (C++ |
| PPv4IDpEN5cudaq14kernel_builderE) |     function)](api/lan            |
| -   [c                            | guages/cpp_api.html#_CPPv4N5cudaq |
| udaq::kernel_builder::constantVal | 10QuakeValue4dumpERNSt7ostreamE), |
|     (C++                          |     [\                            |
|     function)](api/la             | [1\]](api/languages/cpp_api.html# |
| nguages/cpp_api.html#_CPPv4N5cuda | _CPPv4N5cudaq10QuakeValue4dumpEv) |
| q14kernel_builder11constantValEd) | -   [cudaq                        |
| -                                 | ::QuakeValue::getRequiredElements |
|  [cudaq::kernel_builder::detector |     (C++                          |
|     (C++                          |     function)](api/langua         |
|                                   | ges/cpp_api.html#_CPPv4N5cudaq10Q |
|    function)](api/languages/cpp_a | uakeValue19getRequiredElementsEv) |
| pi.html#_CPPv4IDpEN5cudaq14kernel | -   [cudaq::QuakeValue::getValue  |
| _builder8detectorEvDpRR8MeasArgs) |     (C++                          |
| -                                 |     function)]                    |
| [cudaq::kernel_builder::detectors | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4NK5cudaq10QuakeValue8getValueEv) |
|     func                          | -   [cudaq::QuakeValue::inverse   |
| tion)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq14kernel_builder9de |     function)                     |
| tectorsE10QuakeValue10QuakeValue) | ](api/languages/cpp_api.html#_CPP |
| -   [cu                           | v4NK5cudaq10QuakeValue7inverseEv) |
| daq::kernel_builder::getArguments | -                                 |
|     (C++                          |    [cudaq::QuakeValue::isSequence |
|     function)](api/lan            |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](a                  |
| 14kernel_builder12getArgumentsEv) | pi/languages/cpp_api.html#_CPPv4N |
| -   [cu                           | 5cudaq10QuakeValue10isSequenceEv) |
| daq::kernel_builder::getNumParams | -                                 |
|     (C++                          |    [cudaq::QuakeValue::operator\* |
|     function)](api/lan            |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](api                |
| 14kernel_builder12getNumParamsEv) | /languages/cpp_api.html#_CPPv4N5c |
| -   [cud                          | udaq10QuakeValuemlE10QuakeValue), |
| aq::kernel_builder::isArgSequence |                                   |
|     (C++                          | [\[1\]](api/languages/cpp_api.htm |
|     function)](api/languages/cpp_ | l#_CPPv4N5cudaq10QuakeValuemlEKd) |
| api.html#_CPPv4N5cudaq14kernel_bu | -   [cudaq::QuakeValue::operator+ |
| ilder13isArgSequenceENSt6size_tE) |     (C++                          |
| -   [cuda                         |     function)](api                |
| q::kernel_builder::kernel_builder | /languages/cpp_api.html#_CPPv4N5c |
|     (C++                          | udaq10QuakeValueplE10QuakeValue), |
|     function)](api/languages/cpp  |     [                             |
| _api.html#_CPPv4N5cudaq14kernel_b | \[1\]](api/languages/cpp_api.html |
| uilder14kernel_builderERNSt6vecto | #_CPPv4N5cudaq10QuakeValueplEKd), |
| rIN6detail17KernelBuilderTypeEEE) |                                   |
| -   [cudaq::k                     | [\[2\]](api/languages/cpp_api.htm |
| ernel_builder::logical_observable | l#_CPPv4N5cudaq10QuakeValueplEKi) |
|     (C++                          | -   [cudaq::QuakeValue::operator- |
|     function)                     |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     function)](api                |
| v4IDpEN5cudaq14kernel_builder18lo | /languages/cpp_api.html#_CPPv4N5c |
| gical_observableEvDpRR8MeasArgs), | udaq10QuakeValuemiE10QuakeValue), |
|     [\[1\]](ap                    |     [                             |
| i/languages/cpp_api.html#_CPPv4N5 | \[1\]](api/languages/cpp_api.html |
| cudaq14kernel_builder18logical_ob | #_CPPv4N5cudaq10QuakeValuemiEKd), |
| servableE10QuakeValueNSt6size_tE) |     [                             |
| -   [cudaq::kernel_builder::name  | \[2\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq10QuakeValuemiEKi), |
|     function)                     |                                   |
| ](api/languages/cpp_api.html#_CPP | [\[3\]](api/languages/cpp_api.htm |
| v4N5cudaq14kernel_builder4nameEv) | l#_CPPv4NK5cudaq10QuakeValuemiEv) |
| -                                 | -   [cudaq::QuakeValue::operator/ |
|    [cudaq::kernel_builder::qalloc |     (C++                          |
|     (C++                          |     function)](api                |
|     function)](api/language       | /languages/cpp_api.html#_CPPv4N5c |
| s/cpp_api.html#_CPPv4N5cudaq14ker | udaq10QuakeValuedvE10QuakeValue), |
| nel_builder6qallocE10QuakeValue), |                                   |
|     [\[1\]](api/language          | [\[1\]](api/languages/cpp_api.htm |
| s/cpp_api.html#_CPPv4N5cudaq14ker | l#_CPPv4N5cudaq10QuakeValuedvEKd) |
| nel_builder6qallocEKNSt6size_tE), | -                                 |
|     [\[2                          |  [cudaq::QuakeValue::operator\[\] |
| \]](api/languages/cpp_api.html#_C |     (C++                          |
| PPv4N5cudaq14kernel_builder6qallo |     function)](api                |
| cERNSt6vectorINSt7complexIdEEEE), | /languages/cpp_api.html#_CPPv4N5c |
|     [\[3\]](                      | udaq10QuakeValueixEKNSt6size_tE), |
| api/languages/cpp_api.html#_CPPv4 |     [\[1\]](api/                  |
| N5cudaq14kernel_builder6qallocEv) | languages/cpp_api.html#_CPPv4N5cu |
| -   [cudaq::kernel_builder::swap  | daq10QuakeValueixERK10QuakeValue) |
|     (C++                          | -                                 |
|     function)](api/language       |    [cudaq::QuakeValue::QuakeValue |
| s/cpp_api.html#_CPPv4I00EN5cudaq1 |     (C++                          |
| 4kernel_builder4swapEvRK10QuakeVa |     function)](api/languag        |
| lueRK10QuakeValueRK10QuakeValue), | es/cpp_api.html#_CPPv4N5cudaq10Qu |
|                                   | akeValue10QuakeValueERN4mlir20Imp |
| [\[1\]](api/languages/cpp_api.htm | licitLocOpBuilderEN4mlir5ValueE), |
| l#_CPPv4I00EN5cudaq14kernel_build |     [\[1\]                        |
| er4swapEvRKNSt6vectorI10QuakeValu | ](api/languages/cpp_api.html#_CPP |
| eEERK10QuakeValueRK10QuakeValue), | v4N5cudaq10QuakeValue10QuakeValue |
|                                   | ERN4mlir20ImplicitLocOpBuilderEd) |
| [\[2\]](api/languages/cpp_api.htm | -   [cudaq::QuakeValue::size (C++ |
| l#_CPPv4N5cudaq14kernel_builder4s |     funct                         |
| wapERK10QuakeValueRK10QuakeValue) | ion)](api/languages/cpp_api.html# |
| -   [cudaq::KernelExecutionTask   | _CPPv4N5cudaq10QuakeValue4sizeEv) |
|     (C++                          | -   [cudaq::QuakeValue::slice     |
|     type                          |     (C++                          |
| )](api/languages/cpp_api.html#_CP |     function)](api/languages/cpp_ |
| Pv4N5cudaq19KernelExecutionTaskE) | api.html#_CPPv4N5cudaq10QuakeValu |
| -   [cudaq::KernelThunkResultType | e5sliceEKNSt6size_tEKNSt6size_tE) |
|     (C++                          | -   [cudaq::quantum_platform (C++ |
|     struct)]                      |     cl                            |
| (api/languages/cpp_api.html#_CPPv | ass)](api/languages/cpp_api.html# |
| 4N5cudaq21KernelThunkResultTypeE) | _CPPv4N5cudaq16quantum_platformE) |
| -   [cudaq::KernelThunkType (C++  | -   [cudaq:                       |
|                                   | :quantum_platform::beginExecution |
| type)](api/languages/cpp_api.html |     (C++                          |
| #_CPPv4N5cudaq15KernelThunkTypeE) |     function)](api/languag        |
| -   [cudaq::kraus_channel (C++    | es/cpp_api.html#_CPPv4N5cudaq16qu |
|                                   | antum_platform14beginExecutionEv) |
|  class)](api/languages/cpp_api.ht | -   [cudaq::quantum_pl            |
| ml#_CPPv4N5cudaq13kraus_channelE) | atform::configureExecutionContext |
| -   [cudaq::kraus_channel::empty  |     (C++                          |
|     (C++                          |     function)](api/lang           |
|     function)]                    | uages/cpp_api.html#_CPPv4NK5cudaq |
| (api/languages/cpp_api.html#_CPPv | 16quantum_platform25configureExec |
| 4NK5cudaq13kraus_channel5emptyEv) | utionContextER16ExecutionContext) |
| -   [cudaq::kraus_c               | -   [cuda                         |
| hannel::generateUnitaryParameters | q::quantum_platform::endExecution |
|     (C++                          |     (C++                          |
|                                   |     function)](api/langu          |
|    function)](api/languages/cpp_a | ages/cpp_api.html#_CPPv4N5cudaq16 |
| pi.html#_CPPv4N5cudaq13kraus_chan | quantum_platform12endExecutionEv) |
| nel25generateUnitaryParametersEv) | -   [cudaq::q                     |
| -                                 | uantum_platform::enqueueAsyncTask |
|    [cudaq::kraus_channel::get_ops |     (C++                          |
|     (C++                          |     function)](api/languages/     |
|     function)](a                  | cpp_api.html#_CPPv4N5cudaq16quant |
| pi/languages/cpp_api.html#_CPPv4N | um_platform16enqueueAsyncTaskEKNS |
| K5cudaq13kraus_channel7get_opsEv) | t6size_tER19KernelExecutionTask), |
| -   [cud                          |     [\[1\]](api/languag           |
| aq::kraus_channel::identity_flags | es/cpp_api.html#_CPPv4N5cudaq16qu |
|     (C++                          | antum_platform16enqueueAsyncTaskE |
|     member)](api/lan              | KNSt6size_tERNSt8functionIFvvEEE) |
| guages/cpp_api.html#_CPPv4N5cudaq | -   [cudaq::quantum_p             |
| 13kraus_channel14identity_flagsE) | latform::finalizeExecutionContext |
| -   [cud                          |     (C++                          |
| aq::kraus_channel::is_identity_op |     function)](api/languages/c    |
|     (C++                          | pp_api.html#_CPPv4NK5cudaq16quant |
|                                   | um_platform24finalizeExecutionCon |
|    function)](api/languages/cpp_a | textERN5cudaq16ExecutionContextE) |
| pi.html#_CPPv4NK5cudaq13kraus_cha | -   [cudaq::qua                   |
| nnel14is_identity_opENSt6size_tE) | ntum_platform::get_codegen_config |
| -   [cudaq::                      |     (C++                          |
| kraus_channel::is_unitary_mixture |     function)](api/languages/c    |
|     (C++                          | pp_api.html#_CPPv4N5cudaq16quantu |
|     function)](api/languages      | m_platform18get_codegen_configEv) |
| /cpp_api.html#_CPPv4NK5cudaq13kra | -   [c                            |
| us_channel18is_unitary_mixtureEv) | udaq::quantum_platform::get_noise |
| -   [cu                           |     (C++                          |
| daq::kraus_channel::kraus_channel |     function)](api/languages/c    |
|     (C++                          | pp_api.html#_CPPv4N5cudaq16quantu |
|     function)](api/lang           | m_platform9get_noiseENSt6size_tE) |
| uages/cpp_api.html#_CPPv4IDpEN5cu | -   [cudaq::qua                   |
| daq13kraus_channel13kraus_channel | ntum_platform::get_runtime_target |
| EDpRRNSt16initializer_listI1TEE), |     (C++                          |
|                                   |     function)](api/languages/cp   |
|  [\[1\]](api/languages/cpp_api.ht | p_api.html#_CPPv4NK5cudaq16quantu |
| ml#_CPPv4N5cudaq13kraus_channel13 | m_platform18get_runtime_targetEv) |
| kraus_channelERK13kraus_channel), | -   [cud                          |
|     [\[2\]                        | aq::quantum_platform::is_emulated |
| ](api/languages/cpp_api.html#_CPP |     (C++                          |
| v4N5cudaq13kraus_channel13kraus_c |                                   |
| hannelERKNSt6vectorI8kraus_opEE), |    function)](api/languages/cpp_a |
|     [\[3\]                        | pi.html#_CPPv4NK5cudaq16quantum_p |
| ](api/languages/cpp_api.html#_CPP | latform11is_emulatedENSt6size_tE) |
| v4N5cudaq13kraus_channel13kraus_c | -   [cudaq::                      |
| hannelERRNSt6vectorI8kraus_opEE), | quantum_platform::is_library_mode |
|     [\[4\]](api/lan               |     (C++                          |
| guages/cpp_api.html#_CPPv4N5cudaq |     function)](api/languages      |
| 13kraus_channel13kraus_channelEv) | /cpp_api.html#_CPPv4NK5cudaq16qua |
| -                                 | ntum_platform15is_library_modeEv) |
| [cudaq::kraus_channel::noise_type | -   [c                            |
|     (C++                          | udaq::quantum_platform::is_remote |
|     member)](api                  |     (C++                          |
| /languages/cpp_api.html#_CPPv4N5c |     function)](api/languages/cp   |
| udaq13kraus_channel10noise_typeE) | p_api.html#_CPPv4NK5cudaq16quantu |
| -                                 | m_platform9is_remoteENSt6size_tE) |
|   [cudaq::kraus_channel::op_names | -   [cuda                         |
|     (C++                          | q::quantum_platform::is_simulator |
|     member)](                     |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |                                   |
| N5cudaq13kraus_channel8op_namesE) |   function)](api/languages/cpp_ap |
| -                                 | i.html#_CPPv4NK5cudaq16quantum_pl |
|  [cudaq::kraus_channel::operator= | atform12is_simulatorENSt6size_tE) |
|     (C++                          | -   [cudaq:                       |
|     function)](api/langua         | :quantum_platform::list_platforms |
| ges/cpp_api.html#_CPPv4N5cudaq13k |     (C++                          |
| raus_channelaSERK13kraus_channel) |     function)](api/languag        |
| -   [c                            | es/cpp_api.html#_CPPv4N5cudaq16qu |
| udaq::kraus_channel::operator\[\] | antum_platform14list_platformsEv) |
|     (C++                          | -                                 |
|     function)](api/l              |    [cudaq::quantum_platform::name |
| anguages/cpp_api.html#_CPPv4N5cud |     (C++                          |
| aq13kraus_channelixEKNSt6size_tE) |     function)](a                  |
| -                                 | pi/languages/cpp_api.html#_CPPv4N |
| [cudaq::kraus_channel::parameters | K5cudaq16quantum_platform4nameEv) |
|     (C++                          | -   [                             |
|     member)](api                  | cudaq::quantum_platform::num_qpus |
| /languages/cpp_api.html#_CPPv4N5c |     (C++                          |
| udaq13kraus_channel10parametersE) |     function)](api/l              |
| -   [cudaq::krau                  | anguages/cpp_api.html#_CPPv4NK5cu |
| s_channel::populateDefaultOpNames | daq16quantum_platform8num_qpusEv) |
|     (C++                          | -   [cudaq::                      |
|     function)](api/languages/cp   | quantum_platform::onRandomSeedSet |
| p_api.html#_CPPv4N5cudaq13kraus_c |     (C++                          |
| hannel22populateDefaultOpNamesEv) |                                   |
| -   [cu                           | function)](api/languages/cpp_api. |
| daq::kraus_channel::probabilities | html#_CPPv4N5cudaq16quantum_platf |
|     (C++                          | orm15onRandomSeedSetENSt6size_tE) |
|     member)](api/la               | -   [cudaq::q                     |
| nguages/cpp_api.html#_CPPv4N5cuda | uantum_platform::prepareExecution |
| q13kraus_channel13probabilitiesE) |     (C++                          |
| -                                 |     fu                            |
|  [cudaq::kraus_channel::push_back | nction)](api/languages/cpp_api.ht |
|     (C++                          | ml#_CPPv4NK5cudaq16quantum_platfo |
|     function)](api                | rm16prepareExecutionENSt6size_tE) |
| /languages/cpp_api.html#_CPPv4N5c | -   [cud                          |
| udaq13kraus_channel9push_backE8kr | aq::quantum_platform::reset_noise |
| aus_opNSt8optionalINSt6stringEEE) |     (C++                          |
| -   [cudaq::kraus_channel::size   |     function)](api/languages/cpp_ |
|     (C++                          | api.html#_CPPv4N5cudaq16quantum_p |
|     function)                     | latform11reset_noiseENSt6size_tE) |
| ](api/languages/cpp_api.html#_CPP | -   [c                            |
| v4NK5cudaq13kraus_channel4sizeEv) | udaq::quantum_platform::set_noise |
| -   [                             |     (C++                          |
| cudaq::kraus_channel::unitary_ops |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     member)](api/                 | Pv4N5cudaq16quantum_platform9set_ |
| languages/cpp_api.html#_CPPv4N5cu | noiseEPK11noise_modelNSt6size_tE) |
| daq13kraus_channel11unitary_opsE) | -   [cudaq::quant                 |
| -   [cudaq::kraus_op (C++         | um_platform::supports_batched_run |
|     struct)](api/languages/cpp_   |     (C++                          |
| api.html#_CPPv4N5cudaq8kraus_opE) |     functi                        |
| -   [cudaq::kraus_op::adjoint     | on)](api/languages/cpp_api.html#_ |
|     (C++                          | CPPv4NK5cudaq16quantum_platform20 |
|     functi                        | supports_batched_runENSt6size_tE) |
| on)](api/languages/cpp_api.html#_ | -   [cudaq::quantum_platfor       |
| CPPv4NK5cudaq8kraus_op7adjointEv) | m::supports_explicit_measurements |
| -   [cudaq::kraus_op::data (C++   |     (C++                          |
|                                   |     function)](api/l              |
|  member)](api/languages/cpp_api.h | anguages/cpp_api.html#_CPPv4NK5cu |
| tml#_CPPv4N5cudaq8kraus_op4dataE) | daq16quantum_platform30supports_e |
| -   [cudaq::kraus_op::kraus_op    | xplicit_measurementsENSt6size_tE) |
|     (C++                          | -   [cuda                         |
|     functio                       | q::quantum_platform::supports_jit |
| n)](api/languages/cpp_api.html#_C |     (C++                          |
| PPv4I0EN5cudaq8kraus_op8kraus_opE |                                   |
| RKNSt6vectorINSt7complexI1TEEEE), |   function)](api/languages/cpp_ap |
|     [                             | i.html#_CPPv4NK5cudaq16quantum_pl |
| \[1\]](api/languages/cpp_api.html | atform12supports_jitENSt6size_tE) |
| #_CPPv4I0EN5cudaq8kraus_op8kraus_ | -   [cudaq::quantum_pla           |
| opERRNSt16initializer_listI1TEE), | tform::supports_task_distribution |
|     [\[2\]](api/languages/cpp_a   |     (C++                          |
| pi.html#_CPPv4N5cudaq8kraus_op8kr |     fu                            |
| aus_opENSt6vectorI10value_typeEE) | nction)](api/languages/cpp_api.ht |
| -   [cudaq::kraus_op::nCols (C++  | ml#_CPPv4NK5cudaq16quantum_platfo |
|                                   | rm26supports_task_distributionEv) |
| member)](api/languages/cpp_api.ht | -   [cudaq::quantum               |
| ml#_CPPv4N5cudaq8kraus_op5nColsE) | _platform::with_execution_context |
| -   [cudaq::kraus_op::nRows (C++  |     (C++                          |
|                                   |     function)                     |
| member)](api/languages/cpp_api.ht | ](api/languages/cpp_api.html#_CPP |
| ml#_CPPv4N5cudaq8kraus_op5nRowsE) | v4I0DpEN5cudaq16quantum_platform2 |
| -   [cudaq::kraus_op::value_type  | 2with_execution_contextEDaR16Exec |
|     (C++                          | utionContextRR8CallableDpRR4Args) |
|     type                          | -   [cudaq::QuantumTask (C++      |
| )](api/languages/cpp_api.html#_CP |     type)](api/languages/cpp_api. |
| Pv4N5cudaq8kraus_op10value_typeE) | html#_CPPv4N5cudaq11QuantumTaskE) |
| -   [cudaq::KrausSelection (C++   | -   [cudaq::qubit (C++            |
|     s                             |     type)](api/languages/c        |
| truct)](api/languages/cpp_api.htm | pp_api.html#_CPPv4N5cudaq5qubitE) |
| l#_CPPv4N5cudaq14KrausSelectionE) | -   [cudaq::qudit (C++            |
| -   [cudaq:                       |     clas                          |
| :KrausSelection::circuit_location | s)](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4I_NSt6size_tEEN5cudaq5quditE) |
|     member)](api/langua           | -   [cudaq::qudit::qudit (C++     |
| ges/cpp_api.html#_CPPv4N5cudaq14K |                                   |
| rausSelection16circuit_locationE) | function)](api/languages/cpp_api. |
| -                                 | html#_CPPv4N5cudaq5qudit5quditEv) |
|  [cudaq::KrausSelection::is_error | -   [cudaq::QuEraRemoteRESTQPU    |
|     (C++                          |     (C++                          |
|     member)](a                    |     clas                          |
| pi/languages/cpp_api.html#_CPPv4N | s)](api/languages/cpp_api.html#_C |
| 5cudaq14KrausSelection8is_errorE) | PPv4N5cudaq18QuEraRemoteRESTQPUE) |
| -   [cudaq::Kra                   | -   [cudaq::qvector (C++          |
| usSelection::kraus_operator_index |     class)                        |
|     (C++                          | ](api/languages/cpp_api.html#_CPP |
|     member)](api/languages/       | v4I_NSt6size_tEEN5cudaq7qvectorE) |
| cpp_api.html#_CPPv4N5cudaq14Kraus | -   [cudaq::qvector::back (C++    |
| Selection20kraus_operator_indexE) |     function)](a                  |
| -   [cuda                         | pi/languages/cpp_api.html#_CPPv4N |
| q::KrausSelection::KrausSelection | 5cudaq7qvector4backENSt6size_tE), |
|     (C++                          |                                   |
|     function)](a                  |   [\[1\]](api/languages/cpp_api.h |
| pi/languages/cpp_api.html#_CPPv4N | tml#_CPPv4N5cudaq7qvector4backEv) |
| 5cudaq14KrausSelection14KrausSele | -   [cudaq::qvector::begin (C++   |
| ctionENSt6size_tENSt6vectorINSt6s |     fu                            |
| ize_tEEENSt6stringENSt6size_tEb), | nction)](api/languages/cpp_api.ht |
|     [\[1\]](api/langu             | ml#_CPPv4N5cudaq7qvector5beginEv) |
| ages/cpp_api.html#_CPPv4N5cudaq14 | -   [cudaq::qvector::clear (C++   |
| KrausSelection14KrausSelectionEv) |     fu                            |
| -                                 | nction)](api/languages/cpp_api.ht |
|   [cudaq::KrausSelection::op_name | ml#_CPPv4N5cudaq7qvector5clearEv) |
|     (C++                          | -   [cudaq::qvector::end (C++     |
|     member)](                     |                                   |
| api/languages/cpp_api.html#_CPPv4 | function)](api/languages/cpp_api. |
| N5cudaq14KrausSelection7op_nameE) | html#_CPPv4N5cudaq7qvector3endEv) |
| -   [                             | -   [cudaq::qvector::front (C++   |
| cudaq::KrausSelection::operator== |     function)](ap                 |
|     (C++                          | i/languages/cpp_api.html#_CPPv4N5 |
|     function)](api/languages      | cudaq7qvector5frontENSt6size_tE), |
| /cpp_api.html#_CPPv4NK5cudaq14Kra |                                   |
| usSelectioneqERK14KrausSelection) |  [\[1\]](api/languages/cpp_api.ht |
| -                                 | ml#_CPPv4N5cudaq7qvector5frontEv) |
|    [cudaq::KrausSelection::qubits | -   [cudaq::qvector::operator=    |
|     (C++                          |     (C++                          |
|     member)]                      |     functio                       |
| (api/languages/cpp_api.html#_CPPv | n)](api/languages/cpp_api.html#_C |
| 4N5cudaq14KrausSelection6qubitsE) | PPv4N5cudaq7qvectoraSERK7qvector) |
| -   [cudaq::KrausTrajectory (C++  | -   [cudaq::qvector::operator\[\] |
|     st                            |     (C++                          |
| ruct)](api/languages/cpp_api.html |     function)                     |
| #_CPPv4N5cudaq15KrausTrajectoryE) | ](api/languages/cpp_api.html#_CPP |
| -                                 | v4N5cudaq7qvectorixEKNSt6size_tE) |
|  [cudaq::KrausTrajectory::builder | -   [cudaq::qvector::qvector (C++ |
|     (C++                          |     function)](api/               |
|     function)](ap                 | languages/cpp_api.html#_CPPv4N5cu |
| i/languages/cpp_api.html#_CPPv4N5 | daq7qvector7qvectorENSt6size_tE), |
| cudaq15KrausTrajectory7builderEv) |     [\[1\]](a                     |
| -   [cu                           | pi/languages/cpp_api.html#_CPPv4N |
| daq::KrausTrajectory::countErrors | 5cudaq7qvector7qvectorERK5state), |
|     (C++                          |     [\[2\]](api                   |
|     function)](api/lang           | /languages/cpp_api.html#_CPPv4N5c |
| uages/cpp_api.html#_CPPv4NK5cudaq | udaq7qvector7qvectorERK7qvector), |
| 15KrausTrajectory11countErrorsEv) |     [\[3\]](ap                    |
| -   [                             | i/languages/cpp_api.html#_CPPv4N5 |
| cudaq::KrausTrajectory::isOrdered | cudaq7qvector7qvectorERR7qvector) |
|     (C++                          | -   [cudaq::qvector::size (C++    |
|     function)](api/l              |     fu                            |
| anguages/cpp_api.html#_CPPv4NK5cu | nction)](api/languages/cpp_api.ht |
| daq15KrausTrajectory9isOrderedEv) | ml#_CPPv4NK5cudaq7qvector4sizeEv) |
| -   [cudaq::                      | -   [cudaq::qvector::slice (C++   |
| KrausTrajectory::kraus_selections |     function)](api/language       |
|     (C++                          | s/cpp_api.html#_CPPv4N5cudaq7qvec |
|     member)](api/languag          | tor5sliceENSt6size_tENSt6size_tE) |
| es/cpp_api.html#_CPPv4N5cudaq15Kr | -   [cudaq::qvector::value_type   |
| ausTrajectory16kraus_selectionsE) |     (C++                          |
| -   [cudaq:                       |     typ                           |
| :KrausTrajectory::KrausTrajectory | e)](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq7qvector10value_typeE) |
|     function                      | -   [cudaq::qview (C++            |
| )](api/languages/cpp_api.html#_CP |     clas                          |
| Pv4N5cudaq15KrausTrajectory15Krau | s)](api/languages/cpp_api.html#_C |
| sTrajectoryENSt6size_tENSt6vector | PPv4I_NSt6size_tEEN5cudaq5qviewE) |
| I14KrausSelectionEEdNSt6size_tE), | -   [cudaq::qview::back (C++      |
|     [\[1\]](api/languag           |     function)                     |
| es/cpp_api.html#_CPPv4N5cudaq15Kr | ](api/languages/cpp_api.html#_CPP |
| ausTrajectory15KrausTrajectoryEv) | v4N5cudaq5qview4backENSt6size_tE) |
| -   [cudaq::Kr                    | -   [cudaq::qview::begin (C++     |
| ausTrajectory::measurement_counts |                                   |
|     (C++                          | function)](api/languages/cpp_api. |
|     member)](api/languages        | html#_CPPv4N5cudaq5qview5beginEv) |
| /cpp_api.html#_CPPv4N5cudaq15Krau | -   [cudaq::qview::end (C++       |
| sTrajectory18measurement_countsE) |                                   |
| -   [cudaq::KrausTraj             |   function)](api/languages/cpp_ap |
| ectory::measurement_probabilities | i.html#_CPPv4N5cudaq5qview3endEv) |
|     (C++                          | -   [cudaq::qview::front (C++     |
|     member)](api/languages/cpp_ap |     function)](                   |
| i.html#_CPPv4N5cudaq15KrausTrajec | api/languages/cpp_api.html#_CPPv4 |
| tory25measurement_probabilitiesE) | N5cudaq5qview5frontENSt6size_tE), |
| -   [cud                          |                                   |
| aq::KrausTrajectory::multiplicity |    [\[1\]](api/languages/cpp_api. |
|     (C++                          | html#_CPPv4N5cudaq5qview5frontEv) |
|     member)](api/lan              | -   [cudaq::qview::operator\[\]   |
| guages/cpp_api.html#_CPPv4N5cudaq |     (C++                          |
| 15KrausTrajectory12multiplicityE) |     functio                       |
| -   [                             | n)](api/languages/cpp_api.html#_C |
| cudaq::KrausTrajectory::num_shots | PPv4N5cudaq5qviewixEKNSt6size_tE) |
|     (C++                          | -   [cudaq::qview::qview (C++     |
|     member)](api                  |     functio                       |
| /languages/cpp_api.html#_CPPv4N5c | n)](api/languages/cpp_api.html#_C |
| udaq15KrausTrajectory9num_shotsE) | PPv4I0EN5cudaq5qview5qviewERR1R), |
| -   [c                            |     [\[1                          |
| udaq::KrausTrajectory::operator== | \]](api/languages/cpp_api.html#_C |
|     (C++                          | PPv4N5cudaq5qview5qviewERK5qview) |
|     function)](api/languages/c    | -   [cudaq::qview::size (C++      |
| pp_api.html#_CPPv4NK5cudaq15Kraus |                                   |
| TrajectoryeqERK15KrausTrajectory) | function)](api/languages/cpp_api. |
| -   [cu                           | html#_CPPv4NK5cudaq5qview4sizeEv) |
| daq::KrausTrajectory::probability | -   [cudaq::qview::slice (C++     |
|     (C++                          |     function)](api/langua         |
|     member)](api/la               | ges/cpp_api.html#_CPPv4N5cudaq5qv |
| nguages/cpp_api.html#_CPPv4N5cuda | iew5sliceENSt6size_tENSt6size_tE) |
| q15KrausTrajectory11probabilityE) | -   [cudaq::qview::value_type     |
| -   [cuda                         |     (C++                          |
| q::KrausTrajectory::trajectory_id |     t                             |
|     (C++                          | ype)](api/languages/cpp_api.html# |
|     member)](api/lang             | _CPPv4N5cudaq5qview10value_typeE) |
| uages/cpp_api.html#_CPPv4N5cudaq1 | -   [cudaq::range (C++            |
| 5KrausTrajectory13trajectory_idE) |     fun                           |
| -                                 | ction)](api/languages/cpp_api.htm |
|   [cudaq::KrausTrajectory::weight | l#_CPPv4I0EN5cudaq5rangeENSt6vect |
|     (C++                          | orI11ElementTypeEE11ElementType), |
|     member)](                     |     [\[1\]](api/languages/cpp_    |
| api/languages/cpp_api.html#_CPPv4 | api.html#_CPPv4I0EN5cudaq5rangeEN |
| N5cudaq15KrausTrajectory6weightE) | St6vectorI11ElementTypeEE11Elemen |
| -                                 | tType11ElementType11ElementType), |
|    [cudaq::KrausTrajectoryBuilder |     [                             |
|     (C++                          | \[2\]](api/languages/cpp_api.html |
|     class)](                      | #_CPPv4N5cudaq5rangeENSt6size_tE) |
| api/languages/cpp_api.html#_CPPv4 | -   [cudaq::real (C++             |
| N5cudaq22KrausTrajectoryBuilderE) |     type)](api/languages/         |
| -   [cud                          | cpp_api.html#_CPPv4N5cudaq4realE) |
| aq::KrausTrajectoryBuilder::build | -   [cudaq::registry (C++         |
|     (C++                          |     type)](api/languages/cpp_     |
|     function)](api/lang           | api.html#_CPPv4N5cudaq8registryE) |
| uages/cpp_api.html#_CPPv4NK5cudaq | -                                 |
| 22KrausTrajectoryBuilder5buildEv) |  [cudaq::registry::RegisteredType |
| -   [cud                          |     (C++                          |
| aq::KrausTrajectoryBuilder::setId |     class)](api/                  |
|     (C++                          | languages/cpp_api.html#_CPPv4I0EN |
|     function)](api/languages/cpp  | 5cudaq8registry14RegisteredTypeE) |
| _api.html#_CPPv4N5cudaq22KrausTra | -   [cudaq::RemoteRESTQPU (C++    |
| jectoryBuilder5setIdENSt6size_tE) |                                   |
| -   [cudaq::Kraus                 |  class)](api/languages/cpp_api.ht |
| TrajectoryBuilder::setProbability | ml#_CPPv4N5cudaq13RemoteRESTQPUE) |
|     (C++                          | -   [cudaq::Resources (C++        |
|     function)](api/languages/cpp  |     class)](api/languages/cpp_a   |
| _api.html#_CPPv4N5cudaq22KrausTra | pi.html#_CPPv4N5cudaq9ResourcesE) |
| jectoryBuilder14setProbabilityEd) | -   [cudaq::run (C++              |
| -   [cudaq::Krau                  |     function)]                    |
| sTrajectoryBuilder::setSelections | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4I0DpEN5cudaq3runENSt6vectorINSt1 |
|     function)](api/languag        | 5invoke_result_tINSt7decay_tI13Qu |
| es/cpp_api.html#_CPPv4N5cudaq22Kr | antumKernelEEDpNSt7decay_tI4ARGSE |
| ausTrajectoryBuilder13setSelectio | EEEEENSt6size_tERN5cudaq11noise_m |
| nsENSt6vectorI14KrausSelectionEE) | odelERR13QuantumKernelDpRR4ARGS), |
| -   [cudaq::logical_observable    |     [\[1\]](api/langu             |
|     (C++                          | ages/cpp_api.html#_CPPv4I0DpEN5cu |
|     function)](api/languages/c    | daq3runENSt6vectorINSt15invoke_re |
| pp_api.html#_CPPv4IDpEN5cudaq18lo | sult_tINSt7decay_tI13QuantumKerne |
| gical_observableEvDpRR8MeasArgs), | lEEDpNSt7decay_tI4ARGSEEEEEENSt6s |
|     [\[1\]](api/l                 | ize_tERR13QuantumKernelDpRR4ARGS) |
| anguages/cpp_api.html#_CPPv4N5cud | -   [cudaq::run_async (C++        |
| aq18logical_observableERKNSt6vect |     functio                       |
| orI14measure_resultEENSt6size_tE) | n)](api/languages/cpp_api.html#_C |
| -   [cudaq::M2DSparseMatrix (C++  | PPv4I0DpEN5cudaq9run_asyncENSt6fu |
|     st                            | tureINSt6vectorINSt15invoke_resul |
| ruct)](api/languages/cpp_api.html | t_tINSt7decay_tI13QuantumKernelEE |
| #_CPPv4N5cudaq15M2DSparseMatrixE) | DpNSt7decay_tI4ARGSEEEEEEEENSt6si |
| -   [cudaq::M2OSparseMatrix (C++  | ze_tENSt6size_tERN5cudaq11noise_m |
|     st                            | odelERR13QuantumKernelDpRR4ARGS), |
| ruct)](api/languages/cpp_api.html |     [\[1\]](api/la                |
| #_CPPv4N5cudaq15M2OSparseMatrixE) | nguages/cpp_api.html#_CPPv4I0DpEN |
| -   [cudaq::matrix_callback (C++  | 5cudaq9run_asyncENSt6futureINSt6v |
|     c                             | ectorINSt15invoke_result_tINSt7de |
| lass)](api/languages/cpp_api.html | cay_tI13QuantumKernelEEDpNSt7deca |
| #_CPPv4N5cudaq15matrix_callbackE) | y_tI4ARGSEEEEEEEENSt6size_tENSt6s |
| -   [cudaq::matrix_handler (C++   | ize_tERR13QuantumKernelDpRR4ARGS) |
|                                   | -   [cudaq::RuntimeTarget (C++    |
| class)](api/languages/cpp_api.htm |                                   |
| l#_CPPv4N5cudaq14matrix_handlerE) | struct)](api/languages/cpp_api.ht |
| -   [cudaq::mat                   | ml#_CPPv4N5cudaq13RuntimeTargetE) |
| rix_handler::commutation_behavior | -   [cudaq::sample (C++           |
|     (C++                          |     function)](api/languages/c    |
|     struct)](api/languages/       | pp_api.html#_CPPv4I0DpEN5cudaq6sa |
| cpp_api.html#_CPPv4N5cudaq14matri | mpleE13sample_resultRK14sample_op |
| x_handler20commutation_behaviorE) | tionsRR13QuantumKernelDpRR4Args), |
| -                                 |     [\[1\                         |
|    [cudaq::matrix_handler::define | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4I0DpEN5cudaq6sampleE13sample_r |
|     function)](a                  | esultRR13QuantumKernelDpRR4Args), |
| pi/languages/cpp_api.html#_CPPv4N |     [\                            |
| 5cudaq14matrix_handler6defineENSt | [2\]](api/languages/cpp_api.html# |
| 6stringENSt6vectorINSt7int64_tEEE | _CPPv4I0DpEN5cudaq6sampleEDaNSt6s |
| RR15matrix_callbackRKNSt13unorder | ize_tERR13QuantumKernelDpRR4Args) |
| ed_mapINSt6stringENSt6stringEEE), | -   [cudaq::sample_options (C++   |
|                                   |     s                             |
| [\[1\]](api/languages/cpp_api.htm | truct)](api/languages/cpp_api.htm |
| l#_CPPv4N5cudaq14matrix_handler6d | l#_CPPv4N5cudaq14sample_optionsE) |
| efineENSt6stringENSt6vectorINSt7i | -   [cudaq::sample_result (C++    |
| nt64_tEEERR15matrix_callbackRR20d |                                   |
| iag_matrix_callbackRKNSt13unorder |  class)](api/languages/cpp_api.ht |
| ed_mapINSt6stringENSt6stringEEE), | ml#_CPPv4N5cudaq13sample_resultE) |
|     [\[2\]](                      | -   [cudaq::sample_result::append |
| api/languages/cpp_api.html#_CPPv4 |     (C++                          |
| N5cudaq14matrix_handler6defineENS |                                   |
| t6stringENSt6vectorINSt7int64_tEE |    function)](api/languages/cpp_a |
| ERR15matrix_callbackRRNSt13unorde | pi.html#_CPPv4N5cudaq13sample_res |
| red_mapINSt6stringENSt6stringEEE) | ult6appendERK15ExecutionResultb), |
| -                                 |     [\[1\]](api/languages/cpp_    |
|   [cudaq::matrix_handler::degrees | api.html#_CPPv4N5cudaq13sample_re |
|     (C++                          | sult6appendERR15ExecutionResultb) |
|     function)](ap                 | -   [cudaq::sample_result::begin  |
| i/languages/cpp_api.html#_CPPv4NK |     (C++                          |
| 5cudaq14matrix_handler7degreesEv) |     function)]                    |
| -                                 | (api/languages/cpp_api.html#_CPPv |
|  [cudaq::matrix_handler::displace | 4N5cudaq13sample_result5beginEv), |
|     (C++                          |     [\[1\]]                       |
|     function)](api/language       | (api/languages/cpp_api.html#_CPPv |
| s/cpp_api.html#_CPPv4N5cudaq14mat | 4NK5cudaq13sample_result5beginEv) |
| rix_handler8displaceENSt6size_tE) | -   [cudaq::sample_result::cbegin |
| -   [cudaq::matrix                |     (C++                          |
| _handler::get_expected_dimensions |     function)](                   |
|     (C++                          | api/languages/cpp_api.html#_CPPv4 |
|                                   | NK5cudaq13sample_result6cbeginEv) |
|    function)](api/languages/cpp_a | -   [cudaq::sample_result::cend   |
| pi.html#_CPPv4NK5cudaq14matrix_ha |     (C++                          |
| ndler23get_expected_dimensionsEv) |     function)                     |
| -   [cudaq::matrix_ha             | ](api/languages/cpp_api.html#_CPP |
| ndler::get_parameter_descriptions | v4NK5cudaq13sample_result4cendEv) |
|     (C++                          | -   [cudaq::sample_result::clear  |
|                                   |     (C++                          |
| function)](api/languages/cpp_api. |     function)                     |
| html#_CPPv4NK5cudaq14matrix_handl | ](api/languages/cpp_api.html#_CPP |
| er26get_parameter_descriptionsEv) | v4N5cudaq13sample_result5clearEv) |
| -   [c                            | -   [cudaq::sample_result::count  |
| udaq::matrix_handler::instantiate |     (C++                          |
|     (C++                          |     function)](                   |
|     function)](a                  | api/languages/cpp_api.html#_CPPv4 |
| pi/languages/cpp_api.html#_CPPv4N | NK5cudaq13sample_result5countENSt |
| 5cudaq14matrix_handler11instantia | 11string_viewEKNSt11string_viewE) |
| teENSt6stringERKNSt6vectorINSt6si | -   [                             |
| ze_tEEERK20commutation_behavior), | cudaq::sample_result::deserialize |
|     [\[1\]](                      |     (C++                          |
| api/languages/cpp_api.html#_CPPv4 |     functio                       |
| N5cudaq14matrix_handler11instanti | n)](api/languages/cpp_api.html#_C |
| ateENSt6stringERRNSt6vectorINSt6s | PPv4N5cudaq13sample_result11deser |
| ize_tEEERK20commutation_behavior) | ializeERNSt6vectorINSt6size_tEEE) |
| -   [cuda                         | -   [cudaq::sample_result::dump   |
| q::matrix_handler::matrix_handler |     (C++                          |
|     (C++                          |     function)](api/languag        |
|     function)](api/languag        | es/cpp_api.html#_CPPv4NK5cudaq13s |
| es/cpp_api.html#_CPPv4I0_NSt11ena | ample_result4dumpERNSt7ostreamE), |
| ble_if_tINSt12is_base_of_vI16oper |     [\[1\]                        |
| ator_handler1TEEbEEEN5cudaq14matr | ](api/languages/cpp_api.html#_CPP |
| ix_handler14matrix_handlerERK1T), | v4NK5cudaq13sample_result4dumpEv) |
|     [\[1\]](ap                    | -   [cudaq::sample_result::end    |
| i/languages/cpp_api.html#_CPPv4I0 |     (C++                          |
| _NSt11enable_if_tINSt12is_base_of |     function                      |
| _vI16operator_handler1TEEbEEEN5cu | )](api/languages/cpp_api.html#_CP |
| daq14matrix_handler14matrix_handl | Pv4N5cudaq13sample_result3endEv), |
| erERK1TRK20commutation_behavior), |     [\[1\                         |
|     [\[2\]](api/languages/cpp_ap  | ]](api/languages/cpp_api.html#_CP |
| i.html#_CPPv4N5cudaq14matrix_hand | Pv4NK5cudaq13sample_result3endEv) |
| ler14matrix_handlerENSt6size_tE), | -   [                             |
|     [\[3\]](api/                  | cudaq::sample_result::expectation |
| languages/cpp_api.html#_CPPv4N5cu |     (C++                          |
| daq14matrix_handler14matrix_handl |     f                             |
| erENSt6stringERKNSt6vectorINSt6si | unction)](api/languages/cpp_api.h |
| ze_tEEERK20commutation_behavior), | tml#_CPPv4NK5cudaq13sample_result |
|     [\[4\]](api/                  | 11expectationEKNSt11string_viewE) |
| languages/cpp_api.html#_CPPv4N5cu | -   [cuda                         |
| daq14matrix_handler14matrix_handl | q::sample_result::get_annotations |
| erENSt6stringERRNSt6vectorINSt6si |     (C++                          |
| ze_tEEERK20commutation_behavior), |     function)](api/langua         |
|     [\                            | ges/cpp_api.html#_CPPv4NK5cudaq13 |
| [5\]](api/languages/cpp_api.html# | sample_result15get_annotationsEv) |
| _CPPv4N5cudaq14matrix_handler14ma | -   [c                            |
| trix_handlerERK14matrix_handler), | udaq::sample_result::get_marginal |
|     [                             |     (C++                          |
| \[6\]](api/languages/cpp_api.html |     function)](api/languages/cpp_ |
| #_CPPv4N5cudaq14matrix_handler14m | api.html#_CPPv4NK5cudaq13sample_r |
| atrix_handlerERR14matrix_handler) | esult12get_marginalERKNSt6vectorI |
| -                                 | NSt6size_tEEEKNSt11string_viewE), |
|  [cudaq::matrix_handler::momentum |     [\[1\]](api/languages/cpp_    |
|     (C++                          | api.html#_CPPv4NK5cudaq13sample_r |
|     function)](api/language       | esult12get_marginalERRKNSt6vector |
| s/cpp_api.html#_CPPv4N5cudaq14mat | INSt6size_tEEEKNSt11string_viewE) |
| rix_handler8momentumENSt6size_tE) | -   [cuda                         |
| -                                 | q::sample_result::get_total_shots |
|    [cudaq::matrix_handler::number |     (C++                          |
|     (C++                          |     function)](api/langua         |
|     function)](api/langua         | ges/cpp_api.html#_CPPv4NK5cudaq13 |
| ges/cpp_api.html#_CPPv4N5cudaq14m | sample_result15get_total_shotsEv) |
| atrix_handler6numberENSt6size_tE) | -   [cuda                         |
| -                                 | q::sample_result::has_even_parity |
| [cudaq::matrix_handler::operator= |     (C++                          |
|     (C++                          |     fun                           |
|     fun                           | ction)](api/languages/cpp_api.htm |
| ction)](api/languages/cpp_api.htm | l#_CPPv4N5cudaq13sample_result15h |
| l#_CPPv4I0_NSt11enable_if_tIXaant | as_even_parityENSt11string_viewE) |
| NSt7is_sameI1T14matrix_handlerE5v | -   [cuda                         |
| alueENSt12is_base_of_vI16operator | q::sample_result::has_expectation |
| _handler1TEEEbEEEN5cudaq14matrix_ |     (C++                          |
| handleraSER14matrix_handlerRK1T), |     funct                         |
|     [\[1\]](api/languages         | ion)](api/languages/cpp_api.html# |
| /cpp_api.html#_CPPv4N5cudaq14matr | _CPPv4NK5cudaq13sample_result15ha |
| ix_handleraSERK14matrix_handler), | s_expectationEKNSt11string_viewE) |
|     [\[2\]](api/language          | -   [cu                           |
| s/cpp_api.html#_CPPv4N5cudaq14mat | daq::sample_result::most_probable |
| rix_handleraSERR14matrix_handler) |     (C++                          |
| -   [                             |     fun                           |
| cudaq::matrix_handler::operator== | ction)](api/languages/cpp_api.htm |
|     (C++                          | l#_CPPv4NK5cudaq13sample_result13 |
|     function)](api/languages      | most_probableEKNSt11string_viewE) |
| /cpp_api.html#_CPPv4NK5cudaq14mat | -                                 |
| rix_handlereqERK14matrix_handler) | [cudaq::sample_result::operator+= |
| -                                 |     (C++                          |
|    [cudaq::matrix_handler::parity |     function)](api/langua         |
|     (C++                          | ges/cpp_api.html#_CPPv4N5cudaq13s |
|     function)](api/langua         | ample_resultpLERK13sample_result) |
| ges/cpp_api.html#_CPPv4N5cudaq14m | -                                 |
| atrix_handler6parityENSt6size_tE) |  [cudaq::sample_result::operator= |
| -                                 |     (C++                          |
|  [cudaq::matrix_handler::position |     function)](api/langua         |
|     (C++                          | ges/cpp_api.html#_CPPv4N5cudaq13s |
|     function)](api/language       | ample_resultaSERR13sample_result) |
| s/cpp_api.html#_CPPv4N5cudaq14mat | -                                 |
| rix_handler8positionENSt6size_tE) | [cudaq::sample_result::operator== |
| -   [cudaq::                      |     (C++                          |
| matrix_handler::remove_definition |     function)](api/languag        |
|     (C++                          | es/cpp_api.html#_CPPv4NK5cudaq13s |
|     fu                            | ample_resulteqERK13sample_result) |
| nction)](api/languages/cpp_api.ht | -   [                             |
| ml#_CPPv4N5cudaq14matrix_handler1 | cudaq::sample_result::probability |
| 7remove_definitionERKNSt6stringE) |     (C++                          |
| -                                 |     function)](api/lan            |
|   [cudaq::matrix_handler::squeeze | guages/cpp_api.html#_CPPv4NK5cuda |
|     (C++                          | q13sample_result11probabilityENSt |
|     function)](api/languag        | 11string_viewEKNSt11string_viewE) |
| es/cpp_api.html#_CPPv4N5cudaq14ma | -   [cud                          |
| trix_handler7squeezeENSt6size_tE) | aq::sample_result::register_names |
| -   [cudaq::m                     |     (C++                          |
| atrix_handler::to_diagonal_matrix |     function)](api/langu          |
|     (C++                          | ages/cpp_api.html#_CPPv4NK5cudaq1 |
|     function)](api/lang           | 3sample_result14register_namesEv) |
| uages/cpp_api.html#_CPPv4NK5cudaq | -                                 |
| 14matrix_handler18to_diagonal_mat |    [cudaq::sample_result::reorder |
| rixERNSt13unordered_mapINSt6size_ |     (C++                          |
| tENSt7int64_tEEERKNSt13unordered_ |     function)](api/langua         |
| mapINSt6stringENSt7complexIdEEEE) | ges/cpp_api.html#_CPPv4N5cudaq13s |
| -                                 | ample_result7reorderERKNSt6vector |
| [cudaq::matrix_handler::to_matrix | INSt6size_tEEEKNSt11string_viewE) |
|     (C++                          | -   [cu                           |
|     function)                     | daq::sample_result::sample_result |
| ](api/languages/cpp_api.html#_CPP |     (C++                          |
| v4NK5cudaq14matrix_handler9to_mat |     function)](api/               |
| rixERNSt13unordered_mapINSt6size_ | languages/cpp_api.html#_CPPv4N5cu |
| tENSt7int64_tEEERKNSt13unordered_ | daq13sample_result13sample_result |
| mapINSt6stringENSt7complexIdEEEE) | E16CountsDictionary10cudaq_json), |
| -                                 |     [                             |
| [cudaq::matrix_handler::to_string | \[1\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq13sample_result13sa |
|     function)](api/               | mple_resultERK15ExecutionResult), |
| languages/cpp_api.html#_CPPv4NK5c |     [\[2\]](api/la                |
| udaq14matrix_handler9to_stringEb) | nguages/cpp_api.html#_CPPv4N5cuda |
| -                                 | q13sample_result13sample_resultER |
| [cudaq::matrix_handler::unique_id | KNSt6vectorI15ExecutionResultEE), |
|     (C++                          |                                   |
|     function)](api/               |  [\[3\]](api/languages/cpp_api.ht |
| languages/cpp_api.html#_CPPv4NK5c | ml#_CPPv4N5cudaq13sample_result13 |
| udaq14matrix_handler9unique_idEv) | sample_resultERR13sample_result), |
| -   [cudaq:                       |     [                             |
| :matrix_handler::\~matrix_handler | \[4\]](api/languages/cpp_api.html |
|     (C++                          | #_CPPv4N5cudaq13sample_result13sa |
|     functi                        | mple_resultERR15ExecutionResult), |
| on)](api/languages/cpp_api.html#_ |     [\[5\]](api/lan               |
| CPPv4N5cudaq14matrix_handlerD0Ev) | guages/cpp_api.html#_CPPv4N5cudaq |
| -   [cudaq::matrix_op (C++        | 13sample_result13sample_resultEdR |
|     type)](api/languages/cpp_a    | KNSt6vectorI15ExecutionResultEE), |
| pi.html#_CPPv4N5cudaq9matrix_opE) |     [\[6\]](api/lan               |
| -   [cudaq::matrix_op_term (C++   | guages/cpp_api.html#_CPPv4N5cudaq |
|                                   | 13sample_result13sample_resultEv) |
|  type)](api/languages/cpp_api.htm | -                                 |
| l#_CPPv4N5cudaq14matrix_op_termE) |  [cudaq::sample_result::serialize |
| -                                 |     (C++                          |
|    [cudaq::mdiag_operator_handler |     function)](api                |
|     (C++                          | /languages/cpp_api.html#_CPPv4NK5 |
|     class)](                      | cudaq13sample_result9serializeEv) |
| api/languages/cpp_api.html#_CPPv4 | -   [cudaq::sample_result::size   |
| N5cudaq22mdiag_operator_handlerE) |     (C++                          |
| -   [cudaq::measure_handle (C++   |     function)](api/languages/c    |
|                                   | pp_api.html#_CPPv4NK5cudaq13sampl |
| class)](api/languages/cpp_api.htm | e_result4sizeEKNSt11string_viewE) |
| l#_CPPv4N5cudaq14measure_handleE) | -   [cudaq::sample_result::to_map |
| -   [cudaq::measure_result (C++   |     (C++                          |
|                                   |     function)](api/languages/cpp  |
|  type)](api/languages/cpp_api.htm | _api.html#_CPPv4NK5cudaq13sample_ |
| l#_CPPv4N5cudaq14measure_resultE) | result6to_mapEKNSt11string_viewE) |
| -   [cudaq::mpi (C++              | -   [cuda                         |
|     type)](api/languages          | q::sample_result::\~sample_result |
| /cpp_api.html#_CPPv4N5cudaq3mpiE) |     (C++                          |
| -   [cudaq::mpi::all_gather (C++  |     funct                         |
|     fu                            | ion)](api/languages/cpp_api.html# |
| nction)](api/languages/cpp_api.ht | _CPPv4N5cudaq13sample_resultD0Ev) |
| ml#_CPPv4N5cudaq3mpi10all_gatherE | -   [cudaq::scalar_callback (C++  |
| RNSt6vectorIdEERKNSt6vectorIdEE), |     c                             |
|                                   | lass)](api/languages/cpp_api.html |
|   [\[1\]](api/languages/cpp_api.h | #_CPPv4N5cudaq15scalar_callbackE) |
| tml#_CPPv4N5cudaq3mpi10all_gather | -   [c                            |
| ERNSt6vectorIiEERKNSt6vectorIiEE) | udaq::scalar_callback::operator() |
| -   [cudaq::mpi::all_reduce (C++  |     (C++                          |
|                                   |     function)](api/language       |
|  function)](api/languages/cpp_api | s/cpp_api.html#_CPPv4NK5cudaq15sc |
| .html#_CPPv4I00EN5cudaq3mpi10all_ | alar_callbackclERKNSt13unordered_ |
| reduceE1TRK1TRK14BinaryFunction), | mapINSt6stringENSt7complexIdEEEE) |
|     [\[1\]](api/langu             | -   [                             |
| ages/cpp_api.html#_CPPv4I00EN5cud | cudaq::scalar_callback::operator= |
| aq3mpi10all_reduceE1TRK1TRK4Func) |     (C++                          |
| -   [cudaq::mpi::broadcast (C++   |     function)](api/languages/c    |
|     function)](api/               | pp_api.html#_CPPv4N5cudaq15scalar |
| languages/cpp_api.html#_CPPv4N5cu | _callbackaSERK15scalar_callback), |
| daq3mpi9broadcastERNSt6stringEi), |     [\[1\]](api/languages/        |
|     [\[1\]](api/la                | cpp_api.html#_CPPv4N5cudaq15scala |
| nguages/cpp_api.html#_CPPv4N5cuda | r_callbackaSERR15scalar_callback) |
| q3mpi9broadcastERNSt6vectorIdEEi) | -   [cudaq:                       |
| -   [cudaq::mpi::finalize (C++    | :scalar_callback::scalar_callback |
|     f                             |     (C++                          |
| unction)](api/languages/cpp_api.h |     function)](api/languag        |
| tml#_CPPv4N5cudaq3mpi8finalizeEv) | es/cpp_api.html#_CPPv4I0_NSt11ena |
| -   [cudaq::mpi::initialize (C++  | ble_if_tINSt16is_invocable_r_vINS |
|     function                      | t7complexIdEE8CallableRKNSt13unor |
| )](api/languages/cpp_api.html#_CP | dered_mapINSt6stringENSt7complexI |
| Pv4N5cudaq3mpi10initializeEiPPc), | dEEEEEEbEEEN5cudaq15scalar_callba |
|     [                             | ck15scalar_callbackERR8Callable), |
| \[1\]](api/languages/cpp_api.html |     [\[1\                         |
| #_CPPv4N5cudaq3mpi10initializeEv) | ]](api/languages/cpp_api.html#_CP |
| -   [cudaq::mpi::is_initialized   | Pv4N5cudaq15scalar_callback15scal |
|     (C++                          | ar_callbackERK15scalar_callback), |
|     function                      |     [\[2                          |
| )](api/languages/cpp_api.html#_CP | \]](api/languages/cpp_api.html#_C |
| Pv4N5cudaq3mpi14is_initializedEv) | PPv4N5cudaq15scalar_callback15sca |
| -   [cudaq::mpi::num_ranks (C++   | lar_callbackERR15scalar_callback) |
|     fu                            | -   [cudaq::scalar_operator (C++  |
| nction)](api/languages/cpp_api.ht |     c                             |
| ml#_CPPv4N5cudaq3mpi9num_ranksEv) | lass)](api/languages/cpp_api.html |
| -   [cudaq::mpi::rank (C++        | #_CPPv4N5cudaq15scalar_operatorE) |
|                                   | -                                 |
|    function)](api/languages/cpp_a | [cudaq::scalar_operator::evaluate |
| pi.html#_CPPv4N5cudaq3mpi4rankEv) |     (C++                          |
| -   [cudaq::noise_model (C++      |                                   |
|                                   |    function)](api/languages/cpp_a |
|    class)](api/languages/cpp_api. | pi.html#_CPPv4NK5cudaq15scalar_op |
| html#_CPPv4N5cudaq11noise_modelE) | erator8evaluateERKNSt13unordered_ |
| -   [cudaq::n                     | mapINSt6stringENSt7complexIdEEEE) |
| oise_model::add_all_qubit_channel | -   [cudaq::scalar_ope            |
|     (C++                          | rator::get_parameter_descriptions |
|     function)](api                |     (C++                          |
| /languages/cpp_api.html#_CPPv4IDp |     f                             |
| EN5cudaq11noise_model21add_all_qu | unction)](api/languages/cpp_api.h |
| bit_channelEvRK13kraus_channeli), | tml#_CPPv4NK5cudaq15scalar_operat |
|     [\[1\]](api/langua            | or26get_parameter_descriptionsEv) |
| ges/cpp_api.html#_CPPv4N5cudaq11n | -   [cu                           |
| oise_model21add_all_qubit_channel | daq::scalar_operator::is_constant |
| ERKNSt6stringERK13kraus_channeli) |     (C++                          |
| -                                 |     function)](api/lang           |
|  [cudaq::noise_model::add_channel | uages/cpp_api.html#_CPPv4NK5cudaq |
|     (C++                          | 15scalar_operator11is_constantEv) |
|     funct                         | -   [c                            |
| ion)](api/languages/cpp_api.html# | udaq::scalar_operator::operator\* |
| _CPPv4IDpEN5cudaq11noise_model11a |     (C++                          |
| dd_channelEvRK15PredicateFuncTy), |     function                      |
|     [\[1\]](api/languages/cpp_    | )](api/languages/cpp_api.html#_CP |
| api.html#_CPPv4IDpEN5cudaq11noise | Pv4N5cudaq15scalar_operatormlENSt |
| _model11add_channelEvRKNSt6vector | 7complexIdEERK15scalar_operator), |
| INSt6size_tEEERK13kraus_channel), |     [\[1\                         |
|     [\[2\]](ap                    | ]](api/languages/cpp_api.html#_CP |
| i/languages/cpp_api.html#_CPPv4N5 | Pv4N5cudaq15scalar_operatormlENSt |
| cudaq11noise_model11add_channelER | 7complexIdEERR15scalar_operator), |
| KNSt6stringERK15PredicateFuncTy), |     [\[2\]](api/languages/cp      |
|                                   | p_api.html#_CPPv4N5cudaq15scalar_ |
| [\[3\]](api/languages/cpp_api.htm | operatormlEdRK15scalar_operator), |
| l#_CPPv4N5cudaq11noise_model11add |     [\[3\]](api/languages/cp      |
| _channelERKNSt6stringERKNSt6vecto | p_api.html#_CPPv4N5cudaq15scalar_ |
| rINSt6size_tEEERK13kraus_channel) | operatormlEdRR15scalar_operator), |
| -   [cudaq::noise_model::empty    |     [\[4\]](api/languages         |
|     (C++                          | /cpp_api.html#_CPPv4NKR5cudaq15sc |
|     function                      | alar_operatormlENSt7complexIdEE), |
| )](api/languages/cpp_api.html#_CP |     [\[5\]](api/languages/cpp     |
| Pv4NK5cudaq11noise_model5emptyEv) | _api.html#_CPPv4NKR5cudaq15scalar |
| -                                 | _operatormlERK15scalar_operator), |
| [cudaq::noise_model::get_channels |     [\[6\]]                       |
|     (C++                          | (api/languages/cpp_api.html#_CPPv |
|     function)](api/l              | 4NKR5cudaq15scalar_operatormlEd), |
| anguages/cpp_api.html#_CPPv4I0ENK |     [\[7\]](api/language          |
| 5cudaq11noise_model12get_channels | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| ENSt6vectorI13kraus_channelEERKNS | alar_operatormlENSt7complexIdEE), |
| t6vectorINSt6size_tEEERKNSt6vecto |     [\[8\]](api/languages/cp      |
| rINSt6size_tEEERKNSt6vectorIdEE), | p_api.html#_CPPv4NO5cudaq15scalar |
|     [\[1\]](api/languages/cpp_a   | _operatormlERK15scalar_operator), |
| pi.html#_CPPv4NK5cudaq11noise_mod |     [\[9\                         |
| el12get_channelsERKNSt6stringERKN | ]](api/languages/cpp_api.html#_CP |
| St6vectorINSt6size_tEEERKNSt6vect | Pv4NO5cudaq15scalar_operatormlEd) |
| orINSt6size_tEEERKNSt6vectorIdEE) | -   [cu                           |
| -                                 | daq::scalar_operator::operator\*= |
|  [cudaq::noise_model::noise_model |     (C++                          |
|     (C++                          |     function)](api/languag        |
|     function)](api                | es/cpp_api.html#_CPPv4N5cudaq15sc |
| /languages/cpp_api.html#_CPPv4N5c | alar_operatormLENSt7complexIdEE), |
| udaq11noise_model11noise_modelEv) |     [\[1\]](api/languages/c       |
| -   [cu                           | pp_api.html#_CPPv4N5cudaq15scalar |
| daq::noise_model::PredicateFuncTy | _operatormLERK15scalar_operator), |
|     (C++                          |     [\[2                          |
|     type)](api/la                 | \]](api/languages/cpp_api.html#_C |
| nguages/cpp_api.html#_CPPv4N5cuda | PPv4N5cudaq15scalar_operatormLEd) |
| q11noise_model15PredicateFuncTyE) | -   [                             |
| -   [cud                          | cudaq::scalar_operator::operator+ |
| aq::noise_model::register_channel |     (C++                          |
|     (C++                          |     function                      |
|     function)](api/languages      | )](api/languages/cpp_api.html#_CP |
| /cpp_api.html#_CPPv4I00EN5cudaq11 | Pv4N5cudaq15scalar_operatorplENSt |
| noise_model16register_channelEvv) | 7complexIdEERK15scalar_operator), |
| -   [cudaq::                      |     [\[1\                         |
| noise_model::requires_constructor | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4N5cudaq15scalar_operatorplENSt |
|     type)](api/languages/cp       | 7complexIdEERR15scalar_operator), |
| p_api.html#_CPPv4I0DpEN5cudaq11no |     [\[2\]](api/languages/cp      |
| ise_model20requires_constructorE) | p_api.html#_CPPv4N5cudaq15scalar_ |
| -   [cudaq::noise_model_type (C++ | operatorplEdRK15scalar_operator), |
|     e                             |     [\[3\]](api/languages/cp      |
| num)](api/languages/cpp_api.html# | p_api.html#_CPPv4N5cudaq15scalar_ |
| _CPPv4N5cudaq16noise_model_typeE) | operatorplEdRR15scalar_operator), |
| -   [cudaq::no                    |     [\[4\]](api/languages         |
| ise_model_type::amplitude_damping | /cpp_api.html#_CPPv4NKR5cudaq15sc |
|     (C++                          | alar_operatorplENSt7complexIdEE), |
|     enumerator)](api/languages    |     [\[5\]](api/languages/cpp     |
| /cpp_api.html#_CPPv4N5cudaq16nois | _api.html#_CPPv4NKR5cudaq15scalar |
| e_model_type17amplitude_dampingE) | _operatorplERK15scalar_operator), |
| -   [cudaq::noise_mode            |     [\[6\]]                       |
| l_type::amplitude_damping_channel | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4NKR5cudaq15scalar_operatorplEd), |
|     e                             |     [\[7\]]                       |
| numerator)](api/languages/cpp_api | (api/languages/cpp_api.html#_CPPv |
| .html#_CPPv4N5cudaq16noise_model_ | 4NKR5cudaq15scalar_operatorplEv), |
| type25amplitude_damping_channelE) |     [\[8\]](api/language          |
| -   [cudaq::n                     | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| oise_model_type::bit_flip_channel | alar_operatorplENSt7complexIdEE), |
|     (C++                          |     [\[9\]](api/languages/cp      |
|     enumerator)](api/language     | p_api.html#_CPPv4NO5cudaq15scalar |
| s/cpp_api.html#_CPPv4N5cudaq16noi | _operatorplERK15scalar_operator), |
| se_model_type16bit_flip_channelE) |     [\[10\]                       |
| -   [cudaq::                      | ](api/languages/cpp_api.html#_CPP |
| noise_model_type::depolarization1 | v4NO5cudaq15scalar_operatorplEd), |
|     (C++                          |     [\[11\                        |
|     enumerator)](api/languag      | ]](api/languages/cpp_api.html#_CP |
| es/cpp_api.html#_CPPv4N5cudaq16no | Pv4NO5cudaq15scalar_operatorplEv) |
| ise_model_type15depolarization1E) | -   [c                            |
| -   [cudaq::                      | udaq::scalar_operator::operator+= |
| noise_model_type::depolarization2 |     (C++                          |
|     (C++                          |     function)](api/languag        |
|     enumerator)](api/languag      | es/cpp_api.html#_CPPv4N5cudaq15sc |
| es/cpp_api.html#_CPPv4N5cudaq16no | alar_operatorpLENSt7complexIdEE), |
| ise_model_type15depolarization2E) |     [\[1\]](api/languages/c       |
| -   [cudaq::noise_m               | pp_api.html#_CPPv4N5cudaq15scalar |
| odel_type::depolarization_channel | _operatorpLERK15scalar_operator), |
|     (C++                          |     [\[2                          |
|                                   | \]](api/languages/cpp_api.html#_C |
|   enumerator)](api/languages/cpp_ | PPv4N5cudaq15scalar_operatorpLEd) |
| api.html#_CPPv4N5cudaq16noise_mod | -   [                             |
| el_type22depolarization_channelE) | cudaq::scalar_operator::operator- |
| -                                 |     (C++                          |
|  [cudaq::noise_model_type::pauli1 |     function                      |
|     (C++                          | )](api/languages/cpp_api.html#_CP |
|     enumerator)](a                | Pv4N5cudaq15scalar_operatormiENSt |
| pi/languages/cpp_api.html#_CPPv4N | 7complexIdEERK15scalar_operator), |
| 5cudaq16noise_model_type6pauli1E) |     [\[1\                         |
| -                                 | ]](api/languages/cpp_api.html#_CP |
|  [cudaq::noise_model_type::pauli2 | Pv4N5cudaq15scalar_operatormiENSt |
|     (C++                          | 7complexIdEERR15scalar_operator), |
|     enumerator)](a                |     [\[2\]](api/languages/cp      |
| pi/languages/cpp_api.html#_CPPv4N | p_api.html#_CPPv4N5cudaq15scalar_ |
| 5cudaq16noise_model_type6pauli2E) | operatormiEdRK15scalar_operator), |
| -   [cudaq                        |     [\[3\]](api/languages/cp      |
| ::noise_model_type::phase_damping | p_api.html#_CPPv4N5cudaq15scalar_ |
|     (C++                          | operatormiEdRR15scalar_operator), |
|     enumerator)](api/langu        |     [\[4\]](api/languages         |
| ages/cpp_api.html#_CPPv4N5cudaq16 | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| noise_model_type13phase_dampingE) | alar_operatormiENSt7complexIdEE), |
| -   [cudaq::noi                   |     [\[5\]](api/languages/cpp     |
| se_model_type::phase_flip_channel | _api.html#_CPPv4NKR5cudaq15scalar |
|     (C++                          | _operatormiERK15scalar_operator), |
|     enumerator)](api/languages/   |     [\[6\]]                       |
| cpp_api.html#_CPPv4N5cudaq16noise | (api/languages/cpp_api.html#_CPPv |
| _model_type18phase_flip_channelE) | 4NKR5cudaq15scalar_operatormiEd), |
| -                                 |     [\[7\]]                       |
| [cudaq::noise_model_type::unknown | (api/languages/cpp_api.html#_CPPv |
|     (C++                          | 4NKR5cudaq15scalar_operatormiEv), |
|     enumerator)](ap               |     [\[8\]](api/language          |
| i/languages/cpp_api.html#_CPPv4N5 | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| cudaq16noise_model_type7unknownE) | alar_operatormiENSt7complexIdEE), |
| -                                 |     [\[9\]](api/languages/cp      |
| [cudaq::noise_model_type::x_error | p_api.html#_CPPv4NO5cudaq15scalar |
|     (C++                          | _operatormiERK15scalar_operator), |
|     enumerator)](ap               |     [\[10\]                       |
| i/languages/cpp_api.html#_CPPv4N5 | ](api/languages/cpp_api.html#_CPP |
| cudaq16noise_model_type7x_errorE) | v4NO5cudaq15scalar_operatormiEd), |
| -                                 |     [\[11\                        |
| [cudaq::noise_model_type::y_error | ]](api/languages/cpp_api.html#_CP |
|     (C++                          | Pv4NO5cudaq15scalar_operatormiEv) |
|     enumerator)](ap               | -   [c                            |
| i/languages/cpp_api.html#_CPPv4N5 | udaq::scalar_operator::operator-= |
| cudaq16noise_model_type7y_errorE) |     (C++                          |
| -                                 |     function)](api/languag        |
| [cudaq::noise_model_type::z_error | es/cpp_api.html#_CPPv4N5cudaq15sc |
|     (C++                          | alar_operatormIENSt7complexIdEE), |
|     enumerator)](ap               |     [\[1\]](api/languages/c       |
| i/languages/cpp_api.html#_CPPv4N5 | pp_api.html#_CPPv4N5cudaq15scalar |
| cudaq16noise_model_type7z_errorE) | _operatormIERK15scalar_operator), |
| -   [cudaq::num_available_gpus    |     [\[2                          |
|     (C++                          | \]](api/languages/cpp_api.html#_C |
|     function                      | PPv4N5cudaq15scalar_operatormIEd) |
| )](api/languages/cpp_api.html#_CP | -   [                             |
| Pv4N5cudaq18num_available_gpusEv) | cudaq::scalar_operator::operator/ |
| -   [cudaq::observe (C++          |     (C++                          |
|     function)]                    |     function                      |
| (api/languages/cpp_api.html#_CPPv | )](api/languages/cpp_api.html#_CP |
| 4I00DpEN5cudaq7observeENSt6vector | Pv4N5cudaq15scalar_operatordvENSt |
| I14observe_resultEERR13QuantumKer | 7complexIdEERK15scalar_operator), |
| nelRK15SpinOpContainerDpRR4Args), |     [\[1\                         |
|     [\[1\]](api/languages/cpp_ap  | ]](api/languages/cpp_api.html#_CP |
| i.html#_CPPv4I0DpEN5cudaq7observe | Pv4N5cudaq15scalar_operatordvENSt |
| E14observe_resultNSt6size_tERR13Q | 7complexIdEERR15scalar_operator), |
| uantumKernelRK7spin_opDpRR4Args), |     [\[2\]](api/languages/cp      |
|     [\[                           | p_api.html#_CPPv4N5cudaq15scalar_ |
| 2\]](api/languages/cpp_api.html#_ | operatordvEdRK15scalar_operator), |
| CPPv4I0DpEN5cudaq7observeE14obser |     [\[3\]](api/languages/cp      |
| ve_resultRK15observe_optionsRR13Q | p_api.html#_CPPv4N5cudaq15scalar_ |
| uantumKernelRK7spin_opDpRR4Args), | operatordvEdRR15scalar_operator), |
|     [\[3\]](api/lang              |     [\[4\]](api/languages         |
| uages/cpp_api.html#_CPPv4I0DpEN5c | /cpp_api.html#_CPPv4NKR5cudaq15sc |
| udaq7observeE14observe_resultRR13 | alar_operatordvENSt7complexIdEE), |
| QuantumKernelRK7spin_opDpRR4Args) |     [\[5\]](api/languages/cpp     |
| -   [cudaq::observe_options (C++  | _api.html#_CPPv4NKR5cudaq15scalar |
|     st                            | _operatordvERK15scalar_operator), |
| ruct)](api/languages/cpp_api.html |     [\[6\]]                       |
| #_CPPv4N5cudaq15observe_optionsE) | (api/languages/cpp_api.html#_CPPv |
| -   [cudaq::observe_result (C++   | 4NKR5cudaq15scalar_operatordvEd), |
|                                   |     [\[7\]](api/language          |
| class)](api/languages/cpp_api.htm | s/cpp_api.html#_CPPv4NO5cudaq15sc |
| l#_CPPv4N5cudaq14observe_resultE) | alar_operatordvENSt7complexIdEE), |
| -                                 |     [\[8\]](api/languages/cp      |
|    [cudaq::observe_result::counts | p_api.html#_CPPv4NO5cudaq15scalar |
|     (C++                          | _operatordvERK15scalar_operator), |
|     function)](api/languages/c    |     [\[9\                         |
| pp_api.html#_CPPv4N5cudaq14observ | ]](api/languages/cpp_api.html#_CP |
| e_result6countsERK12spin_op_term) | Pv4NO5cudaq15scalar_operatordvEd) |
| -   [cudaq::observe_result::dump  | -   [c                            |
|     (C++                          | udaq::scalar_operator::operator/= |
|     function)                     |     (C++                          |
| ](api/languages/cpp_api.html#_CPP |     function)](api/languag        |
| v4N5cudaq14observe_result4dumpEv) | es/cpp_api.html#_CPPv4N5cudaq15sc |
| -   [c                            | alar_operatordVENSt7complexIdEE), |
| udaq::observe_result::expectation |     [\[1\]](api/languages/c       |
|     (C++                          | pp_api.html#_CPPv4N5cudaq15scalar |
|                                   | _operatordVERK15scalar_operator), |
| function)](api/languages/cpp_api. |     [\[2                          |
| html#_CPPv4N5cudaq14observe_resul | \]](api/languages/cpp_api.html#_C |
| t11expectationERK12spin_op_term), | PPv4N5cudaq15scalar_operatordVEd) |
|     [\[1\]](api/la                | -   [                             |
| nguages/cpp_api.html#_CPPv4N5cuda | cudaq::scalar_operator::operator= |
| q14observe_result11expectationEv) |     (C++                          |
| -   [cuda                         |     function)](api/languages/c    |
| q::observe_result::id_coefficient | pp_api.html#_CPPv4N5cudaq15scalar |
|     (C++                          | _operatoraSERK15scalar_operator), |
|     function)](api/langu          |     [\[1\]](api/languages/        |
| ages/cpp_api.html#_CPPv4N5cudaq14 | cpp_api.html#_CPPv4N5cudaq15scala |
| observe_result14id_coefficientEv) | r_operatoraSERR15scalar_operator) |
| -   [cuda                         | -   [c                            |
| q::observe_result::observe_result | udaq::scalar_operator::operator== |
|     (C++                          |     (C++                          |
|                                   |     function)](api/languages/c    |
|   function)](api/languages/cpp_ap | pp_api.html#_CPPv4NK5cudaq15scala |
| i.html#_CPPv4N5cudaq14observe_res | r_operatoreqERK15scalar_operator) |
| ult14observe_resultEdRK7spin_op), | -   [cudaq:                       |
|     [\[1\]](a                     | :scalar_operator::scalar_operator |
| pi/languages/cpp_api.html#_CPPv4N |     (C++                          |
| 5cudaq14observe_result14observe_r |     func                          |
| esultEdRK7spin_op13sample_result) | tion)](api/languages/cpp_api.html |
| -                                 | #_CPPv4N5cudaq15scalar_operator15 |
|  [cudaq::observe_result::operator | scalar_operatorENSt7complexIdEE), |
|     double (C++                   |     [\[1\]](api/langu             |
|     functio                       | ages/cpp_api.html#_CPPv4N5cudaq15 |
| n)](api/languages/cpp_api.html#_C | scalar_operator15scalar_operatorE |
| PPv4N5cudaq14observe_resultcvdEv) | RK15scalar_callbackRRNSt13unorder |
| -                                 | ed_mapINSt6stringENSt6stringEEE), |
|  [cudaq::observe_result::raw_data |     [\[2\                         |
|     (C++                          | ]](api/languages/cpp_api.html#_CP |
|     function)](ap                 | Pv4N5cudaq15scalar_operator15scal |
| i/languages/cpp_api.html#_CPPv4N5 | ar_operatorERK15scalar_operator), |
| cudaq14observe_result8raw_dataEv) |     [\[3\]](api/langu             |
| -   [cudaq::operator_handler (C++ | ages/cpp_api.html#_CPPv4N5cudaq15 |
|     cl                            | scalar_operator15scalar_operatorE |
| ass)](api/languages/cpp_api.html# | RR15scalar_callbackRRNSt13unorder |
| _CPPv4N5cudaq16operator_handlerE) | ed_mapINSt6stringENSt6stringEEE), |
| -   [cudaq::optimizable_function  |     [\[4\                         |
|     (C++                          | ]](api/languages/cpp_api.html#_CP |
|     class)                        | Pv4N5cudaq15scalar_operator15scal |
| ](api/languages/cpp_api.html#_CPP | ar_operatorERR15scalar_operator), |
| v4N5cudaq20optimizable_functionE) |     [\[5\]](api/language          |
| -   [cudaq::optimization_result   | s/cpp_api.html#_CPPv4N5cudaq15sca |
|     (C++                          | lar_operator15scalar_operatorEd), |
|     type                          |     [\[6\]](api/languag           |
| )](api/languages/cpp_api.html#_CP | es/cpp_api.html#_CPPv4N5cudaq15sc |
| Pv4N5cudaq19optimization_resultE) | alar_operator15scalar_operatorEv) |
| -   [cudaq::optimizer (C++        | -   [                             |
|     class)](api/languages/cpp_a   | cudaq::scalar_operator::to_matrix |
| pi.html#_CPPv4N5cudaq9optimizerE) |     (C++                          |
| -   [cudaq::optimizer::optimize   |                                   |
|     (C++                          |   function)](api/languages/cpp_ap |
|                                   | i.html#_CPPv4NK5cudaq15scalar_ope |
|  function)](api/languages/cpp_api | rator9to_matrixERKNSt13unordered_ |
| .html#_CPPv4N5cudaq9optimizer8opt | mapINSt6stringENSt7complexIdEEEE) |
| imizeEKiRR20optimizable_function) | -   [                             |
| -   [cu                           | cudaq::scalar_operator::to_string |
| daq::optimizer::requiresGradients |     (C++                          |
|     (C++                          |     function)](api/l              |
|     function)](api/la             | anguages/cpp_api.html#_CPPv4NK5cu |
| nguages/cpp_api.html#_CPPv4N5cuda | daq15scalar_operator9to_stringEv) |
| q9optimizer17requiresGradientsEv) | -   [cudaq::s                     |
| -   [cudaq::orca (C++             | calar_operator::\~scalar_operator |
|     type)](api/languages/         |     (C++                          |
| cpp_api.html#_CPPv4N5cudaq4orcaE) |     functio                       |
| -   [cudaq::orca::sample (C++     | n)](api/languages/cpp_api.html#_C |
|     function)](api/languages/c    | PPv4N5cudaq15scalar_operatorD0Ev) |
| pp_api.html#_CPPv4N5cudaq4orca6sa | -   [cudaq::set_noise (C++        |
| mpleERNSt6vectorINSt6size_tEEERNS |     function)](api/langu          |
| t6vectorINSt6size_tEEERNSt6vector | ages/cpp_api.html#_CPPv4N5cudaq9s |
| IdEERNSt6vectorIdEEiNSt6size_tE), | et_noiseERKN5cudaq11noise_modelE) |
|     [\[1\]]                       | -   [cudaq::set_random_seed (C++  |
| (api/languages/cpp_api.html#_CPPv |     function)](api/               |
| 4N5cudaq4orca6sampleERNSt6vectorI | languages/cpp_api.html#_CPPv4N5cu |
| NSt6size_tEEERNSt6vectorINSt6size | daq15set_random_seedENSt6size_tE) |
| _tEEERNSt6vectorIdEEiNSt6size_tE) | -   [cudaq::simulation_precision  |
| -   [cudaq::orca::sample_async    |     (C++                          |
|     (C++                          |     enum)                         |
|                                   | ](api/languages/cpp_api.html#_CPP |
| function)](api/languages/cpp_api. | v4N5cudaq20simulation_precisionE) |
| html#_CPPv4N5cudaq4orca12sample_a | -   [                             |
| syncERNSt6vectorINSt6size_tEEERNS | cudaq::simulation_precision::fp32 |
| t6vectorINSt6size_tEEERNSt6vector |     (C++                          |
| IdEERNSt6vectorIdEEiNSt6size_tE), |     enumerator)](api              |
|     [\[1\]](api/la                | /languages/cpp_api.html#_CPPv4N5c |
| nguages/cpp_api.html#_CPPv4N5cuda | udaq20simulation_precision4fp32E) |
| q4orca12sample_asyncERNSt6vectorI | -   [                             |
| NSt6size_tEEERNSt6vectorINSt6size | cudaq::simulation_precision::fp64 |
| _tEEERNSt6vectorIdEEiNSt6size_tE) |     (C++                          |
| -   [cudaq::OrcaRemoteRESTQPU     |     enumerator)](api              |
|     (C++                          | /languages/cpp_api.html#_CPPv4N5c |
|     cla                           | udaq20simulation_precision4fp64E) |
| ss)](api/languages/cpp_api.html#_ | -   [cudaq::SimulationState (C++  |
| CPPv4N5cudaq17OrcaRemoteRESTQPUE) |     c                             |
| -   [cudaq::other_policies (C++   | lass)](api/languages/cpp_api.html |
|     s                             | #_CPPv4N5cudaq15SimulationStateE) |
| truct)](api/languages/cpp_api.htm | -   [                             |
| l#_CPPv4N5cudaq14other_policiesE) | cudaq::SimulationState::precision |
| -   [cudaq::PasqalRemoteRESTQPU   |     (C++                          |
|     (C++                          |     enum)](api                    |
|     class                         | /languages/cpp_api.html#_CPPv4N5c |
| )](api/languages/cpp_api.html#_CP | udaq15SimulationState9precisionE) |
| Pv4N5cudaq19PasqalRemoteRESTQPUE) | -   [cudaq:                       |
| -   [cudaq::pauli1 (C++           | :SimulationState::precision::fp32 |
|     class)](api/languages/cp      |     (C++                          |
| p_api.html#_CPPv4N5cudaq6pauli1E) |     enumerator)](api/lang         |
| -                                 | uages/cpp_api.html#_CPPv4N5cudaq1 |
|    [cudaq::pauli1::num_parameters | 5SimulationState9precision4fp32E) |
|     (C++                          | -   [cudaq:                       |
|     member)]                      | :SimulationState::precision::fp64 |
| (api/languages/cpp_api.html#_CPPv |     (C++                          |
| 4N5cudaq6pauli114num_parametersE) |     enumerator)](api/lang         |
| -   [cudaq::pauli1::num_targets   | uages/cpp_api.html#_CPPv4N5cudaq1 |
|     (C++                          | 5SimulationState9precision4fp64E) |
|     membe                         | -                                 |
| r)](api/languages/cpp_api.html#_C |   [cudaq::SimulationState::Tensor |
| PPv4N5cudaq6pauli111num_targetsE) |     (C++                          |
| -   [cudaq::pauli1::pauli1 (C++   |     struct)](                     |
|     function)](api/languages/cpp_ | api/languages/cpp_api.html#_CPPv4 |
| api.html#_CPPv4N5cudaq6pauli16pau | N5cudaq15SimulationState6TensorE) |
| li1ERKNSt6vectorIN5cudaq4realEEE) | -   [cudaq::spin_handler (C++     |
| -   [cudaq::pauli2 (C++           |                                   |
|     class)](api/languages/cp      |   class)](api/languages/cpp_api.h |
| p_api.html#_CPPv4N5cudaq6pauli2E) | tml#_CPPv4N5cudaq12spin_handlerE) |
| -                                 | -   [cudaq:                       |
|    [cudaq::pauli2::num_parameters | :spin_handler::to_diagonal_matrix |
|     (C++                          |     (C++                          |
|     member)]                      |     function)](api/la             |
| (api/languages/cpp_api.html#_CPPv | nguages/cpp_api.html#_CPPv4NK5cud |
| 4N5cudaq6pauli214num_parametersE) | aq12spin_handler18to_diagonal_mat |
| -   [cudaq::pauli2::num_targets   | rixERNSt13unordered_mapINSt6size_ |
|     (C++                          | tENSt7int64_tEEERKNSt13unordered_ |
|     membe                         | mapINSt6stringENSt7complexIdEEEE) |
| r)](api/languages/cpp_api.html#_C | -                                 |
| PPv4N5cudaq6pauli211num_targetsE) |   [cudaq::spin_handler::to_matrix |
| -   [cudaq::pauli2::pauli2 (C++   |     (C++                          |
|     function)](api/languages/cpp_ |     function                      |
| api.html#_CPPv4N5cudaq6pauli26pau | )](api/languages/cpp_api.html#_CP |
| li2ERKNSt6vectorIN5cudaq4realEEE) | Pv4N5cudaq12spin_handler9to_matri |
| -   [cudaq::phase_damping (C++    | xERKNSt6stringENSt7complexIdEEb), |
|                                   |     [\[1                          |
|  class)](api/languages/cpp_api.ht | \]](api/languages/cpp_api.html#_C |
| ml#_CPPv4N5cudaq13phase_dampingE) | PPv4NK5cudaq12spin_handler9to_mat |
| -   [cud                          | rixERNSt13unordered_mapINSt6size_ |
| aq::phase_damping::num_parameters | tENSt7int64_tEEERKNSt13unordered_ |
|     (C++                          | mapINSt6stringENSt7complexIdEEEE) |
|     member)](api/lan              | -   [cuda                         |
| guages/cpp_api.html#_CPPv4N5cudaq | q::spin_handler::to_sparse_matrix |
| 13phase_damping14num_parametersE) |     (C++                          |
| -   [                             |     function)](api/               |
| cudaq::phase_damping::num_targets | languages/cpp_api.html#_CPPv4N5cu |
|     (C++                          | daq12spin_handler16to_sparse_matr |
|     member)](api/                 | ixERKNSt6stringENSt7complexIdEEb) |
| languages/cpp_api.html#_CPPv4N5cu | -                                 |
| daq13phase_damping11num_targetsE) |   [cudaq::spin_handler::to_string |
| -   [cudaq::phase_flip_channel    |     (C++                          |
|     (C++                          |     function)](ap                 |
|     clas                          | i/languages/cpp_api.html#_CPPv4NK |
| s)](api/languages/cpp_api.html#_C | 5cudaq12spin_handler9to_stringEb) |
| PPv4N5cudaq18phase_flip_channelE) | -                                 |
| -   [cudaq::p                     |   [cudaq::spin_handler::unique_id |
| hase_flip_channel::num_parameters |     (C++                          |
|     (C++                          |     function)](ap                 |
|     member)](api/language         | i/languages/cpp_api.html#_CPPv4NK |
| s/cpp_api.html#_CPPv4N5cudaq18pha | 5cudaq12spin_handler9unique_idEv) |
| se_flip_channel14num_parametersE) | -   [cudaq::spin_op (C++          |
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
