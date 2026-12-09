# Standalone CUDA-Q Logical examples

These examples use `cudaq.logical` directly. They do not define
`@cudaq.kernel` functions and do not call `cudaq.estimate`. Instead, they make
the logical authoring, placement, QEC selection, physical lowering, scheduling,
direct estimation, and `cudaq.run` APIs visible.

Examples 00–03 introduce the compiler from a portable logical program to a
complete physical schedule. Continue with encoded execution (04–05), or factory
protocols and evaluation (06–07). Example 08 is an optional capstone combining
synthesis, factories, estimation, and scheduling.

1. `00_logical_program.py` authors a portable Bell program without a CUDA-Q
   kernel and counts its logical resources.
2. `01_logical_placement.py` places a Bell program on a two-slot logical
   machine.
3. `02_code_and_gadget.py` defines the Steane code and a syndrome-extraction
   gadget, then inspects the gadget's static operations.
4. `03_physical_schedule.py` compiles a logical memory experiment onto a
   surface-code device and lowers it to physical events.
5. `04_steane_preparation_check.py` prepares a Steane encoded zero, extracts
   its six stabilizers, and compares noiseless and noisy runs on Stim. It
   stops at raw syndromes and points to EDEM export and CUDA-Q QEC for
   decoding.
6. `05_steane_bernstein_vazirani.py` recovers a hidden bit string with Steane
   encoded qubits using `cudaq.run` on Stim. Its explicit Clifford encoder
   prepares ideal encoded states; it does not perform noisy error correction
   or decoding.
7. `06_magic_state_distillation.py` defines a 15-to-1 T-state distillation
   protocol with resource requests and postselection, then estimates its
   static resources.
8. `07_t_factory_evaluation.py` evaluates T-state distillation with
   non-Clifford gates, measurement feedback, and raw-state noise on `BareQubit`
   patches. It supplies explicit preparation and gate teleportation, selecting
   accepted shots in Python, rather than executing example 06 unchanged.
9. `08_gidney_ekera_lookup_addition.py` compiles a four-bit Gidney--Ekerå
   lookup-addition circuit through synthesis, PBC normalization, placement,
   QEC selection, and physical scheduling, including factory provisioning
   and analytical estimates.

Run any example from the repository root:

```bash
python3 preview/logical/examples/standalone/00_logical_program.py
```

The encoded example uses an explicit Clifford preparation circuit. It does not
claim fault-tolerant preparation or decoded error correction.

For gadget verification, annotated Stim export, and gadget-by-gadget detector
error models, follow the separate [gadget sequence](../gadgets/README.md).
Its `00_verify_gadget.py` introduces verification of one authored gadget;
`01_surface_memory.py` applies the workflow to physical surface-code memory.

## Surface memory with in-shot decoding

`09_realtime_surface_memory.py` prepares a logical zero, stores it for the
requested number of extraction rounds, and measures logical Z. Preparation
and readout each include one extraction. The selected surface-code gadgets
supply the measurement stream and detector contracts. EDEM composes the gadget
models and projects their fault effects onto detectors and logical observables.
CUDA-Q QEC consumes the resulting sparse matrices and fault probabilities and returns
the correction inside the shot. The example reports the number of corrected
logical Z results equal to one.

Use CUDA-Q EDEM and a CUDA-Q QEC installation built for your CUDA-Q version.
Local targets use the CPU `multi_error_lut` decoder with lookup depth two.
Remote submissions default to the `nv-qldpc-decoder` GPU plugin.
Use `--decoder` to select a decoder supported by your target.

```bash
python3 09_realtime_surface_memory.py --target stim --distance 3 --rounds 4 --shots 100
python3 09_realtime_surface_memory.py --target quantinuum --emulate --machine Helios-1SC --shots 10
python3 09_realtime_surface_memory.py --target quantinuum --machine "$MACHINE" --project "$PROJECT" --distance 3 --rounds 3 --max-cost 6 --shots 1
```

The remote command requires a machine and account with support for the selected
realtime decoder. It submits a job using the configured Quantinuum credentials
and attaches the decoder configuration. Set the project, machine, and cost
limit for your account. `--p-cnot` sets the independent per-operand
depolarization probability used to construct the decoder model. Local Stim
shots use the same channel. `--noiseless` disables that channel for Stim shots
while preserving the decoder prior. Quantinuum supplies its own shot noise.
