# Capabilities and status

CUDA-Q Logical reports its own status the way it reports evidence: three-way,
and only against executable artifacts. A capability is **shipped** when it is
part of the installed `cudaq.logical` package, and **exercised** only when a
shipped test or example executes it — the `lit`/`FileCheck` suites and the
`pytest` suite (which runs every Python example under
`preview/logical/examples/`) are the evidence. A capability that is neither is
**out of scope**: a deliberate boundary, stated here. Execution limitations and
the information omitted during lowering are listed below.

## What the product is

CUDA-Q Logical is a compiler and resource-estimation toolkit for fault-tolerant
quantum computing. A program is refined through four strict semantic stages — **P0**
unplaced logical, **P1** placed logical, **P2** QEC realization, and **P3**
physical event graph and schedule. The estimation ladder has four tiers:
`Tier.LOGICAL`, `Tier.STATIC`, `Tier.ANALYTICAL`, and `Tier.SCHEDULE`. Stim
circuit text is an interchange emission target from a verified P2 gadget.
Supported P3 physical builds also translate to Quake for execution through
ordinary `cudaq.run`.

## Subsystem status

Every row cites its exercising evidence in this repository.

| Subsystem                                                                                                                                               | Status             | Exercised by                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Compiler foundation — immutable `Build`, typed stages/facets, serialization and clean-process replay                                                    | shipped, exercised | `examples/standalone/01_logical_placement.py`; provenance fail-closed tests                                             |
| P0 authoring and logical estimation — `@program`, linear values, `Tier.LOGICAL`                                                                         | shipped, exercised | `examples/standalone/00_logical_program.py`, `examples/00_logical_resource_estimate.py`                                 |
| P1 placement — `@machine`, regions/capabilities, constraints, and witnesses                                                                             | shipped, exercised | `examples/standalone/01_logical_placement.py`; placement tests                                                          |
| P2 codes and gadgets — `@code` validation, catalog, `@gadget` with `implements=`, typed records                                                         | shipped, exercised | `examples/standalone/02_code_and_gadget.py`, `examples/04_carbon_code.py`; record-boundary tests                        |
| Gadget verification — code-automorphism and kernel-backed action matching, fail-closed claims                                                       | shipped, exercised | `examples/04_carbon_code.py`; verifier-error lit suites                                                                |
| Protocols — `@protocol`, typed resources, postselection, bounded retry, 15-to-1 distillation                                                            | shipped, exercised | `examples/standalone/06_magic_state_distillation.py`, `examples/standalone/08_gidney_ekera_lookup_addition.py`; tests   |
| Clifford+T synthesis — rotation lowering with provenance                                                                                                | shipped, exercised | `examples/01_clifford_t_resource_estimate.py`, `examples/03_fermi_hubbard.py`                                           |
| Folded PBC normalization — exact static-repeat periods, ownership closure, and immutable source Builds                                                   | shipped, exercised | `test_pbc_api.py`; `to-pbc*.mlir` and `verify-pbc*.mlir`                                                               |
| CUDA-Q ingress — `@cudaq.kernel` programs through CUDA-Q Logical targets                                                                                | shipped, exercised | all top-level numbered examples                                                                                        |
| Static P2 estimation — gadget/operation counts with folding                                                                                             | shipped, exercised | `examples/02_surface_code_resource_estimate.py`, `examples/standalone/06_magic_state_distillation.py`                   |
| P3 physical lowering, routing, native legalization, and scheduling                                                                                      | shipped, exercised | `examples/04_carbon_code.py`, `examples/standalone/03_physical_schedule.py`, `examples/standalone/08_gidney_ekera_lookup_addition.py` |
| Analytical and schedule estimation                                                                                                                      | shipped, exercised | `examples/02_surface_code_resource_estimate.py`, `examples/standalone/03_physical_schedule.py`, `examples/standalone/08_gidney_ekera_lookup_addition.py` |
| Paper-specific Gidney–Ekerå RSA-2048/3072/4096 projection                                                                                               | shipped, exercised | `examples/05_gidney_ekera.py`                                                                                          |
| Stim text emission — the `--fabric-to-stim` translation                                                                                                 | shipped, exercised | `examples/mlir/stim_memory.mlir` via `qlx-translate`; Stim-emission tests                                               |
| P3 execution — `Build.to_quake()` and `cudaq.run`                                                                                                        | shipped, exercised | `python/tests/cudaq/logical/test_run_physical.py`; standalone examples 05 and 06                                        |

## Present but not yet exercised

These APIs exist in the package but carry no executed test or example in this
release, so the documentation does not teach them yet: dynamic codes
(`MeasurementPhase`, `EncodingEpoch`), code switching (`PatchTransform`),
concatenation (`cudaq.logical.codes.Concatenated`), meta-checks
(`cudaq.logical.codes.MetaChecks`), and P2 block requests
(`cudaq.logical.codes.qec_block`). Treat them as preview surface: use them at
your own risk until exercised evidence lands.

## Execution and documented boundaries

**Execution uses ordinary CUDA-Q targets.** `cudaq.run(physical_build, ...)`
translates a supported P3 `Build` through `Build.to_quake()` and executes the
resulting circuit on the selected target. A program can return a `bool`, a list
of `bool`, or a tuple of `bool`. Each shot returns a `bool` for a single entry,
and a `list[bool]` in return order for several. No implicit final measurements
or decoding are added. See the
[Steane Bernstein–Vazirani](../use-cases/examples/steane-bernstein-vazirani.md)
and [T-factory](../use-cases/examples/t-factory-evaluation.md) execution examples.

**Realtime decoding and corrected logical readout.**

A QEC protocol can stream measurement records to a named decoder as each
syndrome round completes. At a decision point, `decode_bit` submits the
terminal measurement records and returns a Boolean. The kernel takes the
parity on the declared support and applies the optional sign inversion.
It then combines that bit with the decoder's predicted flip using XOR.
The Boolean can control a gate in that shot.

For example, a three-qubit repetition code measures the two adjacent Z checks
each round. In this physical graph fragment, `check01` and `check12` are the
syndrome measurements. Later, `a`, `b`, and `c` are the data readouts. The
protocol chooses Z on the first data qubit as its logical Z representative.

```python
stream = cql.qec.DecoderSpec("logical_z")
ops.submit_syndrome((check01, check12), decoder=stream, round=0)
# Subsequent rounds can submit more measurements to the same stream.
result = ops.decode_bit((a, b, c), decoder=stream, parity_indices=(0,))
target, = ops.cond(result, carries=(target,),
                   then=lambda q: (ops.apply(actions.X, q),),
                   else_=lambda q: (q,))
```

For the interleaved surface recipe, pass `decoder=stream` to
`surface.interleaved_nz_definitions` to submit each round's syndrome
measurements and return the corrected logical Z readout.
To customize it, give the recipe a distinct `name` and pass either or both
callbacks. `on_checks(records)` receives the named check measurements in
circuit order. `readout(records, support)` receives the terminal data and the
names that form the raw logical parity, and returns the logical bit.
If a callback reorders measurements, the decoder model must use that order.

A gadget or protocol expresses these operations in Fabric. A physical
projector preserves the decoder name and record order in
`phys.submit_syndrome` and `phys.decode_bit`. A direct physical builder can
emit the same operations. Omitting `parity_indices` takes the parity of all
terminal records. The decoder receives every terminal record, including
records outside the logical support.

Submissions and readouts with the same stream name share decoder state.
After physical compilation, use `physical.decoder_sessions[stream.name]`
as the ID when configuring that stream’s CUDA-Q QEC model.
For a model that jointly predicts flips of two observables, set
`num_observables=2` on the `DecoderSpec`. Supply one `decode_bit` per observable
in the model's order and in the same control-flow block after gadget inlining.
Both terminal measurements must reach the decoder before either corrected bit
can be used. A gadget's affine outcome map identifies the raw signed observable
used to configure the model.

The Quake lowering calls the CUDA-Q QEC kernels `reset_decoder`,
`enqueue_syndromes` and `get_corrections`. Each referenced decoder resets at
shot entry. Submissions take raw measurement handles directly. To select
between records measured on different paths, submit the chosen record inside
its branch. Express parities of input records in the decoder's
measurement-to-detector map.

**How Logical links a CUDA-Q QEC device kernel.** For a single observable,
`GraphLowering::lowerDecodeBit` emits a Quake call to
`@cudaq_qec.get_corrections(session_id, 1, false)`. The arguments identify
the decoder session, request one correction bit, and retain the session state.
Quake lowering declares the callee, and `Build.to_quake()` links its implementation.

CUDA-Q QEC exposes the C++ `__qpu__` kernel through its Python bindings.
Its target callback loads the device library for the selected target and then
registers the compiled Quake under the qualified Python binding name.
Logical's `link_decoder_kernels` retrieves the registered definition, checks
its signature, and merges it under the symbol used by the caller.
[Target callback](https://github.com/NVIDIA/cudaq-qec/blob/main/libs/qec/python/cudaq_qec/loader.py)
and [kernel registration](https://github.com/NVIDIA/cudaq-qec/blob/main/libs/qec/python/bindings/py_decoding.cpp).

Python's role in this call ends at linking. During a Quantinuum shot, the
linked C++ wrapper invokes `cudaq::device_call(get_corrections_ui64, ...)`
and unpacks the reply into correction bits. The Logical kernel XORs the
corresponding bit with the raw logical parity to produce the readout.
[Quantinuum device kernel](https://github.com/NVIDIA/cudaq-qec/blob/main/libs/qec/lib/realtime/quantinuum/quantinuum_device.cpp).

The standalone example `09_realtime_surface_memory.py` runs this workflow
from a P0 logical program.

**A CUDA-Q kernel returns measured bits.** A `@cudaq.kernel` compiled for a
Logical target can return nothing, a measurement as a `bool`, or a
`tuple[bool, ...]` of measurements. P0 keeps one result per member, in order.
Where the kernel returns a tuple, `cudaq.run` on the P3 Build returns a
`list[bool]`. Compilation rejects a `list[bool]` result, a constant or computed
bit such as `not m`, a member read back with `t[0]`, a branch on a measurement,
and a gate after a measurement.

**Execution covers a subset of P3.** Forms such as resource and factory flows,
in-graph postselection, bounded retry, code epoch changes, and patch-granularity
resources produce diagnostics instead of executable Quake. Support for compiling
or estimating these forms does not imply execution support.

**Target capabilities and memory limits still apply.** CUDA-Q's `stim` target
executes Clifford circuits with supported Pauli noise. Non-Clifford examples,
and any Pauli-product rotation, require a compatible target, such as `nvidia`
or `density-matrix-cpu`.
Successful compilation does not guarantee that a simulator has enough memory
for the physical carriers, including ancillas. The ordinary `noise_model`
argument applies supported channels to emitted gates. P3 operating-point error
and timing assumptions remain estimation inputs, not runtime noise channels.

**Execution does not model the physical schedule.** The current lowering omits
`phys.delay`, `phys.barrier`, `phys.move`, and `event.fence`. It does not execute
their timing, transport, or synchronization effects or model the associated
idle and transport noise. It does not submit P3 schedules to hardware.

**Annotated Stim export covers closed single-block contract chains.** The
Python exporter lowers detector and observable declarations and attaches an
explicit physical noise policy. See the
[surface-memory example](../use-cases/stim-emission.md#export-a-surface-code-memory-with-detector-contracts).
Sampling, DEM extraction, and decoding use downstream tools. P3 physical error
and timing assumptions remain inputs to resource estimates; they do not select
the circuit's noise policy.

Native gadget EDEM derivation and serial composition are also available; see
[Derive an error model from gadgets](../use-cases/gadget-edems.md).

**Stages stop at P3.** P3 represents physical carriers, routing, native events,
and schedules. Quake translation connects supported physical graphs to CUDA-Q's
existing execution path and simulators without adding a Logical compilation stage.

**The native P1 placer is a subset.** `qlx-to-lvm` is a deterministic first-fit
placement for explicitly machine-scoped, inlined programs; the Python placement
solver (`cudaq.logical.compiler.place`) is the rich path. The native pass fails
on inputs outside the shared supported subset rather than approximating.

**Stim emission is terminal and checked.** The `--fabric-to-stim` translation
accepts a verified P2 entry gadget. Emission never invents an implementation
that selection did not link.

**Rotation synthesis is explicit, not automatic.**
`cudaq.logical.compiler.synthesize` legalizes a logical program to a named gate
set (Clifford+T, example 01) under an operator-norm `precision=` bound;
unsupported gate sets are rejected with a `ValueError` rather than
approximated.

**Paper-specific projections are labeled as such.** Example 05's default
Gidney–Ekerå path combines compiler-counted logical resources with explicit
paper equations. Its `--physical` path instead performs P3 compilation and
scheduling. Neither path simulates or executes the workload.
