# Derive a detector error model from gadgets

A **detector error model (DEM)** lists an experiment's possible faults. For
each fault it gives the detectors and logical observables the fault flips and
the fault's probability. Samplers and decoders take a DEM as input. Stim
derives one by analyzing a complete circuit, such as the one exported in
[Stim emission](stim-emission.md).

CUDA-Q Logical can instead build the DEM gadget by gadget. An **extended
detector error model (EDEM)** describes the faults of a single gadget while its
encoded input and output remain open. Besides detectors and observables, it
records how each fault changes the error carried into the next gadget. This
lets you:

- derive each gadget's EDEM once and reuse it wherever the gadget repeats;
- compose the EDEMs in execution order;
- **project** the result to an ordinary DEM once preparation and readout close
  both ends.

No circuit simulation is involved. For the surface-memory experiment from the
Stim tutorial, the projected result is the DEM that Stim derives from the
exported circuit; the test suite checks that the two agree.

This page first shows what an EDEM records for one gadget. It then derives,
inspects, saves, and samples the surface-memory DEM. The final section covers
custom faults, derivation one stage at a time, and the checks that run during
derivation.

For a shorter first example with the standard noise policy and physical
ancilla extraction, start with
[Physical surface-code memory](examples/gadget-surface-memory.md). The
custom-noise example on this page uses ideal MPP measurements so the fault
factory can focus on data errors.

## What an EDEM records

Consider a one-qubit H gadget on a bare qubit with no error correction. H turns
an X error into a Z error. The example inserts an X fault at the gadget's input
and derives its EDEM:

```python
import cudaq.logical as cql
from cudaq.logical.analysis import FaultSet, edem_from_gadget


@cql.gadget(implements=cql.logical.h)
def bare_h(block: cql.patch[cql.codes.BareQubit]) -> cql.patch[cql.codes.BareQubit]:
    return cql.h(block.data)


# An empty insertion site denotes the input boundary.
faults = FaultSet().pauli_error("", 0, "x", 0.01)
bare_h_edem = edem_from_gadget(
    bare_h, contract=cql.gadgets.GadgetContract(bare_h), faults=faults)
assert bare_h_edem.apply([1, 0, 0]) == [0, 1]
```

`edem_from_gadget` accepts the gadget directly and compiles its declared
contract internally. This bare gadget has no measurements or stabilizers,
so its explicit contract has no detector or syndrome declarations. For a
custom gadget with measurements, declare those relations as described in
[Declare a contract](../reference/detector-contracts.md#declare-a-contract).

`bare_h_edem.apply` maps the bits entering the gadget to the bits leaving it,
over GF(2):

- **Input `[1, 0, 0]`.** The first bit is the fault indicator: the X fault
  occurred. The remaining bits describe the error already on the incoming
  encoded block. Here the incoming block carries no error.
- **Output `[0, 1]`.** The gadget has no detectors, observables, or success
  rows, so the output is only the error on the outgoing block. `[0, 1]` is a
  logical Z error.

In general, each encoded block on either side contributes three coordinates:

- `ΔV` is the change in the expected stabilizer values, the virtual syndrome.
- `S` is the syndrome of the residual error.
- `L` is the residual error's logical effect, with X and Z coordinates
  interleaved.

The bare code has no stabilizers, so `ΔV` and `S` have width zero and only
`L = (x, z)` remains. The input `L` is `(0, 0)` and the output `L` is `(0, 1)`.
[Virtual syndromes and boundary errors](../reference/detector-contracts.md#virtual-syndromes-and-boundary-errors)
defines these coordinates precisely.

Composition connects these coordinates. One gadget's output error becomes the
next gadget's input error, which is how a fault in one gadget can flip a later
gadget's detectors. A preparation has no encoded input and a destructive
readout has no encoded output. A chain that starts with one and ends with the
other is therefore **closed**: no boundary coordinates remain, and its EDEM
can be projected to a DEM.

## Derive a surface-memory DEM

This tutorial uses ideal MPP stabilizer measurements and explicit data noise.
The [physical-memory introduction](examples/gadget-surface-memory.md) uses
standard gate, reset and measurement noise. The advanced
[reference comparison](examples/surface-memory-circuit.md) additionally exports
individual gadget EDEMs and compares them with Stim's generated
rotated-memory circuit.

Surface-library gadgets carry their declared contracts, so deriving one EDEM
with standard noise needs only the gadget and noise policy:

```python
from cudaq.logical.architectures import surface

implementation = surface.interleaved_nz_definitions(3)
noise = cql.compiler.StandardDepolarizingNoise(
    after_clifford_depolarization=0.001)
memory_edem = edem_from_gadget(implementation.syndrome_extraction, noise=noise)
```

For other gadgets, pass `contract=` explicitly or declare a default with
`@cql.gadget(contract=factory)`. Missing contracts raise an error; detector
relations are never inferred. `faults=` supplies an explicit fault set, while
`noise=` and `depolarizations=` generate standard faults. An explicit fault
set cannot be combined with either standard-noise argument.

The [memory experiment](../../../examples/gadgets/03_custom_noise.py)
derives the DEM for the surface-memory experiment in the Stim tutorial:
prepare logical zero, measure the stabilizers for several rounds, and read out
logical Z. Run it from the repository root:

```bash
python3 preview/logical/examples/gadgets/03_custom_noise.py
```

```text
Exported d=3, rounds=3: 20 detectors, 1 observable, 81 fault indicators
Model: memory-edem/memory.edemb
```

To also sample the DEM with Stim, see [Sample the DEM](#sample-the-dem).
The following
steps explain the example's `# %%` cells so you can modify the experiment. Run
the full script, or work through its cells interactively.

### Import the libraries

Import CUDA-Q Logical, the surface recipe, and `cudaq_edem`, which provides
composition and DEM operations. It is installed with CUDA-Q Logical:

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: from pathlib import Path
   :end-before: # %%
```

### Configure the experiment

The parameter cell controls the experiment size and where noise occurs:

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: distance = 3
   :end-before: # %%
```

- `distance` sets the code size; distance three uses nine data qubits.
- `rounds` counts stabilizer rounds, including preparation's. For
  `rounds = 3`, the sequence is preparation, two memory rounds, and logical-Z
  readout.
- `data_noise_kind` chooses `"pauli_channel"` (the default) or
  `"independent_pauli"`.
- `data_pauli_probabilities` supplies the X, Y and Z probabilities per noisy
  data qubit and round. In channel mode they are mutually exclusive
  alternatives; in independent mode each is a separate binary event.
- `noisy_rounds` selects which rounds receive the channel. Round 0 is
  preparation.
- `noisy_data_qubits` restricts the channel to some data qubits; `None` means
  all of them.
- `shots` and `seed` control the optional Stim sampling step. The default
  `shots = 0` skips it.

Stabilizer measurements and readout are ideal; all noise comes from the data
channels. Useful changes include:

- Set `noisy_rounds = (1,)` to apply data noise only before the first memory
  round.
- Set `noisy_data_qubits = (0, 1)` to restrict noise to two data qubits.
- Change `data_pauli_probabilities` to compare symmetric and Z-biased noise.
  The DEM and saved file represent biased channels exactly. Keep `shots = 0`
  for categorical laws that lack a supported exact factorization. Biased
  independent errors can be sampled directly.
- Increase `distance` or `rounds` to change the experiment size.

### Select the gadget contracts

The DEM uses the same three recipe gadgets and contracts as the Stim tutorial:

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: implementation = surface.definitions(distance)
   :end-before: # %%
```

Each contract declares a gadget's detectors, its incoming and outgoing virtual
syndromes, and, for readout, the logical observable. The Stim tutorial explains
these rules for the surface gadgets in
[Describe which results signal errors](stim-emission.md#describe-which-results-signal-errors).
To use a gadget of your own, put its contract in the sequence; see
[Declare a contract](../reference/detector-contracts.md#declare-a-contract).

### Choose where faults occur

Faults are inserted at **sites** of each gadget's Clifford projection, the
list of physical instructions in its realization. A fault takes effect
immediately *after* the instruction with the given `site_id`. The empty site
`""` means the gadget's input boundary, before its first instruction.

`derive_edem_chain` calls a **fault factory** once for each occurrence, that
is, each position in the contract sequence. The factory receives the
occurrence index, the contract, and the projection, and returns that
occurrence's complete fault set:

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: def memory_faults(
   :end-before: # %%
```

The factory finds each gadget's first stabilizer check (`MPP`) and inserts the
noise just before it:

- In preparation, the noise goes after the reset, so the reset does not erase
  it.
- In a memory round, the check is the first instruction, so the noise goes at
  the input boundary.
- Readout receives no faults.

`pauli_channel` adds one channel per data qubit. Its X, Y, and Z alternatives
are mutually exclusive, and each one becomes a **fault indicator**, a column
of the DEM that is 1 when that fault occurs. With the defaults, there are
9 data qubits × 3 alternatives × 3 noisy rounds = 81 fault indicators.

With `data_noise_kind="independent_pauli"`, the factory instead uses
`pauli_error` for each supplied X, Y and Z rate. Several events can fire on
the same qubit. The same numeric rates therefore describe a different noise
model from mutually exclusive channel alternatives.

For example, the default channel has total depolarizing probability `p`:
its X, Y and Z alternatives each have probability `p / 3`. To represent
that same channel with independent mechanisms, use `factorize_dem`, which
transforms the probabilities. Merely choosing independent mode with three
rates of `p / 3` does not perform that conversion.

For the standard noise policy, you can skip the factory. Pass
`noise=StandardDepolarizingNoise(...)` and per-occurrence `depolarizations=` to
`derive_edem_chain` instead, using the same placements as `compiler.emit_stim`.
The two styles can't be combined. To insert other faults, such as measurement
flips or correlated errors, see [Specify faults](#specify-faults).

### Derive and compose the EDEMs

Pass the contracts and the factory to `derive_edem_chain`, then project the
result:

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: composed = cql.analysis.derive_edem_chain(
   :end-before: # %%
```

`derive_edem_chain` derives one EDEM for each distinct pair of gadget and
fault set. Here the two memory rounds receive identical faults, so they share
one derived EDEM. Composition then gives every occurrence its own fault
indicators, so faults in different rounds stay independent. Because the chain
starts with a preparation and ends with a readout, it is closed, and
`edem.project_DEM` turns it into a DEM.

### Inspect the DEM

<!--
% invisible-code-block: python
%
% profiles, projected = load_ql_example(
%     "preview/logical/examples/gadgets/03_custom_noise.py", "profiles",
%     "projected")
-->

The projected DEM groups its detectors and fault indicators by occurrence:

```python
assert projected.inputs == projected.outputs == []
assert projected.detectors == [4, 8, 8]
assert projected.observables == [1]
assert [fault.size for fault in projected.faults] == [27, 27, 27]
```

- Empty `inputs` and `outputs` mean the DEM is closed.
- The 4 + 8 + 8 detectors are the same 20 described in the Stim tutorial's
  [Read the exported circuit](stim-emission.md#read-the-exported-circuit).
- Each noisy occurrence contributes 27 fault indicators. Readout has none.

`apply` shows the effect of any combination of faults. Indicator 0 is the X
alternative on data qubit 0 before the first round:

```python
x_error_on_qubit_0 = [1] + [0] * 80
flips = projected.apply(x_error_on_qubit_0)
assert [i for i, bit in enumerate(flips[:20]) if bit] == [0]
assert flips[20:] == [1]
```

This fault fires detector 0, the first-round check `Z0*Z1*Z3*Z4`, and flips the
logical-Z observable. Indicator 2, the Z alternative on the same qubit, flips
nothing, because the X-type checks only set a baseline in the first round.

### Save and reload the DEM

Save the projected DEM to `memory-edem/memory.edemb`:

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: output = Path(output)
   :end-before: # %%
```

The file keeps each Pauli channel exactly as specified, without approximating it
as independent errors. Loading it requires only `cudaq_edem`, with no gadget
definitions or CUDA-Q Logical installation:

```python
from pathlib import Path
from cudaq_edem import DEM

reloaded = DEM.from_bytes(Path("memory-edem/memory.edemb").read_bytes())
assert reloaded.to_bytes() == projected.to_bytes()
```

### Sample the DEM

The script's last cell converts the projected DEM to a Stim DEM and samples it.
To enable it, install Stim and set `shots` to a positive number, such as `100`:

```bash
python3 -m pip install 'stim>=1.16,<2'
```

```{eval-rst}
.. literalinclude:: ../../../examples/gadgets/03_custom_noise.py
   :language: python
   :start-at: if shots:
```

Stim samples independent errors, so the conversion takes three steps:

1. `factorize_dem` preserves independent groups and replaces supported Pauli
   channels with independent errors that
   have exactly the same distribution.
2. `coalesce_dem_columns` merges errors that flip the same detectors and
   observables.
3. `to_stim_dem` formats the result as a `stim.DetectorErrorModel`.

The exact factorization exists for uniform one- and two-qubit Pauli channels,
with total error probability up to `3/4` and `15/16`, respectively. Other
channels, such as the Z-biased example, make `factorize_dem` raise
`ValueError`. DEMs with postselection can't be converted.

Each shot reports which detectors fired and whether the logical-Z observable
flipped. These counts are uncorrected; to estimate a logical error rate after
correction, pass the Stim DEM to a decoder.

You can also load the saved file directly in CUDA-Q QEC and evaluate it there.
Support for EDEM files is being added in
[NVIDIA/cudaq-qec#868](https://github.com/NVIDIA/cudaq-qec/pull/868).

<!-- TODO: Replace the pull-request link with the CUDA-Q QEC documentation URL
once NVIDIA/cudaq-qec#868 is merged. -->

## Going further

### Specify faults

A `FaultSet` lists faults explicitly. Each fault is placed at a site from
`projection.instructions[i].site_id` and takes effect immediately after that
instruction. It must target a carrier that is live at that point. Site IDs
belong to a fixed realization, so obtain a new projection after rewriting the
circuit.

Besides Pauli errors, a **record flip** inverts a recorded measurement bit
without adding a physical error. This example flips a memory round's first
check result and adds an X error after its last check:

```python
round_profile = profiles[1]
round_build = cql.compile(round_profile)
round_projection = cql.compiler.project_clifford(
    round_build, gadget=round_profile.gadget.name)
last_check_site = round_projection.instructions[-1].site_id
data_carrier = round_projection.interface.inputs[0].data_carriers[0]
faults = FaultSet().record_flip(round_projection.interface.measurements[0].record, 0.01)
faults = faults.pauli_error(last_check_site, data_carrier, "x", 0.02)
noisy_round_edem = edem_from_gadget(
    round_profile.gadget, contract=round_profile, faults=faults)
```

The two faults affect the output boundary differently. The record flip changes
the outgoing virtual syndrome `ΔV` without leaving a physical error, so `S`
does not change. The late X error changes `S` without changing `ΔV`, because no
later check in this gadget measures it.

Faults can be combined in several ways:

- **Independent faults.** Faults outside a group are independent. Each has
  its own indicator, even when two faults have identical effects.
- **Mutually exclusive alternatives.** `FaultSet.pauli_channel`, `depolarize1`,
  and `depolarize2` keep each alternative as a separate indicator, and at most
  one alternative occurs.
- **Correlated events.** An `ElementaryFault` can group several
  `PauliInsertion` values and record flips into one indicator.

Probabilities must be finite and in `[0, 1]`, and mutually exclusive
alternatives must sum to at most one. Fault column `i` corresponds to
`faults.faults[i]`. The packed EDEM doesn't store fault sources, so keep the
ordered fault set if you need to map columns back to faults.

The workflow supports stabilizer codes with `r = 0` (no gauge qubits), Clifford
operations, static calls and repeats, Pauli errors, and record flips. Erasures,
subsystem codes, dynamic feedback, and non-Clifford operations are
unsupported.

### Derive EDEMs stage by stage

`derive_edem_chain` packages a sequence of steps you can also run yourself:
derive each gadget's EDEM with its contract and noise policy, then compose the
results:

```python
import cudaq_edem as edem

prep_profile, round_profile, *_, readout_profile = profiles
noise = cql.compiler.StandardDepolarizingNoise()


def gadget_edem(profile):
    return cql.analysis.edem_from_gadget(
        profile.gadget, contract=profile, noise=noise)


round_edem = gadget_edem(round_profile)
chain = edem.compose_chain([
    gadget_edem(prep_profile), round_edem, round_edem,
    gadget_edem(readout_profile)
])
assert sum(edem.project_DEM(chain).detectors) == 20
```

The `noise=` argument applies the same noise policy as `compiler.emit_stim`.
Use `faults=` with your own `FaultSet` to describe other faults, obtaining a
Clifford projection first when you need instruction sites or record indices.
`compose_chain` supports serial chains in which adjacent boundaries use the
same code presentation, meaning the same code and stabilizer ordering. Call
`project_DEM` only once every encoded boundary is closed.

### Emit a decoder configuration

The same chain can be compiled for the CUDA-Q QEC decoding server.
`cql.decoding.emit_task_graph` takes the contracts and noise arguments of
`derive_edem_chain` and writes a directory:

<!--
% invisible-code-block: python
%
% memory_faults = load_ql_example(
%     "preview/logical/examples/gadgets/03_custom_noise.py", "memory_faults")
-->

```python
import tempfile

plan = cql.decoding.emit_task_graph(profiles,
                                    tempfile.mkdtemp(),
                                    fault_factory=memory_faults,
                                    decoder="single_error_lut")
task, = plan.tasks
assert len(task.detectors) == len(task.checks) == 20
assert (plan.measurement_count, task.measurement_count) == (25, 24)
assert plan.observables == ((24,),)
```

- `decoders.yaml` is a configuration for `decoding_server --config`. It holds
  one `single_window` task-graph node around the named decoder plugin, with
  the projected DEM as flat matrices: each fault's detector and observable
  responses, its probability, and the measurements that form each detector.
- `program.json` and one packed EDEM per distinct gadget describe the program
  independently of how decoding is split: the occurrences in order, their
  measurements, and their detector rows. They suffice to regenerate the
  configuration.

The DEM is factorized exactly and its equal columns are merged, as for
sampling. Choose a decoder that accepts the result. A matching decoder needs
every fault to flip at most two detectors; some faults in this chain flip
four.

Send each shot's measurements in the order of the exported Stim circuit's
measurement record: by occurrence, then by measurement within the gadget. The
server reads the first `task.measurement_count` of them. Here that is 24 of
25, because the final logical readout belongs to no detector. Each row of
`plan.observables` lists the measurements whose parity is a raw observable
value; XOR it with the server's correction. If `plan.constant_measurement` is
set, the stream carries a constant one at that index, like `MPAD 1` in the
Stim export.

`cql.decoding.monolithic` returns the same plan without writing files, and
`cql.decoding.to_qec_config` formats its configuration text.

#### Describe a program on several code blocks

A chain acts on one code block. A program on several blocks lists its
occurrences in stream order as pairs of a contract and the blocks it acts on.
A block passes from the occurrence that last produced it to the next that
consumes it; a gadget with no input port prepares its blocks, and one with no
output port destroys them. Here two surface patches are prepared, extracted
once, coupled by a transversal CX and read out:

```python
from cudaq.logical.architectures import surface

recipe = surface.interleaved_nz_definitions(3)
prepare, extract, read = map(
    surface.gadget_contract,
    (recipe.prepare_zero, recipe.syndrome_extraction,
     recipe.measure_z_with_syndrome))
gate = surface.gadget_contract(surface.definitions(3).transversal_cx)
calls = [(prepare, (0,)), (prepare, (1,)), (extract, (0,)), (extract, (1,)),
         (gate, (0, 1)), (read, (0,)), (read, (1,))]

program = cql.decoding.emit_program(calls, tempfile.mkdtemp())
assert [(o.layer, o.blocks) for o in program.occurrences
       ] == [(0, (0,)), (0, (1,)), (1, (0,)), (1, (1,)), (2, (0, 1)),
             (3, (0,)), (3, (1,))]
assert program.tasks == () and len(program.observables) == 2
```

`cql.decoding.emit_program` writes `program.json` and the packed gadget EDEMs
only. Each occurrence carries its blocks and its layer, which is one more
than the latest layer on its blocks. No decoder problem is composed and no
decoder configuration is written: a composer builds the DEM of any decoding
window from these files. `cql.compiler.emit_stim` exports the matching Stim
circuit from the same pairs, with observables numbered by occurrence, and
`cql.compiler.resolve_program` returns the carrier and measurement layout
both share.

#### Decode a program in windows

A decoding window is a small detector error model and the part of it that
the window answers for. It has `checks`, the columns that flip each of its
rows; `priors`, the probability of each column; `committed`, the number of
leading columns it answers for; and `logical`, what those columns do to its
logical rows. It names nothing of a program. A placed window binds it: the
program detector of each row, the program observables that each logical row
flips, and the program faults that each column stands for. A window registry
holds the distinct windows and their placements. The order in which windows
are decoded and what one hands to another are not in it; a task graph derives
them.

`cql.decoding.WindowRegistry` also builds windows from the gadget EDEMs of a
plan of `program_only`. Such a window is described as a small diagram of
gadget EDEMs, its parts, wired as the program wires them. Each part lies in
a zone of the window: `commit`, or a buffer, which the window reads but
does not answer for. A `buffer` is outgoing: its faults are columns the
window does not commit, and what the window commits may reach into it. An
`incoming-buffer`,
used under the `by-source` rule, is a part whose faults other windows commit
first; they are not columns, and what they do arrives as a delta. Each open
code bundle of the diagram is a port, rough or smooth. A rough port leads to
something the window does not know; a smooth port leads to something other
windows decide first. The kind of a port says what is done with a fault that
straddles it when the window is built, and is apart from buffers: a port of
either kind may lie next to a commit part. The window's rows are the
detectors of its parts, except those that compare with a measurement from
before the window, and its
columns are the faults of its parts that flip a row. A commit rule decides
which columns the window commits: `by-detector` commits a column that flips a
detector of a commit part, and `by-source` commits the faults of the commit
parts.

Here a memory of eleven layers is split into three sliding windows. The first
commits the preparation and three rounds, the next three more rounds, and the
last three rounds and the readout. Toward a rough port each keeps three
rounds of buffer. A later window starts with the last round that the window
before it commits, which has no rows and is there for its faults:

```python
import json

noise = cql.compiler.StandardDepolarizingNoise(
    after_clifford_depolarization=.001,
    before_measure_flip_probability=.002,
    after_reset_flip_probability=.003)
memory = cql.decoding.program_only([(prepare, (0,))] + [(extract, (0,))] * 9 +
                                   [(read, (0,))],
                                   noise=noise)
start, middle, end = (memory.occurrences[i].edem for i in (0, 1, 10))

registry = cql.decoding.WindowRegistry(memory)
first = registry.window([(start, "commit")] + [(middle, "commit")] * 3 +
                        [(middle, "buffer")] * 3)
later = registry.window([(middle, "buffer")] + [(middle, "commit")] * 3 +
                        [(middle, "buffer")] * 3,
                        past="smooth")
last = registry.window([(middle, "buffer")] + [(middle, "commit")] * 3 +
                       [(end, "commit")],
                       past="smooth")
registry.place(first, range(0, 7))
registry.place(later, range(3, 10))
registry.place(last, range(6, 11))
assert registry.check() == (frozenset(), frozenset({0}), frozenset({1}))

window, structure = registry.windows[later], registry.structures[later]
assert len(window.checks) == 6 * 8 and window.committed < window.columns
assert [(port.label, port.kind) for port in structure.ports
       ] == [("past[0]", "smooth"), ("future[0]", "rough")]
assert structure.logical_rows == (("wire", 3, 0, 0), ("wire", 3, 0, 1))
assert registry.structures[last].logical_rows == (("observable", 4, 0),)

placed = registry.placed[1]
assert placed.detectors[0] == 28 and len(placed.detectors) == 6 * 8
assert placed.observables == ((0,), ())
assert len(placed.faults) == window.columns

# The window's rows as parities of its own measurements, which the placement
# names in the program.
local, constant = registry.detector_maps[later][0]
assert sorted(placed.measurements[m] for m in local
             ) == sorted(memory.occurrences[4].detectors[0])
```

`registry.window` takes `(edem, zone)` pairs, which form a chain unless
`wires` lists `(part, output bundle, part, input bundle)` for a part on
several code blocks; `past` and `future` give the kinds of the ports, and
`rule` names the commit rule. It builds each distinct window once and raises
if the commit rule refuses a column, for example where a window needs more
buffer. How a window was built is kept beside it and is not part of it:
`registry.structures` has the parts, wires, ports and rule, with the detector
`(part, detector)` of each row and the meaning of each logical row, and
`registry.decompositions` has the faults `(part, fault)` of each column.
`registry.place` names the occurrence of each part and works out the
placement from them, so a window can be placed many times. A window made in
another way is appended to `registry.windows`, and a
`cql.decoding.PlacedWindow` for it to `registry.placed`.

A registry may also hold a detector map per window, in
`registry.detector_maps`: each row of the window as a parity
`(measurements, constant)` of measurements that are numbered within the
window. A placement names the program measurement of each in its
`measurements`. `registry.place` writes both, numbering the measurements of
the window's parts in order, so the map is stated once however often the
window is placed. A task can then find the detector values of a placed
window from that window's measurements alone. The maps are optional: a
window made in another way may go without, and they are written to the file
only when every window has one.

`registry.check` compares the placed windows with the detector error model
of the program.
It first raises unless the registry is well formed: a window commits no more
columns than it has and its rows name its columns, a placement binds every
row, logical row and column, a fault is in at most one column of a
placement, a committed column names at least one fault, and a detector map
gives, through each placement's measurements, the program's parity of each
detector. Writing the registry makes the same test. It then raises unless
every fault that flips a detector is committed by exactly one placed window,
every column does in the program what the window says, and a committed
column does nothing else. It returns, for each placement, the
placements whose committed faults it must hear about before it is decoded: a
fault that flips one of its rows without being one of its columns is
committed by one of them.

Two columns of a window that flip the same rows look alike to a decoder,
which picks one by its prior. `registry.check` accepts them only where the
choice changes nothing, and raises in two cases:

- Both are committed and flip different observables of the program. The
  logical result would depend on the decoder's choice.
- One is committed and the other is not, and the other does something else
  in the program: it flips a detector outside the window or other
  observables, or it names no fault. What the window commits would depend on
  the decoder's choice.

The message names the placed window, the two columns, the program detectors
of their rows, and what the second column does beyond them, for example:

```text
placed window 0: columns 792 and 846 flip the same rows (detectors [56] of
the program), but column 792 is committed and column 846 is not, and column
846 also flips detectors [72] outside the window and flips observables [],
where column 792 flips []. A decoder cannot tell them apart, so what the
window commits would depend on which one it picks. Give the window rows
that tell them apart, or commit both or neither
```

More buffer gives the window the rows that tell the two apart. The
`by-detector` rule does not commit a fault whose only rows lie in a buffer,
so it avoids the second case; `by-source` can run into it, as it does here
before a transversal CX with one round of buffer. A column that is not
committed and does in the program exactly what a committed one does is the
same event under another name, and is accepted.

A column that is not committed may name no fault of the program. It stands
for what the window does not know, such as a neighbor that is not placed
yet, and `registry.check` takes its prior as given instead of comparing it
with the program.

A placement settles a detector if it reads it and commits every one of its
columns that flips it. Whatever else flips the detector reaches that
placement as a delta, so the committed parts of all estimates add up to the
detector's value once every window has explained its syndrome. A placement
waits only for the placements that commit a fault which flips a detector it
settles and which is not among its columns. A detector it does not settle
it can explain with a column it does not commit, so it does not wait for
what flips that one.
`registry.check` raises if a detector is left that no placement settles, and
`registry.unsettled()` lists them. Windows that are decoded without waiting
for each other leave such detectors where they overlap, and a residual may
remain there; `registry.check(zero_residual=False)` accepts them.

`cql.decoding.emit_windows` checks the registry, writes the program bundle as
`emit_program` does, and writes `windows.json` beside it:

```python
directory = tempfile.mkdtemp()
data = json.loads(cql.decoding.emit_windows(registry, directory).read_text())
assert data["schema"] == "cudaq.logical.window-registry/v1"
assert set(data["windows"][later]
          ) == {"checks", "priors", "logical", "committed"}
assert set(data["placed"][1]) == {
    "window", "detectors", "observables", "faults", "measurements"
}
assert len(data["detector_maps"]) == len(data["windows"])

program = data["program"]
measurements, constant = program["detectors"][28]
assert not constant
assert measurements == sorted(memory.occurrences[4].detectors[0])
```

`windows.json` has the schema `cudaq.logical.window-registry/v1`. Each entry
of `windows` is one window. Windows that are equal, with equal detector maps
if those are written, are written once, so a window's index in the file may
differ from its index in `registry.windows`; each placement keeps its own
binding:

- `checks` has one list of columns per row: the columns that flip it.
- `priors` has one probability per column.
- `committed` is the number of columns the window answers for; they come
  first.
- `logical` has, per logical row, the committed columns that flip it.

Each entry of `placed` names a `window` and binds it: `detectors` has the
program detector of each row, `observables` the program observables that a
flip of each logical row flips, and `faults` the program faults that each
column stands for; a fault is in at most one column, and only a column
that is not committed may have none. `detector_maps` is
optional. If present it has one entry per window, in the order of `windows`:
per row, `[measurements, constant]` over measurements numbered within the
window, and each entry of `placed` then has `measurements`, the program
measurement of each. `program` has what a task graph needs of the program:
`measurement_count`, `detector_count`, `observable_count` and `fault_count`;
the measurement maps `detectors` and `observables`, which give each detector
and the raw value of each observable as `[measurements, constant]`, the
parity of those measurements of the stream, flipped once more if `constant`
is `true`; and `digest`, `sha256:` followed by the SHA-256 of `program.json`,
which ties the two files together.

A task for a placed window takes its rows' values from the program's
detectors, or finds them from its own measurements if the registry has
detector maps, adds the deltas of the placed windows it depends on, decodes, and
hands on what its committed columns do to its rows. A flip on a logical row
reaches the program observables that `observables` lists; here the first
logical coordinate of the wire leaving the later window's commit parts
reaches the readout's observable, and the second reaches none.

Every window here is placed before the program runs. Choosing and placing
windows while a program runs, for a program that branches on a decoded
result, comes later. A window already names nothing of a program; what is
missing is a placement made per shot, a check at each cut in place of the
check against the whole program, and a delta handed over as the state of a
code-bundle wire, which needs no detector numbering that both windows share.

### Column arithmetic and component-owned windows

Derived plans include optional `fault_sources` in `program.json`, indexed by
model, fault port and indicator. The original source ID, insertions, record
flips, probabilities and exclusive groups belong to the model definition.
An occurrence instantiates its own draw. Imported EDEMs can use their native
fault coordinates without this table.

A `MechanismRef` identifies an occurrence, port and indicator. Its `group`
field identifies the original exclusive law when exact factorization supplied
the independent mechanism. In that case the reference traces the response
to the law group; it cannot identify which physical alternative fired.
Monolithic graph export writes `column-map.json` in occurrence/port/indicator
order, with the final decoder column for each mechanism and null for a
discarded mechanism. Open gadget factorization checks every fault response
that can leave the gadget, including its virtual, syndrome and logical outputs.


After exact factorization, a decoder mechanism is one Bernoulli draw with probability `p` and a
binary column of detector and observable flips. Two operations on columns
use different probability rules.

* **Merge independent faults with the same projected effect.** An odd number
  of occurrences gives that effect. For two independent priors the merged
  prior is `p * (1 - q) + q * (1 - p)`. The v1 builder merges columns only
  within the same commitment decision and projected effect.
* **Decompose one fault.** All components occur on the same draw. Their
  detector supports XOR to the parent detector support, and their observable
  supports XOR to the parent observable support. A coordinate may occur in
  two components and cancel. The grouped event carries the parent's one
  prior. Treating its components as independent during decoding is a
  separate decoder approximation.

`emit_windows` uses whole-fault commitment (v1). For component ownership,
`emit_component_windows(plan, directory, windows=..., components=...,
decomposition="...")` writes the proposed v2 handoff in program-observable
coordinates. Supply a mapping from a `MechanismRef` obtained from
`plan.mechanisms(occurrence)` to an ordered tuple of
`FaultComponent(detectors, observables)` in program coordinates. Every
unlisted fault with a nonempty effect retains its original column as component
zero. The caller supplies each `ComponentWindow(detectors, owns)`, with its
ordered detector IDs and owned `(fault, component_ordinal)` pairs.

For example, a parent that flips `D0 D1` may be decomposed into `D0 L0` and
`D1 L0`. If different windows own the two components, each has one potential
`L0` correction. The two cancel when both are selected. Each owner must see
all detectors of its component. Other windows can use a component's visible
detectors as evidence. Only its owner carries the observable effect.
The producer checks ownership against the composed program and records
occurrence, occurrence-local fault index and ordinal in the handoff. Window
results combine by XOR with no residual-delta dependency.

### Contract checks during derivation

`edem_from_gadget` checks the contract against the realization before deriving
an EDEM. Declared detectors must be zero without faults, and outgoing virtual
syndromes must match the measured stabilizers. The contract must also account
for every deterministic measurement relation. An inconsistent or incomplete
contract is rejected.

Compilation materializes the authored declarations; it does not establish
their correctness. EDEM derivation checks the detector contract, but does not
prove the gadget's intended logical action. Use
[`cql.gadgets.verify_gadget`](../reference/detector-contracts.md#verify-a-contract-and-the-logical-action)
to check both the contract and supported logical behavior.
