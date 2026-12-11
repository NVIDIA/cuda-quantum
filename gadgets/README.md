# cudaq-gadgets

## Layout

Each component depends only on those above it. Names follow the CUDA-Q user
API style: `snake_case` throughout, types included.

| Component | Headers | Sources | Contents |
| --- | --- | --- | --- |
| `core` | [core.h](include/cudaq/gadgets/core.h) | [core.cpp](lib/core.cpp) | C ABI version |
| `pauli` | [pauli.h](include/cudaq/gadgets/pauli.h) | [pauli.cpp](lib/pauli.cpp) | Dense and sparse Pauli strings |
| `utils` | [utils.h](include/cudaq/gadgets/utils.h) | [utils.cpp](lib/utils.cpp) | Operation payloads, signatures, and wires |
| `circuit` | [circuit/](include/cudaq/gadgets/circuit/) `circuit.h` `standard.h` `instructions.h` | [circuit/](lib/circuit/) | Base nodes and circuits; semantic operations and circuits; instruction circuits and sets |
| `codes` | [codes/subsystem_code.h](include/cudaq/gadgets/codes/subsystem_code.h) | [codes/](lib/codes/) | Subsystem codes |
| `gadget` | [gadget/gadget.h](include/cudaq/gadgets/gadget/gadget.h) | [gadget/](lib/gadget/) | Gadgets, outcome maps, contracts, and gadget circuits |
| `noise` | [noise/noise.h](include/cudaq/gadgets/noise/noise.h) | [noise/](lib/noise/) | Stochastic Pauli noise and noise models |
| `analysis` | [analysis/analysis.h](include/cudaq/gadgets/analysis/analysis.h) | [analysis/](lib/analysis/) | Verification and EDEM generation |

Everything builds into one library, `cudaq-gadgets`. Tests are in
[test/](test/).

## Where things are defined

| Structure | Definition |
| --- | --- |
| `pauli`, `dense_pauli_string`, `sparse_pauli_string` | [pauli.h](include/cudaq/gadgets/pauli.h) |
| `qubit_kind`, `signature`, `wire_id`, `get_unique_wire`, `wires`, `clifford_images`, `conditional_pauli`, `diagonal_unitary`, `unitary` | [utils.h](include/cudaq/gadgets/utils.h) |
| `opcode`, `payload`, `get_signature`, `to_string`, `find_opcode`, `opcode_node`, `semantic_circuit` | [circuit/standard.h](include/cudaq/gadgets/circuit/standard.h); table in [standard.cpp](lib/circuit/standard.cpp) |
| `node`, `circuit` | [circuit/circuit.h](include/cudaq/gadgets/circuit/circuit.h) |
| `instruction_node`, `instruction_circuit`, `instruction_set`, `physical_instruction_set` | [circuit/instructions.h](include/cudaq/gadgets/circuit/instructions.h) |
| `physical_instruction_definition` | [circuit/instructions.h](include/cudaq/gadgets/circuit/instructions.h); signature checks in [instructions.cpp](lib/circuit/instructions.cpp) |
| `subsystem_code`, `pauli_pair` | [codes/subsystem_code.h](include/cudaq/gadgets/codes/subsystem_code.h) |
| `virtual_outcome`, `extended_outcome_parity`, `outcome_map` | [gadget/gadget.h](include/cudaq/gadgets/gadget/gadget.h) |
| `gadget`, `gadget_contract`, `gadget_node`, `gadget_circuit` | [gadget/gadget.h](include/cudaq/gadgets/gadget/gadget.h); code size checks in [gadget.cpp](lib/gadget/gadget.cpp) |
| `noise_model`, `instruction_set_noise_model`, `elementary_fault`, `discrete_distribution`, `probability_distribution`, `stochastic_pauli_noise`, `gadget_noise`, `physical_instruction_noise` | [noise/noise.h](include/cudaq/gadgets/noise/noise.h) |
| `EDEM`, `verification_result`, `verification_report`, `verify`, `get_edem` | [analysis/analysis.h](include/cudaq/gadgets/analysis/analysis.h) |

## Differences from the spec

- Wires are single-assignment: each wire ID is defined once and names one
  segment. Wire IDs are opaque numbers from `get_unique_wire()`, compared
  only for equality.
- There are no subroutine or repeat nodes.
- Circuits are immutable and carry a signature. A circuit takes its
  signature, boundary wires, and nodes at construction, and throws unless the
  wiring is sound: each node reads live qubits (defined, not yet used) and
  defined bits, and defines only new wires; the live qubits at the end
  are exactly the qubit outputs; classical outputs are defined bits.
  `check_legal()` checks each node's content (payloads, called gadgets) and
  qubit kinds, including the signature's kinds at the outputs.
- `trace(k)` gives the output that qubit input k reaches, or none if it
  ends.
- A `semantic_circuit` holds semantic operations (`opcode`, with payloads). An
  `instruction_circuit` calls the instructions of a physical instruction set by
  name.
- A `gadget_circuit` calls gadgets; its qubit wires are code blocks, one per
  input or output code. `check_legal()` checks that each block carries the
  code its consumer expects. Codes are shared objects, compared by pointer:
  create each code once and pass the same `std::shared_ptr` everywhere.
- Outcome maps and contracts use extended outcome parities
  (`extended_outcome_parity`): the XOR of realization outcomes (measured bits,
  by wire), input virtual outcomes (by input code index and generator index),
  and a shift. An outcome map is one parity per logical classical output, in
  order. Output virtual outcomes are not referred to; a contract's output
  syndromes define them by position.
- Noise is separate from gadgets and instruction sets. Stochastic Pauli noise
  is elementary faults (Paulis on wires, together) with a distribution of
  independent groups, each choosing at most one fault. It attaches to a gadget
  (`gadget_noise`) or a physical instruction (`physical_instruction_noise`). A
  `noise_model` maps a circuit to its noise; `instruction_set_noise_model` places
  each instruction's noise at every call to it.

## Checks

Each structure enforces its own contract, so others can rely on it. Checks are
split three ways:

- **Constructors** check shape: sizes and counts, indices and names that
  resolve, uniqueness, and a circuit's wiring.
- **`check_legal()`** checks content: what values mean, such as probabilities,
  qubit kinds, Pauli algebra, and a code's commutation relations.
- **`verify()`** checks semantics by simulation, such as whether a realization
  implements its logical action.

Constructors throw `std::invalid_argument`; `check_legal()` returns a `bool`,
so callers decide whether to refuse or throw; `verify()` returns a
`verification_report`.

## To do

`verify()` is a stub, as are the spec's other algorithms
(EDEM generation, composition). Instruction definitions do not yet answer
port-flag queries (prepared, reset, discarded, inactive).

## Build and test

In-tree, the library builds with CUDA-Q. Gadgets is not one of the default
projects, so add it to the defaults (`cudaq;runtime;python`) and turn its tests
on:

```bash
bash scripts/build_cudaq.sh -c Debug -i -- \
  '-DCUDAQ_ENABLE_PROJECTS=cudaq;runtime;python;gadgets' \
  -DCUDAQ_GADGETS_BUILD_TESTS=ON
```

Then run the tests:

```bash
build/gadgets/test/gadgets_core_test
build/gadgets/test/gadgets_circuit_test
build/gadgets/test/gadgets_codes_test
build/gadgets/test/gadgets_gadget_test
```
