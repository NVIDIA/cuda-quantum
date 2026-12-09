# cudaq-gadgets

## Layout

The project is three libraries:

- `cudaq-gadgets-definitions` (internal): Pauli strings through noise models.
- `cudaq-gadgets-analysis` (user API): verification and EDEM generation.
- `cudaq-gadgets-frontend` (user API): the C ABI version, for now.

All three keep the `cudaq::gadgets` namespace and `cudaq/gadgets/` include
prefix. The definitions use `camelCase` functions and variables (MLIR style); the
analysis and frontend use snake_case (user API style). Each component depends
only on those above it.

| Component | Headers | Sources | Contents |
| --- | --- | --- | --- |
| `core` | [Core.h](frontend/include/cudaq/gadgets/Core.h) | [Core.cpp](frontend/lib/Core.cpp) | C ABI version |
| `pauli` | [Pauli.h](definitions/include/cudaq/gadgets/Pauli.h) | [Pauli.cpp](definitions/lib/Pauli.cpp) | Dense and sparse Pauli strings |
| `utils` | [Utils.h](definitions/include/cudaq/gadgets/Utils.h) | [Utils.cpp](definitions/lib/Utils.cpp) | Operation payloads, signatures, and wires |
| `circuit` | [circuit/](definitions/include/cudaq/gadgets/circuit/) `Circuit.h` `Standard.h` `Instructions.h` | [circuit/](definitions/lib/circuit/) | Base nodes and circuits; semantic operations and circuits; instruction circuits and sets |
| `codes` | [codes/SubsystemCode.h](definitions/include/cudaq/gadgets/codes/SubsystemCode.h) | [codes/](definitions/lib/codes/) | Subsystem codes |
| `gadget` | [gadget/Gadget.h](definitions/include/cudaq/gadgets/gadget/Gadget.h) | [gadget/](definitions/lib/gadget/) | Gadgets, outcome maps, contracts, and gadget circuits |
| `noise` | [noise/Noise.h](definitions/include/cudaq/gadgets/noise/Noise.h) | [noise/](definitions/lib/noise/) | Stochastic Pauli noise and noise models |
| `analysis` | [analysis/analysis.h](analysis/include/cudaq/gadgets/analysis/analysis.h) | [analysis/](analysis/lib/) | Verification and EDEM generation |

Tests are in [test/](test/).

## Where things are defined

| Structure | Definition |
| --- | --- |
| `Pauli`, `DensePauliString`, `SparsePauliString` | [Pauli.h](definitions/include/cudaq/gadgets/Pauli.h) |
| `QubitKind`, `Signature`, `Wires`, `CliffordImages`, `ConditionalPauli`, `DiagonalUnitary`, `Unitary` | [Utils.h](definitions/include/cudaq/gadgets/Utils.h) |
| `Opcode`, `Payload`, `getSignature`, `toString`, `findOpcode`, `OpcodeNode`, `SemanticCircuit` | [circuit/Standard.h](definitions/include/cudaq/gadgets/circuit/Standard.h); table in [Standard.cpp](definitions/lib/circuit/Standard.cpp) |
| `Node`, `Circuit` | [circuit/Circuit.h](definitions/include/cudaq/gadgets/circuit/Circuit.h) |
| `InstructionNode`, `InstructionCircuit`, `InstructionSet`, `PhysicalInstructionSet` | [circuit/Instructions.h](definitions/include/cudaq/gadgets/circuit/Instructions.h) |
| `PhysicalInstructionDefinition` | [circuit/Instructions.h](definitions/include/cudaq/gadgets/circuit/Instructions.h); signature checks in [Instructions.cpp](definitions/lib/circuit/Instructions.cpp) |
| `SubsystemCode`, `PauliPair` | [codes/SubsystemCode.h](definitions/include/cudaq/gadgets/codes/SubsystemCode.h) |
| `ParityExpr`, `OutcomeMap` | [gadget/Gadget.h](definitions/include/cudaq/gadgets/gadget/Gadget.h) |
| `Gadget`, `GadgetContract`, `GadgetNode`, `GadgetCircuit` | [gadget/Gadget.h](definitions/include/cudaq/gadgets/gadget/Gadget.h); code size checks in [Gadget.cpp](definitions/lib/gadget/Gadget.cpp) |
| `NoiseModel`, `InstructionSetNoiseModel`, `ElementaryFault`, `DiscreteDistribution`, `ProbabilityDistribution`, `StochasticPauliNoise`, `GadgetNoise`, `PhysicalInstructionNoise` | [noise/Noise.h](definitions/include/cudaq/gadgets/noise/Noise.h) |
| `EDEM`, `VerificationResult`, `VerificationReport`, `verify`, `get_edem` | [analysis/analysis.h](analysis/include/cudaq/gadgets/analysis/analysis.h) |

## Differences from the spec

- Wires are single-assignment: each wire ID is defined once and names one
  segment.
- There are no subroutine or repeat nodes.
- Circuits are immutable and carry a signature. A circuit takes its
  signature, boundary wires, and nodes at construction, and throws unless the
  wiring is sound: each node reads outstanding qubits of the right kind and
  defined bits, and defines only new wires; the outstanding qubits at the end
  are exactly the qubit outputs, with the signature's kinds; classical
  outputs are defined bits. `validate()` checks qubit kinds.
- `trace(k)` gives the output that qubit input k reaches, or none if it
  ends.
- A `SemanticCircuit` holds semantic operations (`Opcode`, with payloads). An
  `InstructionCircuit` calls the instructions of a physical instruction set by
  name.
- A `GadgetCircuit` calls gadgets; its qubit wires are code blocks, one per
  input or output code. Code matching between calls is not checked yet.
- Noise is separate from gadgets and instruction sets. Stochastic Pauli noise
  is elementary faults (Paulis on wires, together) with a distribution of
  independent groups, each choosing at most one fault. It attaches to a gadget
  (`GadgetNoise`) or a physical instruction (`PhysicalInstructionNoise`). A
  `NoiseModel` maps a circuit to its noise; `InstructionSetNoiseModel` places
  each instruction's noise at every call to it.

## Checks

Each structure enforces its own contract, so others can rely on it. Checks are
split three ways:

- **Constructors** check shape: sizes and counts, indices and names that
  resolve, uniqueness, and a circuit's wiring.
- **`validate()`** checks content: what values mean, such as probabilities,
  qubit kinds, Pauli algebra, and a code's commutation relations.
- **`verify()`** checks semantics by simulation, such as whether a realization
  implements its logical action.

Constructors throw `std::invalid_argument`; `validate()` returns a `bool`,
so callers decide whether to refuse or throw; `verify()` returns a
`VerificationReport`.

## To do

`verify()` is a stub, as are the spec's other algorithms
(EDEM generation, composition). `TODO` comments in the headers mark what each
structure still needs.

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
