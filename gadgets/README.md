# cudaq-gadgets

## Layout

Each component depends only on those above it.

| Component | Headers | Sources | Contents |
| --- | --- | --- | --- |
| core | [core.h](include/cudaq/gadgets/core.h) | [core.cpp](lib/core.cpp) | C ABI version |
| utils | [utils.h](include/cudaq/gadgets/utils.h) | [utils.cpp](lib/utils.cpp) | Paulis and operation payloads |
| circuit | [circuit/](include/cudaq/gadgets/circuit/) `circuit.h` `standard.h` `instructions.h` | [circuit/](lib/circuit/) | Base nodes and circuits; semantic operations and circuits; instruction circuits and sets |
| codes | [codes/subsystem_code.h](include/cudaq/gadgets/codes/subsystem_code.h) | [codes/](lib/codes/) | Subsystem codes |
| gadget | [gadget/gadget.h](include/cudaq/gadgets/gadget/gadget.h) | — | Gadgets, outcome maps, contracts, and gadget circuits |
| noise | [noise/noise.h](include/cudaq/gadgets/noise/noise.h) | [noise/](lib/noise/) | Stochastic Pauli noise and noise models |
| analysis | [analysis/analysis.h](include/cudaq/gadgets/analysis/analysis.h) | [analysis/](lib/analysis/) | Verification and EDEM generation |

Everything builds into one library, `cudaq-gadgets`. Tests are in [test/](test/).

## Where things are defined

| Structure | Definition |
| --- | --- |
| `Pauli`, `DensePauliString`, `SparsePauliString`, `QubitKind`, `Signature`, `Wires`, `CliffordImages`, `ConditionalPauli`, `DiagonalUnitary`, `Unitary` | [utils.h](include/cudaq/gadgets/utils.h) |
| `Opcode`, `Payload`, `get_signature`, `to_string`, `find_opcode`, `OpcodeNode`, `SemanticCircuit` | [circuit/standard.h](include/cudaq/gadgets/circuit/standard.h); table in [standard.cpp](lib/circuit/standard.cpp) |
| `Node`, `Circuit` | [circuit/circuit.h](include/cudaq/gadgets/circuit/circuit.h) |
| `InstructionNode`, `InstructionCircuit`, `InstructionSet`, `PhysicalInstructionSet` | [circuit/instructions.h](include/cudaq/gadgets/circuit/instructions.h) |
| `PhysicalInstructionDefinition` | [circuit/instructions.h](include/cudaq/gadgets/circuit/instructions.h); signature tracing in [instructions.cpp](lib/circuit/instructions.cpp) |
| `SubsystemCode`, `PauliPair` | [codes/subsystem_code.h](include/cudaq/gadgets/codes/subsystem_code.h) |
| `ParityExpr`, `OutcomeMap` | [gadget/gadget.h](include/cudaq/gadgets/gadget/gadget.h) |
| `Gadget`, `GadgetContract`, `GadgetNode`, `GadgetCircuit` | [gadget/gadget.h](include/cudaq/gadgets/gadget/gadget.h) |
| `NoiseModel`, `InstructionSetNoiseModel`, `ElementaryFault`, `DiscreteDistribution`, `ProbabilityDistribution`, `StochasticPauliNoise`, `GadgetNoise`, `PhysicalInstructionNoise` | [noise/noise.h](include/cudaq/gadgets/noise/noise.h) |
| `EDEM`, `VerificationResult`, `VerificationReport`, `verify`, `get_edem` | [analysis/analysis.h](include/cudaq/gadgets/analysis/analysis.h) |

## Differences from the spec

- Wires are single-assignment: each wire ID is defined once and names one
  segment.
- There are no subroutine or repeat nodes.
- A `SemanticCircuit` holds semantic operations (`Opcode`, with payloads). An
  `InstructionCircuit` calls the instructions of a physical instruction set by
  index.
- A `GadgetCircuit` calls gadgets; its qubit wires are code blocks, one per
  input or output code. Code matching between calls is not checked yet.
- Noise is separate from gadgets and instruction sets. Stochastic Pauli noise
  is elementary faults (Paulis on wires, together) with a distribution of
  independent groups, each choosing at most one fault. It attaches to a gadget
  (`GadgetNoise`) or a physical instruction (`PhysicalInstructionNoise`). A
  `NoiseModel` maps a circuit to its noise; `InstructionSetNoiseModel` places
  each instruction's noise at every call to it.

## TODO

Construction and validation are TODOs throughout: structures can be built,
but almost nothing checks them, and the spec's algorithms (verification, EDEM
generation, composition) are stubs or missing. `TODO` comments in the headers
mark what each structure still needs.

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
