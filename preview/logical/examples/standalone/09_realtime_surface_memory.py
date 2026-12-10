# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Run a P0 rotated-surface memory with in-shot CUDA-Q QEC decoding."""

import argparse

import cudaq
import cudaq.logical as cql
from cudaq.logical.architectures import surface
import cudaq_qec as qec
import cudaq_edem as edem

MEMORY_DECODER = cql.qec.DecoderSpec("surface_memory")


def compile_memory(distance, rounds):
    """Compile a logical-Z memory experiment for a distance-d surface code.

    Return the physical Build consumed by cudaq.run and a tuple of gadget
    contracts in circuit order consumed by decoder_config.
    """

    @cql.program
    def memory() -> bool:
        q = cql.prepare_zero()
        # Preparation and terminal readout each include one extraction.
        for _ in range(rounds - 2):
            q = cql.idle(q, rounds=1)
        return cql.measure_z(q)

    # The recipe bundles the rotated surface code, its qubit coordinates, and
    # three GadgetDefinitions using the interleaved N/Z extraction schedule.
    recipe = surface.interleaved_nz_definitions(distance,
                                                decoder=MEMORY_DECODER)

    # Give the QEC compiler implementations for prepare_zero, idle (one round),
    # and measure_z. The QECArchitecture pairs these link roots with the code's
    # default encoding. The logical program above determines their call order.
    gadgets = (recipe.prepare_zero, recipe.syndrome_extraction,
               recipe.measure_z_with_syndrome)
    architecture = cql.devices.QECArchitecture("surface_memory",
                                               recipe.code.default_encoding,
                                               link_roots=gadgets)

    # DeviceBuilder collects the device description. source_module=None uses
    # this module for definition discovery. add_compute returns a logical
    # region handle with room for the one logical qubit in memory().
    builder = cql.devices.DeviceBuilder("memory_device", source_module=None)
    logical_region = builder.logical.add_compute(capacity=1)
    # Bind that logical region to the surface encoding and its gadgets. The
    # returned QEC region handle identifies the encoded block to place below.
    region = builder.qec.bind(logical_region, architecture=architecture)

    # add_qubits returns a physical resource handle sized for one block,
    # including its data qubits and check ancillas. Physical lowering may
    # use native Clifford gates and computational-basis measurement here.
    qubits = builder.physical.add_qubits(
        recipe.code.block.size,
        native_actions=cql.architecture.physical_actions.clifford_set(),
        native_instruments=(cql.architecture.physical_instruments.MZ,))
    # bind records and returns the QEC-to-physical binding. The builder keeps
    # it so physical lowering can map this block onto those qubits.
    builder.physical.bind(region, to=qubits)
    # Freeze the regions, resources, and bindings into an immutable Device.
    device = builder.build()

    # Lower the P0 logical program to a P2N Build. Its entry protocol now
    # calls the selected surface-code gadget for each logical operation.
    encoded = cql.compile(memory,
                          device=device,
                          pipeline=cql.compiler.pipelines.qec())

    # calls() returns gadget symbols in program order, including repetitions.
    # Look up each GadgetDefinition to get its GadgetContract, which describes
    # its code boundaries, detectors, and logical observables. EDEM needs one
    # contract per call. For four rounds the two middle calls use the same
    # extraction contract twice.
    by_name = {g.name: g for g in gadgets}
    entry = encoded.definitions[encoded.root.symbol]
    contracts = tuple(
        surface.gadget_contract(by_name[name]) for name in entry.calls())

    # Map the same encoded circuit to the device's qubits and native operations.
    # The resulting P3 Build carries the physical circuit that cudaq.run executes.
    physical = cql.compile(encoded,
                           device=device,
                           pipeline=cql.compiler.pipelines.physical())
    return physical, contracts


def decoder_config(contracts, p_cnot, *, session_id, decoder="multi_error_lut"):
    """Build the CUDA-Q QEC sparse decoder inputs from the gadget EDEMs."""

    def cx_faults(occurrence, contract, projection):
        faults = cql.analysis.FaultSet()
        for op in projection.instructions:
            if op.kind == "CX":
                for carrier in op.carriers:
                    faults = faults.depolarize1(op.site_id, carrier, p_cnot)
        return faults

    chain = cql.analysis.derive_edem_chain(contracts, fault_factory=cx_faults)
    independent = edem.factorize_dem(edem.project_DEM(chain))
    model, _ = edem.coalesce_dem_columns(independent)
    # Coalescing consolidates the fault columns and each output port kind.
    faults, = model.faults
    prior, = faults.groups
    checks = [[] for _ in range(sum(model.detectors))]
    observables = [[] for _ in range(sum(model.observables))]
    outputs = {
        edem.PortKind.DETECTOR: checks,
        edem.PortKind.OBSERVABLE: observables
    }
    for block in model.blocks:
        rows = outputs[block.output.kind]
        for row, fault in block.matrix.entries:
            rows[row].append(fault)

    config = qec.decoder_config()
    config.id = session_id
    config.type = decoder
    config.block_size = faults.size
    config.syndrome_size = len(checks)
    # H and O share fault columns with the prior. Each row lists the faults
    # that flip that detector or logical observable. D uses a different set
    # of columns indexed by the raw measurement records in circuit order.
    config.H_sparse = qec.d_sparse(checks)
    config.O_sparse = qec.d_sparse(observables)
    config.error_rate_vec = list(prior.probabilities)
    config.D_sparse = qec.d_sparse(
        cql.compiler.detector_record_indices(contracts))
    if decoder == "multi_error_lut":
        config.decoder_custom_args = {"lut_error_depth": 2}
    elif decoder == "nv-qldpc-decoder":
        config.decoder_custom_args = {"use_sparsity": True, "use_osd": True}
    else:
        raise ValueError(f"Unsupported memory decoder {decoder!r}")
    result = qec.multi_decoder_config()
    result.decoders = [config]
    return result


def run(args):
    if args.target == "quantinuum":
        options = {"machine": args.machine, "extra_payload_provider": "decoder"}
        if args.project:
            options["project"] = args.project
        if args.max_cost is not None:
            options["max_cost"] = args.max_cost
        options["max_qubits"] = 2 * args.distance**2 - 1
        cudaq.set_target("quantinuum", emulate=args.emulate, **options)
    else:
        cudaq.set_target("stim")
    cudaq.set_random_seed(args.seed)
    physical, contracts = compile_memory(args.distance, args.rounds)
    # The memory recipe uses one stream. Configure its model at the ID
    # assigned to that stream in the executable.
    session_id = physical.decoder_sessions[MEMORY_DECODER.name]
    configuration = decoder_config(contracts,
                                   args.p_cnot,
                                   session_id=session_id,
                                   decoder=args.decoder)
    kwargs = {}
    if args.target == "stim" and not args.noiseless:
        noise = cudaq.NoiseModel()
        noise.add_all_qubit_channel("x",
                                    qec.TwoQubitDepolarization(args.p_cnot),
                                    num_controls=1)
        kwargs["noise_model"] = noise
    try:
        if qec.configure_decoders(configuration) != 0:
            raise RuntimeError(
                "CUDA-Q QEC could not configure the memory decoder")
        bits = cudaq.run(physical, shots_count=args.shots, **kwargs)
    finally:
        qec.finalize_decoders()
    if len(bits) != args.shots:
        raise RuntimeError(
            f"Expected {args.shots} logical readouts, got {len(bits)}")
    return sum(bits)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",
                        choices=("stim", "quantinuum"),
                        default="stim")
    parser.add_argument("--decoder",
                        choices=("multi_error_lut", "nv-qldpc-decoder"),
                        help="CUDA-Q QEC decoder for the selected target")
    parser.add_argument("--emulate",
                        action="store_true",
                        help="Run Quantinuum QIR locally")
    parser.add_argument("--machine", help="Quantinuum device name")
    parser.add_argument("--project",
                        help="Quantinuum project for a remote submission")
    parser.add_argument("--max-cost",
                        type=int,
                        help="Maximum cost for a remote submission")
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--rounds",
                        type=int,
                        help="Total extractions (defaults to distance)")
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--p-cnot", type=float, default=.001)
    parser.add_argument("--noiseless",
                        action="store_true",
                        help="Disable local Stim shot noise")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.rounds is None:
        args.rounds = args.distance
    if args.distance < 3 or args.distance % 2 == 0 or args.rounds < args.distance:
        parser.error("use an odd distance >= 3 and at least distance rounds")
    if args.shots < 1 or not 0 < args.p_cnot < .75:
        parser.error("shots must be positive and p-cnot must be in (0, .75)")
    if args.max_cost is not None and args.max_cost < 1:
        parser.error("--max-cost must be positive")
    if args.target == "stim":
        if args.emulate or args.machine or args.project or args.max_cost is not None:
            parser.error(
                "--emulate, --machine, --project and --max-cost require --target quantinuum"
            )
    else:
        if args.noiseless:
            parser.error("--noiseless applies to local Stim shot noise")
        args.machine = args.machine or ("Helios-1SC"
                                        if args.emulate else "Helios-1E")
        if not args.emulate:
            if args.machine.startswith("Helios") and args.machine.endswith(
                    "SC"):
                parser.error(
                    "remote Helios syntax checkers do not return shots")
            if not args.project or args.max_cost is None:
                parser.error("supply --project and --max-cost for a remote job")
    if args.decoder is None:
        remote = args.target == "quantinuum" and not args.emulate
        args.decoder = "nv-qldpc-decoder" if remote else "multi_error_lut"
    return args


if __name__ == "__main__":
    args = parse_args()
    failures = run(args)
    print(
        f"Logical Z failures: {failures}/{args.shots} (d={args.distance}, rounds={args.rounds})"
    )
