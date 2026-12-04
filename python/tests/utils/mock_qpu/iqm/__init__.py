# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
import asyncio
import uuid
from typing import Optional
import math
from cmath import exp
from os import environ

# Use IQM Client Tools to verify data structures
import iqm.iqm_client as iqm_client
from fastapi import FastAPI, HTTPException, Request
from contextlib import asynccontextmanager
from pydantic import AliasChoices, BaseModel, Field, StrictStr, model_validator
import numpy as np

# Testing constants
good_access_token = "Bearer good_access_token"

bad_qubits_prx = []
"""
To simulate a QPU with an imperfect calibration this list can be used to
deliberately exclude `prx` gates from the dynamic quantum architecture.
By default 2 qubits are excluded which the integration needs to skip over
in order for tests to succeed. This list can be set at startup by assigning
a list to the environment variable IQM_MOCK_BAD_PRX_GATES. It can also be
extended dynamically at runtime using HTTP requests to endpoints defined below.
"""

bad_cz_gates = []
"""
Similar to `bad_qubits_prx` this lists all the CZ gates which should be removed
from the dynamic quantum architecture to simulate an imperfect calibration.
This list can be set at startup by assigning a list to the environment variable
IQM_MOCK_BAD_CZ_GATES. It can also be extended dynamically at runtime using
HTTP requests to endpoints defined below.
"""

qubits = []

qubit_connectivity = []

computational_resonators = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Once on server start get configuration from the environment.
       Setting the environment variable `IQM_MOCK_BAD_PRX_GATES` with a comma
       separated list of qubit names will remove these qubits from the list
       of qubits with PRX functionality in the dynamic quantum architecture.
       Example: `export IQM_MOCK_BAD_PRX_GATES="QB2,QB5"`

       Setting the environment variable `IQM_MOCK_BAD_CZ_GATES` with a comma
       separated list of qubit name pairs separated by hyphen will remove
       matching cz-gates from the list of gates with CZ functionality in the
       dynamic quantum architecture.
       Example: `export IQM_MOCK_BAD_CZ_GATES="QB1-QB2,QB5-QB6,QB19-QB20"`
    """

    # default quantum architecture on startup
    _generate_quantum_architecture("crystal-20")

    if ("IQM_MOCK_BAD_PRX_GATES" in environ):
        # Allow setting the list of bad PRX gates via environment variable.
        bad_qubits_prx.clear()
        gate_list = environ["IQM_MOCK_BAD_PRX_GATES"]
        _parse_bad_prx_gate_list(gate_list)

    for qb in bad_qubits_prx:
        print(f"Disabled PRX-gate on: {qb}")

    if ("IQM_MOCK_BAD_CZ_GATES" in environ):
        # Likewise a list of bad CZ gates can be given.
        bad_cz_gates.clear()
        gate_list = environ["IQM_MOCK_BAD_CZ_GATES"]
        _parse_bad_cz_gate_list(gate_list)

    _process_bad_cz_gate_list()

    yield


# Define the REST Server App
app = FastAPI(title="IQM Mock QPU Server", version="V1", lifespan=lifespan)


def _parse_bad_prx_gate_list(gate_list: str):
    """Parse the given list and update the global var bad_qubits_prx."""
    for qb in gate_list.split(","):
        qb = qb.strip()
        if qb in qubits and qb not in bad_qubits_prx:
            bad_qubits_prx.append(qb)


def _parse_bad_cz_gate_list(gate_list: str):
    """Parse the given list and update the global var bad_cz_gates."""
    for gate in gate_list.split(","):
        cz_qubits: list[str] = gate.split("-")
        if len(cz_qubits) == 2 and cz_qubits not in bad_cz_gates:
            bad_cz_gates.append(cz_qubits)


def _process_bad_cz_gate_list():
    """Process the global var bad_cz_gates and remove the listed cz-gates from
    the qubit connectivity list."""
    for gate in bad_cz_gates:
        if gate in qubit_connectivity:
            qubit_connectivity.remove(gate)
            print(f"Disabled CZ-gate between: {gate[0]}-{gate[1]}")
        else:
            reverse_gate: list[str] = gate.copy()
            reverse_gate.reverse()
            if reverse_gate in qubit_connectivity:
                qubit_connectivity.remove(reverse_gate)
                print(f"Disabled CZ-gate between: "
                      f"{reverse_gate[0]}-{reverse_gate[1]}")


def _generate_quantum_architecture(qpu: str) -> bool:
    """Generate the quantum architecture description of the specified QPU.
    This populates the global variables 'qubits' and 'qubit_connectivity'."""
    architectures = {
        "crystal-5": [1, 0, 3, 1, 1, -1],
        "crystal-20": [2, 0, 5, 1, 5, 0, 5, 0, 3, -1],
        "crystal-54": [2, 0, 5, 2, 7, 1, 8, 1, 9, 0, 8, -1, 7, 0, 5, -1, 3, -1]
    }
    if qpu not in architectures:
        return False

    qubits.clear()
    qubit_connectivity.clear()
    layout = architectures[qpu]

    # generate the list of two qubit gates
    row_start = 1
    last_row_start = 0
    last_row_length = 0

    for r in range(0, len(layout), 2):
        row_length = layout[r]
        row_offset = layout[r + 1]

        # horizontal
        for qb in range(0, row_length - 1):
            qb1 = row_start + qb
            qb2 = qb1 + 1
            qubit_connectivity.append([f"QB{qb1}", f"QB{qb2}"])

        # vertical
        if last_row_start != 0:
            for qb in range(0, min(last_row_length, row_length)):
                if row_offset >= 0:
                    qb1 = last_row_start + qb
                    qb2 = row_start + row_offset + qb
                else:
                    qb1 = last_row_start - row_offset + qb
                    qb2 = row_start + qb
                qubit_connectivity.append([f"QB{qb1}", f"QB{qb2}"])

        last_row_length = row_length
        last_row_start = row_start
        row_start += row_length

    # generate the list of qubits
    qubit_cnt = row_start - 1
    qubits.extend(f"QB{qb + 1}" for qb in range(qubit_cnt))

    return True


class MockInstruction(iqm_client.Instruction):
    # IQM QDMI uses "locus" and the older IQM client model expects "qubits".
    qubits: tuple[StrictStr,
                  ...] = Field(validation_alias=AliasChoices("qubits", "locus"))

    @model_validator(mode="before")
    @classmethod
    def convert_prx_for_legacy_model(cls, instruction):
        if (not isinstance(instruction, dict) or "locus" not in instruction or
                instruction.get("name") != "prx"):
            return instruction
        args = instruction.get("args")
        if not isinstance(args, dict) or set(args) != {"angle", "phase"}:
            raise ValueError("IQM PRX requires angle and phase in radians")
        if not all(isinstance(value, (float, int)) for value in args.values()):
            raise ValueError("IQM PRX angles must be numeric")
        return {
            **instruction, "args": {
                "angle_t": args["angle"] / math.tau,
                "phase_t": args["phase"] / math.tau
            }
        }


class MockCircuit(iqm_client.Circuit):
    instructions: tuple[MockInstruction, ...]


class MockRunRequest(iqm_client.RunRequest):
    circuits: list[MockCircuit]


class Counts(BaseModel):
    """State histogram"""

    measurement_keys: list[str]
    counts: dict[str, int]


# Keep job artifacts
class Job(BaseModel):
    """Job information"""

    id: str
    status: iqm_client.Status
    result: Optional[iqm_client.RunResult] = None
    counts_batch: Optional[list[Counts]] = None
    metadata: iqm_client.Metadata
    payload: dict


# New job created response
class PostJobsResponse(BaseModel):
    """POST /jobs response"""

    id: str


# Jobs storage
createdJobs: dict[str, Job] = {}


def _contract_einsum(A: np.ndarray, U: np.ndarray, indices: list[int],
                     a_dims: list[int], arity):
    """Unitary operator A acting on the given subsystems of the register,
    multiplied by the full-register propagator U."""
    A = A.reshape(2 * a_dims)
    u_inds = np.arange(2 * arity)

    # some u indexes are contracted and replaced with new indices
    new_inds = np.arange(len(a_dims)) + len(u_inds)
    a_inds = list(new_inds) + indices

    # output indexes are same as input indexes, but with the contracted ones replaced with the new ones
    out_inds = u_inds.copy()
    out_inds[indices] = new_inds

    return np.einsum(A, a_inds, U, u_inds, out_inds)


def _make_phased_rx_unitary_matrix(theta: float, phi: float) -> np.ndarray:
    """Return the unitary matrix for a phased RX gate."""
    cos = math.cos(theta / 2)
    sin = math.sin(theta / 2)
    exp_m = exp(-1j * phi)
    exp_p = exp(1j * phi)
    r_gate = np.array([[cos, -1j * exp_m * sin], [-1j * exp_p * sin, cos]])
    return r_gate


def _make_cz_unitary_matrix() -> np.ndarray:
    """Return the unitary matrix for a CZ gate."""
    CZ = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]])
    return CZ


def _validate_measurements(job: Job, circuit: iqm_client.Circuit) -> bool:
    """Check that the circuit contains measurements"""
    measurements = [
        instruction for instruction in circuit.instructions
        if instruction.name == "measure"
    ]
    if len(measurements) == 0:
        job.status = iqm_client.Status.FAILED
        job.result = iqm_client.RunResult(
            status=job.status,
            metadata=job.metadata,
            message="Circuit contains no measurements",
        )
        createdJobs[job.id] = job
        return False
    return True


def _validate_connectivity(job: Job, circuit: iqm_client.Circuit) -> bool:
    """Check connectivity matches the qpu-architecture"""
    request = job.metadata.request
    qubit_mapping: Optional[dict[str, str]] = None

    if (request.qubit_mapping is not None) and (request.qubit_mapping):
        qubit_mapping = {}
        for sqm in request.qubit_mapping:
            qubit_mapping[sqm.logical_name] = sqm.physical_name

    for instruction in circuit.instructions:
        if instruction.name == "cz":
            qubit_pair = list(instruction.qubits)
            if qubit_mapping is not None:
                qubit_pair[0] = qubit_mapping[qubit_pair[0]]
                qubit_pair[1] = qubit_mapping[qubit_pair[1]]
            reverse_qubit_pair = qubit_pair.copy()
            reverse_qubit_pair.reverse()

            if qubit_pair not in qubit_connectivity \
               and reverse_qubit_pair not in qubit_connectivity:
                # qubit combination not found in architecture -> abort
                job.status = iqm_client.Status.FAILED
                job.result = iqm_client.RunResult(
                    status=job.status,
                    metadata=job.metadata,
                    message="Some circuits in the batch have gates between" +
                    " uncoupled qubits: " + "-".join(qubit_pair),
                )
                createdJobs[job.id] = job
                return False
    return True


def _simulate_circuit(instructions: list[iqm_client.Instruction],
                      shots: int) -> Counts:
    """Simulate the circuit and return bits in each measurement's locus order."""
    sites = sorted({site for inst in instructions for site in inst.qubits})
    positions = {site: axis for axis, site in enumerate(sites)}
    number_of_qubits = len(sites)

    # calculate circuit operator and measure qubits
    dims = [2] * number_of_qubits
    D = np.prod(dims)
    operator: np.ndarray = np.eye(int(D), dtype=complex)
    operator = operator.reshape(2 * dims)

    for instruction in instructions:
        if instruction.name == "prx":
            qubit_position = positions[instruction.qubits[0]]
            r_gate = _make_phased_rx_unitary_matrix(
                float(instruction.args["angle_t"]) * (2.0 * np.pi),
                float(instruction.args["phase_t"]) * (2.0 * np.pi),
            )

            # arity here is `number_of_qubits` because `operator` is an operation over all the qubits
            operator = _contract_einsum(r_gate, operator, [qubit_position],
                                        [2] * 1, number_of_qubits)
        elif instruction.name == "cz":
            control_qubit_position, target_qubit_position = (
                positions[qubit] for qubit in instruction.qubits)
            cz_gate = _make_cz_unitary_matrix()

            # arity here is `number_of_qubits` because `operator` is an operation over all the qubits
            operator = _contract_einsum(
                cz_gate,
                operator,
                [control_qubit_position, target_qubit_position],
                [2] * 2,
                number_of_qubits,
            )
        else:
            continue

    operator = operator.reshape((D, D))

    # The initial state is |0...0>, so the final state is the first column.
    measurements = [inst for inst in instructions if inst.name == "measure"]
    columns = [positions[site] for inst in measurements for site in inst.qubits]
    probabilities = {}
    for state, probability in enumerate(np.abs(operator[:, 0])**2):
        bits = format(state, f"0{number_of_qubits}b")
        outcome = "".join(bits[col] for col in columns)
        probabilities[outcome] = probabilities.get(outcome, 0.) + probability

    # Cumulative rounding preserves the requested shot count.
    ends = np.rint(np.cumsum(list(probabilities.values())) * shots).astype(int)
    counts = dict(zip(probabilities, np.diff(ends, prepend=0)))
    return Counts(counts=counts,
                  measurement_keys=[inst.args["key"] for inst in measurements])


async def compile_and_submit_job(job: Job):
    """Analyze measurements and construct corresponding counts"""
    request = job.metadata.request
    circuits = request.circuits

    job.counts_batch = []
    for circuit in circuits:
        if not _validate_measurements(job, circuit):
            return

        if not _validate_connectivity(job, circuit):
            return

        job.counts_batch.append(
            _simulate_circuit(circuit.instructions, request.shots))

    job.status = iqm_client.Status.READY
    job.result = iqm_client.RunResult(status=job.status, metadata=job.metadata)
    createdJobs[job.id] = job


@app.get("/api/v1/quantum-computers")
async def get_quantum_computers(request: Request):
    """List quantum computers for the QDMI device."""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    return {"quantum_computers": [{"id": "mock-qpu", "alias": "mock-qpu"}]}


@app.get(
    "/api/v1/quantum-computers/{qc}/artifacts/static-quantum-architectures")
async def get_static_quantum_architectures(request: Request):
    """Expose the existing architecture through the QDMI device's API."""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    return [{
        "qubits": qubits,
        "connectivity": qubit_connectivity,
        "computational_resonators": computational_resonators
    }]


@app.get("/api/v1/calibration-sets/{qc}/{calibration_set}/metrics")
async def get_calibration_metrics(request: Request):
    """The mock does not model calibration quality metrics."""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    return {"observations": []}


@app.get("/api/v1/calibration-sets/{qc}/default/dynamic-quantum-architecture")
async def get_dynamic_quantum_architecture(
        request: Request) -> iqm_client.DynamicQuantumArchitecture:
    """Get the dynamic quantum architecture"""

    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    return iqm_client.DynamicQuantumArchitecture(
        calibration_set_id=str(uuid.uuid4()),
        qubits=qubits,
        computational_resonators=computational_resonators,
        gates={
            "cz":
                iqm_client.GateInfo(
                    implementations={
                        "crf_crf":
                            iqm_client.GateImplementationInfo(loci=tuple(
                                tuple(pair) for pair in qubit_connectivity)),
                    },
                    default_implementation="crf_crf",
                    override_default_implementation={},
                ),
            "measure":
                iqm_client.GateInfo(
                    implementations={
                        "constant":
                            iqm_client.GateImplementationInfo(loci=tuple(
                                (qubit,) for qubit in qubits))
                    },
                    default_implementation="constant",
                    override_default_implementation={},
                ),
            "prx":
                iqm_client.GateInfo(
                    implementations={
                        "drag_crf":
                            iqm_client.GateImplementationInfo(loci=tuple(
                                (qubit,)
                                for qubit in qubits
                                if qubit not in bad_qubits_prx))
                    },
                    default_implementation="drag_crf",
                    override_default_implementation={},
                ),
        })


@app.post("/api/v1/jobs/{qc}/circuit")
async def post_job(job_request: MockRunRequest,
                   request: Request) -> PostJobsResponse:
    """Register a new job and start execution"""

    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    metadata = iqm_client.Metadata(request=job_request)
    new_job_id = str(uuid.uuid4())
    new_job = Job(
        id=new_job_id,
        status=iqm_client.Status.COMPILATION_STARTED,
        metadata=metadata,
        payload=await request.json(),
    )
    createdJobs[new_job_id] = new_job

    # start compilation and execution
    asyncio.create_task(compile_and_submit_job(new_job))
    await asyncio.sleep(0.0)

    return PostJobsResponse(id=new_job_id)


@app.get("/api/v1/jobs/{job_id}")
async def get_job_status(job_id: str, request: Request):
    """Get the status of a job"""

    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    if job_id not in createdJobs:
        raise HTTPException(404)

    job = createdJobs[job_id]

    results = {
        # Note: this is a subset of what a real server would return.
        "artifacts": [],
        "messages": [],
        "queue_position":
            1,
        "runtime_ms":
            None,
        "status":
            "completed"
            if job.status == iqm_client.Status.READY else job.status,
        "message":
            job.result.message if job.result and job.result.message else None,
        "counts_batch":
            job.counts_batch,
        "metadata":
            job.metadata,
    }

    if job.status == iqm_client.Status.FAILED:
        results["errors"] = list()
        results["errors"].append({
            "error_code": "unknown",
            "message": job.result.message,
            "source": "iqm-server"
        })

    return results


@app.get("/api/v1/jobs/{job_id}/payload")
async def get_job_payload(job_id: str, request: Request):
    """Get the payload of a job"""

    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    if job_id not in createdJobs:
        raise HTTPException(404)

    job = createdJobs[job_id]
    return job.payload


@app.get("/api/v1/jobs/{job_id}/artifacts/measurement_counts")
async def get_job_counts(job_id: str, request: Request):
    """Get the result of a job"""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    if job_id not in createdJobs:
        raise HTTPException(404)

    job = createdJobs[job_id]

    return job.counts_batch


@app.get("/api/v1/jobs/{job_id}/artifacts/measurements")
async def get_job_measurements(job_id: str, request: Request):
    if request.headers.get("Authorization") != good_access_token:
        raise HTTPException(401)
    if job_id not in createdJobs:
        raise HTTPException(404)

    job = createdJobs[job_id]
    measurements = []
    for circuit, histogram in zip(job.metadata.request.circuits,
                                  job.counts_batch):
        widths = {
            instruction.args["key"]: len(instruction.qubits)
            for instruction in circuit.instructions
            if instruction.name == "measure"
        }
        rows = {}
        offset = 0
        for key in histogram.measurement_keys:
            width = widths[key]
            rows[key] = [[int(bit)
                          for bit in outcome[offset:offset + width]]
                         for outcome, count in histogram.counts.items()
                         for _ in range(count)]
            offset += width
        measurements.append(rows)
    return measurements


@app.get("/config/qa/qpu")
async def set_qa_qpu(qpu: str, request: Request):
    """Set the quantum architecture by selecting a QPU"""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    status = _generate_quantum_architecture(qpu)
    if not status:
        raise HTTPException(404, "Requested QPU not found")

    bad_qubits_prx.clear()
    bad_cz_gates.clear()

    print(f"Using QPU architecture {qpu} now.")
    return {"message": "ok"}


@app.get("/config/qa/bad-prx-gates")
async def set_qa_bad_qubits_prx(loci_list: str, request: Request):
    """Set a list of qubits which cannot be used for PRX gates."""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    _parse_bad_prx_gate_list(loci_list)
    for qb in bad_qubits_prx:
        print(f"Disabled PRX-gate on: {qb}")
    return {"message": "ok"}


@app.get("/config/qa/bad-cz-gates")
async def set_qa_bad_cz_gates(loci_list: str, request: Request):
    """Set a list of cz-gates which cannot be used."""
    access_token = request.headers.get("Authorization")
    if access_token != good_access_token:
        raise HTTPException(401)

    _parse_bad_cz_gate_list(loci_list)
    _process_bad_cz_gate_list()
    return {"message": "ok"}


def startServer(port):
    import uvicorn
    uvicorn.run(app, port=port, host='0.0.0.0', log_level="info")
