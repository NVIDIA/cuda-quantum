# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import json
import os
import subprocess
import sys
import textwrap

import pytest

cudaq = pytest.importorskip("cudaq")
from cudaq.util import trace


@cudaq.kernel(output=list[bool])
def bell():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    cudaq.log_output(cudaq.to_bools(mz(q)))


def test_file_backed_chrome_backend_interleaves_python_and_mlir_pass(tmp_path):
    """A file-backed ChromeBackend captures the Python span plus every
    MLIR pass that runs inside it, and every pass event is contained in the
    outer Python span's time window."""
    # Reset target in case a prior xdist test on this worker set a remote
    # backend (e.g. backends/test_Quantinuum_*) and did not restore.
    cudaq.set_target("qpp-cpu")
    trace_path = tmp_path / "trace.json"

    trace.set_backend(trace.ChromeBackend(str(trace_path)))
    with trace.span("outer"):
        cudaq.sample(bell, shots_count=10)
    trace.reset_backend()

    doc = json.loads(trace_path.read_text())
    by_cat = {}
    for e in doc["traceEvents"]:
        by_cat.setdefault(e.get("cat"), []).append(e)

    outer = next(e for e in by_cat.get("python", []) if e["name"] == "outer")
    assert by_cat.get("mlir_pass"), "no mlir_pass events"

    outer_end = outer["ts"] + outer.get("dur", 0)
    for e in by_cat["mlir_pass"]:
        assert outer["ts"] <= e["ts"] <= e["ts"] + e.get("dur", 0) <= outer_end


def test_in_memory_chrome_backend_exposes_events_without_file():
    """A ChromeBackend constructed with no path is pure in-memory: to_json()
    and to_dict() agree, get_backend() round-trips, and the destructor must
    not write any file."""
    backend = trace.ChromeBackend()
    trace.set_backend(backend)
    assert trace.get_backend() is backend

    with trace.span("inmem"):
        pass
    trace.reset_backend()

    dict_form = backend.to_dict()
    assert dict_form == json.loads(backend.to_json())
    assert any(e["name"] == "inmem" and e["cat"] == "python"
               for e in dict_form["traceEvents"])


def test_builtin_python_phase_spans_wrap_kernel_lifecycle():
    """Built-in @trace.traced decorators emit spans covering the Python
    entry, JIT compile, and prepare_call / clone_module bridge phases."""
    # Reset target in case a prior xdist test on this worker set a remote
    # backend (e.g. backends/test_Quantinuum_*) and did not restore.
    cudaq.set_target("qpp-cpu")

    # Fresh kernel forces a JIT compile inside the traced region.
    @cudaq.kernel(output=list[bool])
    def fresh():
        q = cudaq.qvector(1)
        h(q[0])
        cudaq.log_output(cudaq.to_bools(mz(q)))

    backend = trace.ChromeBackend()
    trace.set_backend(backend)
    try:
        cudaq.sample(fresh, shots_count=10)
    finally:
        trace.reset_backend()

    events = backend.to_dict()["traceEvents"]
    names = {e["name"] for e in events if e.get("cat") == "python"}
    assert "cudaq.runtime.sample.sample" in names
    assert "cudaq.kernel.kernel_decorator.PyKernelDecorator.compile" in names
    assert "cudaq.kernel.kernel_decorator.PyKernelDecorator.prepare_call" in names
    assert "kernel.clone_module" in names
    # AST-bridge build span and the AOT pipeline marker emitted from
    # compile_to_mlir. Tooling attributes per-pass events to AOT vs JIT by
    # the cudaq.pipeline.* span ancestry, so a refactor that drops either
    # name needs to update both this test and the contract.
    assert "ast_bridge.build_module" in names
    assert "cudaq.pipeline.aot" in names
    assert "ast_bridge.visit.Assign" in names
    assert "ast_bridge.visit.Call" in names
    assert "ast_bridge.call.resolve_qualified_name" in names
    assert "ast_bridge.call.process_quake_ctor" in names
    assert "ast_bridge.call.group_values" in names
    assert "ast_bridge.call.emit_quantum_operation" in names
    assert "ast_bridge.call.emit_measurement" in names
    assert "ast_bridge.call.emit_qvector" in names


def test_builder_trace_marks_aot_and_jit_pipeline_spans():
    """Builder kernels also run the AOT prep pipeline before JIT lowering."""
    cudaq.set_target("qpp-cpu")

    kernel = cudaq.make_kernel()
    q = kernel.qalloc(1)
    kernel.h(q)
    kernel.mz(q)

    backend = trace.ChromeBackend()
    trace.set_backend(backend)
    try:
        cudaq.sample(kernel, shots_count=10)
    finally:
        trace.reset_backend()

    events = backend.to_dict()["traceEvents"]
    names = {e["name"] for e in events}
    assert "cudaq.kernel.kernel_builder.PyKernel.compile" in names
    assert "cudaq.pipeline.aot" in names
    assert "cudaq.pipeline.jit" in names


def test_file_backed_chrome_backend_writes_on_process_exit(tmp_path):
    """A file-backed ChromeBackend installed in a subprocess writes its JSON
    at process exit even without an explicit reset_backend / write_file /
    del. Pins the shared_ptr shutdown-ordering contract."""
    trace_path = tmp_path / "deferred.json"
    script = textwrap.dedent(f"""
        from cudaq.util import trace
        trace.set_backend(trace.ChromeBackend({str(trace_path)!r}))
        with trace.span("deferred"):
            pass
    """)
    subprocess.run([sys.executable, "-c", script], check=True)

    assert trace_path.exists()
    doc = json.loads(trace_path.read_text())
    assert any(e["name"] == "deferred" and e["cat"] == "python"
               for e in doc["traceEvents"])


def test_env_configured_chrome_backend_captures_without_trace_logging(tmp_path):
    """CUDAQ_TRACE_FORMAT=chrome alone must record spans. It must not also
    require CUDAQ_LOG_LEVEL=trace."""
    trace_path = tmp_path / "env.json"
    script = textwrap.dedent("""
        from cudaq.util import trace
        with trace.span("from_env"):
            pass
    """)
    env = {k: v for k, v in os.environ.items() if k != "CUDAQ_LOG_LEVEL"}
    env["CUDAQ_TRACE_FORMAT"] = "chrome"
    env["CUDAQ_TRACE_PATH"] = str(trace_path)
    subprocess.run([sys.executable, "-c", script], check=True, env=env)

    doc = json.loads(trace_path.read_text())
    assert any(e["name"] == "from_env" and e["cat"] == "python"
               for e in doc["traceEvents"])


def test_env_configured_chrome_backend_writes_to_stderr_for_dash():
    """CUDAQ_TRACE_PATH=- writes the trace as one JSON line on stderr at
    process exit, leaving stdout to the program."""
    script = textwrap.dedent("""
        from cudaq.util import trace
        with trace.span("to_stderr"):
            print("program output")
    """)
    env = {k: v for k, v in os.environ.items() if k != "CUDAQ_LOG_LEVEL"}
    env["CUDAQ_TRACE_FORMAT"] = "chrome"
    env["CUDAQ_TRACE_PATH"] = "-"
    proc = subprocess.run([sys.executable, "-c", script],
                          check=True,
                          env=env,
                          capture_output=True,
                          text=True)

    assert proc.stdout == "program output\n"
    doc = json.loads(proc.stderr.strip().splitlines()[-1])
    assert any(e["name"] == "to_stderr" and e["cat"] == "python"
               for e in doc["traceEvents"])
