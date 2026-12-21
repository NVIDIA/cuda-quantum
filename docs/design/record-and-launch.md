# Explicit kernel outputs: `record` and `launch`

This is a draft design for review. It is not intended to merge into `main`.

## Context

CUDA-Q plans to update `sample` and `observe` so that a kernel declares its own
outputs. Today, part of what these APIs report is decided outside the kernel.
The bits `sample` reports and the qubits an `observe` operator refers to follow
the order in which the kernel allocates qubits, `run` publishes a kernel's
return value, and a kernel cannot report several or intermediate results from
one execution. [Unified execution for CUDA-Q
users](https://gist.github.com/anpaz/79bcbaa4c1aac14dced7390735ca1d13) describes
the proposed user experience; its API spellings are illustrative.

This document covers the first step of that plan. It adds two APIs and changes
nothing that exists today:

- `record`, which a kernel calls to publish a classical value.
- `launch`, which runs a kernel once and returns the values it recorded.

The step is useful on its own: one execution can report several values,
including intermediate ones and values from helpers, loops, and branches. Later
steps build on it to update `sample` and `observe`; they are not part of this
proposal.

The choices below are proposed, not approved APIs or completed work. Comments on
any of them are welcome; [Feedback wanted](#feedback-wanted) lists the open
questions.

## What users see

### Example

C++:

```cpp
#include <cudaq.h>
#include <tuple>

__qpu__ void experiment(double theta) {
  cudaq::qubit q;
  ry(theta, q);
  bool bit = mz(q);
  cudaq::record(bit, "readout");
  cudaq::record(std::tuple{bit, theta}, "summary");
}

int main() {
  // Returns a handle before the kernel runs.
  auto handle = cudaq::launch(experiment, 0.5);
  // ... other host work ...
  auto result = handle.get();  // Waits for the execution to finish.
  result.throw_if_failed();
  auto readout = result.records[0].as<bool>();
  auto summary = result.records[1].as<std::tuple<bool, double>>();
}
```

Python:

```python
@cudaq.kernel
def experiment(theta: float):
    q = cudaq.qubit()
    ry(theta, q)
    bit = mz(q)
    cudaq.record(bit, "readout")
    cudaq.record((bit, theta), "summary")

# Returns a handle before the kernel runs.
handle = cudaq.launch(experiment, 0.5)
# ... other host work ...
result = handle.get()  # Waits for the execution to finish.
result.throw_if_failed()
readout = result.records[0].value
summary = result.records[1].value
```

### `record`

`record(value, label)` publishes a classical value from inside a kernel:

- The value is captured where the call executes; later changes to the variable
  do not change the record.
- Each execution of a `record` call appends one record to the execution's
  records, in program order. Calls in helpers, loops, and branches append to the
  same records, and a helper's return value keeps its ordinary meaning.
- The compiler never removes or duplicates a record, or reorders it relative to
  other records or to the operations that change its value.
- The label is optional and must be a string literal. Labels need not be unique:
  two calls with the same label produce two records, and records are not looked
  up by label.
- The value is classical. Measurement results are recorded as Booleans, and
  recording a qubit is an error.

Initially, `record` accepts Booleans, signed and unsigned 8-, 16-, 32-, and
64-bit integers where the frontend exposes them, 32- and 64-bit floating-point
numbers, tuples, fixed-size arrays, and structures that contain these types.
Sequences of Booleans, integers, and floating-point numbers whose length is
known only at run time are also accepted. Nested sequences of run-time length,
sequences of structures, pointers, qubits, and callables are rejected at compile
time. These are limits of the first implementation, not of the design.

### `launch`

`launch(kernel, args...)` runs a kernel that returns `void` exactly once. A loop
in the kernel is part of that one execution; `launch` adds no repetition.

`launch` is asynchronous. It submits the kernel for execution instead of calling
it, and returns a handle without waiting for the kernel to run. There is one
form of `launch`, with no separate blocking or `launch_async` variant; a caller
that needs the result immediately writes `launch(...).get()`.

- Before it returns, `launch` compiles the kernel and copies its arguments, so
  compilation and argument errors are raised by `launch` itself, and the caller
  can change or destroy the arguments while the kernel runs.
- The handle's `get()` waits for the execution to finish and returns an owning
  result. Records are delivered together when the execution finishes, not
  incrementally.
- An execution failure is reported in the result, together with the complete
  records produced before the failure, and `throw_if_failed()` turns it into an
  exception. This keeps a failed execution from looking like a successful one
  that recorded nothing.
- Launches on the same target run one at a time, in the order they were
  submitted.
- Destroying a handle without calling `get()` does not cancel the execution; its
  result is discarded.

The result is:

```text
LaunchResult {
    status: succeeded | failed | indeterminate
    error: optional diagnostic
    records: ordered list of Record
}
Record {
    ordinal: index in this execution's records
    label: optional source string
    value: owning classical value: Boolean, integer, floating-point number,
           tuple, or array
}
```

A local launch produces only `succeeded` or `failed`; `indeterminate` is
reserved for executions whose outcome cannot be established, such as a remote
job whose status is lost.

In C++, the result owns its values and gives checked access with
`record.as<T>()` for the supported types. Records are not decoded by copying
device bytes into arbitrary C++ objects, or by using the kernel's return type.
In Python, each record converts to `bool`, `int`, `float`, `tuple`, or `list`; a
recorded dataclass initially converts to a tuple of its field values in
declaration order. The result stays valid after the handle and the compiled
module are destroyed.

In this step, `launch` runs on local simulators, and every other target,
including target emulation, reports an unsupported-target error.

### What does not change

- `sample`, `observe`, and `run` keep their current behavior in C++ and Python,
  and kernels that do not call `record` compile and run as before.
- A kernel that calls `record`, directly or through a helper, is rejected with
  an error naming the kernel when it is started with `sample`, `observe`, `run`,
  or another existing launch policy. The error is raised when the kernel is
  started, not when it is compiled, because `nvq++` compiles a kernel before it
  is known which API will start it. Without this check, a `record` call could
  change what `sample` reports or corrupt `run` results, as explained in
  [Rejecting `record` on the existing
  paths](#rejecting-record-on-the-existing-paths).
- In C++ library mode, calling `record` or `launch` raises an error.

## What the current code provides

The facts below were checked at `de67914e4b` on `main`.

| Existing code | Current behavior and change needed |
| --- | --- |
| `cudaq/include/cudaq/Optimizer/Dialect/Quake/QuakeOps.td`, `quake.evince` | Marks values as observable with explicit I/O side effects, accepts variadic operands, and has a `compilerGenerated` flag. It has no label or site attribute. |
| `cudaq/lib/Optimizer/Transforms/GenKernelExecution.cpp`, `genRunStack` | Generates the void `.run` wrapper that publishes a kernel's returned value with a compiler-generated `evince`. Ordinary helper returns need no redesign for `launch`. |
| `cudaq/lib/Optimizer/CodeGen/ReturnToOutputLog.cpp` | Lowers `evince` operands to Boolean, integer, double, tuple, and array recording calls, recursively through structures, fixed arrays, and sequences of constant size. Dynamic sequences of Booleans, integers, and floats use span helpers on full QIR only. When dynamic output is disabled, a dynamic sequence is silently dropped; a dynamic sequence of any other element type traps at run time. Records are labeled by type name. |
| `cudaq/lib/Optimizer/CodeGen/Pipelines.cpp` | Runs `ReturnToOutputLog` after QIR conversion and before CC-to-LLVM conversion, enabling dynamic output only for full QIR. |
| `cudaq/lib/Optimizer/Transforms/Mapping.cpp` | Moves every `evince` to the end of its block (around lines 3297–3310) for terminal `run` output. It runs only for targets configured with qubit mapping, not for local simulators. |
| `runtime/nvqir/NVQIR.cpp`, `quantumRTGenericRecordOutput` | Appends tab-separated `OUTPUT` lines to the simulator's `outputLog` string with default stream precision. No output file is required. |
| `runtime/nvqir/CircuitSimulator.h` and `runtime/cudaq/algorithms/run/policy.h` | Clear the log at run setup and return it as `run_result.outputLog` at finalization. `launch` needs its own sink beside this path, leaving `run`'s collection unchanged. |
| `runtime/cudaq/algorithms/launch.h`, `runtime/common/CompiledModule.h` | Connect source modules, compilation, compiled artifacts, arguments, and policy-specific QPU submission. The new `launch` reuses `CompiledModule` and argument handling, but not the policy dispatch. `launch.h` also declares the public `cudaq::launch(msm_size_policy, ...)` and `cudaq::launch(msm_policy, ...)`. |
| `runtime/cudaq/algorithms/policy_compile_options.cpp`, `runtime/internal/compiler/PassPipeline.cpp`, `cudaq/lib/Optimizer/Transforms/Pipelines.cpp` | Give each policy its own compile options; `sample`'s request `AddMeasurements`. The shared preparation pipeline runs `InjectImplicitOutput` for every kernel, whichever API starts it. |
| `cudaq/lib/Optimizer/CodeGen/ConvertToQIRAPI.cpp` | Writes a result-record call for every measurement unless the function carries `run`'s `quake.cudaq_run` attribute (around line 1707). `QirInsertArrayRecord.cpp` and `Mapping.cpp` check the same attribute. |
| `runtime/cudaq/CompiledModuleExecution.cpp`, `runtime/common/ExecutionContext.h` | `executeCompiledModule` runs a compiled module without requiring a policy. While a kernel frame is active, the simulator stores a kernel error in `ExecutionContext::deferredKernelException` rather than throwing through JIT frames, and the launcher re-throws it afterward; without an execution context, the simulator throws directly. |
| `runtime/cudaq/platform/quantum_platform.h`, `enqueueAsyncTask` | Has a general overload, `enqueueAsyncTask(qpu_id, std::function<void()> &)`, that runs a task on the execution queue of a QPU without a policy; `run_async` uses it with a promise. NVQIR keeps its simulator and measurement state in thread-local variables, so a task's state belongs to the queue thread that runs it. |
| `runtime/common/RecordLogParser.{h,cpp}` | Parses QIR-style records, including `START`/`END` framing, into buffers for homogeneous return values, and discards failed-shot output. It cannot represent the new result directly. |
| `cudaq/lib/Frontend/nvqpp/ConvertExpr.cpp` and `python/cudaq/kernel/ast_bridge.py` | Neither frontend produces `evince` from user code; `record` must be recognized in both. |

The existing `.run` wrapper already publishes a kernel's return value through
`evince` for one invocation.

## Design

### `launch` is a separate path

`launch` is not another launch policy. A kernel's meaning should not depend on
the API that starts it, so a kernel's only outputs under `launch` are its
records. `launch` reuses the target's compiler, compiled-module, and simulator
infrastructure, but not the dispatch of `sample`, `observe`, and `run`.

`launch` still uses an execution context, named `launch`, that names no policy.
A host kernel stub hands its module and arguments to the runtime only through
`ExecutionContext::executeKernelApi`, so `launch` calls the kernel under that
context to capture them. The context also carries a kernel error that the
simulator defers out of JIT frames; see [Collection and
errors](#collection-and-errors). `launch`'s compile options start from the
generic options of the existing APIs (`other_policies`), with `explicitOutput`
set.

In C++, `cudaq::launch(kernel, args...)` is a new overload beside the existing
`cudaq::launch` overloads that take an `msm_policy` or `msm_size_policy`. It is
constrained the way `sample` is constrained in
`runtime/cudaq/algorithms/sample.h`, to kernels that accept the arguments and
return `void`. A policy object is not such a kernel, so a call with a policy as
its first argument still resolves only to the existing overloads. Python has no
existing `cudaq.launch`.

### Compilation

`record` lowers to the existing `quake.evince` operation. Add an optional
`label` attribute and a `record` unit attribute to `quake.evince`. An `evince`
with `record` is an explicit record: its verifier requires exactly one classical
operand and rejects `compilerGenerated`, and a `label` without `record` is
rejected. The verifier keys on `record`, not on the absence of
`compilerGenerated`, because existing code and tests place `evince` on qubits
without that flag. Declare
`cudaq::record` in the public QIS headers and recognize it in
`cudaq/lib/Frontend/nvqpp/ConvertExpr.cpp`, and recognize `cudaq.record` in the
Python AST bridge. The frontend lowering of `record` to `evince` in
[PR #5875](https://github.com/NVIDIA/cuda-quantum/pull/5875)
can be consulted for both frontends; it handles qubit operands under
restrictions this design does not have, so it needs adapting to classical
operands and labels, and a `record` call on a qubit becomes a diagnostic. Both
frontends check arity, supported classical types, and that the label is a string
literal. Measurement values, including vectors of measurement results, are
materialized as Booleans before they are recorded.

`launch` compiles with the target's usual pass pipeline, so target fixes apply
to `launch` and the existing APIs alike. Only `launch` sets the compile option
`explicitOutput`, which allows a kernel to record; without it the compiler
rejects a kernel that records (see [Rejecting `record` on the existing
paths](#rejecting-record-on-the-existing-paths)). On local simulators no pass
has to be left out for a kernel's only outputs to be its records:

- `InjectImplicitOutput` adds compiler-generated `evince` operations on qubits.
  They are erased before code generation, so they add no output; they only keep
  unmeasured qubits from being eliminated as dead code.
- `AddMeasurements` runs only when the compile options request it, which only
  those of `sample` do.
- On full QIR, which local simulators use, `ConvertToQIRAPI` adds no output for
  measurements, and `QirInsertArrayRecord` only acts on that output. QIR
  profiles record every measurement; see [Later work](#later-work).

`nvq++` also compiles each kernel to native code, with the implicit output of
the existing APIs. `launch` compiles the kernel's registered Quake instead,
specialized with the launch's arguments. `explicitOutput` and this override are
temporary; see [Later work](#later-work). Ordinary return lowering is unchanged.

`ReturnToOutputLog` rejects, at compile time, an explicit record that it cannot
serialize on the selected target, instead of dropping it or emitting a trap: a
sequence of run-time length where dynamic output is unavailable, a sequence of
run-time length whose elements are not Booleans, integers, or floating-point
numbers, and any other type it cannot lower. Compiler-generated `evince`
operations, including those that publish `run` return values, keep their
current lowering.

An audit of the existing transformations found that they leave an explicit
record in place and do not change how often it executes. `evince` declares no
memory effects, so MLIR treats it as having unknown side effects:
canonicalization, common-subexpression elimination, and dead-value elimination
neither remove, merge, nor move it, and quantum rewrites only change quantum
operations. Inlining and loop unrolling copy it, and each copy executes as
often as the code it came from. The measurement-delay
transformation runs only for the QIR base profile, and the mapper, which moves
every `evince` to the end of its block, does not run for local simulators.
Tests cover records after mutation, between measurements, in helpers, and under
conditions at quantum optimization levels 0 to 3.

The output log carries everything needed to decode the records, so compilation
produces no separate schema. Each record carries its label in its envelope, and
its value is rebuilt from the kinds and element counts of the lines that follow
(see [Output encoding](#output-encoding)). A record's position in the log is
its ordinal; labels need not be unique and are not used to find records. The
width of the source type is not kept: integers are read as 64-bit two's
complement values, floating-point numbers as doubles, and a reader converts to
the type it asks for. `explicitOutput` is part of the compile options' hash, so
`launch`'s compiled artifacts are kept apart from those of the existing APIs in
any compilation cache. The encoding version is part of every envelope's label,
and the decoder rejects any other version.

### Output encoding

`ReturnToOutputLog` already emits CUDA-Q's QIR-style
`__quantum__rt__bool_record_output`, `int_record_output`,
`double_record_output`, `tuple_record_output`, and `array_record_output` calls
for each operand. For an explicit record, that output is wrapped in a
one-element tuple, the envelope, whose reserved label identifies the encoding
version and carries the user label. This gives each record an unambiguous
boundary, even when its value is an empty tuple or array. For example,
`record(42, "answer")` with a 64-bit integer lowers conceptually to:

```llvm
; @env names the literal "cudaq.record.v1:answer", and @i64 names "i64".
call void @__quantum__rt__tuple_record_output(i64 1, ptr @env)
call void @__quantum__rt__int_record_output(i64 42, ptr @i64)
```

The value keeps the type-name label of the existing output; the decoder does
not use it.

The envelope's label is `cudaq.record.v1` for a record without a label, and
`cudaq.record.v1:` followed by the label otherwise, so an empty label is kept
and differs from no label. The compiler percent-encodes the label, which is a
string literal: control characters and `%` become `%` followed by two
hexadecimal digits, so any label stays one field of a tab-separated log line.
Other bytes, including `:`, are written as they are. Compiler-generated `evince`
operations keep their current output.

On the local NVQIR path, the output looks like this, with tabs between fields:

```text
OUTPUT  TUPLE  1   cudaq.record.v1:answer
OUTPUT  INT    42  i64
```

A new decoder consumes the outer tuple as an envelope, decodes its label, and
rebuilds one record from the kinds and element counts of the lines that follow.
It validates element counts, value syntax, and complete envelopes, and limits
nesting to 64 levels. This stream does not go through the homogeneous
return-buffer assumptions of `RecordLogParser`; shared token parsing can be
factored out, and the existing decoding for `run` stays. Integer payloads are
encoded as 64-bit sign-extended patterns. Floating-point
values in explicit records use round-trip-safe formatting, with explicit
handling of signed zero, infinities, and `NaN` values;
`NaN` payload bits are not preserved. `quantumRTGenericRecordOutput` keeps its
current formatting for the existing `run` output, so `run` results do not
change.

### Collection and errors

For local execution, `launch` collects its records from the simulator's
existing output log. Before returning, `launch` compiles the kernel into a
`CompiledModule` and copies its arguments. It then submits a task through the
general `enqueueAsyncTask(qpu_id, std::function<void()> &)` overload and returns
a handle backed by a promise, as `run_async` does. The task clears the log,
executes the module once on the local simulator through
`executeCompiledModule`, takes the log, decodes it, and fulfills the promise.
NVQIR keeps the log in thread-local state, and the launches on a QPU run one at
a time on its queue thread, so a launch's log never holds the output of another
execution, and `run` keeps its current collection. The task does not use
`detail::launch` or the policy-specific QPU overloads. It fixes the execution
count to one and does not infer output from the kernel signature. It destroys
the compiled module before it fulfills the promise, because destroying a
JIT-compiled module runs code generation for its destructors, which must not
race with the program exiting after `get()` returns.

Exceptions cannot unwind through JIT frames on some platforms, notably macOS
arm64, so the simulator defers a kernel error into the execution context while a
kernel frame is active; without a context it throws directly, which terminates
the process there. The task therefore runs the kernel under its own `launch`
execution context, which names no policy, and `ExecutionContext` is unchanged.
The context is installed on the queue thread only for the execution. The log is
read on both success and failure, including a deferred kernel error, and the
simulator then releases any qubits a failed kernel left allocated, so the next
launch starts clean. Complete envelopes produced before a failure are kept; an
interrupted envelope is not a complete record, and the truncation is reported.
The compiler can move a qubit allocation before records that precede it in the
source, so a failure to allocate qubits can come before those records. The
decoder limits nesting to 64 levels; no limit on output size is enforced yet.
No filesystem access is required.

### Targets

Local simulators are supported first. They compile to full QIR, NVQIR implements
the recording calls, and the mapper does not run for them, so explicit records
execute at their position. Support is not inferred from
`CodeGenConfig.outputLog`: it establishes an output-log path, not support for
every record shape, dynamic length, or `record` position.

Other targets, including target emulation, can require all output at the end of
the program, and the mapper moves every `evince` there on targets configured
with qubit mapping. Supporting them needs records to be deferred safely, which
is [later work](#later-work), so `launch` reports an unsupported-target error on
them for now.

### Rejecting `record` on the existing paths

The compiler rejects a kernel that records unless it compiles the kernel for
`launch`. `Compiler::compile` looks for an explicit record anywhere in the
module, which includes reachable helpers. The existing APIs run
the native code that `nvq++` produced without compiling it, so for that code
`compileModule` looks for an explicit record in the kernel's registered Quake
instead. Both raise an error that names the kernel and `cudaq::launch` when the
kernel is started. The C++ and Python implementations of `sample`, `observe`,
and `run` need no change for this, because Python kernels compile through the
same compiler. Without this check, a top-level `record` would stop
`InjectImplicitOutput` from adding the implicit output that `sample` relies on,
and a record in a kernel used with `run` would be mixed into the return values
that `RecordLogParser` decodes.

## Implementation steps and acceptance checks

1. **Attributes, encoding, and decoder.** Add the `label` and `record`
   attributes and the verifier, the record envelope in `ReturnToOutputLog`, the
   envelope decoder, and round-trip-safe float formatting for explicit records.
   Done when compiler and decoder tests cover scalars, structures, nested fixed
   containers, empty values, repeated labels, label encoding, integer
   boundaries, and malformed or truncated envelopes.
2. **C++ `record` and `launch`.** Add the public QIS declaration and frontend
   lowering, `launch`'s compile options, the `launch` path with its owning
   result and handle, local record collection, and the rejection of `record` on
   the existing paths. Done when a void kernel records from helpers, loops, and
   branches, and success with no records, failure before any record, and failure
   after records are distinguishable; `launch` returns before the execution
   finishes, changing the arguments after `launch` does not affect the
   execution, launches in flight keep their records separate and complete in
   submission order, and dropping a handle without `get()` leaves no state
   behind; cleanup after exceptions is exercised; and `sample` and `run` reject
   a kernel that records, also through a helper.
3. **Sequences of run-time length.** Decode the existing span output inside the
   record envelope, including empty sequences and Boolean storage, and replace
   the silent drop with a diagnostic where dynamic output is unavailable. Done
   when recorded C++ sequences keep their values after mutation, scope exit,
   module destruction, and handle destruction.
4. **Position and optimization.** Complete the transformation audit. Test
   `record` calls followed by mutation, placed between measurements, inside
   helpers, and under conditions, at supported optimization levels. Check
   measurement correlations across records, and run the existing `run`,
   `sample`, and `observe` regression suites.
5. **Python `record` and `launch`.** Add `cudaq.record` to the AST bridge, the
   `cudaq.launch` binding, and conversion of records to Python values. Done when
   the Python tests mirror steps 2 to 4 for the types Python kernels support.
6. **Diagnostics for unsupported paths.** Add the diagnostics for C++ library
   mode and for `launch` on targets other than local simulators.

The checks belong in the existing compiler tests under `cudaq/test/Frontend` and
the code-generation tests, the parser tests under `unittests/output_record`, the
C++ execution tests under `targettests/execution`, and the Python kernel tests.
Steps 1 and 2 give the first usable C++ slice on a local simulator.

## Done when

- In C++ and Python, a kernel started with `launch` on a local simulator
  publishes values with `record`, including from helpers, loops, and branches.
- `launch` returns a handle before the kernel finishes, and the handle's `get()`
  returns the records in program order with the execution's completion status,
  including after a failure.
- `launch` reports an error on targets it does not support yet.
- `sample`, `observe`, and `run` are unchanged: kernels that do not call
  `record` behave as before, the existing regression suites pass, and a kernel
  that calls `record` is rejected with an error naming the kernel when started
  with them.
- Every unsupported path described above, including `launch` under target
  emulation and C++ library mode, gives a diagnostic instead of wrong or missing
  output.

## Later work

Targets without mid-circuit measurement, and QIR profiles that require output
calls after all measurements, need records at the end of the program. On those
targets, a `record` call will be deferred only after its value is copied at the
call's position, and the order of records will not change. A `record` call that
cannot be deferred this way, for example one under measurement-dependent control
flow, will be rejected rather than moved without the copy or dropped.

Moving `sample`, `observe`, and `run` onto `launch` belongs to the later steps
of the plan to update `sample` and `observe`. When that happens, the
implicit-output passes that only those APIs need can be removed, together with
the temporary code that keeps the two output models apart. That code is marked
`TEMPORARY(implicit-output)`:

- `CompileOptions::explicitOutput` in `runtime/common/CompileOptions.h`, which
  `launch` sets so that a kernel may record.
- The override in `launch` (`runtime/cudaq/algorithms/launch.h`) that compiles
  the kernel's registered Quake instead of the native code `nvq++` produced,
  because that code has the other APIs' implicit output.
- The two rejections of a kernel that records when it is not started with
  `launch`, both in `runtime/internal/compiler/Compiler.cpp`: one in
  `Compiler::compile`, and one in `compileModule` for native code, with
  `kernelHasExplicitRecords`.

On local simulators, which compile to full QIR, `ConvertToQIRAPI` adds no
output for measurements. On QIR profiles it records every measurement, so
`launch` on those targets will need that output turned off.

## Feedback wanted

- A single asynchronous `launch`, rather than CUDA-Q's usual pair of a blocking
  call and an `_async` variant, and the handle's semantics: whether `get()` can
  be called more than once, and whether destroying a handle should wait for the
  execution.
