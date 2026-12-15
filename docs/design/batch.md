# Independent executions: `batch`

This is a draft design for review. It is not intended to merge into `main`.

## Context

CUDA-Q plans to update `sample`, `observe`, and `run` so that a kernel declares
its own outputs. The first step, `record` and `launch` (design in #6070,
implementation in #6099), lets a kernel started with `launch` publish values
with `record`. This document covers the second step: `batch`, which runs
a kernel a given number of times as independent executions and keeps each
execution's output separate.

Today, the repetition that `run` needs is supplied outside the kernel. On local
simulators, `run` launches the kernel once per shot in a host loop and
concatenates the logs; on providers it sends a shot count. Nothing in the
output marks where one execution ends and the next begins, and only `sample`
with `explicit_measurements` can use Stim's one-pass execution.

`batch` puts the repetition in the program, so the same request can be computed
natively by a simulator or a provider, or decomposed into a loop. It is useful
on its own, and later steps build `run` and the decomposition of `frequencies`
on it. It changes nothing that exists today.

The choices below are proposed, not approved APIs or completed work. [Feedback
wanted](#feedback-wanted) lists the open questions.

## What users see

### Example

```cpp
#include <cudaq.h>

__qpu__ void experiment(double theta) {
  cudaq::qubit q;
  ry(theta, q);
  bool m = mz(q);
  cudaq::record(m, "m");
}

__qpu__ void entry(double theta, std::size_t shots) {
  cudaq::record(theta, "theta");
  cudaq::batch(experiment, shots, theta);
}

int main() {
  auto result = cudaq::launch(entry, 0.5, 3).get();
  result.throw_if_failed();
  // entries: a record, then a batch of three executions.
}
```

The result holds one record followed by one batch:

```text
record theta = 0.5
batch: 3 shots requested
  shot 0: record m = true;  succeeded
  shot 1: record m = false; succeeded
  shot 2: record m = true;  succeeded
```

### `batch`

`cudaq::batch(kernel, count, args...)` runs `kernel` `count` times with the
same arguments, evaluated once when `batch` starts. Each execution is a shot.

- `batch` publishes nothing itself and returns nothing. Everything published
  while a shot runs belongs to that shot, in program order, followed by its
  status: values the kernel and its callees record, and the shots of any
  `batch` they run, so batches nest.
- Each shot starts with fresh allocations and shares no state with the others,
  other than the arguments.
- Shots are delivered in order, whatever order an implementation computes them
  in. Zero shots give an empty batch.
- A value the kernel returns is not published; only `record` publishes. The
  compiler warns when `batch` discards a returned value. A kernel whose result
  should be published records it, or is wrapped in a kernel that does.
- A failed shot keeps the records published before the failure and is marked
  failed, and the remaining shots still run.

In this step, `batch` is available in C++ kernels started with `launch` on
local simulators. The kernel must be a direct reference to a `__qpu__` function
or functor.

### The result

`launch_result` changes from a flat list of records to an ordered list of
entries, so that records and batches keep their order:

```text
launch_result {
    status, error
    entries: ordered list of entry
}
entry = record | batch
batch  { requested, shots: ordered list of shot }
shot   { index, outcome: succeeded | failed | not_attempted, entries }
```

Accessor names are illustrative. `not_attempted` appears only when the whole
launch fails during a batch.

### What does not change

- `sample`, `observe`, and `run` keep their current behavior. The check that
  rejects a kernel that records when it is started with them also rejects a
  kernel that runs a `batch`, which it looks for the same way.
- Kernels that do not call `batch` compile and run as before.

## What the current code provides

The facts below were checked on the `record-launch` branch at `8e89dace13`,
which implements the first step on top of `main` at `de67914e4b`.

| Existing code | Current behavior and change needed |
| --- | --- |
| `cudaq/lib/Optimizer/CodeGen/ReturnToOutputLog.cpp` | Wraps each explicit record in a `cudaq.record.v1` envelope written with the QIR output calls. Batch and shot markers use the same calls with new labels. |
| `runtime/common/RecordDecoder.{h,cpp}` | Decodes a flat sequence of record envelopes and rejects any other line. It needs batch frames, shots, and their outcomes. |
| `runtime/cudaq/algorithms/launch_result.h` | Holds a flat list of records. It needs the ordered entry list. |
| `runtime/cudaq/algorithms/launch_local.cpp` | Runs the compiled module once under a `launch` execution context, then calls `endExecution()` so qubits a failed kernel left allocated are released. A batch runs inside that one execution. |
| `runtime/nvqir/CircuitSimulator.h`, `deferOrThrowKernelException` | While a kernel frame is active, stores a kernel error in the execution context instead of throwing through JIT frames. Gate application then becomes a no-op, but the kernel keeps running, and `quantumRTGenericRecordOutput` in `NVQIR.cpp` keeps appending output. |
| `runtime/nvqir/CircuitSimulator.h`, `sample` | Every simulator implements `sample(qubits, shots, includeSequentialData)`, which draws outcomes from the current state and can return each shot's bitstring. For `sample`, the base class already defers measurements and tracks gates on measured qubits with `operatesOnMeasuredQubit`. |
| `runtime/nvqir/stim/StimCircuitSimulator.h` | `getBatchSize` uses the shot count as the frame simulator's batch size only for `sample` without measurement-dependent conditionals. In a one-pass run the kernel executes once; `measureQubit` returns shot 0's result, and the frame simulator's record table holds every shot's bits. |
| `cudaq/lib/Optimizer/Transforms/AddMetadata.cpp`, `QuakePropagateMetadata.cpp` | Set `qubitMeasurementFeedback` on a function when a value derived from a measurement reaches a branch, a loop condition, a quantum operation, or a call, or when a measured qubit is reset, and copy it to callers. It errs toward reporting feedback. `CompiledModule` metadata only exposes a module-wide summary. |
| `cudaq/lib/Optimizer/Transforms/GenKernelExecution.cpp`, `genRunStack` | Generates the `.run` wrapper that publishes a kernel's returned value. The `run` entry kernel over `batch` is generated beside it. |
| `runtime/cudaq/algorithms/run.h` | On local simulators, `run` launches the kernel once per shot and concatenates the logs. Unchanged in this step. |

## Design

### Compilation

Add `quake.batch` with a symbol reference to the kernel, its classical
arguments, and an `i64` execution count. It has no result and is effectful:
passes must not duplicate, merge, reorder, or hoist it. The C++ frontend
recognizes `cudaq::batch(...)` in `ConvertExpr.cpp`, as it does
`cudaq::record`. It rejects a kernel that is not a direct reference, and warns
when the kernel's returned value is discarded.

For local simulators, the operation lowers to one runtime call:

```c
void __quantum__rt__batch(void (*execute)(const void *args), const void *args,
                          int64_t count, const char *label, int64_t count_width,
                          bool one_pass_allowed);
```

- `execute` is a generated function that calls the kernel once with the packed
  arguments in `args`, which stay valid for the duration of the call.
- `label` and `count_width` are null and zero. They are used by the
  decomposition of `frequencies` in the next step, which marks a batch whose
  shots the decoder counts into a histogram.
- `one_pass_allowed` is the compiler's report that the kernel and its callees
  have no measurement feedback, read from their `qubitMeasurementFeedback`
  attribute rather than the module-wide summary, and run no `batch` or
  `frequencies`.

A decomposition pass replaces the operation with the reference loop: write the
batch frame, then for each execution write the shot's begin marker, call the
kernel, and write the end marker with status 0; then close the frame. Targets
that cannot run `batch` natively will list it in their pipeline, as they list
gate decompositions. No target does in this step; tests apply the pass to
compare it with the native path. A decomposed execution that fails ends the
program before its end marker, which the decoder reports as a failure.

### Output encoding

Batch frames and shots are written with the same output calls as records,
`__quantum__rt__tuple_record_output` and `__quantum__rt__int_record_output`,
with reserved labels, so compiled code and the simulator runtime write the same
lines. On the local NVQIR path, the example above writes, with tabs between
fields:

```text
OUTPUT  TUPLE  1  cudaq.record.v1:theta
OUTPUT  DOUBLE 0.5 f64
OUTPUT  TUPLE  2  cudaq.batch.v1          ← batch frame
OUTPUT  INT    3                             shots requested
OUTPUT  INT    0                             count width
OUTPUT  TUPLE  1  cudaq.shot.v1           ← shot 0
OUTPUT  INT    0                             index
OUTPUT  TUPLE  1  cudaq.record.v1:m
OUTPUT  BOOL   true i1
OUTPUT  TUPLE  1  cudaq.shot.end.v1
OUTPUT  INT    0                             status: succeeded
...
OUTPUT  TUPLE  0  cudaq.batch.end.v1
```

Frames and shots have begin and end markers rather than element counts,
because the number of records an execution writes is not known when it starts.
A shot can hold any item, including another batch frame. The provider
`START`/`END` lines that `RecordLogParser` reads are not used: providers
already frame their own shots with them, the parser rejects nesting them, and
compiled code cannot write them through the QIR output calls.

The decoder reads frames and shots recursively, under the nesting, line, and
storage limits it already has. It assigns each shot an outcome: a shot
ending with status 0 succeeded; a shot ending with another status, or with no
end marker in a failed launch, failed; an index below the requested count with
no shot, in a failed launch, was not attempted.

### `batch` in the simulator base class

`CircuitSimulator` gains a `batch` method, which NVQIR calls for
`__quantum__rt__batch`. Its implementation is shared, so every simulator
supports `batch` without writing a loop.

**Every execution.** The default path writes the batch frame and, for each
execution, the shot's begin marker, calls `execute`, and writes the end
marker. If the execution deferred a kernel error, the base class writes a
failed status, clears the error, releases the qubits the execution left
allocated, and continues. Once an error is deferred, NVQIR stops appending
output until the execution ends, so a failed shot holds only what was
published before the failure; today it keeps appending, as noted above.

**One pass.** For `n` executions that each make `m` measurements, the joint
outcomes form an `n × m` table. When the table can be drawn from one final
state, the base class simulates once instead of `n` times:

1. If `one_pass_allowed` is false, or the simulator's state cannot represent
   the resets and noise channels the kernel applies exactly, run every
   execution. Each simulator answers the second question with one predicate: a
   density matrix can, a state vector cannot, because it applies a reset or a
   noise channel to one sampled branch. The default answer is no.
2. Run shot 0 as a probe: gates are applied, each `mz` notes its qubit and
   returns a placeholder without collapsing the state, and nothing is written.
   If a gate or reset acts on a qubit after it was measured, or, when the
   predicate is no, any reset or noise channel occurs, discard the probe and run
   every execution. Without feedback, the placeholders cannot change which
   quantum operations run.
3. Draw `n` joint outcomes of the measured qubits from the final state with
   `sample(qubits, n, true)`, keeping each shot's bitstring in measurement
   order.
4. Replay the kernel once per execution, writing its shot around it: gates are
   skipped and each `mz` returns that execution's bit from the table. The
   kernel's own code computes and records its outputs, so a record computed
   from measurements, such as a parity, is correct.

For example, a kernel that prepares a Bell pair, measures both qubits, and
records `a ^ b` is simulated once; `sample` draws `n` two-bit outcomes; and `n`
replays record each parity. A replay costs about as much as the kernel's
classical code.

**Stim** overrides only how the table is produced. Its frame simulator computes
every execution's measurements in one pass, including mid-circuit
measurements, resets, and noise, so only `one_pass_allowed` limits it. Replay
and shot writing stay in the base class.

A kernel that runs a `batch` or `frequencies` is run once per execution, and
the inner operation makes its own choice, so a probe or replay never contains
another one.

### The `run` entry kernel

For a kernel `k` that returns a value, the compiler generates a wrapper that
records it and an entry kernel that runs the wrapper:

```cpp
__qpu__ void k_recorded(double theta) { cudaq::record(k(theta)); }
__qpu__ void k_run_entry(std::size_t shots, double theta) {
  cudaq::batch(k_recorded, shots, theta);
}
```

`run` does not use it yet; a later step moves `run` onto it and `launch`. Tests
launch the entry kernel directly and compare its shots with what `run` returns
for the same kernel.

## Implementation steps and acceptance checks

1. **Decoder and result.** Batch frames and shots in `RecordDecoder`, and the
   entry list in `launch_result`. Done when decoder tests cover shots with and
   without records, failed shots, shots without an end marker, unattempted
   executions, empty batches, records around batches, nested batches, and
   truncation.
2. **Operation.** `quake.batch`, its verifier, the direct-reference diagnostic,
   the discarded-return warning, and the rejection of `batch` under `sample`,
   `observe`, and `run` in `Compiler.cpp`. Done when compiler tests cover them
   and show that optimization passes leave the operation in place.
3. **Every execution.** The lowering to `__quantum__rt__batch`, the compiler's
   one-pass report, and the base-class path that runs every execution, with
   output stopped after a deferred error. Done when, on `qpp-cpu`, shots arrive
   in order holding everything each execution records, including from callees
   and a nested `batch`; a failure marks only its shot and keeps only what was
   published before it; and zero executions give an empty batch.
4. **Decomposition.** The decomposition pass. Done when the decomposed form
   gives the same shots as the native form, and a failure gives the expected
   failed and unattempted outcomes.
5. **C++ frontend.** `cudaq::batch` in `ConvertExpr.cpp`. Done when the tests
   of steps 3 and 4 run from C++ source.
6. **Replay prototype.** Done when NVQIR runs a kernel with gates skipped and
   measurement results supplied in the order a probe recorded them, writes its
   records, and leaks no allocations.
7. **One pass.** The outcome table, probe, simulator predicate, replay, and
   Stim override, with a test-visible report of which path ran. Done when
   one-pass and every-execution results match as distributions, including
   computed records and ancillas measured mid-circuit, and the reported path
   is:

   | Kernel | `qpp-cpu` | `density-matrix-cpu` | Stim |
   | --- | --- | --- | --- |
   | No feedback, no reset, no noise | one pass | one pass | one pass |
   | Reset or noise | every execution | one pass | one pass |
   | Gate on a qubit after measuring it | every execution | every execution | one pass |
   | Measurement feedback | every execution | every execution | every execution |
   | Runs a `batch` or `frequencies` | every execution | every execution | every execution |

8. **`run` entry kernel.** Done when launching it gives one shot per execution
   holding the returned value, matching `run` on the same kernel.

Steps 1 to 3 give the first usable slice. Steps 4 and 6 can proceed in parallel
after step 3, and step 7 starts once step 6 succeeds. If replay is not
feasible, one pass is limited to kernels whose records are all raw measurement
results, which the simulator can fill in from the table by reference; that
still gives Stim its one-pass path.

The checks belong in the compiler tests under `cudaq/test`, the decoder tests
under `unittests/output_record`, and the C++ execution tests under
`targettests/execution`.

## Done when

- A C++ kernel started with `launch` on a local simulator runs `batch`, and
  everything each execution records arrives in its own shot with its status,
  in execution order, including for nested batches and failed executions.
- Stim runs eligible batches in one pass, and the other simulators follow the
  one-pass table above.
- The generated `run` entry kernel, started with `launch`, records each
  execution's returned value in its shot.
- The tests of the first step and the existing `sample`, `observe`, and `run`
  regression suites pass.

## Later work

- `frequencies` reuses the outcome table: a simulator prepares once when it
  can, draws every shot, and counts the register's readouts. Its decomposition
  is a `batch` of a readout kernel with `count_width` set.
- Python `batch`, a label argument, and kernels passed as arguments, such as a
  `cudaq::qkernel` parameter.
- Providers implement `batch` by submitting one execution with the shot count
  and writing each provider shot's output as a shot.
- `run` moves onto its entry kernel and `launch`, which replaces its host loop
  on local simulators and gives kernels without feedback the one-pass path.

## Feedback wanted

- Replay: running a kernel's code again with gates skipped and measurement
  results supplied. Is there a reason it cannot work in NVQIR, for example with
  allocation tracking or with simulators that keep state outside the base
  class?
- Returned values are not published by `batch`, so a kernel that returns its
  result must record it or be wrapped. Is the compiler warning enough, or should
  `batch` reject kernels whose returned value it would discard?
- `batch` is a statement rather than a loop over execution values. A loop would
  read as if its body ran once per execution, which a native implementation
  never does.
- Stopping output after a deferred kernel error also changes the first step's
  `launch`, where records written after a failure are kept today.
