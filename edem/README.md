# cudaq-edem

> [!NOTE]
> This library's API, ABI, and packed format are unstable and subject to
> breaking changes during 0.x development.
> It is provided as-is for the sake of open development and the benefit of
> developers interested in using it on that basis.
> Feedback and contributions are always welcome, just please understand that
> its purpose is the support of other user-facing components in CUDA-Q.

cudaq-edem provides shared data structures and operations for extended detector
error models (EDEMs). Its packed representation and C API allow compilers and
runtime components to exchange and evaluate EDEMs.

This component provides caller-owned sparse GF(2) matrices, typed linear maps,
and open EDEM values.
It constructs, validates, packs, reads, and evaluates models independently of
cudaq-logical. The public interface is C11. The private implementation uses
C++20 without exceptions, RTTI, or a C++ runtime dependency. Setup operations
use per-call allocation callbacks, with `malloc`/`free` as the default.
Evaluation uses caller vectors and never allocates.

GF2 sources live in `math/gf2`. cudaq-edem owns their combined installation and
CMake package. GF2 has no separate package or release version.

## Standalone build

Building the libraries requires CMake 3.23 or newer, a C11 compiler, and a C++20
compiler. C applications can consume the installed package without enabling C++.

From the CUDA-Q repository root:

```sh
cmake -S edem -B build/edem -DBUILD_SHARED_LIBS=ON
cmake --build build/edem
ctest --test-dir build/edem --output-on-failure
cmake --install build/edem --prefix /path/to/install
```

Set `BUILD_SHARED_LIBS=OFF` for static libraries and
`CUDAQ_EDEM_BUILD_TESTS=OFF` to omit tests. The standalone build brings GF2 in
from the sibling source directory.
GF2 can also build and test independently, without configuring cudaq-edem:

```sh
cmake -S math/gf2 -B build/gf2 -DBUILD_SHARED_LIBS=ON
cmake --build build/gf2
ctest --test-dir build/gf2 --output-on-failure
```

Use `CUDAQ_GF2_BUILD_TESTS=OFF` to omit its sparse-matrix and typed-map tests.
When included by cudaq-edem, their default follows `CUDAQ_EDEM_BUILD_TESTS`.
GF2's standalone build does not create another distribution or install package.

## Python bindings and wheel

Python bindings use nanobind and require Python 3.11 or newer. Enable them in a
native build with `CUDAQ_EDEM_BUILD_PYTHON=ON` after
installing `nanobind>=2.12,<3` into the chosen Python environment. Set
`Python_EXECUTABLE` to select an interpreter. Standalone native builds default to
`CUDAQ_EDEM_BUILD_PYTHON=OFF`.

Native Python bindings install under
`lib/pythonX.Y/site-packages/cudaq_edem` by default. Set
`CUDAQ_EDEM_PYTHON_INSTALL_DIR` to change the package directory relative to
`CMAKE_INSTALL_PREFIX`. `scripts/build_cudaq.sh -L` sets it to `cudaq_edem`,
beside the native installation's `cudaq` package, so the same `PYTHONPATH`
entry exposes both packages.

The `cudaq-edem` wheel includes the `cudaq_edem` Python package, both native
libraries, headers, and CMake exports. The Python module owns aligned buffers
and delegates construction, validation, and evaluation to the C interface.
Python requires no NumPy or Stim dependency. Dependent packages can link to the
standalone wheel's native libraries and use its ownership protocol to exchange
packed EDEM values without bundling another copy of the libraries.

Python exposes EDEM values, sparse matrices with buffer access to their
indices, serial composition, diagrams of EDEM occurrences with contraction to
a stated boundary, opening of input bundles, and checked DEM projection.
Generic typed-map construction, diagrams of generic maps, sparse arithmetic
and section access are available through the C interface.

From the repository root, build the source distribution and its wheel:

```sh
python3 -m pip install "build[virtualenv]"
python3 edem/scripts/build_wheel.py --outdir dist/edem
```

The script stages the cudaq-edem and GF2 sources with `pyproject.toml.edem` as the
standard `pyproject.toml`. It leaves the repository's main wheel configuration
unchanged. Scikit-build-core builds the standalone cudaq-edem project and
packages its CMake installation. The wheel version comes from `CUDAQ_EDEM_VERSION`.

Source staging copies only the exact paths in `edem/package-sources.txt`.
Add new package files to that manifest; missing files and paths outside the
source tree are errors. Build release artifacts from a clean checkout so listed
files also have their committed contents.

Install the resulting wheel with pip. A downstream CMake build can locate its
package configuration through the same Python environment:

```sh
cmake -S /path/to/consumer -B build-consumer \
  -Dcudaq-edem_DIR="$(python3 -c 'import cudaq_edem; print(cudaq_edem.get_cmake_dir())')"
```

Wheels use CPython and platform compatibility tags. The Deployments workflow
builds Linux wheels for CPython 3.11 through 3.14 in a `manylinux_2_28` container
(`.github/workflows/edem_wheels.yml`), repairs them with `auditwheel`, and runs
`check_wheel.py` on the repaired wheel. It attaches the wheels and the source
distribution to the draft release. The `cudaq` package depends on the exact
`cudaq-edem` version from `CUDAQ_EDEM_VERSION` on Linux, so `pip install cudaq`
installs it. PyPI never accepts a second upload of a version, so a Deployments
run that creates a release fails if `CUDAQ_EDEM_VERSION` is already on PyPI with
different sources (see `edem/scripts/check_pypi_version.py`). Bump the version
before publishing changes. The Deployments release images also install the
Python 3.12 wheel into the system Python. Publish `cudaq-edem` to PyPI before
`cudaq`.

## CUDA-Q build

Append `edem` to `CUDAQ_ENABLE_PROJECTS`, for example:

```sh
cmake -S . -B build -DCUDAQ_ENABLE_PROJECTS="cudaq;runtime;edem"
```

The top-level CUDA-Q configuration retains its usual toolchain and dependency
requirements. cudaq-edem tests default to off in a parent build; enable them with
`CUDAQ_EDEM_BUILD_TESTS=ON`.

When `CUDAQ_ENABLE_PROJECTS` also includes `python`, cudaq-edem Python bindings
default to on. Set `CUDAQ_EDEM_BUILD_PYTHON=OFF` to omit them, or set it to `ON`
to build them independently of the parent's Python selection. Explicit
component options take precedence over these defaults.

## Installed package

Use the same targets in source-tree and installed builds:

```cmake
find_package(cudaq-edem CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE cudaq::edem)
```

Add the installation prefix to `CMAKE_PREFIX_PATH`. The package also exports
`cudaq::gf2`; linking cudaq-edem supplies that dependency transitively. Both
targets share the cudaq-edem distribution version.

Each native shared library exports an explicit list of C symbols. On ELF,
the cudaq-edem and GF2 lists use the `CUDAQ_EDEM_0.1` and `CUDAQ_GF2_0.1` ABI version
nodes. macOS derives its export lists from the same files. Build checks verify
the complete exported surface and, on ELF, each symbol's version node.

Headers, static archives, and package configuration files belong to the
development install component; shared libraries belong to the runtime component.
Parent CUDA-Q builds supply their component names. Standalone builds use
`Development` and `Runtime`. Python bindings and their third-party notices
belong to `EDEMPython`.

## Packaging checks

The tests compile and link C and C++ consumers using the build-tree targets,
then install, relocate, and consume the package from a separate build. They
also exercise a parent that defines GF2 before adding cudaq-edem and installs both
libraries through one `Core` component, and a standalone build with custom
library and header installation directories.

Component checks exhaust the responses of an open syndrome-round fixture,
including incoming boundary errors and faults that survive at the output.
They also check sparse construction, exact fault groups, canonical packing,
relocation, invalid content, large fault distributions, and canonical packed
bytes. GF2's own tests under `math/gf2/test` check sparse matrices, typed maps,
multiwire bundles and the trailing directory without linking cudaq-edem. Native build
checks permit `malloc`/`free` only in GF2's default allocator and reject other
allocator imports, C++ runtime dependencies, and exports outside the C API.
Failure-injection and bounded-arena tests check callback routing, cleanup and
result publication. Relocated package checks also build a consumer
that enables only C, for both shared and static libraries.

When Python bindings are enabled, CTest also checks the build-tree import.
Its value tests require the native producer helper and exercise ownership
transfer, callback lifetimes, and allocation-failure cleanup. The helper is
absent from installed packages.
`edem/test/check_wheel.py` installs a wheel into a fresh virtual environment,
imports its extension, loads both native libraries, relocates the installed
package, and compiles C and C++ consumers against its CMake exports. Run it with
the path to the wheel as its argument.

`edem/test/check_sdist.py --outdir dist/edem` builds from a temporary source
tree containing additional unlisted files. It checks the source archive against
the manifest and source contents, then copies the source archive and its wheel
to the requested output directory. This check requires no Git metadata.

## Native interface and memory

The C headers are the native user surface. `cudaq/gf2/core.h` provides sparse
matrices and their arithmetic; `cudaq/gf2/map.h` provides typed linear maps and
their packed storage; `cudaq/gf2/diagram.h` provides diagrams of typed maps and
their contraction. `cudaq/edem/core.h` adds semantic construction, presentation
and distribution checks, endpoint translation, and access to fault
distributions. `cudaq/edem/diagram.h` and `cudaq/edem/composition.h` add
diagrams of EDEMs, serial composition, opening of input bundles and DEM
projection.

Construction accepts matrix blocks keyed by semantic endpoints such as output
syndrome of code bundle 2. Producers supply code presentations and
coefficients; cudaq-edem builds the type table and bundles. It returns a
checked `cudaq_edem_view`
containing a GF2 map in its `.map` member. EDEM getters accept this distinct
checked type. Use `&value.map` with the GF2 map API for bundles, widths,
offsets, blocks, vector sizes and evaluation.
There is no duplicate EDEM map-getter family or apply function.
`cudaq_edem_resolve_endpoint` and `cudaq_edem_describe_wire` translate vocabulary
between semantic endpoints and generic bundle/wire coordinates.

Construction is one call. The library computes storage requirements internally,
allocates temporary scratch and an exact packed result, and returns a
caller-held `cudaq_gf2_owned_buffer` with a checked, borrowed view:

```c
cudaq_gf2_owned_buffer owner = {0};
cudaq_edem_view value;
cudaq_edem_status status = cudaq_edem_construct(&description, NULL, &owner, &value);
if (status == CUDAQ_EDEM_OK) {
  /* Query or evaluate value.map while owner.data remains alive and immutable. */
  cudaq_gf2_owned_buffer_release(&owner);
}
```

`cudaq_gf2_map_construct` provides the same ownership model for generic maps.
`cudaq/gf2/memory.h` defines GF2 allocation and ownership types shared by both
libraries. The owner stores the packed pointer,
size, deallocation callback and callback context directly; it needs no hidden
header, allocated descriptor, reference count or library handle. It is a unique
owner: move it by copying the record and clearing the source. Release clears the
record and invokes the captured callback once. The callback, its code and its
context must remain alive until release. Moving an owner does not move its bytes
or invalidate existing borrowed views.

Each setup call accepts an optional `cudaq_gf2_memory` with separate `scratch` and
`result` allocator slots. A null policy uses `cudaq_gf2_default_allocator()` for
both. An explicit used slot must provide both callbacks; missing callbacks are
invalid, and there is no fallback to the system allocator. The same provider
may fill both slots. Scratch is released before returning and is never retained;
the result captures only its deallocator and context, not the policy object.
Construct requires an empty result owner. Failures leave output owners and
views unchanged and release all temporary or unpublished allocations.

For bounded operation, `cudaq/gf2/bump_allocator.h` supplies a C11 header-only
provider over caller storage. Its deallocator does nothing. Exhaustion returns
`ALLOCATION_FAILED`, and failed operations do not rewind the arena cursor.
Use separate scratch and result arenas when scratch should be reset after each
call; reset an arena only when none of its allocations remain live. There is no
public exact-size preflight for packed map construction. The low-level CSC
matrix builder retains its caller-buffer interface.

To load an EDEM, call `cudaq_edem_read(buffer, size, memory, &value)`. It validates
GF2 content and EDEM semantics before publishing the checked view. Reading is
zero-copy: the view borrows the supplied aligned, immutable bytes. Read,
description validation and semantic checking use only the scratch slot.

Advanced callers with an already validated GF2 map can use `cudaq_edem_check`
to obtain a checked EDEM view. `cudaq_edem_schema()` declares recognized
sections for an explicit GF2 read; recognition alone does not establish EDEM
semantics. Ordinary loading
uses the EDEM reader so the semantic check cannot accidentally be skipped.
Checked views borrow immutable backing bytes; fabricating a struct or mutating
its backing bytes violates the token's initialization and lifetime rules.

Operations retain no state, caches or allocator policy between calls. Getters
and evaluation allocate nothing. The default provider is the only code in the
native libraries that imports `malloc` and `free`.

Canonical ordering sorts index arrays. Matrix interning uses fingerprints with
full equality checks. Fault coverage uses one bit per indicator. The semantic
constructor also stages its lowered map description and canonical EDEM section
payloads in temporary scratch; its storage is linear in the input size.
Packed values remain independent of this setup storage.

## C++ ownership helper

The installed header `cudaq/edem/owned.hpp` provides
`cudaq::edem::v0::PackedEDEM`, a move-only C++17 owner over the C ownership
record and a checked EDEM view. Its operations return C status codes and work
with exceptions and RTTI disabled. Construction takes the semantic C description.

cudaq-logical can keep this owner in compiler code and translate status codes
into LLVM or MLIR diagnostics. A library such as cudaq-qec can reuse it inside
its model implementation and provide its own public C++ type for decoder-facing
operations. An implementation behind a pointer keeps the helper out of that
type's binary layout. This reuses ownership and validation without duplicating
the library's domain API.

Applications may use the installed header directly. It is a source convenience,
compiled in each consumer with hidden visibility and a versioned inline
namespace. Cross-package exchange uses the C ownership record and packed bytes;
each receiving consumer obtains its own checked view.

For a caller-supplied description and optional memory provider:

```cpp
cudaq::edem::PackedEDEM model;
auto status = cudaq::edem::PackedEDEM::construct(description, model, memory);
if (status != CUDAQ_EDEM_OK)
  return status;

const cudaq_edem_view &view = model.view();
// Use the C EDEM getters and GF2 operations while model owns the bytes.
```

`construct` replaces its output on success and preserves it on failure.
`adopt` validates an aligned, uniquely owned C record and consumes it only
on success, without copying the payload. `clone` makes an independent copy
and validates it through a fresh read. `release` returns the C record and
clears the owner and cached view; `reset` frees the payload. A view requires
a nonempty owner and cannot be obtained from a temporary. Copy a C view token
before moving an owner if that token must survive the move; references into the
helper object itself follow that object's lifetime and state.

Setup methods accept the same per-call memory provider as the C API, including
reusable scratch arenas. The helper retains only the result's C ownership record.
Allocator callbacks and contexts must outlive the owner and any released record.
Consumers that retain callback or module dependencies beside the helper must
destroy the payload owner first. Python producers can release the C record into
the capsule protocol in `cudaq/edem/python.h`.

## Component boundary

EDEM supports the map
`(F, V_in, S_in, L_in) -> (D, O, Success, V_out, S_out, L_out)`.
Each code bundle has three wires, `(V,S,L)`, with widths `(v,s,2k)`.
Input and output code bundle counts are independent.

A type is a nonempty UTF-8 name, a role and a wire count. Names compare by exact
UTF-8 bytes, without normalization. Types are nominal, with no subtyping.
Free bundles do not participate in wiring. Interface bundle compatibility
requires matching type names, roles, wire counts and widths. Local type IDs are
indices, not cross-value identities. GF2 constructs, validates, applies and
contracts typed maps; cudaq-edem attaches presentations and fault laws to the
same operations on its packed values.

EDEM uses four reserved, single-wire free types: `edem.fault`,
`edem.detector`, `edem.observable`, and `edem.success`. It retains all four in
its type table, including unused types. A presentation named `P` creates the
three-wire interface type `edem.code/P`. The separate, name-sorted presentation
table records `s`, `v` and `k` explicitly. Names are unique and identify a
presentation; equal names must have equal counts. A packed EDEM retains exactly
the presentations its code bundles use. Every bundle using that code type must
have the recorded `(v,s,2k)` widths. Presentation names identify generator
ordering and logical representatives; producers supply their code algebra and
coefficients.

A description carries its presentations in `code_table`, and code bundles name
them by index into that array. Construction checks the whole table: names are
nonempty UTF-8 and unique.

`cudaq_edem_shape` holds only port counts, with `input_code_count` and
`output_code_count` counting code bundles. `block_count` sits beside `blocks`
(`cudaq_edem_matrix_block`) in the description. On a checked value,
`cudaq_edem_get_code_count` returns the number of retained presentations and the
GF2 map shape returns the packed matrix block count.

GF2 owns type/bundle layout, block validation, canonical storage, matrix
interning, packing, reading and apply. cudaq-edem checks its vocabulary, permitted
input/output roles, presentation consistency, and structural zeros from V_in
to S_out and L_out. Fault inputs have one distribution per bundle. Exact
independent and mutually exclusive groups cover original indicators once;
separate bundles retain separate laws. Equal matrix blocks never identify
faults. Original indicators are used directly as fault coordinates.

The component consumes caller-provided coefficients and does not perform
circuit compilation. The open-round fixtures exercise this interface with
explicit coefficients, including boundary inputs and faults that survive at
the output.

## Fault distributions

Each probability must be finite and within `[0, 1]`, with no allowance on
individual bounds. Exclusive-group totals use compensated binary64 summation
and must not exceed `1 + CUDAQ_EDEM_EXCLUSIVE_TOTAL_TOLERANCE`. The named
constant is `1e-6`, a compatibility allowance on the total. Construction and
packed-value validation use the same check. Independent probabilities have no
group-total bound.

Packing preserves the supplied probability bits except for normalization of
negative zero to positive zero. It performs no probability renormalization.
Packed-value validation requires positive zero, preserving canonical bytes.

## Python construction

This open boundary-transfer example preserves the incoming coordinates and
adds one late data fault to the outgoing syndrome:

```python
from cudaq_edem import (
    CodePresentation, EDEM, Endpoint, FaultDistribution, MatrixBlock, PortKind,
    SparseMatrix,
)

identity = SparseMatrix(2, 2, [(0, 0), (1, 1)])
model = EDEM(
    codes=[CodePresentation("repetition-3", syndrome_count=2,
                            virtual_outcome_count=2, logical_qubit_count=1)],
    inputs=[0], outputs=[0],
    faults=[FaultDistribution.independent([0.01])],
    blocks=[
        MatrixBlock(Endpoint(kind), Endpoint(kind), identity)
        for kind in (PortKind.VIRTUAL, PortKind.SYNDROME, PortKind.LOGICAL)
    ] + [
        MatrixBlock(Endpoint(PortKind.SYNDROME), Endpoint(PortKind.FAULT),
                    SparseMatrix(2, 1, [(0, 0)])),
    ],
)
assert model.apply([1, 0, 0, 0, 0, 0, 0]) == [0, 0, 1, 0, 0, 0]
assert EDEM.from_bytes(model.to_bytes()).to_bytes() == model.to_bytes()
```

For constructor-created models, input vector order is F ports followed by
`(V,S,L)` for each input code bundle; output order is D, O, Success ports
followed by `(V,S,L)` for each output code bundle. Input ports thus partition
the columns of the EDEM matrix and output ports partition its rows. Values
loaded from packed bytes retain the GF2 map's bundle order. An endpoint and an
endpoint direction describe a port. `model.port(endpoint)` returns an input
port's width and offset; pass `direction=EndpointDirection.OUTPUT` for output
ports.

Properties return independent metadata/matrix copies. Reconstructing a loaded
value from these properties uses the constructor's bundle order. Use
`to_bytes()` and `from_bytes()` to preserve a loaded layout. Python loading
copies bytes once into aligned owner storage and validates them before
publication.

Native producers can instead return a single-use capsule following
`cudaq/edem/python.h`, containing a stable `cudaq_gf2_owned_buffer` record:

```python
model = EDEM.adopt(producer_capsule)
```

Adoption validates the bytes before consuming ownership and keeps their original
address. It retains the producer capsule so callback code and contexts can stay
alive through final release. Reusing a consumed capsule is an error; failed
validation leaves it available to its producer. Native producers can transfer
constructed results without intermediate strings or byte copies.
`from_bytes` remains the convenience entry point for serialized input.

## Packed format

The v0.x storage schemas are declared in `cudaq/gf2/format.h` and
`cudaq/edem/format.h`. These schemas are unstable during v0.x development.
Numeric ABI and format tags identify concrete development revisions, not major
releases.
Multibyte integers and IEEE binary64 probabilities are little-endian; indices
are 32-bit, and counts and offsets are 64-bit.

The common 64-byte header contains magic `CQGF2\0\0\0`, format revision, value
kind, total size, checked alignment and index-width constants, directory offset,
entry count, directory byte length, and a zero reserved field. The implemented
kind is a linear map. An EDEM is that map with presentation and distribution
sections, in the same buffer.

The directory is at the end. Each 32-byte entry records a unique section ID,
required/optional flags, element count, payload byte length and payload offset.
Entries sort by ID. Required IDs are below `0x80000000`; optional IDs are at or
above it, and flags must agree. Core map IDs are reserved below `0x10000`.
Extension schemas start at `0x10000`. The five required map sections are:

| ID | Payload |
|---|---|
| 1 | Types and their UTF-8 names |
| 2 | Input bundles, wire widths and vector offsets |
| 3 | Output bundles, wire widths and vector offsets |
| 4 | Sparse block bindings |
| 5 | Interned CSC matrices |
| `0x10000` | EDEM presentation table: type ID, s, v, k |
| `0x10001` | EDEM distributions associated with input fault bundles |

Required payloads follow the header, optional payloads follow those, and the
directory comes last. Nonempty payloads occur in directory order at aligned,
non-overlapping offsets. Empty payloads have offset zero. There are no unused
ranges other than alignment padding; all padding and reserved fields are zero.
The directory's byte extent ends exactly at total size.

Alignment is the fixed format constant of eight bytes. It is checked in the
header and is not a packing or sizing input. Python owners need only meet that
constant. Nested arrays use schema-defined natural alignment: eight for
64-bit arrays and records, four for 32-bit arrays, and one for strings. Every
reference within a section is relative to that section's start. Changing the
alignment requires a format revision.

Type names sort by UTF-8 bytes and local IDs are remapped. Bundle order is
preserved. Blocks sort by output bundle/wire, then input bundle/wire. Duplicate
endpoint pairs are rejected, zero blocks are omitted, and equal matrices are
stored once in first-use order. Packed wire offsets are checked against widths.
Fault groups sort by kind and first indicator, with sorted members and positive
zero probabilities. cudaq-edem checks their exact coverage with caller scratch.

A packed diagram is a second kind of value in the same container
(`CUDAQ_EDEM_KIND_DIAGRAM`, declared in `cudaq/edem/format.h`). It has exactly
three required sections: the registry record (the number of definitions and
the fingerprint of their packed bytes), one 32-bit definition index per node,
and one 16-byte record per wire, sorted by target node and bundle. The
definitions are not part of the value. Kinds from `0x10000` on belong to
extensions, as section IDs do; `cudaq_gf2_map_read` reads linear maps only.

Appending optional metadata preserves every required payload's bytes and
offset: copy the required region, emit optional payloads in ID order, write a
new trailing directory and update header layout fields. Unknown required
sections are unsupported; unknown optional sections can be skipped after their
bounds and padding are checked. Optional metadata does not change the map's
meaning.

## Serial composition and DEM projection

`cudaq/edem/composition.h` provides `cudaq_edem_compose_chain`,
`cudaq_edem_is_dem`, and `cudaq_edem_project_dem`. Serial composition connects
every output code bundle to the same ordinal input bundle of the next
occurrence. Counts and code presentations (name, `s`, `v` and `k`) must match.
The first input and last output boundaries remain exposed. Repeated definitions
create distinct occurrence fault ports with their original indicators and exact
independent/exclusive distributions.

The C++17 conveniences in `cudaq/edem/composition.hpp` use `PackedEDEM` and
return C status codes. For supplied native values:

```cpp
cudaq_edem_view occurrences[] = {
    prep.view(), sec.view(), sec.view(), sec.view(), mz.view()};
cudaq::edem::PackedEDEM composed, dem;
auto status = cudaq::edem::compose_chain(occurrences, 5, composed);
if (status != CUDAQ_EDEM_OK)
  return status;
return cudaq::edem::project_DEM(composed, dem);
```

Python calls the same native operations and returns owning values:

```python
from cudaq_edem import compose_chain, project_DEM

composed = compose_chain([prep, sec, sec, sec, mz])
dem = project_DEM(composed)
```

Closure is structural, including zero-width code bundles. Success outputs and
exclusive groups do not prevent closure. Strict projection rejects either
exposed boundary. The semantic format already uses original indicator
coordinates, so projection copies the closed packed EDEM into an independently
owned, checked DEM value without changing its basis or fault laws. Detector,
observable and success matrices remain its fault-to-output blocks. Ports
retain occurrence/local-port order; consumers concatenate columns by fault
port and then original indicator. Projection does not convert exclusive laws
to independent errors or serialize a Stim detector error model.

The serial composer is a reference operation. Contraction of a diagram, in a
later section, is the way to compose EDEMs; on the diagram that wires each
occurrence to the next, with the boundary that keeps everything, it returns
the bytes of `cudaq_edem_compose_chain`. The serial composer shares no code
with contraction: it evaluates basis columns through native GF2 typed-map
apply and materializes the complete result, so its cost grows with the number
of source columns and downstream maps. Operations retain no state or caches.
Scratch and results use the same per-call memory provider as construction.

## Sparse arithmetic

`cudaq_gf2_csc_multiply` and `cudaq_gf2_csc_add` compute products and sums of
validated CSC matrices into caller arrays, like `cudaq_gf2_csc_construct`. The
product of `left` and `right` builds each result column as the sum of the left
columns that the right column selects, with one scratch byte per row.
`cudaq_gf2_csc_multiply_bound` returns the row-index capacity a product needs:
per result column, the nonzeros of the selected left columns, capped by the row
count. Neither operation allocates.

## Diagrams and contraction

A diagram is a borrowed description, not an object with state.
`cudaq_gf2_diagram` holds a table of checked maps (the definitions), one
definition index per node, and wires. A node is one occurrence of its
definition, and a definition can occur any number of times. A port is
`(node, bundle)`. A wire carries an output bundle of one node to an input
bundle of a later node; both are interface bundles of one type with equal
widths. Node indices are a topological order, an input bundle has at most one
driver, and an output bundle at most one consumer.

`cudaq_gf2_diagram_contract` turns a convex, nonempty set of nodes into one
map. A set is convex when no path leaves it and comes back. The caller states
the result's boundary (`cudaq_gf2_boundary`): an ordered list of input bundles,
which become the result's input bundles, and an ordered list of output
bundles, which become its output bundles. An input bundle that no node of the
set drives and that is not listed carries zero. An output bundle that is not
listed is dropped. An output bundle that a node of the set consumes can still
be listed; the result then also reports the value on that wire. Without a
boundary the result keeps everything: every input bundle that no node of the
set drives and every output bundle that no node of the set consumes, in node
order, then bundle order. `cudaq_gf2_diagram_boundary` returns that list.

Contraction is one pass over the nodes in order. Each wire holds, for every
boundary input that reaches it, the matrix from that input; a node multiplies
its blocks into what arrives and adds parallel paths. An identity block passes
its factor on without a copy, and outputs that nobody reads are not computed.
Work and scratch grow with the nonzeros of these intermediate blocks.
Validation walks the whole diagram, so a caller that contracts many small sets
of a large diagram can pass each set as a diagram of its own.

`cudaq/edem/diagram.h` applies this to EDEMs. `cudaq_edem_diagram` is the same
diagram with checked EDEM views as its definitions: the definitions are the
registry, and nodes are occurrences with fault indicators and laws of their
own. Ports use the bundle indices of the definitions' maps, which
`cudaq_edem_resolve_endpoint` returns; only code bundles can be wired.
`cudaq_edem_contract` returns an ordinary EDEM. Its boundary chooses, port by
port, what the result keeps:

| Port | Listed | Not listed |
|---|---|---|
| Fault port | Kept, with its exact law | Left out: its faults do not occur |
| Input code bundle | Stays open | Closed with zero |
| Detector, observable or success port | Kept | Dropped |
| Output code bundle | Stays open | Dropped |

The result groups its ports by kind (fault ports, then input code bundles;
detector, observable and success ports, then output code bundles) and keeps
the listed order within a kind. `cudaq_edem_diagram_boundary` returns the
boundary that keeps everything, in that order. With it, a chain wired bundle
by bundle contracts to the bytes of `cudaq_edem_compose_chain`, the
independent reference that the tests compare against.

```c
/* Three rounds of one definition and a readout, wired in a chain. */
const cudaq_edem_view definitions[] = {round, readout};
const uint32_t nodes[] = {0, 0, 0, 1};
const cudaq_gf2_diagram_wire wires[] = {
    {{0, round_out}, {1, round_in}},
    {{1, round_out}, {2, round_in}},
    {{2, round_out}, {3, readout_in}}};
const cudaq_edem_diagram diagram = {2, 4, definitions, nodes, 3, wires};

/* The last two nodes, with the faults of both and the detectors of both. */
const uint32_t window[] = {2, 3};
const cudaq_gf2_diagram_port inputs[] = {{2, 0}, {3, 0}, {2, round_in}},
                             outputs[] = {{2, 0}, {3, 0}};
const cudaq_gf2_boundary boundary = {3, 2, inputs, outputs};
cudaq_gf2_owned_buffer owner = {0};
cudaq_edem_view contracted;
cudaq_edem_status status = cudaq_edem_contract(
    &diagram, window, 2, &boundary, NULL, &owner, &contracted);
```

`cudaq_edem_open_inputs` replaces input code bundles by fault ports. What
enters on an opened bundle is treated as unknown: its V, S and L coordinates
become the indicators of one new fault port, each an independent mechanism
with the given prior, and the response column of an indicator is the column
of its coordinate. A contracted window whose remaining input bundles are
opened and whose output bundles were not listed is closed, so it continues
through `cudaq_edem_project_dem`, `cudaq_edem_into_independent_faults_dem` and
`cudaq_edem_coalesce_dem_columns`.

`cudaq_edem_diagram_pack` writes a diagram's nodes and wires with the
fingerprint of its registry; `cudaq_edem_diagram_read` checks packed bytes
against a registry and returns a diagram that borrows them.
`cudaq_edem_registry_fingerprint` identifies a registry by its size and the
packed bytes of its definitions, in order. It tells registries apart when a
diagram is read or a cached result is looked up; it is not a cryptographic
digest.

In Python, a `Diagram` holds the registry, the nodes and the wires, and calls
the same operations:

```python
from cudaq_edem import Diagram, Endpoint, PortKind, open_inputs, project_DEM

diagram = Diagram([round_model, readout])
for definition in (0, 0, 0, 1):
    diagram.add(definition)
for node in range(1, 4):
    diagram.connect(node - 1, 0, node, 0)   # code bundle ordinals

inputs, outputs = diagram.boundary([2, 3])  # (node, bundle) ports
window = diagram.contract([2, 3], inputs=inputs, outputs=outputs)
dem = project_DEM(open_inputs(window, [(0, 0.5)]))

block = dem.block(Endpoint(PortKind.DETECTOR, 0), Endpoint(PortKind.FAULT, 0))
offsets, rows = block.column_offsets, block.row_indices  # memoryviews

packed = diagram.to_bytes()
again = Diagram.from_bytes(packed, diagram.definitions)
```

`add` also accepts an EDEM value, which joins the registry the first time it
is used. `connect`, `wires`, `exposed_inputs` and `exposed_outputs` name code
bundles by ordinal; `boundary` and `contract` name ports by `(node, bundle)`,
and `EDEM.bundle(endpoint, direction=...)` gives the bundle of an endpoint.
`block` returns one matrix by its endpoints. `column_offsets` and
`row_indices` are read-only memoryviews of unsigned 64-bit and 32-bit integers
that copy nothing and keep their matrix alive; NumPy can wrap them, and the
package does not need it.

## Exact noise conversion and column coalescing

Noise transformations are separate native operations in `cudaq/edem/noise.h`.
They return independently owned DEMs and leave their inputs unchanged:

```python
from cudaq_edem import factorize_dem, coalesce_dem_columns

independent = factorize_dem(dem)
reduced, source_to_result = coalesce_dem_columns(independent)
```

`cudaq_edem_into_independent_faults_dem` preserves response columns and
ports. It keeps independent probabilities and exactly factors supported
exclusive channels into independent mechanisms. A supported exclusive group
has 3 or 15 equally probable alternatives whose complete response columns,
including identity,
form a uniform linear image of the one- or two-qubit Pauli group. The total
probability must be at most `3/4` or `15/16`, respectively. Unsupported groups
return `CUDAQ_EDEM_UNSUPPORTED_DISTRIBUTION`; conversion never approximates or
renormalizes their laws. These conditions are checked from the response columns,
including zero responses and collisions. The joint detector, observable, and
success distribution is preserved. Converted coordinates label independent
mechanisms with the same responses, rather than the original physical events.

`cudaq_edem_coalesce_dem_columns` requires independent groups. It merges equal
complete responses using the parity probability `p + q - 2*p*q`, evaluated
stably for small probabilities and probabilities above one half. It discards
zero responses and zero-probability combined mechanisms. The result has one
fault port and at most one port for each output kind; global rows retain
detector, observable, then success order, each in original port/row order.
Distinct columns sort lexicographically by their sorted global row IDs.
Per-kind row totals and the result column count must fit `uint32_t`.

The C operation also returns an owned `uint64_t` array mapping each input
response column to its result column. `UINT64_MAX` denotes a discarded
mechanism. Python returns the mapping as a list, using `None` for discarded
mechanisms. Factorization preserves column coordinates, so this mapping can
also refer back to the original DEM's response columns. It does not map sampled
independent events back to categorical physical events; retain the original
DEM for its exact source laws and occurrence bindings.

The C++17 helpers `factorize_dem` and `coalesce_dem_columns` in
`cudaq/edem/noise.hpp` use `PackedEDEM` and the move-only `ColumnMapping` owner,
returning C status codes without exceptions. Both operations use the same
per-call scratch/result resources as construction. Coalescing uses sparse
response columns and sorting, with memory linear in columns and nonzeros.
Formatting adapters consume the transformed DEM without changing probabilities,
merging columns, or introducing a simulator dependency into the library.
