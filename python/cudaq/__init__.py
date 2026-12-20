# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import multiprocessing
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy

# Split wheels share the cudaq namespace across installation prefixes. The
# frontend owns this initializer; core alone is a namespace package.
from pkgutil import extend_path as _extend_path

__path__ = _extend_path(__path__, __name__)

from . import core as _core

_core_lib = Path(_core.__file__).parent / "lib"
if _core_lib.is_dir():
    # Resolve shared providers before loading the frontend extension. Relative
    # RPATHs alone cannot reach core when pip reuses it from another prefix.
    import ctypes as _ctypes
    from .mlir._mlir_libs import _backends
    _ctypes.CDLL(
        str(_core_lib /
            ("libnvqir.dylib" if sys.platform == "darwin" else "libnvqir.so")),
        mode=_ctypes.RTLD_GLOBAL
        if sys.platform == "darwin" else _ctypes.RTLD_LOCAL)

# ============================================================================ #
# Enable logging to match the CUDAQ_LOG_LEVEL environment variable.
# ============================================================================ #
if os.environ.get("CUDAQ_LOG_LEVEL", ""):
    import logging
    logger = logging.getLogger("cudaq")

    level = os.environ["CUDAQ_LOG_LEVEL"].upper()
    if level == "DEBUG":
        logger.setLevel(logging.DEBUG)
    elif level == "INFO":
        logger.setLevel(logging.INFO)
    elif level == "WARNING":
        logger.setLevel(logging.WARNING)
    elif level == "ERROR":
        logger.setLevel(logging.ERROR)
    else:
        print(f"Unrecognized CUDAQ_LOG_LEVEL={level}, defaulting to INFO")
        logger.setLevel(logging.INFO)

    # Attach a console handler so CUDA-Q log messages are visible when run.
    if not any(
            isinstance(handler, logging.StreamHandler)
            for handler in logger.handlers):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter(
                fmt=
                "[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
        logger.addHandler(console_handler)

from ._metadata import cuda_major
from ._packages import get_library_path

# Set the multiprocessing start method to `forkserver` if not already set
if multiprocessing.get_start_method(allow_none=True) is None:
    multiprocessing.set_start_method('forkserver')


# ============================================================================ #
# CUDA Library Path Configuration
# ============================================================================ #
def _configure_cuda_library_paths() -> None:
    """
    Sets the `CUDAQ_DYNLIBS` environment variable with paths to required
    CUDA libraries based on the detected CUDA version.
    """
    # Skip if already configured or CUDA not detected
    if "CUDAQ_DYNLIBS" in os.environ or cuda_major is None:
        return

    # Library configuration: (package_name_template, library_filename_template)
    # Common libraries
    common_libs: Dict[str, Tuple[str, str]] = {
        'cutensor': ('cutensor-cu{cuda_major}', 'libcutensor.so.2'),
        'custatevec': ('custatevec-cu{cuda_major}', 'libcustatevec.so.1'),
        'custabilizer': ('custabilizer-cu{cuda_major}', 'libcustabilizer.so.0'),
        'cutensornet': ('cutensornet-cu{cuda_major}', 'libcutensornet.so.2'),
        'cudensitymat': ('cudensitymat-cu{cuda_major}', 'libcudensitymat.so.0'),
    }

    # CUDA 12 specific libraries
    cuda_12_specific: Dict[str, Tuple[str, str]] = {
        'curand': ('nvidia-curand-cu{cuda_major}', 'libcurand.so.10'),
        'cudart':
            ('nvidia-cuda_runtime-cu{cuda_major}', 'libcudart.so.{cuda_major}'),
        'nvrtc':
            ('nvidia-cuda_nvrtc-cu{cuda_major}', 'libnvrtc.so.{cuda_major}'),
        'cublas': ('nvidia-cublas-cu{cuda_major}', 'libcublas.so.{cuda_major}'),
        'cublaslt':
            ('nvidia-cublas-cu{cuda_major}', 'libcublasLt.so.{cuda_major}'),
        'cusolver': ('nvidia-cusolver-cu{cuda_major}', 'libcusolver.so.11'),
        'cusolvermg': ('nvidia-cusolver-cu{cuda_major}', 'libcusolverMg.so.11'),
    }

    # CUDA 13 specific libraries
    cuda_13_specific: Dict[str, Tuple[str, str]] = {
        'curand': ('nvidia-curand', 'libcurand.so.10'),
        'cudart': ('nvidia-cuda_runtime', 'libcudart.so.{cuda_major}'),
        'nvrtc': ('nvidia-cuda_nvrtc', 'libnvrtc.so.{cuda_major}'),
        'nvrtc_builtins':
            ('nvidia-cuda_nvrtc', 'libnvrtc-builtins.so.{cuda_major}.0'),
        'cublas': ('nvidia-cublas', 'libcublas.so.{cuda_major}'),
        'cublaslt': ('nvidia-cublas', 'libcublasLt.so.{cuda_major}'),
        'cusolver': ('nvidia-cusolver', 'libcusolver.so.12'),
        'cusolvermg': ('nvidia-cusolver', 'libcusolverMg.so.12'),
    }

    # Load dependencies first
    load_order: List[str] = [
        'cudart', 'curand', 'nvrtc', 'nvrtc_builtins', 'cublaslt', 'cublas',
        'cusolver', 'cusolvermg', 'cutensor', 'custatevec', 'cutensornet',
        'cudensitymat', 'custabilizer'
    ]

    # Select library configuration based on CUDA version
    if cuda_major == 12:
        lib_config = {**common_libs, **cuda_12_specific}
    elif cuda_major == 13:
        lib_config = {**common_libs, **cuda_13_specific}
    else:
        warnings.warn(f"Unsupported CUDA version {cuda_major}.", RuntimeWarning)
        return

    # Colon-separated list of library paths for `LinkedLibraryHolder` to load
    library_paths: List[str] = []

    # Attempt to load each library
    for lib_name in load_order:
        if lib_name not in lib_config:
            continue

        package_template, lib_filename_template = lib_config[lib_name]

        try:
            # Resolve package and library names
            package_name = package_template.format(cuda_major=cuda_major)
            lib_filename = lib_filename_template.format(cuda_major=cuda_major)
            # Get library directory and construct full path
            lib_dir = get_library_path(package_name)
            lib_path = os.path.join(lib_dir, lib_filename)
            # Verify the library file exists
            if not os.path.isfile(lib_path):
                raise FileNotFoundError(f"Library file not found: {lib_path}")

            library_paths.append(lib_path)

        except Exception:
            continue

    os.environ["CUDAQ_DYNLIBS"] = ":".join(library_paths)


# CUDAQ_DYNLIBS must be set before any other imports that would initialize
# `LinkedLibraryHolder`.
try:
    _configure_cuda_library_paths()
except Exception:
    import importlib.util
    package_spec = importlib.util.find_spec(f"cuda-quantum-cu{cuda_major}")
    if not package_spec is None and not package_spec.loader is None:
        print("Could not find a suitable cuQuantum Python package.")
    pass


def _discover_external_backends() -> None:
    """Load `cudaq.backends` entry points after runtime symbols are exported."""
    try:
        from importlib.metadata import entry_points as _entry_points
        import traceback as _traceback

        for _ep in _entry_points(group='cudaq.backends'):
            try:
                _ep.load()()
            except Exception:
                warnings.warn(
                    f"cudaq.backends entry point {_ep.name!r} failed to load:\n"
                    f"{_traceback.format_exc()}",
                    stacklevel=1,
                )
    except Exception:
        pass


def _patch_mlir_isinstance() -> None:
    import builtins

    from .mlir._mlir_libs import _mlir as _mlir_ext
    ir = _mlir_ext.ir
    value_base = getattr(ir, "Value", None)
    py_isinstance = builtins.isinstance
    for name in dir(ir):
        cls = getattr(ir, name)
        if not py_isinstance(cls, type) or "isinstance" in cls.__dict__:
            continue
        static_typeid = None
        try:
            static_typeid = cls.static_typeid
        except Exception:
            pass
        if static_typeid is not None:

            def _isinstance(other, _tid=static_typeid):
                try:
                    return other.typeid == _tid
                except Exception:
                    return False
        elif value_base is not None and cls is not value_base and \
                issubclass(cls, value_base):

            def _isinstance(other, _cls=cls, _isinst=py_isinstance):
                try:
                    return _isinst(other.maybe_downcast(), _cls)
                except Exception:
                    return False
        else:
            continue
        setattr(cls, "isinstance", staticmethod(_isinstance))


_patch_mlir_isinstance()
del _patch_mlir_isinstance

# ============================================================================ #
# Module Imports
# ============================================================================ #

from .display import display_trace
from .kernel.kernel_decorator import kernel, PyKernelDecorator
from .kernel.kernel_builder import (make_kernel, QuakeValue, PyKernel)
from .kernel.ast_bridge import (globalRegisteredOperations, PyASTBridge)
from .runtime.sample import sample
from .runtime.sample import sample_async, AsyncSampleResult
from .runtime.observe import observe
from .runtime.observe import observe_async
from .runtime.run import run
from .runtime.run import run_async
from .runtime import ptsbe
from .runtime.translate import translate
from .runtime.state import (get_state, get_state_async, to_cupy)
from .runtime.draw import draw
from .runtime.unitary import get_unitary
from .runtime.compile import compile
from .runtime.resource_count import estimate
from .runtime.resource_count import estimate_resources
from .runtime.dem import dem_from_kernel
from .runtime.vqe import vqe  # Removed! Use VQE from CUDA-QX
from .kernel.register_op import register_operation
from .mlir._mlir_libs._quakeDialects import cudaq_runtime

try:
    from qutip import Qobj, Bloch
except ImportError:
    from .visualization.bloch_visualize_err import install_qutip_request as add_to_bloch_sphere
    from .visualization.bloch_visualize_err import install_qutip_request as show
else:
    from .visualization.bloch_visualize import add_to_bloch_sphere
    from .visualization.bloch_visualize import show_bloch_sphere as show

# cudaq.logical is optional and may be absent. If cudaq-logical is installed, check that it
# can be imported. Catches cases where cudaq and cudaq-logical are installed in different
# directories, which is currently not supported.
try:
    from . import logical  # noqa: F401
except ImportError:
    # A failed import can leave half-initialized `cudaq.logical*` modules behind,
    # which would break any later attempt to import them.
    for _m in [
            m for m in sys.modules if m == f"{__name__}.logical" or
            m.startswith(f"{__name__}.logical.")
    ]:
        del sys.modules[_m]
    from importlib.metadata import PackageNotFoundError as _PkgNotFound, distribution as _dist
    try:
        _dist("cudaq-logical")
    except _PkgNotFound:
        pass
    else:
        import warnings as _warnings
        _warnings.warn(
            "cudaq-logical is installed but cudaq.logical could not be imported. "
            "cudaq.logical must live inside the same directory tree as cudaq "
            "(both wheels installed into the same site-packages, non-editable).",
            RuntimeWarning,
            stacklevel=2)

# Add the parallel runtime types
parallel = cudaq_runtime.parallel

# Primitive Types (stubs; used only in kernels, parsed to MLIR)
from .kernel_types import (_KERNEL_ONLY_ERROR_MESSAGE, measure_handle, qubit,
                           qvector, qview)

Pauli = cudaq_runtime.Pauli
Kernel = PyKernel
Target = cudaq_runtime.Target
State = cudaq_runtime.State
pauli_word = cudaq_runtime.pauli_word
Tensor = cudaq_runtime.Tensor
SimulationPrecision = cudaq_runtime.SimulationPrecision
Resources = cudaq_runtime.Resources
EstimateResult = cudaq_runtime.EstimateResult

# to be deprecated
qreg = qvector

# Operator API
from .operators import boson
from .operators import fermion
from .operators import spin
from .operators import custom as operators
from .operators.definitions import *
from .operators.manipulation import OperatorArithmetics
# needs to be imported, since otherwise e.g. evaluate is not defined
import cudaq.operators.expressions
from .operators.super_op import SuperOperator

InitialStateType = cudaq_runtime.InitialStateType

# Optimizers + Gradients
optimizers = cudaq_runtime.optimizers
gradients = cudaq_runtime.gradients
OptimizationResult = cudaq_runtime.OptimizationResult

# Runtime Functions
__version__ = cudaq_runtime.__version__
initialize_cudaq = cudaq_runtime.initialize_cudaq


def set_target(target, *, compile_target=None, **extra_config):
    """Set the backend used for CUDA-Q kernel execution.

    Can provide optional, target-specific configuration data via Python `kwargs`.

    Args:
      target: The CUDA-Q target that kernels run on at runtime, specified as a
        recognized target name (``str``) or a :class:`cudaq.Target` instance.
        Support for instances of ``cudaq._experimental.CustomTarget`` is
        experimental.
      compile_target: The ``cudaq._experimental.CompileTarget`` that kernels
        are compiled against before running on ``target``. If omitted, the
        target's default compile target is used. Not supported when
        ``target`` is a ``CustomTarget``, which carries its own compile
        target. This argument is experimental.
      **extra_config: Target-specific configuration for the named-target
        overload.

    Raises:
      TypeError: For unsupported target types or keyword arguments.
    """
    if isinstance(target, Target) or isinstance(target, str):
        # The overwhelmingly common case: a named target. Resolve it without
        # ever importing cudaq._experimental, so that module being
        # unavailable (e.g. not staged into an incremental build) can't
        # break ordinary target selection.
        return cudaq_runtime.set_target(target,
                                        compile_target=compile_target,
                                        **extra_config)

    from cudaq._experimental import CustomTarget

    if isinstance(target, CustomTarget):
        if compile_target is not None or extra_config:
            raise TypeError(
                "cudaq.set_target() does not accept keyword arguments when "
                "target is a cudaq._experimental.CustomTarget.")
        cudaq_runtime.set_target(target.compile_target, target.runtime_endpoint)
        return target

    raise TypeError(f"Unsupported target type: {type(target)}")


reset_target = cudaq_runtime.reset_target
has_target = cudaq_runtime.has_target
get_target = cudaq_runtime.get_target
get_targets = cudaq_runtime.get_targets
register_backend_path = cudaq_runtime.register_backend_path
_register_target_config = cudaq_runtime._register_target_config
_discover_external_backends()
del _discover_external_backends
set_random_seed = cudaq_runtime.set_random_seed
mpi = cudaq_runtime.mpi
num_available_gpus = cudaq_runtime.num_available_gpus

# Strong references to the noise models registered through the deprecated
# `cudaq.set_noise` API. `cudaq_runtime.set_noise` stores a borrowed pointer to
# the noise model in the QPU (`QPU::setNoiseModel`), so without these
# references a model that goes out of scope is freed while the runtime still
# points at it - the next kernel execution then reads freed memory, which shows
# up as a segmentation fault or, worse, as silently noiseless sampling.
# See https://github.com/NVIDIA/cuda-quantum/issues/5946.
_noise_model_refs = []


def set_noise(model):
    warnings.warn(
        "set_noise is deprecated; please use launch arguments or launch options.",
        DeprecationWarning,
        stacklevel=2)
    # Register first: if the runtime rejects the model the previously retained
    # references must stay intact, otherwise the still-registered model could
    # be collected while the runtime is using it.
    result = cudaq_runtime.set_noise(model)
    # Every model registered since the last `unset_noise` is kept alive, not
    # only the most recent one: work already queued on a QPU may still be
    # holding the earlier model. Re-registering the same object does not add a
    # second reference. The list is cleared by `unset_noise`.
    if not any(retained is model for retained in _noise_model_refs):
        _noise_model_refs.append(model)
    return result


def unset_noise():
    warnings.warn(
        "unset_noise is deprecated; please use launch arguments or launch options.",
        DeprecationWarning,
        stacklevel=2)
    # Unregister first so that a failure does not release models the runtime
    # may still reference.
    result = cudaq_runtime.unset_noise()
    _noise_model_refs.clear()
    return result


register_set_target_callback = cudaq_runtime.register_set_target_callback
unregister_set_target_callback = cudaq_runtime.unregister_set_target_callback

# Noise Modeling
KrausChannel = cudaq_runtime.KrausChannel
KrausOperator = cudaq_runtime.KrausOperator
NoiseModelType = cudaq_runtime.NoiseModelType
NoiseModel = cudaq_runtime.NoiseModel
DepolarizationChannel = cudaq_runtime.DepolarizationChannel
AmplitudeDampingChannel = cudaq_runtime.AmplitudeDampingChannel
PhaseFlipChannel = cudaq_runtime.PhaseFlipChannel
BitFlipChannel = cudaq_runtime.BitFlipChannel
PhaseDamping = cudaq_runtime.PhaseDamping
ZError = cudaq_runtime.ZError
XError = cudaq_runtime.XError
YError = cudaq_runtime.YError
Pauli1 = cudaq_runtime.Pauli1
Pauli2 = cudaq_runtime.Pauli2
Depolarization1 = cudaq_runtime.Depolarization1
Depolarization2 = cudaq_runtime.Depolarization2

# Functions
SampleResult = cudaq_runtime.SampleResult
ObserveResult = cudaq_runtime.ObserveResult
AsyncObserveResult = cudaq_runtime.AsyncObserveResult
EvolveResult = cudaq_runtime.EvolveResult
AsyncEvolveResult = cudaq_runtime.AsyncEvolveResult
AsyncStateResult = cudaq_runtime.AsyncStateResult
displaySVG = display_trace.displaySVG
getSVGstring = display_trace.getSVGstring

ComplexMatrix = cudaq_runtime.ComplexMatrix

testing = cudaq_runtime.testing

# target-specific. The ORCA bindings are only compiled into the extension when
# the ORCA target was built (CUDAQ_ENABLE_ORCA_BACKEND), so this must not be
# assumed present: importing cudaq at all would otherwise fail on a build that
# legitimately disabled it.
orca = getattr(cudaq_runtime, "orca", None)

# ============================================================================ #
# Utility Functions
# ============================================================================ #


def synthesize(kernel, *args):
    return PyKernelDecorator(None,
                             module=cudaq_runtime.synthesize(kernel, *args),
                             kernelName=kernel.name,
                             decorator=kernel)


def complex():
    """
    Return the data type for the current simulation backend,
    either `numpy.complex128` or `numpy.complex64`.
    """
    target = get_target()
    precision = target.get_precision()
    if precision == cudaq_runtime.SimulationPrecision.fp64:
        return numpy.complex128
    return numpy.complex64


def amplitudes(array_data):
    """
    Create a state array with the appropriate data type for the
    current simulation backend target.
    """
    return numpy.array(array_data, dtype=complex())


def to_bools(handles):
    """Bulk-discriminate a ``list[cudaq.measure_handle]`` into a
    ``list[bool]``. Device-only: this Python symbol exists so kernel
    code can call ``cudaq.to_bools(...)``; the AST bridge intercepts
    the call and lowers it to a vector form ``quake.discriminate`` on
    ``!cc.sequence<!quake.measure>``. Host-side invocation raises a
    ``RuntimeError``.
    """
    raise RuntimeError(_KERNEL_ONLY_ERROR_MESSAGE.format("cudaq.to_bools"))


def detector(*measurements):
    """Define a detector over one or more measurement results.

    A detector is a parity constraint: under noise-free execution the XOR of
    the referenced measurements is deterministic. Each call defines one
    detector. Arguments are individual ``cudaq.measure_handle`` values or a
    single ``list[cudaq.measure_handle]``.
    """
    raise RuntimeError(_KERNEL_ONLY_ERROR_MESSAGE.format("cudaq.detector"))


def logical_observable(*measurements, observable_index=0):
    """Define a logical observable over one or more measurement results.

    The variadic form uses ``observable_index = 0``. Codes with ``k``
    logical qubits should pass a single ``list[cudaq.measure_handle]`` and
    an explicit ``observable_index`` for each observable ``0..k-1``.
    """
    raise RuntimeError(
        _KERNEL_ONLY_ERROR_MESSAGE.format("cudaq.logical_observable"))


def detectors(prev, curr):
    """Define N detectors by pairing two measurement vectors element-wise.

    Standard form for cross-round detectors: each detector ``i`` is the
    parity of ``prev[i]`` and ``curr[i]``. Size agreement between ``prev``
    and ``curr`` is checked at runtime.
    """
    raise RuntimeError(_KERNEL_ONLY_ERROR_MESSAGE.format("cudaq.detectors"))


def __clearKernelRegistries():
    global globalRegisteredOperations
    globalRegisteredOperations.clear()


# Lazy-loaded modules. The `dynamics`, `kernels`, and `domains` packages pull
# in heavy dependencies that most users don't need on every import. Rather
# than importing them eagerly, we defer them until first access via
# `__getattr__` (PEP 562). Known names are mapped explicitly below;
# star-import names (like integrator classes) fall through to
# `_DEFERRED_STAR_MODULES` so new exports are picked up automatically.

_LAZY_ATTRS = {
    'DEMResult': '.runtime.dem',
    'Schedule': '.dynamics.schedule',
    'evolve': '.dynamics.evolution',
    'evolve_async': '.dynamics.evolution',
    'IntermediateResultSave': '.dynamics.helpers',
    'amplitude_encode': '.contrib.encoding',
    'angular_encode': '.contrib.encoding',
}

_LAZY_SUBMODULES = {
    'chemistry': '.domains.chemistry',
    'uccsd': '.kernels.uccsd',
    'ast': '.dbg.ast',
}

_DEFERRED_STAR_MODULES = [
    '.dynamics.integrators',
]


def __getattr__(name):
    # Fail fast for `dunder` attributes, which get probed by tools such as pytest
    if name.startswith('__') and name.endswith('__'):
        raise AttributeError(f"module 'cudaq' has no attribute {name!r}")

    import importlib

    if name in _LAZY_ATTRS:
        mod = importlib.import_module(_LAZY_ATTRS[name], __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val

    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(_LAZY_SUBMODULES[name], __name__)
        globals()[name] = mod
        return mod

    # Fallback: try deferred star-import modules.
    for mod_path in _DEFERRED_STAR_MODULES:
        mod = importlib.import_module(mod_path, __name__)
        if hasattr(mod, name):
            val = getattr(mod, name)
            globals()[name] = val
            return val

    # Fallback: try importing as a cudaq submodule (e.g., `cudaq.kernels`,
    # `cudaq.dynamics`). This handles sub-packages that were previously
    # accessible as side effects of eager imports.
    try:
        mod = importlib.import_module(f'.{name}', __name__)
        globals()[name] = mod
        return mod
    except ImportError:
        pass

    raise AttributeError(f"module 'cudaq' has no attribute {name!r}")


def __dir__():
    """Includes lazy-loaded names so tab-completion matches pre-lazy behavior.

    This triggers the deferred star-module imports (e.g.
    ``dynamics.integrators``) on first tab-completion, so there is a one-time
    performance cost in interactive sessions.
    """
    import importlib
    names = list(globals().keys())
    names.extend(_LAZY_ATTRS.keys())
    names.extend(_LAZY_SUBMODULES.keys())
    for mod_path in _DEFERRED_STAR_MODULES:
        try:
            mod = importlib.import_module(mod_path, __name__)
            names.extend(getattr(mod, '__all__', dir(mod)))
        except ImportError:
            pass
    return names


# ============================================================================ #
# Command Line Argument Parsing
# ============================================================================ #


def parse_args(args: Sequence[str] | None = None):
    """
    Parse CUDA-Q command-line arguments and initialize the CUDA-Q environment.

    This function must be called explicitly. Importing ``cudaq`` does not
    inspect or parse command-line arguments.
    """
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--target', '-target', type=str, dest='target')
    parser.add_argument('--target-option', type=str, dest='option')
    parser.add_argument('--emulate', action='store_true', dest='emulate')
    parser.add_argument('--cudaq-full-stack-trace',
                        action='store_true',
                        dest='full_stack_trace')

    # Parse only known arguments to avoid errors from unrecognized options
    args, _ = parser.parse_known_args(args)

    if not args.full_stack_trace:
        sys.tracebacklimit = 0

    args = vars(args)  # convert to dict
    args.pop('full_stack_trace', None)

    cudaq_runtime.initialize_cudaq(**args)


if __name__ == '__main__':
    parse_args()
else:
    cudaq_runtime.initialize_cudaq()

warnings.warn(
    "The CUDA-Q `sample` and `observe` algorithmic primitives will change in "
    "a future release. Existing code may require updates. See "
    "https://nvidia.github.io/cuda-quantum/latest/using/migration/"
    "upcoming_changes.html for details.",
    FutureWarning,
    stacklevel=2)
