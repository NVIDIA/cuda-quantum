# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import ast
import dataclasses
import inspect
import io
import types
import typing
from functools import wraps
from cudaq.kernel.utils import emitWarning
import numpy as np
import sys

from cudaq.handlers import get_target_handler
from cudaq.mlir._mlir_libs._quakeDialects import cudaq_runtime
from cudaq.util import trace
from cudaq.mlir.dialects import cc, func, quake
from cudaq.mlir.ir import (ComplexType, F32Type, F64Type, FunctionType,
                           IntegerType, NoneType, TypeAttr, UnitAttr, Module,
                           Type, DictAttr, StringAttr, SymbolTable, WalkResult)
from cudaq.mlir.passmanager import PassManager
from .analysis import FunctionDefVisitor
from .kernel_signature import (CapturedLinkedKernel, CapturedVariable,
                               KernelSignature)
from .ast_bridge import compile_to_mlir
from .utils import (cudaqModuleName, emitFatalError, emitErrorIfInvalidPauli,
                    get_function_source_or_raise, get_module_name,
                    globalRegisteredTypes, isQuantumReferenceType,
                    mlirTypeFromPyType, mlirTypeToPyType, nvqppPrefix,
                    getMLIRContext, recover_func_op, recover_value_of,
                    cudaq__unique_attr_name, set_optimization_level_attr,
                    get_optimization_level_attr)

# This file implements the decorator mechanism needed to JIT compile CUDA-Q
# kernels. It exposes the cudaq.kernel() decorator which hooks us into the JIT
# compilation infrastructure which maps the AST representation to an MLIR
# representation and ultimately executable code.


def ensure_compiled(method):
    """
    Decorator for `PyKernelDecorator` methods that ensures the kernel
    is compiled before the method body executes.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        self._ensure_compiled()
        return method(self, *args, **kwargs)

    return wrapper


def ensure_not_recursive(method):
    """
    Decorator for `PyKernelDecorator.resolve_captured_arguments` method that
    ensures the method is not called recursively.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if self._resolving_arguments:
            self._resolving_arguments = False
            emitFatalError(
                f"Not supported: recursive kernel call detected in {self.name}."
            )

        self._resolving_arguments = True
        try:
            return method(self, *args, **kwargs)
        finally:
            # Clear the flag on every exit path. Without `finally`, an
            # exception raised by `method` leaks `_resolving_arguments=True`
            # to the next invocation, which then misreports the real error
            # as a recursive-call diagnostic.
            self._resolving_arguments = False

    return wrapper


class DecoratorCapture:

    def __init__(self, decorator):
        self.decorator = decorator
        self.resolved = decorator.resolve_captured_arguments()

    def __str__(self):
        self.decorator.name + " -> " + str(self.resolved)

    def __repr__(self):
        "name: " + self.decorator.name + ", resolved: " + str(self.resolved)


class LinkedKernelCapture:
    '''
    Captures a linked C++ kernel. Includes the name of the
    linked kernel and its quake code.
    '''

    def __init__(self, linkedKernel, qkeModule):
        self.linkedKernel = linkedKernel
        self.qkeModule = qkeModule

    def __str__(self):
        self.linkedKernel

    def __repr__(self):
        "name: " + self.linkedKernel


def _is_scalar_output(t):
    return t in (bool, int, float) or (isinstance(t, type) and issubclass(
        t, (np.bool_, np.integer, np.floating)))


def _struct_output_members(t):
    """The member types of a `tuple[...]`, a dataclass or a `NamedTuple`, in
    the order of the constructor, or None."""
    if typing.get_origin(t) is tuple:
        return list(typing.get_args(t))
    if dataclasses.is_dataclass(t):
        hints = typing.get_type_hints(t)
        return [hints[f.name] for f in dataclasses.fields(t)]
    if isinstance(t, type) and issubclass(t, tuple) and hasattr(t, "_fields"):
        hints = typing.get_type_hints(t)
        return [hints[name] for name in t._fields]
    return None


def _is_supported_output(t):
    """An output is a scalar, a list of scalars, or a tuple or dataclass of
    scalars: the types a launch can read back from the output log."""
    if _is_scalar_output(t):
        return True
    if typing.get_origin(t) is list:
        (element,) = typing.get_args(t) or (None,)
        return _is_scalar_output(element)
    members = _struct_output_members(t)
    return members is not None and bool(members) and all(
        _is_scalar_output(m) for m in members)


def _validate_output_type(output):
    """Check the `output` argument of `cudaq.kernel`: `None`, or a Python type
    that is the type of a record, such as `bool`, `int`, `float` or
    `list[bool]`."""
    if output is None:
        return None
    # A class that is the output is known to the kernel by its name, as one that
    # is used in the body of the kernel is.
    if isinstance(output, type) and hasattr(output, '__annotations__'):
        globalRegisteredTypes.registerClass(output.__name__, output)
    is_a_type = isinstance(output,
                           type) or typing.get_origin(output) is not None
    if is_a_type and not _is_supported_output(output):
        raise TypeError(
            f"unsupported output type {output!r}: an output is a scalar, a "
            "list of scalars, or a tuple or dataclass of scalars.")
    try:
        mlirTypeFromPyType(output, getMLIRContext())
    except Exception as e:
        raise TypeError(
            f"`output` must be the type of the record the kernel logs, such "
            f"as `bool`, `int`, `float`, `list[bool]` or `tuple[int, float]`, "
            f"but got {output!r}.") from e
    return output


class PyKernelDecorator(object):
    """
    The `PyKernelDecorator` serves as a standard Python decorator that takes 
    the decorated function as input. The function AST is parsed and converted to
    a Quake MLIR representation. This is passed on to the CUDAQ runtime for
    execution at kernel call time.

    By default, MLIR compilation is deferred until the first call to the kernel.
    If `defer_compilation` is set to `False`, the kernel will be compiled at
    declaration time instead.
    """

    def __init__(self,
                 function,
                 verbose=False,
                 defer_compilation=True,
                 disable_quantum_optimization=False,
                 module=None,
                 kernelName=None,
                 signature=None,
                 location=None,
                 overrideGlobalScopedVars=None,
                 decorator=None,
                 *,
                 atomic_quantum_region=False,
                 output=None):

        # Initialize the destructor-visible cache before validating arguments;
        # Python may finalize a partially constructed object when validation
        # raises.
        self._cached_qkeModule = None
        if not isinstance(atomic_quantum_region, bool):
            raise TypeError("atomic_quantum_region must be a bool")
        self._output = _validate_output_type(output)

        self.location = location
        self.signature = signature
        self.kernelModuleName = None
        self.name = kernelName
        self.verbose = verbose
        self.disable_quantum_optimization = disable_quantum_optimization
        self._atomic_quantum_region = atomic_quantum_region
        self.defFrame = _recover_defining_frame()
        # Whether we are currently resolving arguments to self. Used to detect
        # (and prevent) recursive kernel calls.
        self._resolving_arguments = False

        if isinstance(function, str):
            self.kernelFunction = None
            self.funcSrc = function
        else:
            self.kernelFunction = function
            (src, loc) = _get_source(self.kernelFunction)
            self.funcSrc = src
            self.location = loc

        if self.kernelFunction:
            self.kernelModuleName = self.kernelFunction.__module__
            if self.name is None:
                self.name = self.kernelFunction.__name__

        if module is not None:
            if self.kernelFunction is not None or self.funcSrc is not None:
                raise RuntimeError(
                    "constructor arguments `module` and `function` cannot be provided together."
                )

            if decorator is not None:
                # shallow copy attributes from `decorator`
                self.uniqueId = decorator.uniqueId
                self.uniqName = decorator.uniqName
                self._atomic_quantum_region = decorator.atomic_quantum_region
                self._output = decorator.output
            else:
                self.uniqueId = int(kernelName.split("..0x")[1], 16)
                self.uniqName = kernelName

            self._cached_qkeModule = module
            self.astModule = None
            self.signature = KernelSignature.parse_from_mlir(
                self.qkeModule, self.uniqName)
        else:
            # Get any global variables from parent scope. Note here we assume
            # that the parent scope is 2 stack frames up
            self.parentFrame = inspect.stack()[2].frame
            self.globalScopedVars = {}
            if overrideGlobalScopedVars:
                parentVars = overrideGlobalScopedVars
            else:
                parentVars = self.parentFrame.f_locals
            for name, var in parentVars.items():
                self._add_global_scoped_var(name, var)

            # Detect aliases for the cudaq module (e.g. `import cudaq as cq`).
            # Collect all names that refer to the cudaq module so the AST
            # bridge can recognize them alongside the canonical 'cudaq' name.
            # Check both local and global scope since the alias may be at
            # module level while the kernel is defined inside a function.
            self.cudaqAliases = _collect_cudaq_aliases(
                parentVars, self.parentFrame.f_globals)

            self.astModule = _parse_ast(self.funcSrc, self.verbose)
            self.signature = KernelSignature.parse_from_ast(
                self.astModule, self.name, cudaqAliases=self.cudaqAliases)
            self.uniqueId = id(self)
            self.uniqName = self.name + ".." + hex(self.uniqueId)

            if not defer_compilation:
                self.compile()

    def __del__(self):
        # explicitly call `del` on the MLIR `ModuleOp` wrappers.
        if getattr(self, '_cached_qkeModule', None):
            del self._cached_qkeModule

    @property
    @ensure_compiled
    def qkeModule(self):
        """
        A target independent Quake MLIR representation of the kernel.
        """
        return self._cached_qkeModule

    @property
    def atomic_quantum_region(self):
        """Whether each invocation is an atomic quantum region."""
        return self._atomic_quantum_region

    @property
    def output(self):
        """The type of the record the kernel logs with `cudaq.log_output`, or
        `None` if the kernel declares no output."""
        return self._output

    def signatureWithCallables(self):
        """
        returns True if and only if the entry-point contains callable arguments
        and/or return values.
        """
        for ty in self.signature.get_all_types():
            if cc.CallableType.isinstance(ty) or FunctionType.isinstance(ty):
                return True
        return False

    @property
    def return_type(self):
        return self.signature.return_type

    def arg_types(self, include_captured: bool = False) -> list[Type]:
        arg_types = self.signature.arg_types
        if include_captured:
            arg_types = arg_types + self.signature.captured_types()
        return arg_types

    def captured_variables(self):
        """The list of variables captured by the kernel."""
        return self.signature.captured_variables()

    def _ensure_compiled(self):
        """
        Ensure that the kernel is compiled.
        """
        if self._cached_qkeModule is None:
            self.compile()

    def is_compiled(self):
        """Whether the kernel has already been compiled."""
        return self._cached_qkeModule is not None

    def supports_compilation(self):
        """Whether the kernel can be compiled for the current target."""
        handler = get_target_handler()
        return not handler.skip_compilation()

    @trace.traced
    def compile(self):
        """
        Compile the Python AST to portable Quake.
        """
        if not self.astModule:
            emitFatalError(
                f"Cannot compile kernel {self.name}: no AST module available")

        if not self.supports_compilation():
            emitFatalError(
                f"Cannot compile kernel '{self.name}': target handler "
                f"'{cudaq_runtime.get_target().name}' does not support "
                f"compilation")

        self._cached_qkeModule = compile_to_mlir(
            id(self),
            self.astModule,
            self.signature,
            self.defFrame,
            verbose=self.verbose,
            location=self.location,
            kernelName=self.name,
            kernelModuleName=self.kernelModuleName,
            cudaqAliases=getattr(self, 'cudaqAliases', None),
            disable_quantum_optimization=self.disable_quantum_optimization,
            atomic_quantum_region=self.atomic_quantum_region,
            output=self.output)

        # recursively compile any captured kernels if required
        for captured_arg in self.signature.captured_args:
            if isinstance(captured_arg, CapturedVariable
                         ) and captured_arg.name in self.globalScopedVars:
                var = self.globalScopedVars[captured_arg.name]
                if isa_kernel_decorator(var):
                    var._ensure_compiled()

    def merge_kernel(self, otherMod):
        """
        Merge the kernel in this PyKernelDecorator (the ModuleOp) with the
        provided ModuleOp.
        """
        # NB: this method used by tests.
        if isinstance(otherMod, str):
            raise RuntimeError("otherMod must be an MlirModule")
        newMod = cudaq_runtime.mergeExternalMLIR(self.qkeModule,
                                                 otherMod.qkeModule)
        # Get the name of the kernel entry point
        name = self.uniqName
        for op in newMod.body:
            if isinstance(op, func.FuncOp):
                for attr in op.attributes:
                    if 'cudaq-entrypoint' == attr:
                        name = op.name.value.removeprefix(nvqppPrefix)
                        break

        return PyKernelDecorator(None,
                                 kernelName=name,
                                 module=newMod,
                                 decorator=self)

    def merge_quake_source(self, quakeText):
        """
        Merge a module of quake code from source text form into this decorator's
        `qkeModule` attribute.
        """
        if not isinstance(quakeText, str):
            raise RuntimeError("argument must be a string")
        newMod = cudaq_runtime.mergeMLIRString(self.qkeModule, quakeText)
        # Get the name of the kernel entry point
        name = self.uniqName
        for op in newMod.body:
            if isinstance(op, func.FuncOp):
                for attr in op.attributes:
                    if 'cudaq-entrypoint' == attr:
                        name = op.name.value.removeprefix(nvqppPrefix)
                        break

        return PyKernelDecorator(None,
                                 kernelName=name,
                                 module=newMod,
                                 decorator=self)

    def __str__(self):
        """
        Return a string representation for this kernel as MLIR.
        """
        return str(self.qkeModule)

    @ensure_compiled
    def _repr_svg_(self):
        """
        Return the SVG representation of `self` (:class:`PyKernelDecorator`).
        This assumes no arguments are required to execute the kernel, and
        `latex` (with `quantikz` package) and `dvisvgm` are installed, and the
        temporary directory is writable.  If any of these assumptions fail,
        returns None.
        """
        if len(self.arg_types(include_captured=True)) != 0:
            return None
        from cudaq import getSVGstring

        try:
            from subprocess import CalledProcessError

            try:
                return getSVGstring(self)
            except CalledProcessError:
                return None
        except ImportError:
            return None

    def isCastablePyType(self, fromTy, toTy):
        if IntegerType.isinstance(toTy) and IntegerType(toTy).width != 1:
            return IntegerType.isinstance(fromTy) and IntegerType(
                fromTy).width != 1

        if F64Type.isinstance(toTy):
            return F32Type.isinstance(fromTy) or IntegerType.isinstance(fromTy)

        if F32Type.isinstance(toTy):
            return F64Type.isinstance(fromTy) or IntegerType.isinstance(fromTy)

        if F64Type.isinstance(toTy):
            return F32Type.isinstance(fromTy) or IntegerType.isinstance(fromTy)

        if ComplexType.isinstance(toTy):
            floatToType = ComplexType(toTy).element_type
            if ComplexType.isinstance(fromTy):
                floatFromType = ComplexType(fromTy).element_type
                return self.isCastablePyType(floatFromType, floatToType)

            return fromTy == floatToType or self.isCastablePyType(
                fromTy, floatToType)

        # Support passing `list[int]` to a `list[float]` argument and
        # passing `list[int]` or `list[float]` to a `list[complex]` argument.
        if cc.SequenceType.isinstance(fromTy):
            if cc.SequenceType.isinstance(toTy):
                fromEleTy = cc.SequenceType.getElementType(fromTy)
                toEleTy = cc.SequenceType.getElementType(toTy)

                return self.isCastablePyType(fromEleTy, toEleTy)

        return False

    def scalarCaster(self, toTy):
        """Return a one-argument callable converting a scalar to `toTy`.

        Which conversion applies depends only on the target type, so a list can
        resolve it once instead of once per element.
        None means `toTy` is not a scalar this can convert
        """
        if IntegerType.isinstance(toTy):
            width = IntegerType(toTy).width
            if width == 1:
                return bool
            if width == 8:
                return np.int8
            if width == 16:
                return np.int16
            if width == 32:
                return np.int32
            if width == 64:
                return int
            return None

        if F64Type.isinstance(toTy):
            return float

        if F32Type.isinstance(toTy):
            return np.float32

        if ComplexType.isinstance(toTy):
            if F64Type.isinstance(ComplexType(toTy).element_type):
                return complex
            return np.complex64

        return None

    def castPyType(self, fromTy, toTy, value):
        if self.isCastablePyType(fromTy, toTy):
            caster = self.scalarCaster(toTy)
            if caster is not None:
                return caster(value)

            # Support passing `list[int]` to a `list[float]` argument and
            # passing `list[int]` or `list[float]` to a `list[complex]` argument
            if cc.SequenceType.isinstance(fromTy):
                if cc.SequenceType.isinstance(toTy):
                    fromEleTy = cc.SequenceType.getElementType(fromTy)
                    toEleTy = cc.SequenceType.getElementType(toTy)

                    if self.isCastablePyType(fromEleTy, toEleTy):
                        eleCaster = self.scalarCaster(toEleTy)
                        if eleCaster is not None:
                            return [eleCaster(element) for element in value]
                        # A list of lists, whose elements need the full path.
                        return [
                            self.castPyType(fromEleTy, toEleTy, element)
                            for element in value
                        ]
        return value

    def convertStringsToPauli(self, arg):
        if isinstance(arg, str):
            # Only allow `pauli_word` as string input
            emitErrorIfInvalidPauli(arg)
            return cudaq_runtime.pauli_word(arg)

        if issubclass(type(arg), list):
            return [self.convertStringsToPauli(a) for a in arg]

        return arg

    def formal_arity(self):
        return len(self.arg_types())

    def _validate_argument_count(self, supplied, caller):
        expected = self.formal_arity()
        if supplied == expected:
            return
        # Callers may omit all positional arguments only when no entry-block
        # argument has a use in the compiled kernel.
        if supplied == 0 and self.launch_args_required() == 0:
            return
        raise RuntimeError(f"Invalid number of arguments passed to {caller}. "
                           f"{supplied} given and {expected} expected.")

    @ensure_compiled
    @ensure_not_recursive
    def resolve_captured_arguments(self):
        """
        Resolve the captured arguments of the decorator.

        These arguments get resolved in the scope of the kernel definition
        (lexical scoping).
        """
        captured_args = []

        for arg in self.signature.captured_args:
            if isinstance(arg, CapturedLinkedKernel):
                # Lifted argument is a registered C++ kernel, load and capture it
                [linkedKernel,
                 maybeCode] = cudaq_runtime.checkRegisteredCppDeviceKernel(
                     self.qkeModule, arg.kernel_name)
                qkeModule = Module.parse(maybeCode,
                                         context=self.qkeModule.context)
                captured_args.append(
                    LinkedKernelCapture(linkedKernel, qkeModule))
            else:
                arg_value = recover_value_of(arg.name, self.defFrame)
                arg = self.process_argument(arg_value, arg.type)
                captured_args.append(arg)

        return captured_args

    @ensure_compiled
    def process_call_arguments(self, *args, allow_no_args=False):
        """
        Resolve the arguments passed to the decorator at call site.
        """
        args = [
            self.process_argument(arg, arg_type)
            for arg, arg_type in zip(args, self.arg_types())
        ]

        # If we're compiling a kernel that's not an entry point, allowing
        # compiling without providing all arguments
        if allow_no_args:
            expected = len(self.arg_types(include_captured=False))
            actual = len(args)
            if actual != 0 and actual != expected:
                raise RuntimeError(
                    "Cannot partially reduce a python kernel! Must either "
                    "provide all arguments or no arguments.")
            [args.append(None) for k in range(actual, expected)]

        return args

    @trace.traced
    def prepare_call(self, *args, allow_no_args=False, optimization_level=None):
        """
        Process call site arguments, capture lifted arguments and retrieve
        compiled module for kernel execution.

        # Returns:

        `processed_args` : list
            The list of processed runtime arguments, including captured
            arguments.
        `module` : Module
            A clone of the MLIR module to be used for kernel execution.
        """
        processed_args = self.process_call_arguments(
            *args, allow_no_args=allow_no_args)
        # append captured arguments
        processed_args.extend(self.resolve_captured_arguments())

        with trace.span("kernel.clone_module"):
            module = cudaq_runtime.cloneModule(self.qkeModule)

        # An optimization level declared on the kernel (e.g. `disable_quantum_optimization`)
        # overrides launch options.
        if (optimization_level is not None and get_optimization_level_attr(
                self.qkeModule, self.uniqName) is None):
            set_optimization_level_attr(module, self.uniqName,
                                        optimization_level)

        return processed_args, module

    def compiledModuleCache(self):
        """Return this kernel's shared compiled-module cache, creating an empty
        one on first access."""
        if not hasattr(self, '_compiled_module_cache'):
            self._compiled_module_cache = cudaq_runtime.CompiledModuleCache()
        return self._compiled_module_cache

    def get_none_type(self):
        if self._cached_qkeModule:
            context = self._cached_qkeModule.context
        else:
            context = getMLIRContext()
        return NoneType.get(context)

    def handle_call_results(self):
        if not self.return_type:
            return self.get_none_type()
        return self.return_type

    @ensure_compiled
    def launch_args_required(self):
        """
        This is a deeper query on the quake module. The quake module may have
        been specialized such that none of the arguments are, in fact, required
        to be provided in order to run the kernel. (Argument synthesis.)
        
        This will analyze the designated entry-point kernel for the quake module
        and determine if any arguments are used and return the number used.
        """
        if len(self.arg_types(include_captured=True)) == 0:
            return 0
        shortName = self.uniqName
        return cudaq_runtime.get_launch_args_required(self.qkeModule, shortName)

    def __call__(self, *args, optimization_level=None):
        """
        Invoke the CUDA-Q kernel. JIT compilation of the kernel AOT Quake module
        to machine code will occur here.
        """

        # If this target requires library mode (no MLIR compilation), just
        # launch it.
        handler = get_target_handler()
        if handler.call_processed(self.kernelFunction, args) is True:
            return

        self._validate_argument_count(len(args), self.name)
        processed_args, module = self.prepare_call(
            *args, optimization_level=optimization_level)
        return cudaq_runtime.marshal_and_launch_module(
            self.uniqName,
            module,
            *processed_args,
            cache=self.compiledModuleCache())

    def beta_reduction(self, isEntryPoint, *args):
        """
        Perform beta reduction on this kernel decorator in the current calling
        context. We are primary concerned with resolving the lambda lifted
        arguments, but the formal arguments may be supplied as well.

        This beta reduction may happen in a context that is earlier than the
        actual call to the decorator. While this loses some of Python's
        intrinsic dynamism, it allows Python kernels to be specialized and
        passed to algorithms written in C++ that call back to these Python
        kernels in a functional composition.
        """
        processed_args, module = self.prepare_call(*args, allow_no_args=True)
        return cudaq_runtime.marshal_and_retain_module(self.uniqName, module,
                                                       isEntryPoint,
                                                       *processed_args)

    def process_argument(self, arg, arg_type):
        if isa_kernel_decorator(arg):
            _validate_kernel_callable_arg(arg, arg_type)
            return DecoratorCapture(arg)

        # NumPy booleans (e.g. the result of `x > 0`) are not Python `bool`s.
        if isinstance(arg, np.bool_):
            arg = bool(arg)

        depth, eleType = _sequence_depth_and_element(arg_type)

        # Rebuild `list` subclasses as plain lists.
        if isinstance(arg, list):
            arg = _normalize_list_subclasses(arg, depth)

        if _may_hold_pauli_string(arg, eleType):
            arg = self.convertStringsToPauli(arg)

        mlirType = mlirTypeFromPyType(type(arg),
                                      getMLIRContext(),
                                      argInstance=arg,
                                      argTypeToCompareTo=arg_type)

        # Check error conditions before proceeding.
        if cc.CallableType.isinstance(mlirType):
            emitFatalError(
                f"Argument has callable type but the argument ({arg}) is not "
                f"a kernel decorator.")

        # Validate size limit for list[complex] arguments used for `qvector`
        # state initialization.
        if cc.SequenceType.isinstance(arg_type):
            eleTy = cc.SequenceType.getElementType(arg_type)
            if ComplexType.isinstance(eleTy) and hasattr(
                    arg, '__len__') and len(arg) > 2**10:
                num_qubits = int(np.log2(len(arg)))
                emitFatalError(
                    f"State vector initialization with more than 10 qubits is"
                    f" not supported. Requested {num_qubits} qubits.")

        if self.isCastablePyType(mlirType, arg_type):
            return self.castPyType(mlirType, arg_type, arg)

        if mlirType != arg_type:
            emitFatalError(f"Invalid runtime argument type. Argument of type "
                           f"{mlirTypeToPyType(mlirType)} was provided, but "
                           f"{mlirTypeToPyType(arg_type)} was expected.")

        # Convert `numpy` arrays to lists
        if cc.SequenceType.isinstance(mlirType) and hasattr(arg, "tolist"):
            if arg.ndim != 1:
                emitFatalError(
                    f"CUDA-Q kernels only support array arguments from NumPy "
                    f"that are one dimensional (found shape = {arg.shape}).")
            return arg.tolist()
        else:
            return arg

    def _add_global_scoped_var(self, name, var):
        self.globalScopedVars[name] = var

        # Register any external class types that may be used in the kernel
        # definition
        if isinstance(var, type) and hasattr(var, '__annotations__'):
            globalRegisteredTypes.registerClass(name, var)


def mk_decorator(builder):
    """
    Make a kernel decorator object from a kernel builder object to make any code
    that handles both CUDA-Q kernel object classes more unified.
    """
    builder.compile()
    decorator = PyKernelDecorator(None,
                                  module=builder.qkeModule,
                                  kernelName=builder.uniqName)
    # The adapter is transient — one is made per wrapper call (`draw`,
    # `get_state`, etc.). Share the builder's compiled-module cache so repeated
    # wrapper calls reuse one compilation state instead of receiving a fresh,
    # always-cold cache each time.
    decorator._compiled_module_cache = builder.compiledModuleCache()
    return decorator


def _check_allowed_dialects(module):
    # The dialects a module admitted by `_kernel_from_quake` may use: `builtin`
    # and the dialects that `cudaq::registerAllDialects` registers
    # (`cudaq/include/cudaq/Optimizer/InitAllDialects.h`).
    _quakeModuleDialects = frozenset(("arith", "builtin", "cc", "cf", "complex",
                                      "func", "llvm", "math", "qec", "quake"))
    foreign = []

    def visit(op):
        if op.name.split(".", 1)[0] in _quakeModuleDialects:
            return WalkResult.ADVANCE
        foreign.append(f"'{op.name}' at {op.location}")
        return WalkResult.INTERRUPT

    module.operation.walk(visit)
    if foreign:
        raise RuntimeError(f"Quake module contains operation {foreign[0]}, "
                           "which is not in a CUDA-Q dialect")


def _quake_entry_point(module):
    entries = [
        op for op in module.body.operations
        if isinstance(op, func.FuncOp) and 'cudaq-entrypoint' in op.attributes
    ]
    if len(entries) != 1:
        names = "".join(f" @{op.name.value}" for op in entries)
        raise RuntimeError("Quake module must have exactly one function with "
                           f"the `cudaq-entrypoint` attribute, found "
                           f"{len(entries)}{names}")
    entry = entries[0]
    return entry


def _python_type_of_output(ty):
    """The Python type that declares the MLIR output type \\p ty, as the `output`
    argument of `cudaq.kernel` does, or None if there is none."""
    if IntegerType.isinstance(ty):
        return {
            1: bool,
            8: np.int8,
            16: np.int16,
            32: np.int32,
            64: int
        }.get(IntegerType(ty).width)
    if F64Type.isinstance(ty):
        return float
    if F32Type.isinstance(ty):
        return np.float32
    if cc.SequenceType.isinstance(ty):
        element = _python_type_of_output(cc.SequenceType.getElementType(ty))
        return list[element] if element is not None else None
    if cc.StructType.isinstance(ty):
        members = [
            _python_type_of_output(t) for t in cc.StructType.getTypes(ty)
        ]
        if members and all(m is not None for m in members):
            return tuple[tuple(members)]
    return None


def _kernel_from_quake(module):
    """
    Return an ordinary kernel for a Quake module that was produced outside the
    Python frontend, such as the result of an object's `to_quake()` method.

    The module may use only CUDA-Q dialects, and it must contain exactly one
    function with the `cudaq-entrypoint` attribute. Its qubits may be
    references or wires. `run` checks the function's arguments and result as
    it does for any kernel.

    A kernel that is run declares the type of its output, with the
    `cudaq-output-type` attribute of the function, and logs it with
    `quake.evince`. Its return value, if any, is not the output.

    The module is copied into CUDA-Q's MLIR context, so the caller's module is
    left unchanged. The copy gets the naming conventions of `compile_to_mlir`
    and runs through the same `aot-prep-pipeline`. The result therefore takes
    no path of its own: every target, simulated or remote, compiles and runs it
    as it does any other kernel, and `run`'s existing checks apply to it.
    """
    if not isinstance(module, Module):
        raise TypeError("`to_quake()` must return a `cudaq.mlir.ir.Module`, "
                        f"not {type(module).__name__}")
    _check_allowed_dialects(module)
    # Bytecode keeps the source locations that `str(module)` drops.
    bytecode = io.BytesIO()
    module.operation.write_bytecode(bytecode)
    ctx = getMLIRContext()
    try:
        module = Module.parse(bytecode.getvalue(), context=ctx)
    except Exception as e:
        raise RuntimeError(
            f"`to_quake()` returned an invalid module.\n{e}") from e
    entry = _quake_entry_point(module)

    # `kernel-execution` generates the `.run` function only for a symbol in
    # the mangled-name map, and the decorator parses the `..0x` suffix.
    name = entry.name.value.removeprefix(nvqppPrefix).split("..0x")[0]
    uniqName = f"{name}..{hex(id(module))}"
    symbol = nvqppPrefix + uniqName
    SymbolTable.replace_all_symbol_uses(entry.name.value, symbol,
                                        module.operation)
    SymbolTable.set_symbol_name(entry, symbol)
    hostName = StringAttr.get(symbol + '_PyKernelEntryPointRewrite',
                              context=ctx)
    module.operation.attributes['quake.mangled_name_map'] = DictAttr.get(
        {symbol: hostName}, context=ctx)
    pm = PassManager.parse("builtin.module(aot-prep-pipeline)", context=ctx)
    try:
        with trace.span("cudaq.pipeline.aot"):
            cudaq_runtime.runPassManager(pm, module)
    except Exception as e:
        raise RuntimeError(f"could not compile code for '{name}'.\n{e}") from e
    module.operation.attributes[cudaq__unique_attr_name] = StringAttr.get(
        uniqName, context=ctx)
    cudaq_runtime.set_data_layout(module)
    # The type of the output that the entry point declares, if it does.
    output = None
    if 'cudaq-output-type' in entry.attributes:
        output = _python_type_of_output(
            TypeAttr(entry.attributes['cudaq-output-type']).value)
    return PyKernelDecorator(None,
                             module=module,
                             kernelName=uniqName,
                             output=output)


def kernel(function=None, external=False, backend_symbol=None, **kwargs):
    """
    The `cudaq.kernel` represents the CUDA-Q language function attribute that
    programmers leverage to indicate the following function is a CUDA-Q kernel
    and should be compile and executed on an available quantum coprocessor.

    Verbose logging can be enabled via `verbose=True`. Set
    `atomic_quantum_region=True` to preserve the boundary around each kernel
    invocation from cross-boundary quantum optimization.

    Set `output=T` to declare the type of the record the kernel logs. A kernel
    that has an output logs one record per execution with `cudaq.log_output`.
    The output is orthogonal to the measurements and to the return value: a
    measurement is output only if its bit is logged.

    .. code-block:: python

        @cudaq.kernel(output=bool)
        def coin():
            q = cudaq.qubit()
            h(q)
            cudaq.log_output(bool(mz(q)))

    Set `external=True` to declare a quantum operation that the backend
    implements rather than the compiler. The decorated function is a
    declaration. It is never compiled, and a call to it from another kernel
    reaches the backend as a call of `backend_symbol` (the function name by
    default).

    .. code-block:: python

        @cudaq.kernel(external=True)
        def wait(q: cudaq.qubit, duration: float) -> None:
            ...

        @cudaq.kernel
        def kernel(d: float):
            q = cudaq.qubit()
            rx(numpy.pi / 2, q)
            wait(q, d)
    """
    if external:
        if kwargs:
            emitFatalError(
                "an external kernel is a declaration and takes no other "
                "`cudaq.kernel` options, but got "
                f"{', '.join(sorted(kwargs))}.")
        if function:
            return ExternKernelDecorator(function,
                                         backend_symbol=backend_symbol)
        return lambda f: ExternKernelDecorator(f, backend_symbol=backend_symbol)

    if backend_symbol is not None:
        emitFatalError(
            "`backend_symbol` names the symbol the backend implements, so it "
            "requires `external=True`.")

    if function:
        return PyKernelDecorator(function, **kwargs)
    else:

        def wrapper(function):
            return PyKernelDecorator(function, **kwargs)

        return wrapper


def isa_kernel_decorator(object):
    """
    Return True if and only if object is an instance of PyKernelDecorator.
    """
    return isinstance(object, PyKernelDecorator)


class ExternKernelDecorator(object):
    """
    Declares a quantum operation that the backend implements. The decorated
    function is a declaration, so its body is never compiled and a call to it
    lowers to a call of `backend_symbol` taking quantum references.
    """

    def __init__(self, function, backend_symbol=None):
        self.kernelFunction = function
        self.name = function.__name__
        self.backendSymbol = backend_symbol if backend_symbol else self.name
        self.defFrame = _recover_defining_frame()

        (src, self.location) = _get_source(function)
        self.astModule = _parse_ast(src)
        self.cudaqAliases = _collect_cudaq_aliases(
            self.defFrame.f_locals if self.defFrame else None,
            self.defFrame.f_globals if self.defFrame else None)
        self.signature = KernelSignature.parse_from_ast(
            self.astModule, self.name, cudaqAliases=self.cudaqAliases)

        # A declaration has no body, so its annotations are the only
        # description of its signature. Require them all, including the return
        # annotation, which `KernelSignature` would otherwise let us omit
        # because a declaration never has a return statement.
        visitor = FunctionDefVisitor(self.name)
        visitor.visit(self.astModule)
        if visitor.return_annotation is None:
            emitFatalError(
                f"extern kernel '{self.name}' is missing a return type "
                "annotation. Write `-> None` if it returns nothing.")
        returnTy = self.signature.return_type
        if returnTy is not None and isQuantumReferenceType(returnTy):
            emitFatalError(
                f"extern kernel '{self.name}' cannot return a quantum type. "
                "Qubits it takes as arguments are threaded back to the caller "
                "already.")

    def arg_types(self):
        return self.signature.arg_types

    def __call__(self, *args, **kwargs):
        emitFatalError(
            f"'{self.name}' is an extern kernel implemented by the backend, "
            "so it can only be called from inside a CUDA-Q kernel.")


def isa_extern_kernel_decorator(object):
    """
    Return True if and only if object is an instance of ExternKernelDecorator.
    """
    return isinstance(object, ExternKernelDecorator)


def _get_source(function):
    if function is None:
        return None, None
    return get_function_source_or_raise(function)


def _collect_cudaq_aliases(*scopes):
    """
    The names bound to the `cudaq` module in the given scopes, so an
    annotation written against an alias (`import cudaq as cq`) resolves.
    """
    aliases = {cudaqModuleName}
    for scope in scopes:
        if not scope:
            continue
        for name, var in scope.items():
            if (isinstance(var, types.ModuleType) and
                    getattr(var, '__name__', None) == cudaqModuleName):
                aliases.add(name)
    return aliases


def _recover_defining_frame():
    """
    Walk back from the current frame until we find the first frame that is not
    in the current module. We take that as the "defining scope" of the
    decorator.
    """
    stack = inspect.stack()
    current_module = get_module_name(stack[0].frame)

    assert current_module == "cudaq.kernel.kernel_decorator"

    try:
        for frameinfo in stack:
            # Walk back until we leave the decorator module
            if get_module_name(frameinfo.frame) != current_module:
                return frameinfo.frame
    finally:
        del stack
        del frameinfo
    return None


def _parse_ast(funcSrc: str, verbose: bool = False):
    astModule = ast.parse(funcSrc)
    if verbose:
        try:
            from astpretty import pprint
            pprint(astModule.body[0])
        except ImportError:
            pass
    return astModule


def _sequence_depth_and_element(argType):
    """
    Return the number of declared `list` levels in `argType` and the element
    type beneath them.
    """
    depth = 0
    while cc.SequenceType.isinstance(argType):
        depth += 1
        argType = cc.SequenceType.getElementType(argType)
    return depth, argType


def _normalize_list_subclasses(arg, depth):
    """
    Rebuild `list` subclasses as plain lists to preserve iteration order, even
    in the case of a subclass that redefines `__iter__`.
    """
    if not isinstance(arg, list):
        return arg

    if depth > 1:
        return [_normalize_list_subclasses(a, depth - 1) for a in arg]

    return arg if type(arg) is list else list(arg)


def _may_hold_pauli_string(arg, eleType):
    """
    Return whether `arg`, whose declared element type is `eleType`, can hold a
    string that `convertStringsToPauli` would have to convert.
    """
    if (IntegerType.isinstance(eleType) or F64Type.isinstance(eleType) or
            F32Type.isinstance(eleType) or ComplexType.isinstance(eleType)):
        return False

    return _holds_string(arg)


def _holds_string(arg):
    """
    Return whether `arg` is a string or holds one at any depth. A nested list
    is no evidence on its own, so look inside rather than assume.
    """
    if isinstance(arg, str):
        return True

    if type(arg) is list:
        return any(_holds_string(element) for element in arg)

    return False


def _validate_kernel_callable_arg(kernel, arg_type):
    """
    Validate that `kernel` matches the `arg_type` callable signature.
    """
    if not cc.CallableType.isinstance(arg_type):
        emitFatalError(
            f"Expected argument of type `{arg_type}`, got callable kernel `{kernel.name}`"
        )

    expectedFnTy = cc.CallableType.getFunctionType(arg_type)
    actualFnTy = cc.CallableType.getFunctionType(
        kernel.signature.get_callable_type())

    if expectedFnTy == actualFnTy:
        return

    def _format(fnTy):
        inputs_str = ", ".join(str(t) for t in fnTy.inputs)
        results = fnTy.results
        if results:
            return f"({inputs_str}) -> {results[0]}"
        else:
            return inputs_str

    emitFatalError(
        f"Expected callable with signature {_format(expectedFnTy)}, "
        f"got callable kernel `{kernel.name}` with signature {_format(actualFnTy)}"
    )
