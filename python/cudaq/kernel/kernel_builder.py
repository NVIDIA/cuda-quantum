# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

import random
import re
import string
import uuid
import weakref
from functools import partialmethod
from typing import get_origin

from .kernel_signature import KernelSignature
import numpy as np
from cudaq.mlir.ir import (BoolAttr, Block, Context, Module, TypeAttr, UnitAttr,
                           FunctionType, DictAttr, F32Type, F64Type, NoneType,
                           ArrayAttr, Location, FloatAttr, StringAttr,
                           IntegerAttr, IntegerType, ComplexType,
                           InsertionPoint, SymbolTable, DenseI32ArrayAttr,
                           FlatSymbolRefAttr)
from cudaq.mlir.passmanager import PassManager
from cudaq.mlir.dialects import (complex as complexDialect, arith, quake, cc,
                                 func, math, qec)
from cudaq.mlir._mlir_libs._quakeDialects import (
    cudaq_runtime, gen_vector_of_complex_constant, load_intrinsic)
from cudaq.kernel_types import qubit, qvector
from cudaq.util import trace
from .common.fermionic_swap import fermionic_swap_builder
from .common.givens import givens_builder
from .kernel_decorator import (DecoratorCapture, LinkedKernelCapture,
                               isa_kernel_decorator, _validate_output_type)
from .quake_value import QuakeValue
from .utils import (boundaryDiagnostic, containsMeasureHandle, emitFatalError,
                    emitWarning, nvqppPrefix, getMLIRContext, recover_func_op,
                    mlirTypeToPyType, cudaq__unique_attr_name,
                    mlirTypeFromPyType, emitErrorIfInvalidPauli,
                    globalRegisteredOperations, set_optimization_level_attr,
                    get_optimization_level_attr)

kDynamicPtrIndex: int = -2147483648

# This file reproduces the cudaq::kernel_builder in Python


def __generalOperation(self,
                       opName,
                       parameters,
                       controls,
                       target,
                       isAdj=False,
                       context=None):
    """
    This is a utility function that applies a general quantum operation to the
    internal PyKernel MLIR ModuleOp.
    """
    opCtor = getattr(quake, '{}Op'.format(opName.title()))
    self.clearCache()

    if quake.RefType.isinstance(target.mlirValue.type):
        opCtor([], parameters, controls, [target.mlirValue], is_adj=isAdj)
        return

    # Must be a `veq`, get the size
    size = quake.VeqSizeOp(self.getIntegerType(), target.mlirValue)

    def body(idx):
        extracted = quake.ExtractRefOp(quake.RefType.get(context),
                                       target.mlirValue,
                                       -1,
                                       index=idx).result
        opCtor([], parameters, controls, [extracted], is_adj=isAdj)

    self.createInvariantForLoop(size, body)


def get_parameter_value(self, parameter):
    paramVal = parameter
    if isinstance(parameter, float):
        fty = mlirTypeFromPyType(float, self.ctx)
        paramVal = arith.ConstantOp(fty, FloatAttr.get(fty, parameter))
    elif isinstance(parameter, QuakeValue):
        paramVal = parameter.mlirValue
    return paramVal


def __singleTargetOperation(self, opName, target, isAdj=False):
    """
    Utility function for adding a single target quantum operation to the MLIR
    representation for the PyKernel.
    """
    with self.insertPoint, self.loc:
        __generalOperation(self,
                           opName, [], [],
                           target,
                           isAdj=isAdj,
                           context=self.ctx)


def __singleTargetControlOperation(self, opName, control, target, isAdj=False):
    """
    Utility function for adding a single target controlled quantum operation to
    the MLIR representation for the PyKernel.
    """
    with self.insertPoint, self.loc:
        fwdControls = None
        if isinstance(control, list):
            fwdControls = [c.mlirValue for c in control]
        elif quake.RefType.isinstance(
                control.mlirValue.type) or quake.VeqType.isinstance(
                    control.mlirValue.type):
            fwdControls = [control.mlirValue]
        else:
            emitFatalError(f"invalid control type for {opName}.")

        __generalOperation(self,
                           opName, [],
                           fwdControls,
                           target,
                           isAdj=isAdj,
                           context=self.ctx)


def __singleTargetSingleParameterOperation(self,
                                           opName,
                                           parameter,
                                           target,
                                           isAdj=False):
    """
    Utility function for adding a single target, one parameter quantum operation
    to the MLIR representation for the PyKernel.
    """
    with self.insertPoint, self.loc:
        __generalOperation(self,
                           opName, [get_parameter_value(self, parameter)], [],
                           target,
                           isAdj=isAdj,
                           context=self.ctx)


def __singleTargetSingleParameterControlOperation(self,
                                                  opName,
                                                  parameter,
                                                  controls,
                                                  target,
                                                  isAdj=False):
    """
    Utility function for adding a single target, one parameter, controlled
    quantum operation to the MLIR representation for the PyKernel.
    """
    with self.insertPoint, self.loc:
        fwdControls = None
        if isinstance(controls, list):
            fwdControls = [c.mlirValue for c in controls]
        elif quake.RefType.isinstance(
                controls.mlirValue.type) or quake.VeqType.isinstance(
                    controls.mlirValue.type):
            fwdControls = [controls.mlirValue]
        else:
            emitFatalError(f"invalid controls type for {opName}.")

        __generalOperation(self,
                           opName, [get_parameter_value(self, parameter)],
                           fwdControls,
                           target,
                           isAdj=isAdj,
                           context=self.ctx)


def supportCommonCast(mlirType, otherTy, arg, FromType, ToType, PyType):
    argEleTy = cc.SequenceType.getElementType(mlirType)
    eleTy = cc.SequenceType.getElementType(otherTy)
    if ToType.isinstance(eleTy) and FromType.isinstance(argEleTy):
        return [PyType(i) for i in arg]
    return None


def __generalCustomOperation(self, opName, *args):
    """
    Utility function for adding a generic quantum operation to the MLIR
    representation for the PyKernel.

    A controlled version can be invoked by passing additional arguments to the
    operation. For an N-qubit operation, the last N arguments are treated as
    `targets` and excess arguments as `controls`.
    """

    global globalRegisteredOperations
    unitary = globalRegisteredOperations[opName]

    numTargets = int(np.log2(np.sqrt(unitary.size)))

    qubits = []
    self.clearCache()
    with self.insertPoint, self.loc:
        for arg in args:
            if isinstance(arg, QuakeValue):
                qubits.append(arg.mlirValue)
            else:
                emitFatalError(f"invalid argument type passed to {opName}.")

        targets = []
        controls = []

        if numTargets == len(qubits):
            targets = qubits
        elif numTargets < len(qubits):
            numControls = len(qubits) - numTargets
            targets = qubits[-numTargets:]
            controls = qubits[:numControls]
        else:
            emitFatalError(
                f"too few arguments passed to {opName}, expected ({numTargets})"
            )

        globalName = f'{nvqppPrefix}{opName}_generator_{numTargets}.rodata'
        currentST = SymbolTable(self.module.operation)
        if not globalName in currentST:
            with InsertionPoint(self.module.body):
                gen_vector_of_complex_constant(self.loc, self.module,
                                               globalName, unitary.tolist())

        quake.CustomUnitaryConstantOp([],
                                      matrix=FlatSymbolRefAttr.get(globalName),
                                      parameters=[],
                                      controls=controls,
                                      targets=targets,
                                      is_adj=False)
        return


class PyKernel(object):
    """
    The :class:`Kernel` provides an API for dynamically constructing quantum
    circuits.  The :class:`Kernel` programmatically represents the circuit as an
    MLIR function using the Quake dialect.

    Attributes:
        name (:obj:`str`): The name of the :class:`Kernel` function. Read-only.
        arguments (List[:class:`QuakeValue`]): The arguments accepted by the 
            :class:`Kernel` function. Read-only.
        argument_count (int): The number of arguments accepted by the 
            :class:`Kernel` function. Read-only.

    """

    def __init__(self, argTypeList, output=None):
        self.ctx = getMLIRContext()
        self.output = _validate_output_type(output)
        self.outputType = None
        self.loggedOutput = False

        self.conditionalOnMeasure = False
        self.regCounter = 0
        self.loc = Location.unknown(context=self.ctx)
        self.module = Module.create(loc=self.loc)
        self.uniqId = id(self)
        self.uniqName = "PythonKernelBuilderInstance.." + hex(self.uniqId)
        self.name = self.uniqName
        self.funcName = nvqppPrefix + self.name
        self.funcNameEntryPoint = self.uniqName + '.PyKernelFakeEntryPoint'
        strAttr = StringAttr.get(self.funcNameEntryPoint, context=self.ctx)
        attr = DictAttr.get({self.funcName: strAttr}, context=self.ctx)
        self.module.operation.attributes.__setitem__('quake.mangled_name_map',
                                                     attr)

        # List of in-place applied noise channels (rather than pre-registered
        # noise classes)
        self.appliedNoiseChannels = []

        with self.ctx, InsertionPoint(self.module.body), self.loc:
            self.mlirArgTypes = [
                mlirTypeFromPyType(argType[0], self.ctx, argInstance=argType[1])
                for argType in
                [self.__processArgType(ty) for ty in argTypeList]
            ]

            # `cudaq.make_kernel(...)` produces an entry-point kernel by
            # construction. Reject any handle-containing parameter type before
            # tagging so the AST-bridge boundary check (which never runs on
            # this path) cannot be sidestepped via `cudaq.make_kernel`.
            for argTy in self.mlirArgTypes:
                if containsMeasureHandle(argTy):
                    emitFatalError(boundaryDiagnostic)

            self.funcOp = func.FuncOp(self.funcName, (self.mlirArgTypes, []),
                                      loc=self.loc)
            self.funcOp.attributes.__setitem__('cudaq-entrypoint',
                                               UnitAttr.get())
            self.funcOp.attributes.__setitem__('cudaq-kernel', UnitAttr.get())
            if self.output is not None:
                # The kernel declares the type of its output, which it logs
                # with `log_output`, as a `@cudaq.kernel(output=T)` does.
                self.outputType = mlirTypeFromPyType(self.output, self.ctx)
                self.funcOp.attributes.__setitem__(
                    'cudaq-output-type', TypeAttr.get(self.outputType))
            e = self.funcOp.add_entry_block()
            self.arguments = [self.__createQuakeValue(b) for b in e.arguments]
            self.argument_count = len(self.arguments)

            with InsertionPoint(e):
                func.ReturnOp([])

            self.insertPoint = InsertionPoint.at_block_begin(e)

    def __processArgType(self, ty):
        """
        Process input argument type. Specifically, try to infer the element type
        for a list, e.g. list[float].
        """
        if ty in [qvector, qubit]:
            return ty, None
        if get_origin(ty) == list or isinstance(ty, list):
            if '[' in str(ty) and ']' in str(ty):
                allowedTypeMap = {
                    'int': int,
                    'bool': bool,
                    'float': float,
                    'complex': complex,
                    'numpy.complex128': np.complex128,
                    'numpy.complex64': np.complex64,
                    'pauli_word': cudaq_runtime.pauli_word
                }
                # Infer the slice type
                result = re.search(r'ist\[(.*)\]', str(ty))
                eleTyName = result.group(1)
                if 'cudaq_runtime.pauli_word' in str(ty):
                    eleTyName = 'pauli_word'
                pyType = allowedTypeMap[eleTyName]
                if eleTyName != None and eleTyName in allowedTypeMap:
                    return list, [pyType()]
                emitFatalError(f'Invalid type for kernel builder {ty}')
        return ty, None

    def getIntegerAttr(self, type, value):
        """
        Return an MLIR Integer Attribute of the given IntegerType.
        """
        return IntegerAttr.get(type, value)

    def getIntegerType(self, width=64):
        """
        Return an MLIR `IntegerType` of the given bit width (defaults to 64
        bits).
        """
        return IntegerType.get_signless(width)

    def getConstantInt(self, value, width=64):
        """
        Create a constant integer operation and return its MLIR result Value.
        Takes as input the concrete integer value. Can specify the integer bit
        width.
        """
        ty = self.getIntegerType(width)
        return arith.ConstantOp(ty, self.getIntegerAttr(ty, value)).result

    def getFloatType(self, width=64):
        """
        Return an MLIR float type (single or double precision).
        """
        # Note:
        # `numpy.float64` is the same as `float` type, with width of 64 bit.
        # `numpy.float32` type has width of 32 bit.
        return F64Type.get() if width == 64 else F32Type.get()

    def getFloatAttr(self, type, value):
        """
        Return an MLIR float attribute (single or double precision).
        """
        return FloatAttr.get(type, value)

    def getConstantFloat(self, value, width=64):
        """
        Create a constant float operation and return its MLIR result Value.
        Takes as input the concrete float value.
        """
        ty = self.getFloatType(width=width)
        return self.getConstantFloatWithType(value, ty)

    def getConstantFloatWithType(self, value, ty):
        """
        Create a constant float operation and return its MLIR result Value.
        Takes as input the concrete float value.
        """
        return arith.ConstantOp(ty, self.getFloatAttr(ty, value)).result

    def getComplexType(self, width=64):
        """
        Return an MLIR complex type (single or double precision).
        """
        # Note:
        # `numpy.complex128` is the same as `complex` type,
        # with element width of 64bit (`np.complex64` and `float`)
        # `numpy.complex64` type has element type of `np.float32`.
        return self.getComplexTypeWithElementType(
            self.getFloatType(width=width))

    def getComplexTypeWithElementType(self, eTy):
        """
        Return an MLIR complex type (single or double precision).
        """
        return ComplexType.get(eTy)

    def simulationPrecision(self):
        """
        Return precision for the current simulation backend, see
        `cudaq_runtime.SimulationPrecision`.
        """
        target = cudaq_runtime.get_target()
        return target.get_precision()

    def simulationDType(self):
        """
        Return the data type for the current simulation backend, either
        `numpy.complex128` or `numpy.complex64`.
        """
        if self.simulationPrecision() == cudaq_runtime.SimulationPrecision.fp64:
            return self.getComplexType(width=64)
        return self.getComplexType(width=32)

    def ifPointerThenLoad(self, value):
        """
        If the given value is of pointer type, load the pointer and return that
        new value.
        """
        if cc.PointerType.isinstance(value.type):
            return cc.LoadOp(value).result
        return value

    def ifNotPointerThenStore(self, value):
        """
        If the given value is not of a pointer type, allocate a slot on the
        stack, store the the value in the slot, and return the slot address.
        """
        if not cc.PointerType.isinstance(value.type):
            slot = cc.AllocaOp(cc.PointerType.get(value.type, self.ctx),
                               TypeAttr.get(value.type)).result
            cc.StoreOp(value, slot)
            return slot
        return value

    def __createSequenceWithKnownValues(self, listElementValues):
        # Turn this List into a Sequence<T>
        arrSize = self.getConstantInt(len(listElementValues))
        elemTy = listElementValues[0].type if len(
            listElementValues) > 0 else self.getFloatType()
        arrTy = cc.ArrayType.get(elemTy)
        alloca = cc.AllocaOp(cc.PointerType.get(arrTy),
                             TypeAttr.get(elemTy),
                             seqSize=arrSize).result

        for i, v in enumerate(listElementValues):
            eleAddr = cc.ComputePtrOp(
                cc.PointerType.get(elemTy), alloca, [self.getConstantInt(i)],
                DenseI32ArrayAttr.get([kDynamicPtrIndex],
                                      context=self.ctx)).result
            cc.StoreOp(v, eleAddr)

        vecTy = elemTy
        if cc.PointerType.isinstance(vecTy):
            vecTy = cc.PointerType.getElementType(vecTy)

        return cc.SequenceInitOp(cc.SequenceType.get(vecTy),
                                 alloca,
                                 length=arrSize).result

    def promoteOperandType(self, ty, operand):
        if ComplexType.isinstance(ty):
            complexType = ComplexType(ty)
            floatType = complexType.element_type
            if ComplexType.isinstance(operand.type):
                otherComplexType = ComplexType(operand.type)
                otherFloatType = otherComplexType.element_type
                if (floatType != otherFloatType):
                    real = self.promoteOperandType(
                        floatType,
                        complexDialect.ReOp(operand).result)
                    imag = self.promoteOperandType(
                        floatType,
                        complexDialect.ImOp(operand).result)
                    operand = complexDialect.CreateOp(complexType, real,
                                                      imag).result
            else:
                real = self.promoteOperandType(floatType, operand)
                imag = self.getConstantFloatWithType(0.0, floatType)
                operand = complexDialect.CreateOp(complexType, real,
                                                  imag).result

        if F64Type.isinstance(ty):
            if F32Type.isinstance(operand.type):
                operand = arith.ExtFOp(ty, operand).result
            if IntegerType.isinstance(operand.type):
                operand = arith.SIToFPOp(ty, operand).result

        if F32Type.isinstance(ty):
            if F64Type.isinstance(operand.type):
                operand = arith.TruncFOp(ty, operand).result
            if IntegerType.isinstance(operand.type):
                operand = arith.SIToFPOp(ty, operand).result

        return operand

    def __getMLIRValueFromPythonArg(self, arg, argTy=None):
        """
        Given a python runtime argument, create and return an equivalent
        constant MLIR Value.
        """
        pyType = type(arg)
        mlirType = mlirTypeFromPyType(pyType,
                                      self.ctx,
                                      argInstance=arg,
                                      argTypeToCompareTo=argTy)

        if IntegerType.isinstance(mlirType):
            return self.getConstantInt(arg, mlirType.width)

        if F64Type.isinstance(mlirType):
            return self.getConstantFloat(arg)

        if ComplexType.isinstance(mlirType):
            return complexDialect.CreateOp(mlirType,
                                           self.getConstantFloat(arg.real),
                                           self.getConstantFloat(
                                               arg.imag)).result

        if cc.SequenceType.isinstance(mlirType):
            eleTy = cc.SequenceType.getElementType(mlirType)
            leafTy = eleTy
            while cc.SequenceType.isinstance(leafTy):
                leafTy = cc.SequenceType.getElementType(leafTy)
            if not (IntegerType.isinstance(leafTy) or
                    F64Type.isinstance(leafTy)):
                emitFatalError(
                    f"CUDA-Q kernel builder could not process runtime "
                    f"list-like element type ({leafTy}).")

            size = self.getConstantInt(len(arg))
            arrTy = cc.ArrayType.get(eleTy, context=self.ctx)
            alloca = cc.AllocaOp(cc.PointerType.get(arrTy, self.ctx),
                                 TypeAttr.get(eleTy),
                                 seqSize=size).result

            if cc.SequenceType.isinstance(eleTy):
                # Nested sequences require separately materialized buffers.
                for i, element in enumerate(arg):
                    elementVal = self.__getMLIRValueFromPythonArg(
                        element, eleTy)
                    eleAddr = cc.ComputePtrOp(
                        cc.PointerType.get(eleTy, self.ctx), alloca, [],
                        DenseI32ArrayAttr.get([i], context=self.ctx)).result
                    cc.StoreOp(elementVal, eleAddr)
            elif len(arg):
                if IntegerType.isinstance(eleTy):
                    values = [
                        IntegerAttr.get(eleTy, element) for element in arg
                    ]
                else:
                    values = [FloatAttr.get(eleTy, element) for element in arg]
                data = cc.ConstantArrayOp(cc.ArrayType.get(eleTy, len(arg)),
                                          ArrayAttr.get(values)).result

                def body(idx):
                    indices = DenseI32ArrayAttr.get([kDynamicPtrIndex],
                                                    context=self.ctx)
                    eleAddr = cc.ComputePtrOp(
                        cc.PointerType.get(eleTy, self.ctx), alloca, [idx],
                        indices).result
                    elementVal = cc.ExtractValueOp(eleTy, data, [idx],
                                                   indices).result
                    cc.StoreOp(elementVal, eleAddr)

                # Preserve the runtime copy loop, reading each element from
                # constant data instead of indexing Python data while tracing.
                self.createInvariantForLoop(size, body)
            return cc.SequenceInitOp(cc.SequenceType.get(eleTy, self.ctx),
                                     alloca,
                                     length=size).result

        emitFatalError(
            f"CUDA-Q kernel builder could not translate runtime argument of "
            f"type {pyType} to internal IR value.")

    def createInvariantForLoop(self,
                               endVal,
                               bodyBuilder,
                               startVal=None,
                               stepVal=None,
                               isDecrementing=False):
        """
        Create an invariant loop using the CC dialect. 
        """
        startVal = self.getConstantInt(0) if startVal == None else startVal
        stepVal = self.getConstantInt(1) if stepVal == None else stepVal

        iTy = self.getIntegerType()
        inputs = [startVal]
        resultTys = [iTy]

        loop = cc.LoopOp(resultTys, inputs, BoolAttr.get(False))

        whileBlock = Block.create_at_start(loop.whileRegion, [iTy])
        with InsertionPoint(whileBlock):
            condPred = IntegerAttr.get(
                iTy, 2) if not isDecrementing else IntegerAttr.get(iTy, 4)
            cc.ConditionOp(
                arith.CmpIOp(condPred, whileBlock.arguments[0], endVal).result,
                whileBlock.arguments)

        bodyBlock = Block.create_at_start(loop.bodyRegion, [iTy])
        with InsertionPoint(bodyBlock):
            bodyBuilder(bodyBlock.arguments[0])
            cc.ContinueOp(bodyBlock.arguments)

        stepBlock = Block.create_at_start(loop.stepRegion, [iTy])
        with InsertionPoint(stepBlock):
            incr = arith.AddIOp(stepBlock.arguments[0], stepVal).result
            cc.ContinueOp([incr])

        loop.attributes.__setitem__('invariant', UnitAttr.get())
        return

    def __createQuakeValue(self, value):
        return QuakeValue(value, self)

    def __cloneOrGetFunction(self, astName, currentModule, target):
        """
        Get a the function with the given name.
        If the function is already present in `currentModule`, just return it.
        Otherwise, determine if `target` is a builder or a decorator and merge
        its module into `currentModule`. Once merged, return the function (from
        the current module!) and the current module.
        """
        thisSymbolTable = SymbolTable(currentModule.operation)
        if astName in thisSymbolTable:
            return thisSymbolTable[astName], currentModule
        if isa_kernel_decorator(target):
            otherModule = target.qkeModule
            fulluniq = nvqppPrefix + target.uniqName
            cudaq_runtime.updateModule(fulluniq, currentModule, otherModule)
            fn = recover_func_op(currentModule, fulluniq)
            assert fn and "function may not disappear from module"
            return fn, currentModule
        otherModule = target.module
        cudaq_runtime.updateModule(target.funcName, currentModule, otherModule)
        fn = recover_func_op(currentModule, target.funcName)
        assert fn and "function may not disappear from module"
        return fn, currentModule

    def __addAllCalledFunctionsRecursively(self, otherFunc, currentModule,
                                           otherModule):
        """
        Search the given `FuncOp` for all `CallOps` recursively.  If found, see
        if the called function is in the current `ModuleOp` for this
        `kernel_builder`, if so do nothing. If it is not found, then find it in
        the other `ModuleOp`, clone it, and add it to this `ModuleOp`.
        """

        def walk(topLevel, functor):
            for region in topLevel.regions:
                for block in region:
                    for op in block:
                        functor(op)
                        walk(op, functor)

        def visitAllCallOps(funcOp):

            def functor(op):
                calleeName = ''
                if isinstance(op, func.CallOp) or isinstance(op, quake.ApplyOp):
                    calleeName = FlatSymbolRefAttr(
                        op.attributes['callee']).value

                if len(calleeName) == 0:
                    return

                currentST = SymbolTable(currentModule.operation)
                if calleeName in currentST:
                    return

                otherST = SymbolTable(otherModule.operation)
                if calleeName not in otherST:
                    emitFatalError(
                        f"Invalid called function `{calleeName}`- cannot find"
                        f" the function in the symbol table")

                cloned = otherST[calleeName].operation.clone()
                if 'cudaq-entrypoint' in cloned.operation.attributes:
                    cloned.operation.attributes.__delitem__('cudaq-entrypoint')
                currentModule.body.append(cloned)

                visitAllCallOps(cloned)

            walk(funcOp, functor)

        visitAllCallOps(otherFunc)
        return

    def __applyControlOrAdjoint(self, target, isAdjoint, controls, *args):
        """
        Utility method for adding a Quake `ApplyOp` in the case of
        `cudaq.control` or `cudaq.adjoint`. This function will search
        recursively for all required function operations and add them to the
        module.
        """
        self.clearCache()
        with self.insertPoint, self.loc:
            if isinstance(target, cc.CreateLambdaOp):
                otherFuncCloned = target
                otherModule = self.module
                otherFTy = FunctionType(
                    TypeAttr(target.attributes['function_type']).value).inputs
            else:
                otherFuncCloned, otherModule = self.__cloneOrGetFunction(
                    target.name, self.module, target)
                assert isinstance(otherFuncCloned, func.FuncOp)
                # Same as __addAllCalledFunctionsRecursively does for
                # transitively called functions: a sub-kernel merged into this
                # module is no longer an `entrypoint`.
                if 'cudaq-entrypoint' in otherFuncCloned.operation.attributes:
                    otherFuncCloned.operation.attributes.__delitem__(
                        'cudaq-entrypoint')
                self.__addAllCalledFunctionsRecursively(otherFuncCloned,
                                                        self.module,
                                                        otherModule)
                otherFTy = []
                for a in otherFuncCloned.body.blocks[0].arguments:
                    otherFTy.append(a.type)
            mlirValues = []
            for i, v in enumerate(args):
                argTy = otherFTy[i]
                if not isinstance(v, QuakeValue):
                    # here we have to map constant Python data to an MLIR Value
                    value = self.__getMLIRValueFromPythonArg(v, argTy)
                else:
                    value = v.mlirValue
                inTy = value.type

                if (quake.VeqType.isinstance(inTy) and
                        quake.VeqType.isinstance(argTy)):
                    if quake.VeqType.hasSpecifiedSize(
                            inTy) and not quake.VeqType.hasSpecifiedSize(argTy):
                        value = quake.RelaxSizeOp(argTy, value).result

                mlirValues.append(value)
            if isAdjoint or len(controls) > 0:
                quake.ApplyOp([],
                              controls,
                              mlirValues,
                              callee=FlatSymbolRefAttr.get(
                                  otherFuncCloned.name.value),
                              is_adj=isAdjoint)
            elif isinstance(otherFuncCloned, cc.CreateLambdaOp):
                cc.CallCallableOp([], otherFuncCloned, mlirValues)
            else:
                func.CallOp(otherFuncCloned, mlirValues)

    def __str__(self, canonicalize=True):
        """
        Return a string representation of this kernels MLIR Module.
        """
        if canonicalize:
            pm = PassManager.parse(
                "builtin.module(func.func(unwind-lowering,canonicalize,"
                "cse,quake-add-metadata),quake-propagate-metadata)",
                context=self.ctx)
            cloned = cudaq_runtime.cloneModule(self.module)
            cudaq_runtime.runPassManager(pm, cloned)
            return str(cloned)
        return str(self.module)

    def init_qalloc(self, statePtr, wasCreated):
        """
        Generate pattern to convert `initializer` to a `state` object.
        """
        with self.ctx, self.insertPoint, self.loc:
            i64Ty = self.getIntegerType()
            veqTy = quake.VeqType.get()
            numQubits = quake.GetNumberOfQubitsOp(i64Ty, statePtr).result
            qubits = quake.AllocaOp(veqTy, size=numQubits).result
            ini = quake.InitializeStateOp(veqTy, qubits, statePtr).result
            if wasCreated:
                quake.DeleteStateOp(statePtr)
            return ini

    def get_state_ref(self, stateWrapper):
        with self.ctx, self.insertPoint, self.loc:
            stateTy = cc.PointerType.get(cc.StateType.get())
            refVal = stateWrapper.get_state_refval()
            i64Ty = self.getIntegerType()
            intAttr = IntegerAttr.get(i64Ty, refVal)
            valRef = arith.ConstantOp(i64Ty, intAttr).result
            return cc.CastOp(stateTy, valRef)

    def qalloc(self, initializer=None):
        """
        Allocate a register of qubits of size `qubit_count` and return a handle
        to them as a :class:`QuakeValue`.

        Args:
            initializer (Union[`int`,`QuakeValue`, `list[T]`): The number of
            qubits to allocate or a concrete state to allocate and initialize
            the qubits.
        Returns:
            :class:`QuakeValue`: A handle to the allocated qubits in the MLIR.

        ```python
            # Example:
            kernel = cudaq.make_kernel()
            qubits = kernel.qalloc(10)
        ```
        """
        with self.ctx, self.insertPoint, self.loc:
            # If the initializer is an integer, create `veq<N>`
            if isinstance(initializer, int):
                veqTy = quake.VeqType.get(initializer)
                return self.__createQuakeValue(quake.AllocaOp(veqTy).result)

            if isinstance(initializer, list):
                initializer = np.array(initializer, dtype=type(initializer[0]))

            if isinstance(initializer, np.ndarray):
                if len(initializer.shape) != 1:
                    raise RuntimeError("invalid initializer for qalloc "
                                       "(np.ndarray must be 1D, vector-like)")

                if initializer.dtype not in [
                        complex, np.complex128, np.complex64, float, np.float64,
                        np.float32, int
                ]:
                    raise RuntimeError("invalid initializer for qalloc (must "
                                       "be int, float, or complex dtype)")

                # Get current simulation precision and convert the initializer
                # if needed.
                simulationPrecision = self.simulationPrecision()
                if simulationPrecision == cudaq_runtime.SimulationPrecision.fp64:
                    if initializer.dtype not in [complex, np.complex128]:
                        initializer = initializer.astype(dtype=np.complex128)

                if simulationPrecision == cudaq_runtime.SimulationPrecision.fp32:
                    if initializer.dtype != np.complex64:
                        initializer = initializer.astype(dtype=np.complex64)

                if initializer.dtype == np.complex64:
                    fltTy = self.getFloatType(width=32)
                    eleTy = ComplexType.get(fltTy)
                else:
                    assert initializer.dtype == np.complex128
                    fltTy = self.getFloatType(width=64)
                    eleTy = ComplexType.get(fltTy)

                # Get the size of the array
                size = len(initializer)
                numQubits = np.log2(size)
                if not numQubits.is_integer():
                    raise RuntimeError("invalid input state size for qalloc "
                                       "(not a power of 2)")

                # check state is normalized
                norm = sum([np.conj(a) * a for a in initializer])
                if np.abs(norm.imag) > 1e-4 or np.abs(1. - norm.real) > 1e-4:
                    raise RuntimeError(
                        "invalid input state for qalloc (not normalized)")

                # Read the values from the `np.array` and copy them in a
                # constant array. The builder object resolves all symbols
                # immediately.
                arrTy = cc.ArrayType.get(eleTy, size)
                arrVals = []
                for i in range(size):
                    rePart = FloatAttr.get(fltTy, initializer[i].real)
                    imPart = FloatAttr.get(fltTy, initializer[i].imag)
                    av = ArrayAttr.get([rePart, imPart])
                    arrVals.append(av)
                vals = ArrayAttr.get(arrVals)
                data = cc.ConstantArrayOp(arrTy, vals).result
                buff = cc.AllocaOp(cc.PointerType.get(arrTy),
                                   TypeAttr.get(arrTy)).result
                cc.StoreOp(data, buff)

                i64Ty = self.getIntegerType()
                intAttr = IntegerAttr.get(i64Ty, size)
                lenny = arith.ConstantOp(i64Ty, intAttr).result
                stateTy = cc.PointerType.get(cc.StateType.get())
                statePtr = quake.CreateStateOp(stateTy, buff, lenny)
                init = self.init_qalloc(statePtr, True)
                return self.__createQuakeValue(init)

            # Captured state (from somewhere else).
            if isinstance(initializer, cudaq_runtime.State):
                stateRef = self.get_state_ref(initializer)
                init = self.init_qalloc(stateRef, False)
                return self.__createQuakeValue(init)

            # If the initializer is a QuakeValue, see if it is
            # an integer or a `sequence` type
            if isinstance(initializer, QuakeValue):
                veqTy = quake.VeqType.get()
                if IntegerType.isinstance(initializer.mlirValue.type):
                    # This is an integer size
                    return self.__createQuakeValue(
                        quake.AllocaOp(veqTy,
                                       size=initializer.mlirValue).result)

                if cc.SequenceType.isinstance(initializer.mlirValue.type):
                    value = initializer.mlirValue
                    eleTy = cc.SequenceType.getElementType(value.type)
                    ptrTy = cc.PointerType.get(eleTy)
                    data = cc.SequenceDataOp(ptrTy, value).result
                    intTy = self.getIntegerType()
                    size = cc.SequenceSizeOp(intTy, value).result
                    stateTy = cc.PointerType.get(cc.StateType.get())
                    state = quake.CreateStateOp(stateTy, data, size).result
                    numQubits = quake.GetNumberOfQubitsOp(intTy, state).result
                    qubits = quake.AllocaOp(veqTy, size=numQubits).result
                    init = quake.InitializeStateOp(veqTy, qubits, state).result
                    deleteState = quake.DeleteStateOp(state)
                    return self.__createQuakeValue(init)

                # State pointer
                if cc.PointerType.isinstance(initializer.mlirValue.type):
                    valuePtrTy = initializer.mlirValue.type
                    valueTy = cc.PointerType.getElementType(valuePtrTy)
                    if cc.StateType.isinstance(valueTy):
                        statePtr = initializer.mlirValue

                        i64Ty = self.getIntegerType()
                        numQubits = quake.GetNumberOfQubitsOp(i64Ty,
                                                              statePtr).result

                        veqTy = quake.VeqType.get()
                        qubits = quake.AllocaOp(veqTy, size=numQubits).result
                        init = quake.InitializeStateOp(veqTy, qubits,
                                                       statePtr).result
                        return self.__createQuakeValue(init)

            # If no initializer, create a single qubit
            if initializer == None:
                qubitTy = quake.RefType.get()
                return self.__createQuakeValue(quake.AllocaOp(qubitTy).result)

            raise RuntimeError(
                f"invalid initializer argument for qalloc: {initializer}")

    def __isPauliWordType(self, ty):
        """
        A Pauli word type in our MLIR dialects is a `cc.charspan`. Return True
        if the provided type is equivalent to this, False otherwise.
        """
        return cc.CharspanType.isinstance(ty)

    def exp_pauli(self, theta, *args):
        """
        Apply a general Pauli tensor product rotation, `exp(i theta P)`, on the
        specified qubit register. The Pauli tensor product is provided as a
        string, e.g. `XXYX` for a 4-qubit term. The angle parameter can be
        provided as a concrete float or a `QuakeValue`.
        """
        with self.ctx, self.insertPoint, self.loc:
            quantumVal = None
            qubitsList = []
            pauliWordVal = None
            for arg in args:
                if isinstance(arg, cudaq_runtime.SpinOperatorTerm):
                    arg = arg.get_pauli_word()
                if isinstance(arg, cudaq_runtime.SpinOperator):
                    if arg.term_count > 1:
                        emitFatalError(
                            'exp_pauli operation requires a '
                            'SpinOperator composed of a single term.')
                    arg, *_ = arg
                    arg = arg.get_pauli_word()

                if isinstance(arg, str):
                    retTy = cc.PointerType.get(
                        cc.ArrayType.get(IntegerType.get_signless(8),
                                         int(len(arg) + 1)))
                    pauliWordVal = cc.CreateStringLiteralOp(retTy, arg)
                elif isinstance(arg, QuakeValue) and quake.VeqType.isinstance(
                        arg.mlirValue.type):
                    quantumVal = arg.mlirValue
                elif isinstance(arg, QuakeValue) and self.__isPauliWordType(
                        arg.mlirValue.type):
                    pauliWordVal = arg.mlirValue
                elif isinstance(arg, QuakeValue) and quake.RefType.isinstance(
                        arg.mlirValue.type):
                    qubitsList.append(arg.mlirValue)

            thetaVal = None
            if isinstance(theta, float):
                fty = mlirTypeFromPyType(float, self.ctx)
                thetaVal = arith.ConstantOp(fty, FloatAttr.get(fty,
                                                               theta)).result
            else:
                thetaVal = theta.mlirValue

            if len(qubitsList) > 0:
                quantumVal = quake.ConcatOp(
                    quake.VeqType.get(),
                    ([quantumVal] if quantumVal is not None else []) +
                    qubitsList).result
            quake.ExpPauliOp([], [thetaVal], [], [quantumVal],
                             pauli=pauliWordVal)

    def givens_rotation(self, angle, qubitA, qubitB):
        """
        Add a Givens rotation kernel to the kernel builder object.

        The Givens rotation mixes the two-qubit basis states `|01>` and `|10>`
        and leaves `|00>` and `|11>` unchanged. It is equivalent to
        `exp(-i theta (YX - XY) / 2)`, and in the basis
        `|00>, |01>, |10>, |11>` it is given by::

            | 1  0  0  0 |
            | 0  c -s  0 |         c = cos(theta)
            | 0  s  c  0 |         s = sin(theta)
            | 0  0  0  1 |

        Because it preserves the number of excitations, it is a common
        building block for particle-number conserving ansatz. The angle can be
        provided as a concrete float or a `QuakeValue`.
        """
        givens_builder(self, angle, qubitA, qubitB)

    def fermionic_swap(self, angle, qubitA, qubitB):
        """
        Add a fermionic SWAP rotation kernel to the kernel builder object.

        This rotation acts on two adjacent fermionic modes under the
        Jordan-Wigner mapping, swapping them while tracking the fermionic
        exchange phase. In the basis `|00>, |01>, |10>, |11>` it is given by::

            | 1    0       0      0  |
            | 0   e*c    -i*e*s   0  |    c = cos(phi/2), s = sin(phi/2)
            | 0  -i*e*s   e*c     0  |    e = exp(i phi/2)
            | 0    0       0     e^2 |

        For `phi = pi` this reduces to the fermionic SWAP gate, i.e. a SWAP
        with an additional phase of -1 on `|11>`. The angle can be provided as
        a concrete float or a `QuakeValue`.
        """
        fermionic_swap_builder(self, angle, qubitA, qubitB)

    def from_state(self, qubits, state):
        emitFatalError("from_state not implemented.")

    def u3(self, theta, phi, delta, target):
        """
        Apply the universal three-parameters operator to target qubit.  The
        three parameters are Euler angles - θ, φ, and λ.

        ```python
            # Example
            kernel = cudaq.make_kernel()
            q = cudaq.qubit()
            kernel.u3(np.pi, np.pi, np.pi / 2, q)
        ```
        """
        with self.ctx, self.insertPoint, self.loc:
            parameters = [
                get_parameter_value(self, p) for p in [theta, phi, delta]
            ]

            if quake.RefType.isinstance(target.mlirValue.type):
                quake.U3Op([], parameters, [], [target.mlirValue])
                return

            # Must be a `veq`, get the size
            size = quake.VeqSizeOp(self.getIntegerType(), target.mlirValue)

            def body(idx):
                extracted = quake.ExtractRefOp(quake.RefType.get(),
                                               target.mlirValue,
                                               -1,
                                               index=idx).result
                quake.U3Op([], parameters, [], [extracted])

            self.createInvariantForLoop(size, body)

    def cu3(self, theta, phi, delta, controls, target):
        """
        Controlled u3 operation.  The controls parameter is expected to be a
        list of QuakeValue.

        ```python
            # Example:
            kernel = cudaq.make_kernel()
            qubits = kernel.qalloc(2)
            kernel.cu3(np.pi, np.pi, np.pi / 2, qubits[0], qubits[1]))
        ```
        """
        with self.insertPoint, self.loc:
            fwdControls = None
            if isinstance(controls, list):
                fwdControls = [c.mlirValue for c in controls]
            elif quake.RefType.isinstance(
                    controls.mlirValue.type) or quake.VeqType.isinstance(
                        controls.mlirValue.type):
                fwdControls = [controls.mlirValue]
            else:
                emitFatalError(f"invalid controls type for cu3.")

            quake.U3Op(
                [], [get_parameter_value(self, p) for p in [theta, phi, delta]],
                fwdControls, [target.mlirValue])

    def cswap(self, controls, qubitA, qubitB):
        """
        Controlled swap of the states of the provided qubits.  The controls
        parameter is expected to be a list of QuakeValue.

        ```python
            # Example:
            kernel = cudaq.make_kernel()
            # Allocate qubit/s to the `kernel`.
            qubits = kernel.qalloc(2)
            # Place the 0th qubit in the 1-state.
            kernel.x(qubits[0])
            # Swap their states.
            kernel.swap(qubits[0], qubits[1]))
        ```
        """
        fwdControls = None
        if isinstance(controls, list):
            fwdControls = [c.mlirValue for c in controls]
        elif quake.RefType.isinstance(
                controls.mlirValue.type) or quake.VeqType.isinstance(
                    controls.mlirValue.type):
            fwdControls = [controls.mlirValue]
        else:
            emitFatalError(
                f"Invalid control type for cswap ({type(controls)}).")

        with self.insertPoint, self.loc:
            quake.SwapOp([], [], fwdControls,
                         [qubitA.mlirValue, qubitB.mlirValue])

    def swap(self, qubitA, qubitB):
        """
        Swap the states of the provided qubits. 

        ```python
            # Example:
            kernel = cudaq.make_kernel()
            # Allocate qubit/s to the `kernel`.
            qubits = kernel.qalloc(2)
            # Place the 0th qubit in the 1-state.
            kernel.x(qubits[0])
            # Swap their states.
            kernel.swap(qubits[0], qubits[1]))
        ```
        """
        with self.insertPoint, self.loc:
            quake.SwapOp([], [], [], [qubitA.mlirValue, qubitB.mlirValue])

    def reset(self, target):
        """
        Reset the provided qubit or qubits.
        """
        with self.ctx, self.insertPoint, self.loc:
            if not quake.VeqType.isinstance(target.mlirValue.type):
                quake.ResetOp([], target.mlirValue)
                return

            # target is a VeqType
            if quake.VeqType.hasSpecifiedSize(target.mlirValue.type):
                size = quake.VeqType.getSize(target.mlirValue.type)
                for i in range(size):
                    extracted = quake.ExtractRefOp(quake.RefType.get(),
                                                   target.mlirValue, i).result
                    quake.ResetOp([], extracted)
                return
            else:
                emitFatalError(
                    'reset operation broadcasting on qvector not supported yet.'
                )

    def __measure(self, opClass, target, regName):
        """Common implementation for `mz` / `mx` / `my`. Emits the measurement
        op of class `opClass` against `target`, optionally tagging the result
        with `regName`, and returns the result as a :class:`QuakeValue`."""
        with self.ctx, self.insertPoint, self.loc:
            measTy = quake.MeasureType.get()
            if quake.VeqType.isinstance(target.mlirValue.type):
                measTy = cc.SequenceType.get(measTy)
            if regName is not None:
                res = opClass(measTy, [], [target.mlirValue],
                              registerName=StringAttr.get(regName,
                                                          context=self.ctx))
            else:
                res = opClass(measTy, [], [target.mlirValue])
            return self.__createQuakeValue(res.measOut)

    def log_output(self, value):
        """
        Log the output of the kernel. A kernel declares the type of its output
        with :code:`make_kernel(..., output=T)`, and logs it in exactly one call
        of this method. The output is orthogonal to measurement: measure with
        :code:`mz` and log the resulting bits. For a kernel that declares
        :code:`output=bool`, `value` is the handle of the measurement of one
        qubit. For :code:`output=list[bool]`, `value` is the handle of the
        measurement of a register, or a list of the handles of the measurements
        of single qubits. The bits are in the order they are logged, and a qubit
        that is measured but not logged is not part of the result.

        Args:
            value (:class:`QuakeValue` or list[:class:`QuakeValue`]): The
                measurement results to log.

        ```python
            # Example:
            kernel = cudaq.make_kernel(output=list[bool])
            q = kernel.qalloc(2)
            kernel.x(q[1])
            kernel.log_output([kernel.mz(q[1]), kernel.mz(q[0])])
            cudaq.sample(kernel)  # {'10': 1000}
        ```
        """
        if self.outputType is None:
            emitFatalError('a kernel that calls `log_output` declares the type '
                           'of its output: `make_kernel(..., output=T)`')
        if self.loggedOutput:
            emitFatalError('`log_output` is called once for the output of a '
                           'kernel, with all of the values it logs')
        self.loggedOutput = True
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        if not values or not all(isinstance(v, QuakeValue) for v in values):
            emitFatalError('`log_output` takes the result of a measurement, or '
                           'a list of them')
        with self.ctx, self.insertPoint, self.loc:
            i1 = self.getIntegerType(1)
            isScalar = lambda v: quake.MeasureType.isinstance(v.mlirValue.type)
            isRegister = lambda v: (cc.SequenceType.isinstance(
                v.mlirValue.type) and quake.MeasureType.isinstance(
                    cc.SequenceType.getElementType(v.mlirValue.type)))
            if not all(isScalar(v) or isRegister(v) for v in values):
                emitFatalError('`log_output` takes the result of a '
                               'measurement; measure with `mz` and log the '
                               'result')
            if self.outputType == i1:
                if len(values) != 1 or not isScalar(values[0]):
                    emitFatalError('a kernel with `output=bool` logs the '
                                   'measurement of one qubit')
                bits = quake.DiscriminateOp(i1, values[0].mlirValue).result
            elif cc.SequenceType.isinstance(
                    self.outputType) and cc.SequenceType.getElementType(
                        self.outputType) == i1:
                if len(values) == 1 and isRegister(values[0]):
                    bits = quake.DiscriminateOp(cc.SequenceType.get(i1),
                                                values[0].mlirValue).result
                elif all(isScalar(v) for v in values):
                    bits = self.__sequenceOfBits([
                        quake.DiscriminateOp(i1, v.mlirValue).result
                        for v in values
                    ])
                else:
                    emitFatalError('a kernel with `output=list[bool]` logs the '
                                   'measurement of a register, or a list of '
                                   'the measurements of single qubits')
            else:
                emitFatalError(
                    '`log_output` of a kernel built with `make_kernel` logs '
                    'bits: declare `output=bool` or `output=list[bool]`')
            quake.EvinceOp([], [bits])

    def __sequenceOfBits(self, bits):
        """Build the `!cc.sequence<i1>` of the given `i1` values. The elements
        are stored as bytes, as the compiler does for a list of bools."""
        i1 = self.getIntegerType(1)
        i8 = self.getIntegerType(8)
        n = self.getConstantInt(len(bits))
        buffer = cc.AllocaOp(cc.PointerType.get(cc.ArrayType.get(i8)),
                             TypeAttr.get(i8),
                             seqSize=n).result
        for i, bit in enumerate(bits):
            address = cc.ComputePtrOp(
                cc.PointerType.get(i8), buffer, [self.getConstantInt(i)],
                DenseI32ArrayAttr.get([kDynamicPtrIndex],
                                      context=self.ctx)).result
            cc.StoreOp(
                cc.CastOp(i8, bit, sint=False, zint=True).result, address)
        return cc.SequenceInitOp(cc.SequenceType.get(i1), buffer,
                                 length=n).result

    def mz(self, target, regName=None):
        """
        Measure the given qubit or qubits in the Z-basis. The optional
        `register_name` may be used to retrieve results of this measurement
        after execution on the QPU. If the measurement call is saved as a
        variable, it will return a :class:`QuakeValue` handle to the measurement
        instruction.

        Args:
        target (:class:`QuakeValue`): The qubit or qubits to measure.
        register_name (Optional[:obj:`str`]): The optional name to provide the
            results of the measurement. Defaults to ``None``, in which case
            no register name is attached to the measurement op.

        Returns:
        :class:`QuakeValue`: A handle to this measurement operation in the MLIR.

        Note:
        Measurements may be applied both mid-circuit and at the end of
        the circuit. Conditional logic on mid-circuit measurements is no longer
        supported.

        ```python
            # Example:
            kernel = cudaq.make_kernel()
            # Allocate qubit/s to measure.
            qubit = kernel.qalloc()
            # Measure the qubit/s in the Z-basis.
            kernel.mz(target=qubit))
        ```
        """
        return self.__measure(quake.MzOp, target, regName)

    def mx(self, target, regName=None):
        """
        Measure the given qubit or qubits in the X-basis. The optional
        `register_name` may be used to retrieve results of this measurement
        after execution on the QPU. If the measurement call is saved as a
        variable, it will return a :class:`QuakeValue` handle to the measurement
        instruction.

        Args:
        target (:class:`QuakeValue`): The qubit or qubits to measure.
        register_name (Optional[:obj:`str`]): The optional name to provide the
            results of the measurement. Defaults to ``None``, in which case
            no register name is attached to the measurement op.

        Returns:
        :class:`QuakeValue`: A handle to this measurement operation in the MLIR.

        Note:
        Measurements may be applied both mid-circuit and at the end of
        the circuit. Conditional logic on mid-circuit measurements is no longer
        supported.

        ```python
            kernel = cudaq.make_kernel()
            # Allocate qubit/s to measure.
            qubit = kernel.qalloc()
            # Measure the qubit/s in the X-basis.
            kernel.mx(qubit))
        ```
        """
        return self.__measure(quake.MxOp, target, regName)

    def my(self, target, regName=None):
        """
        Measure the given qubit or qubits in the Y-basis. The optional
        `register_name` may be used to retrieve results of this measurement
        after execution on the QPU. If the measurement call is saved as a
        variable, it will return a :class:`QuakeValue` handle to the measurement
        instruction.

        Args:
        target (:class:`QuakeValue`): The qubit or qubits to measure.
        register_name (Optional[:obj:`str`]): The optional name to provide the
            results of the measurement. Defaults to ``None``, in which case
            no register name is attached to the measurement op.

        Returns:
        :class:`QuakeValue`: A handle to this measurement operation in the MLIR.

        Note:
        Measurements may be applied both mid-circuit and at the end of
        the circuit. Conditional logic on mid-circuit measurements is no longer
        supported.

        ```python
            # Example:
            kernel = cudaq.make_kernel()
            # Allocate qubit/s to measure.
            qubit = kernel.qalloc()
            # Measure the qubit/s in the Y-basis.
            kernel.my(qubit))
        ```
        """
        return self.__measure(quake.MyOp, target, regName)

    def __qecOperandValue(self, qv, opName):
        """Normalize a builder-side QEC operand: must be a
        ``QuakeValue`` whose MLIR type is ``!quake.measure`` or
        ``!cc.sequence<!quake.measure>`` (the value forms produced by
        ``mz`` / ``mx`` / ``my`` for scalar and ``qvector`` targets)."""
        if not isinstance(qv, QuakeValue):
            emitFatalError(
                f"kernel.{opName} arguments must be QuakeValue "
                f"measurement handles (returned by kernel.mz / mx / my)")
        ty = qv.mlirValue.type
        ok = (quake.MeasureType.isinstance(ty) or
              (cc.SequenceType.isinstance(ty) and quake.MeasureType.isinstance(
                  cc.SequenceType.getElementType(ty))))
        if not ok:
            emitFatalError(
                f"kernel.{opName} arguments must each be a "
                f"cudaq.measure_handle or list[cudaq.measure_handle]")
        return qv.mlirValue

    def detector(self, *measurements):
        """Define a detector over one or more measurement results.

        A detector is a parity constraint: under noise-free execution the
        XOR of the referenced measurements is deterministic. Each call
        defines one detector. Arguments are :class:`QuakeValue` handles
        returned by ``kernel.mz`` / ``mx`` / ``my`` (scalar handles or
        handle vectors).
        """
        if not measurements:
            emitFatalError("kernel.detector requires at least one "
                           "cudaq.measure_handle argument")
        with self.ctx, self.insertPoint, self.loc:
            values = [
                self.__qecOperandValue(m, "detector") for m in measurements
            ]
            qec.DetectorOp(values)

    def logical_observable(self, *measurements, observable_index=0):
        """Define a logical observable over one or more measurement results.

        ``observable_index`` selects which logical qubit observable this
        call defines; codes with a single logical qubit can omit it. Any
        combination of scalar handles and handle vectors is accepted.
        """
        if not measurements:
            emitFatalError("kernel.logical_observable requires at least one "
                           "cudaq.measure_handle argument")
        if not isinstance(observable_index, int) or isinstance(
                observable_index, bool):
            emitFatalError(
                "kernel.logical_observable requires observable_index "
                "to be an integer literal")
        if observable_index < 0 or observable_index > (1 << 63) - 1:
            emitFatalError(
                "kernel.logical_observable observable_index must be in "
                "the range [0, 2^63 - 1]")
        with self.ctx, self.insertPoint, self.loc:
            values = [
                self.__qecOperandValue(m, "logical_observable")
                for m in measurements
            ]
            # Skip the attribute at the default 0 so the printed IR omits
            # the optional `index 0` literal at the spec shape.
            idxAttr = None if observable_index == 0 else observable_index
            qec.ObservableOp(values, observableIndex=idxAttr)

    def detectors(self, prev, curr):
        """Define N detectors by pairing two measurement vectors
        element-wise. Standard form for cross-round detectors: each
        detector ``i`` is the parity of ``prev[i]`` and ``curr[i]``.
        Both arguments must be ``list[cudaq.measure_handle]`` handles
        (returned by ``kernel.mz`` on a ``qvector``).
        """
        with self.ctx, self.insertPoint, self.loc:
            prevV = self.__qecOperandValue(prev, "detectors")
            currV = self.__qecOperandValue(curr, "detectors")
            for v in (prevV, currV):
                if not cc.SequenceType.isinstance(v.type):
                    emitFatalError("kernel.detectors arguments must each be a "
                                   "list[cudaq.measure_handle]")
            qec.DetectorsOp(prevV, currV)

    def adjoint(self, otherKernel, *target_arguments):
        """
        Apply the adjoint of the `target` kernel in-place to `self`.

        Args:
        target (:class:`Kernel`): The kernel to take the adjoint of.
        *target_arguments (Optional[:class:`QuakeValue`]): The arguments to the 
            `target` kernel. Leave empty if the `target` kernel doesn't accept 
            any arguments.

        Raises:
        RuntimeError: if the `*target_arguments` passed to the adjoint call
            don't match the argument signature of `target`.

        ```python
            # Example:
            target_kernel = cudaq.make_kernel()
            qubit = target_kernel.qalloc()
            target_kernel.x(qubit)
            # Apply the adjoint of `target_kernel` to `kernel`.
            kernel = cudaq.make_kernel()
            kernel.adjoint(target_kernel))
        ```
        """
        self.__applyControlOrAdjoint(otherKernel, True, [], *target_arguments)
        return

    def control(self, target, control, *target_arguments):
        """
        Apply the `target` kernel as a controlled operation in-place to `self`.
        Uses the provided `control` as control qubit/s for the operation.

        Args:
        target (:class:`Kernel`): The kernel to apply as a controlled 
            operation in-place to self.
        control (:class:`QuakeValue`): The control qubit or register to 
            use when applying `target`.
        *target_arguments (Optional[:class:`QuakeValue`]): The arguments to the 
            `target` kernel. Leave empty if the `target` kernel doesn't accept 
            any arguments.

        Raises:
        RuntimeError: if the `*target_arguments` passed to the control 
            call don't match the argument signature of `target`.

        ```python
            # Example:
            # Create a `Kernel` that accepts a qubit as an argument.
            # Apply an X-gate on that qubit.
            target_kernel, qubit = cudaq.make_kernel(cudaq.qubit)
            target_kernel.x(qubit)
            # Create another `Kernel` that will apply `target_kernel`
            # as a controlled operation.
            kernel = cudaq.make_kernel()
            control_qubit = kernel.qalloc()
            target_qubit = kernel.qalloc()
            # In this case, `control` performs the equivalent of a 
            # controlled-X gate between `control_qubit` and `target_qubit`.
            kernel.control(target_kernel, control_qubit, target_qubit))
        ```
        """
        self.__applyControlOrAdjoint(target, False, [control.mlirValue],
                                     *target_arguments)
        return

    def apply_call(self, target, *target_arguments):
        """
        Apply a call to the given `target` kernel within the function-body of
        `self` at the provided target arguments.

        Args:
        target (:class:`Kernel`): The kernel to call from within `self`.
        *target_arguments (Optional[:class:`QuakeValue`]):
            The arguments to the `target` kernel. Leave empty if the `target`
            kernel doesn't accept any arguments.

        Raises:
        RuntimeError: if the `*target_arguments` passed to the apply 
            call don't match the argument signature of `target`.

        ```python
            # Example:
            # Build a `Kernel` that's parameterized by a `cudaq.qubit`.
            target_kernel, other_qubit = cudaq.make_kernel(cudaq.qubit)
            target_kernel.x(other_qubit)
            # Build a `Kernel` that will call `target_kernel` within its
            # own function body.
            kernel = cudaq.make_kernel()
            qubit = kernel.qalloc()
            # Use `qubit` as the argument to `target_kernel`.
            kernel.apply_call(target_kernel, qubit)
            # The final measurement of `qubit` should return the 1-state.
            kernel.mz(qubit))
        ```
        """
        if isa_kernel_decorator(target):
            if not target.is_compiled():
                name = target.name
                emitFatalError(
                    f"Kernel '{name}' must be compiled to be used in the kernel builder. "
                    f"Call `{name}.compile()` before initializing the kernel builder, "
                    f"or deactivate deferred compilation:\n\n"
                    f"    @cudaq.kernel(defer_compilation=False)\n"
                    f"    def {name}(...): ...\n")
            target = self.resolve_callable_arg(self.insertPoint,
                                               DecoratorCapture(target))
        self.__applyControlOrAdjoint(target, False, [], *target_arguments)

    def resolve_callable_arg(self, insPt,
                             target: DecoratorCapture | LinkedKernelCapture):
        """
        `target` must be a callable. For a simple callable (a `func.FuncOp`),
        resolution is trivial. If the callable is a decorator with lambda lifted
        arguments, then all the lifted arguments must be resolved into a
        closure here.
        Returns a `CreateLambdaOp` closure.
        """
        match target:
            case DecoratorCapture(decorator=decorator, resolved=resolved_args):
                kernel_name = nvqppPrefix + decorator.uniqName
                merge_module = decorator.qkeModule
                signature = decorator.signature
            case LinkedKernelCapture(linkedKernel=kernel_name,
                                     qkeModule=merge_module):
                signature = KernelSignature.parse_from_mlir(
                    merge_module, kernel_name)
                resolved_args = []
            case _:
                raise ValueError(f"Invalid callable arg: {target}")

        # Add the target kernel to the current module.
        cudaq_runtime.updateModule(kernel_name, self.module, merge_module)
        fn = recover_func_op(self.module, kernel_name)
        funcTy = signature.get_lifted_type()
        callableTy = signature.get_callable_type()
        arg_types = signature.arg_types

        # build the closure to capture the lifted `args`
        with insPt, self.loc:
            lamb = cc.CreateLambdaOp(callableTy, loc=self.loc)
            lamb.attributes.__setitem__('function_type', TypeAttr.get(funcTy))
            initRegion = lamb.initRegion
            initBlock = Block.create_at_start(initRegion, arg_types)
            inner = InsertionPoint(initBlock)
            with inner:
                vs = []
                for ba in initBlock.arguments:
                    vs.append(ba)
                for arg in resolved_args:
                    if isinstance(arg, (DecoratorCapture, LinkedKernelCapture)):
                        # The recursive step
                        v = self.resolve_callable_arg(inner, arg)
                    else:
                        v = self.__getMLIRValueFromPythonArg(arg)
                    vs.append(v)
                if funcTy.results:
                    call = func.CallOp(fn, vs).result
                    cc.ReturnOp(call.results)
                else:
                    func.CallOp(fn, vs)
                    cc.ReturnOp([])
                return lamb

    def c_if(self, measurement, function):
        """
        Apply the `function` to the :class:`Kernel` if the provided single-qubit
        `measurement` returns the 1-state.

        Args:
        measurement (:class:`QuakeValue`): The handle to the single qubit 
            measurement instruction.
        function (Callable): The function to conditionally apply to the 
            :class:`Kernel`.

        Raises:
        RuntimeError: No longer supported.
        """
        emitFatalError(
            "`c_if` is no longer supported. Use kernel mode with `run` API.")

    def for_loop(self, start, stop, function):
        """
        Add a for loop that starts from the given `start` index, ends at the
        given `stop` index (non inclusive), applying the provided `function`
        within `self` at each iteration. The step value is provided to mutate
        the iteration variable after every iteration.

        Args:
        start (int or :class:`QuakeValue`): The beginning iterator value for
            the for loop.
        stop (int or :class:`QuakeValue`): The final iterator value
            (non-inclusive) for the for loop.
        function (Callable): The callable function to apply within the `kernel`
            at each iteration.

        ```python
            # Example:
            # Create a kernel function that takes an `int` argument.
            kernel, size = cudaq.make_kernel(int)
            # Parameterize the allocated number of qubits by the int.
            qubits = kernel.qalloc(size)
            kernel.h(qubits[0])

            def foo(index: int):
                # A function that will be applied to `kernel` in a for loop.
                kernel.cx(qubits[index], qubits[index+1])

            # Create a for loop in `kernel`, parameterized by the `size`
            # argument for its `stop` iterator.
            kernel.for_loop(start=0, stop=size-1, function=foo)

            # Execute the kernel, passing along a concrete value (5) for 
            # the `size` argument.
            counts = cudaq.sample(kernel, 5)
            print(counts)
        ```
        """
        with self.insertPoint, self.loc:
            iTy = mlirTypeFromPyType(int, self.ctx)
            startVal = None
            endVal = None
            stepVal = None

            if isinstance(start, int):
                startVal = arith.ConstantOp(iTy, IntegerAttr.get(iTy,
                                                                 start)).result
            elif isinstance(start, QuakeValue):
                startVal = start.mlirValue
            else:
                emitFatalError(
                    f"invalid start value passed to for_loop: {start}")

            if isinstance(stop, int):
                endVal = arith.ConstantOp(iTy, IntegerAttr.get(iTy,
                                                               stop)).result
            elif isinstance(stop, QuakeValue):
                endVal = stop.mlirValue
            else:
                emitFatalError(f"invalid stop value passed to for_loop: {stop}")

            stepVal = arith.ConstantOp(iTy, IntegerAttr.get(iTy, 1)).result
            inputs = [startVal]
            resultTys = [iTy]
            loop = cc.LoopOp(resultTys, inputs, BoolAttr.get(False))

            whileBlock = Block.create_at_start(loop.whileRegion, [iTy])
            with InsertionPoint(whileBlock):
                condPred = IntegerAttr.get(iTy, 2)
                # if not `isDecrementing` else `IntegerAttr.get(iTy, 4)`
                cc.ConditionOp(
                    arith.CmpIOp(condPred, whileBlock.arguments[0],
                                 endVal).result, whileBlock.arguments)

            bodyBlock = Block.create_at_start(loop.bodyRegion, [iTy])
            with InsertionPoint(bodyBlock):
                tmpIp = self.insertPoint
                self.insertPoint = InsertionPoint(bodyBlock)
                function(self.__createQuakeValue(bodyBlock.arguments[0]))
                self.insertPoint = tmpIp
                cc.ContinueOp(bodyBlock.arguments)

            stepBlock = Block.create_at_start(loop.stepRegion, [iTy])
            with InsertionPoint(stepBlock):
                incr = arith.AddIOp(stepBlock.arguments[0], stepVal).result
                cc.ContinueOp([incr])
            loop.attributes.__setitem__('invariant', UnitAttr.get())

    def create_noise_channel_class(self, kraus_channel):
        class_name = "cudaq_gen_kraus_channel_" + str(uuid.uuid4())

        def initSubClass(self, *args):
            cudaq_runtime.KrausChannel.__init__(self, kraus_channel.get_ops())

        new_class = type(class_name, (cudaq_runtime.KrausChannel,), {
            "__init__": initSubClass,
            "num_parameters": 0
        })
        return new_class

    def process_channel_param(self, param):
        # Noise channel parameters
        if isinstance(param, float):
            return self.getConstantFloat(param)
        # Check that it's a MLIR value of float type
        elif isinstance(
                param,
                QuakeValue) and (F64Type.isinstance(param.mlirValue.type) or
                                 F32Type.isinstance(param.mlirValue.type)):
            return param.mlirValue
        else:
            emitFatalError("Noise channel parameter must be float")

    @staticmethod
    def _get_num_parameters(noise_channel):
        """Return the `num_parameters` for a noise channel class,
        supporting both the attribute (custom channels) and the
        method (nanobind-bound built-in channels)."""
        if hasattr(noise_channel, 'num_parameters'):
            return noise_channel.num_parameters
        if hasattr(noise_channel, 'get_num_parameters'):
            return noise_channel.get_num_parameters()
        return None

    @staticmethod
    def _validate_noise_channel_probability_params(noise_channel, param_values):
        """
        Raise `RuntimeError` if any `param` is a constant float outside [0, 1].
        """
        if not (hasattr(noise_channel, 'num_parameters') or
                hasattr(noise_channel, 'get_num_parameters')):
            return
        for p in param_values:
            if isinstance(p, (int, float)):
                val = float(p)
                if val < 0.0 or val > 1.0:
                    raise RuntimeError(
                        "probability must be in the range [0, 1]. " + "Got: " +
                        str(val))

    def apply_noise(self, noise_channel, *args):
        """
        Apply a noise channel to the provided qubit or qubits.
        """
        if isinstance(noise_channel, cudaq_runtime.KrausChannel):
            # If we have an instance of a KrausChannel, create a subclass
            noise_channel = self.create_noise_channel_class(noise_channel)
            self.appliedNoiseChannels.append(noise_channel)

        if not issubclass(noise_channel, cudaq_runtime.KrausChannel):
            if not (hasattr(noise_channel, 'num_parameters') or
                    hasattr(noise_channel, 'get_num_parameters')):
                emitFatalError(
                    'apply_noise kraus channels must have `num_parameters` '
                    'constant class attribute specified.')

            n_params = self._get_num_parameters(noise_channel)
            # We needs to have noise channel parameters + qubit arguments
            if isinstance(args[0], list):
                if len(args[0]) != n_params:
                    emitFatalError(f"Invalid number of arguments passed to "
                                   f"apply_noise for channel `{noise_channel}`")
            elif len(args) <= n_params:
                emitFatalError(f"Invalid number of arguments passed to "
                               f"apply_noise for channel `{noise_channel}`")

        with self.insertPoint, self.loc:
            noise_channel_params = []
            target_qubits = []

            if isinstance(args[0], list):
                # If the first argument is a list, assuming that it is the list
                # of noise channel parameters.
                param_values = args[0]
                self._validate_noise_channel_probability_params(
                    noise_channel, param_values)
                noise_channel_params = [
                    self.process_channel_param(p) for p in param_values
                ]
                # Qubit arguments
                for p in args[1:]:
                    if not (isinstance(p, QuakeValue) and
                            quake.RefType.isinstance(p.mlirValue.type)):
                        emitFatalError("Invalid qubit operand type")
                    target_qubits.append(p.mlirValue)
            else:
                n_params = self._get_num_parameters(noise_channel)
                param_values = args[:n_params]
                self._validate_noise_channel_probability_params(
                    noise_channel, param_values)
                for i, p in enumerate(args):
                    if i < n_params:
                        noise_channel_params.append(
                            self.process_channel_param(p))
                    else:
                        # Qubit arguments
                        if not (isinstance(p, QuakeValue) and
                                quake.RefType.isinstance(p.mlirValue.type)):
                            emitFatalError("Invalid qubit operand type")
                        target_qubits.append(p.mlirValue)

            params = self.__createSequenceWithKnownValues(noise_channel_params)
            asVeq = quake.ConcatOp(quake.VeqType.get(), target_qubits).result
            channel_key = hash(noise_channel)
            quake.ApplyNoiseOp([params], [asVeq],
                               key=self.getConstantInt(channel_key))

    def clearCache(self):
        if hasattr(self, 'qkeModule'):
            del self.qkeModule
        if hasattr(self, '_compiled_module_cache'):
            del self._compiled_module_cache

    def compiledModuleCache(self):
        """Return this builder kernel's shared compiled-module cache, creating
        an empty one on first access."""
        if not hasattr(self, '_compiled_module_cache'):
            self._compiled_module_cache = cudaq_runtime.CompiledModuleCache()
        return self._compiled_module_cache

    def disable_quantum_optimization(self):
        """
        Mark this kernel so that quantum optimization passes (e.g. value
        semantics lowering) are skipped during code generation.
        """
        set_optimization_level_attr(self.module, self.name, level=0)

    def atomic_quantum_region(self):
        """
        Mark each invocation of this kernel as an atomic quantum region.

        Call this method before composing the kernel into another builder.
        Quantum operations can be optimized within an invocation, but not
        across its boundary.
        """
        self.clearCache()
        self.funcOp.attributes.__setitem__('atomic_quantum_region',
                                           UnitAttr.get(context=self.ctx))

    @trace.traced
    def compile(self):
        """
        A `PyKernel` can be dynamically extended up until it is reified to be
        used in a launch scenario. We reify the kernel as-is here.
        """
        if not hasattr(self, 'qkeModule'):
            self.qkeModule = cudaq_runtime.cloneModule(self.module)
            ctx = getMLIRContext()
            pm = PassManager.parse("builtin.module(aot-prep-pipeline)",
                                   context=ctx)
            try:
                with trace.span("cudaq.pipeline.aot"):
                    cudaq_runtime.runPassManager(pm, self.qkeModule)
            except Exception as e:
                raise RuntimeError("could not compile code for '" +
                                   self.uniqName + "'.\n" + str(e)) from e
            self.qkeModule.operation.attributes.__setitem__(
                cudaq__unique_attr_name,
                StringAttr.get(self.uniqName, context=ctx))

    def __call__(self, *args, optimization_level=None):
        """
        Just-In-Time (JIT) compile `self` (:class:`Kernel`), and call the kernel
        function at the provided concrete arguments.

        Args:
            *arguments (Optional[Any]): The concrete values to evaluate the 
                kernel function at. Leave empty if the `target` kernel doesn't 
                accept any arguments.

        ```python
            # Example:
            # Create a kernel that accepts an int and float as its 
            # arguments.
            kernel, qubit_count, angle = cudaq.make_kernel(int, float)
            # Parameterize the number of qubits by `qubit_count`.
            qubits = kernel.qalloc(qubit_count)
            # Apply an `rx` rotation on the first qubit by `angle`.
            kernel.rx(angle, qubits[0])
            # Call the `Kernel` on the given number of qubits (5) and at 
            a concrete angle (pi).
            kernel(5, 3.14))
        ```
        """
        if len(self.appliedNoiseChannels) > 0:
            noise_model = cudaq_runtime.get_noise()
            if noise_model is not None:
                # Note: the runtime would already warn about `apply_noise`
                # called but no noise model provided.  Here, we just ignore the
                # registration of inline noise applications.
                for noise_channel in self.appliedNoiseChannels:
                    noise_model.register_channel(noise_channel)

        if len(args) != len(self.mlirArgTypes):
            emitFatalError(f"Invalid number of arguments passed to kernel "
                           f"`{self.funcName}` ({len(args)} provided, "
                           f"{len(self.mlirArgTypes)} required")
        # validate the argument types
        processedArgs = []
        for i, arg in enumerate(args):
            # Handle `list[str]` separately - we allow this only for
            # `list[cudaq.pauli_word]` inputs
            if issubclass(type(arg), list) and len(arg) and all(
                    isinstance(a, str) for a in arg):
                [emitErrorIfInvalidPauli(a) for a in arg]
                processedArgs.append([cudaq_runtime.pauli_word(a) for a in arg])
                continue

            # Handle `str` input separately - we allow this for
            # `cudaq.pauli_word` inputs
            if isinstance(arg, str):
                emitErrorIfInvalidPauli(arg)
                processedArgs.append(cudaq_runtime.pauli_word(arg))
                continue

            # NumPy booleans (e.g. the result of `x > 0`) are not Python `bool`s.
            if isinstance(arg, np.bool_):
                arg = bool(arg)

            argType = type(arg)
            listType = None
            if argType == list:
                if len(arg) == 0:
                    processedArgs.append(arg)
                    continue
                listType = list[type(arg[0])]
            mlirType = mlirTypeFromPyType(argType, self.ctx)

            if cc.SequenceType.isinstance(mlirType):
                # Support passing `list[int]` to a `list[float]` argument
                if cc.SequenceType.isinstance(self.mlirArgTypes[i]):
                    maybeCasted = supportCommonCast(mlirType,
                                                    self.mlirArgTypes[i], arg,
                                                    IntegerType, F64Type, float)
                    if maybeCasted != None:
                        processedArgs.append(maybeCasted)
                        continue

                    # Support passing `list[float]` to a `list[complex]`
                    # argument
                    maybeCasted = supportCommonCast(mlirType,
                                                    self.mlirArgTypes[i], arg,
                                                    F64Type, ComplexType,
                                                    complex)
                    if maybeCasted != None:
                        processedArgs.append(maybeCasted)
                        continue

            if (mlirType != self.mlirArgTypes[i] and
                    listType != mlirTypeToPyType(self.mlirArgTypes[i])):
                emitFatalError(
                    f"Invalid runtime argument type ({type(arg)} provided,"
                    f" {mlirTypeToPyType(self.mlirArgTypes[i])} required)")

            # Convert `numpy` arrays to lists
            if cc.SequenceType.isinstance(mlirType):
                # Validate that the length of this argument is greater than or
                # equal to the number of unique quake value extractions
                if len(arg) < len(self.arguments[i].knownUniqueExtractions):
                    emitFatalError(
                        f"Invalid runtime list argument - {len(arg)} elements "
                        f"in list but kernel code has at least "
                        f"{len(self.arguments[i].knownUniqueExtractions)} "
                        f"known unique extractions.")
                if hasattr(arg, "tolist"):
                    processedArgs.append(arg.tolist())
                else:
                    processedArgs.append(arg)
            else:
                processedArgs.append(arg)

        self.compile()
        specialized = cudaq_runtime.cloneModule(self.qkeModule)
        # An optimization level declared on the kernel (e.g. `disable_quantum_optimization`)
        # overrides launch options.
        if (optimization_level is not None and
                get_optimization_level_attr(self.qkeModule, self.name) is None):
            set_optimization_level_attr(specialized, self.name,
                                        optimization_level)
        cudaq_runtime.marshal_and_launch_module(
            self.name,
            specialized,
            *processedArgs,
            cache=self.compiledModuleCache())

    def __getattr__(self, attr_name):
        # Search attributes in instance, class, base classes
        try:
            return object.__getattribute__(self, attr_name)
        except AttributeError:
            raise AttributeError(f"'{attr_name}' is not supported on PyKernel")


setattr(PyKernel, 'h', partialmethod(__singleTargetOperation, 'h'))
setattr(PyKernel, 'x', partialmethod(__singleTargetOperation, 'x'))
setattr(PyKernel, 'y', partialmethod(__singleTargetOperation, 'y'))
setattr(PyKernel, 'z', partialmethod(__singleTargetOperation, 'z'))
setattr(PyKernel, 's', partialmethod(__singleTargetOperation, 's'))
setattr(PyKernel, 't', partialmethod(__singleTargetOperation, 't'))
setattr(PyKernel, 'sdg', partialmethod(__singleTargetOperation, 's',
                                       isAdj=True))
setattr(PyKernel, 'tdg', partialmethod(__singleTargetOperation, 't',
                                       isAdj=True))

setattr(PyKernel, 'ch', partialmethod(__singleTargetControlOperation, 'h'))
setattr(PyKernel, 'cx', partialmethod(__singleTargetControlOperation, 'x'))
setattr(PyKernel, 'cy', partialmethod(__singleTargetControlOperation, 'y'))
setattr(PyKernel, 'cz', partialmethod(__singleTargetControlOperation, 'z'))
setattr(PyKernel, 'cs', partialmethod(__singleTargetControlOperation, 's'))
setattr(PyKernel, 'ct', partialmethod(__singleTargetControlOperation, 't'))

setattr(PyKernel, 'rx',
        partialmethod(__singleTargetSingleParameterOperation, 'rx'))
setattr(PyKernel, 'ry',
        partialmethod(__singleTargetSingleParameterOperation, 'ry'))
setattr(PyKernel, 'rz',
        partialmethod(__singleTargetSingleParameterOperation, 'rz'))
setattr(PyKernel, 'r1',
        partialmethod(__singleTargetSingleParameterOperation, 'r1'))

setattr(PyKernel, 'crx',
        partialmethod(__singleTargetSingleParameterControlOperation, 'rx'))
setattr(PyKernel, 'cry',
        partialmethod(__singleTargetSingleParameterControlOperation, 'ry'))
setattr(PyKernel, 'crz',
        partialmethod(__singleTargetSingleParameterControlOperation, 'rz'))
setattr(PyKernel, 'cr1',
        partialmethod(__singleTargetSingleParameterControlOperation, 'r1'))


def make_kernel(*args, output=None):
    """
    Create a :class:`Kernel`: An empty kernel function to be used for quantum 
    program construction. This kernel is non-parameterized if it accepts no 
    arguments, else takes the provided types as arguments. 

    Returns a kernel if it is non-parameterized, else a tuple containing the 
    kernel and a :class:`QuakeValue` for each kernel argument.

.. code-block:: python

    # Example:
    # Non-parameterized kernel.
    kernel = cudaq.make_kernel()

    # Example:
    # Parameterized kernel that accepts an `int` and `float` as arguments.
    kernel, int_value, float_value = cudaq.make_kernel(int, float)

    # Example:
    # A kernel that declares its output as bits, and logs them.
    kernel = cudaq.make_kernel(output=list[bool])
    q = kernel.qalloc(2)
    kernel.log_output(kernel.mz(q))

    Args:
        output: The type of the output the kernel logs with
            :code:`log_output`, such as :code:`bool` or :code:`list[bool]`.
            Defaults to ``None``, for a kernel that logs nothing.
    """

    kernel = PyKernel([*args], output=output)
    if len([*args]) == 0:
        return kernel

    return kernel, *kernel.arguments


def isa_dynamic_kernel(object):
    """
    Return True if and only if object is an instance of PyKernel.
    """
    return isinstance(object, PyKernel)
