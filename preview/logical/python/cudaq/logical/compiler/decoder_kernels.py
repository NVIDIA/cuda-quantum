# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Resolve the decoder kernel declarations against CUDA-Q QEC on the active target."""

from cudaq.mlir import ir

# PhysToQuake emits calls to these Quake symbols. Their suffixes match the
# Python binding names that CUDA-Q QEC registers in py_decoding.cpp after
# loader.py loads the active target's C++ `__qpu__` kernels. At compile time,
# link_decoder_kernels binds each symbol to its registered implementation.
# During a Quantinuum shot, for example, the get_corrections wrapper calls
# `cudaq::device_call(get_corrections_ui64, ...)` and returns the correction bits.
RESET = "cudaq_qec.reset_decoder"
SUBMIT = "cudaq_qec.enqueue_syndromes"
CORRECTIONS = "cudaq_qec.get_corrections"
KERNELS = (RESET, SUBMIT, CORRECTIONS)


def link_decoder_kernels(module):
    """Link target-specific decoder kernel definitions into the Quake module."""
    declarations = {
        op.name.value: op
        for op in module.body.operations
        if op.operation.name == "func.func" and op.name.value in KERNELS
    }
    if not declarations:
        return module

    try:
        import cudaq_qec
    except ModuleNotFoundError as error:
        if error.name != "cudaq_qec":
            raise
        raise ModuleNotFoundError(
            "This program uses decoder device calls. To link them, install "
            "a CUDA-Q QEC package compatible with your CUDA-Q installation "
            "in the active Python environment (missing module 'cudaq_qec').",
            name=error.name) from error
    from cudaq import cudaq_runtime

    with module.context:
        for name, declaration in declarations.items():
            # The registry indexes kernels by their Python binding names and
            # returns the compiled C++ symbol together with its MLIR module.
            key = cudaq_qec.qec.__name__ + "." + name.split(".")[-1]
            registered = cudaq_runtime.checkRegisteredCppDeviceKernel(
                module, key)
            if registered is None:
                raise RuntimeError(
                    f"CUDA-Q QEC has no registered device kernel for {key}")
            symbol, code = registered
            try:
                library = ir.Module.parse(code, context=module.context)
            except ir.MLIRError as error:
                raise RuntimeError(
                    f"Cannot parse the registered CUDA-Q QEC kernel {key}. "
                    "Check that its target library was built with a compatible CUDA-Q compiler."
                ) from error
            definition = ir.SymbolTable(library.operation)[symbol]
            if definition.type != declaration.type:
                raise TypeError(
                    f"{name} requires {declaration.type}, got {definition.type}"
                )
            # Keep the name used by the existing Quake calls. Rename references
            # inside the imported module as well as the definition itself.
            ir.SymbolTable.replace_all_symbol_uses(symbol, name,
                                                   library.operation)
            ir.SymbolTable.set_symbol_name(definition, name)
            # The imported function is a private callee of the physical kernel.
            # `updateModule` replaces the declaration and merges its dependencies.
            if "cudaq-entrypoint" in definition.attributes:
                del definition.attributes["cudaq-entrypoint"]
            definition.attributes["sym_visibility"] = ir.StringAttr.get(
                "private")
            cudaq_runtime.updateModule(name, module, library)
        module.operation.verify()
    return module
