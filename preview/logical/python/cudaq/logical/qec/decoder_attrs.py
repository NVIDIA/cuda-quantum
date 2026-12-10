# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Portable runtime bindings attached to decoder operations."""

import cudaq.mlir.ir as mlir_ir
from cudaq.logical.qec.decoder_spec import DecoderSpec


def decoder_attributes(decoder, context):
    """Encode the decoder reference shared by Fabric and Phys decoder operations.

    An absent session ID lets the compiler assign one at the physical entry
    graph. An absent observable count denotes a single correction bit.
    """
    if not isinstance(decoder, DecoderSpec):
        raise TypeError("decoder= must be a DecoderSpec")
    attributes = {
        "decoder": mlir_ir.FlatSymbolRefAttr.get(decoder.name, context=context),
    }
    if decoder.session_id is not None:
        attributes["decoder_session"] = mlir_ir.IntegerAttr.get(
            mlir_ir.IntegerType.get_signless(64, context=context),
            decoder.session_id)
    if decoder.num_observables != 1:
        attributes["decoder_num_observables"] = mlir_ir.IntegerAttr.get(
            mlir_ir.IntegerType.get_signless(64, context=context),
            decoder.num_observables)
    return attributes


__all__ = ["decoder_attributes"]
