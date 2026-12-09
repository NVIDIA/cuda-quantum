# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Author the streaming decoder operations shared by QEC and physical graphs."""

import cudaq.mlir.ir as ir

from cudaq.logical.types.values import LogicalBool, MeasurementBits, PhysicalRecord, SyndromeValue


class DecoderBuilder:
    """Emit decoder operations from a Fabric or Phys builder.

    Fabric can pass a whole measurement bundle as one SSA operand. After
    physical projection, the decoder receives the individual records in the
    same order. That order determines how the decoder model interprets them.
    """

    _decoder_dialect = "fabric"

    def _decoder_operands(self, bits, *, terminal):
        sequence = isinstance(bits, (list, tuple))
        values = tuple(bits) if sequence else (bits,)
        if self._decoder_dialect == "phys":
            types = (PhysicalRecord, LogicalBool)
        elif terminal:
            if sequence:
                raise TypeError(
                    "fabric.decode_bit expects a measurement bundle or scalar")
            types = (LogicalBool, MeasurementBits)
        else:
            types = (LogicalBool, MeasurementBits, SyndromeValue)
        if not values or any(not isinstance(bit, types) or bit.owner is not self
                             for bit in values):
            raise TypeError(
                "decoder inputs must be nonempty measurement values from this trace"
            )
        return [bit.mlir_value for bit in values]

    def _decoder_attrs(self, name, decoder):
        from cudaq.logical.qec.decoder_attrs import decoder_attributes
        attrs = decoder_attributes(decoder, self.context)
        if self._decoder_dialect == "phys":
            attrs.update(self._event_attrs(name))
        return attrs

    def submit_syndrome(self, bits, *, decoder, round=None):
        operands = self._decoder_operands(bits, terminal=False)
        attrs = self._decoder_attrs("submit_syndrome", decoder)
        if round is None:
            round = self._decoder_rounds.get(decoder.name, 0)
        if type(round) is not int or not 0 <= round < 2**63:
            raise ValueError(
                "round must be a nonnegative signed 64-bit integer")
        if self._decoder_dialect == "fabric":
            # Fabric has separate operand groups for a single value and a list.
            # Exactly one group is populated, even for a single scalar bit.
            segments = [1, 0] if len(operands) == 1 else [0, len(operands)]
            attrs["operandSegmentSizes"] = ir.DenseI32ArrayAttr.get(
                segments, self.context)
        attrs["round"] = ir.IntegerAttr.get(
            ir.IntegerType.get_signless(64, self.context), round)
        self._emit(f"{self._decoder_dialect}.submit_syndrome",
                   operands=operands,
                   attributes=attrs)
        # An explicit round advances the next automatic tag for this stream
        # within this trace. An earlier explicit tag must not rewind it.
        self._decoder_rounds[decoder.name] = max(
            self._decoder_rounds.get(decoder.name, 0), round + 1)

    def decode_bit(self, bits, *, decoder, parity_indices=None, invert=False):
        operands = self._decoder_operands(bits, terminal=True)
        attrs = self._decoder_attrs("decode_bit", decoder)
        # All terminal records go to the decoder. parity_indices selects the
        # raw observable whose parity is XORed with the predicted correction.
        if parity_indices is not None:
            indices = tuple(parity_indices)
            if any(type(i) is not int or not 0 <= i < 2**63 for i in indices):
                raise ValueError(
                    "parity_indices must contain nonnegative integer indices")
            if len(set(indices)) != len(indices):
                raise ValueError("parity_indices must be distinct")
            attrs["parity_indices"] = ir.DenseI64ArrayAttr.get(
                indices, self.context)
        if type(invert) is not bool:
            raise TypeError("invert must be a Boolean")
        if invert:
            attrs["invert"] = ir.BoolAttr.get(True, self.context)
        op = self._emit(f"{self._decoder_dialect}.decode_bit",
                        operands=operands,
                        results=[ir.IntegerType.get_signless(1, self.context)],
                        attributes=attrs)
        return LogicalBool(op.result, owner=self)
