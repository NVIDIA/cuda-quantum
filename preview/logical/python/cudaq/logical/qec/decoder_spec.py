# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Target-independent bindings for a whole-shot decoder."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DecoderSpec:
    """Identify a decoder and specify how many logical observables it corrects.

    Reuse a name to share decoder state across gadgets. Execution preparation
    assigns distinct runtime IDs to distinct names in the selected graph.
    Supply session_id only when deployment requires a fixed ID.

    num_observables is the number of correction bits returned together by
    the model. For a joint readout, gadgets issue one decode_bit per
    observable in the model's order.

    Syndrome measurements are submitted in gadget order. The selected target
    supplies the CUDA-Q QEC device kernels. The application configures the decoder.
    """

    name: str
    session_id: int | None = None
    num_observables: int = 1

    def __post_init__(self):
        if (isinstance(self.num_observables, bool) or
                not isinstance(self.num_observables, int) or
                not 1 <= self.num_observables < 2**63):
            raise ValueError(
                "DecoderSpec.num_observables must be a positive int64")
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("decoder name must be a nonempty string")
        if self.session_id is not None and (
                isinstance(self.session_id, bool) or
                not isinstance(self.session_id, int) or
                not 0 <= self.session_id < 2**63):
            raise ValueError("decoder session_id must be a nonnegative int64")


__all__ = ["DecoderSpec"]
