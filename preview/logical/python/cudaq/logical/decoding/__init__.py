# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Decoding plans and decoder task graphs for gadget programs."""

from pathlib import Path

from .plan import PROGRAM_SCHEMA, DecodingPlan, Occurrence, Task
from .policies import monolithic
from .qec import to_qec_config


def emit_task_graph(contracts,
                    directory,
                    *,
                    decoder,
                    decoder_args=None,
                    noise=None,
                    depolarizations=None,
                    fault_factory=None) -> DecodingPlan:
    """Compile a closed single-block chain to a decoding-server bundle.

    Writes ``decoders.yaml``, the configuration ``decoding_server --config``
    reads, next to ``program.json`` and the packed gadget EDEMs it names. The
    program files describe the measurement stream and suffice to regenerate
    the configuration. ``contracts`` and the noise arguments are those of
    ``analysis.derive_edem_chain``; the decoder arguments are those of
    ``to_qec_config``. Returns the plan that was written.
    """
    plan = monolithic(contracts,
                      noise=noise,
                      depolarizations=depolarizations,
                      fault_factory=fault_factory)
    config = to_qec_config(plan, decoder=decoder, decoder_args=decoder_args)
    plan.write_program(directory)
    (Path(directory) / "decoders.yaml").write_text(config)
    return plan


__all__ = [
    "PROGRAM_SCHEMA",
    "DecodingPlan",
    "Occurrence",
    "Task",
    "emit_task_graph",
    "monolithic",
    "to_qec_config",
]
