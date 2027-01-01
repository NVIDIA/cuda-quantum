# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Lower decoding plans to CUDA-Q QEC decoder configurations.

This module writes configuration text and does not import ``cudaq_qec``.
"""

from __future__ import annotations

import json
from typing import Mapping

from .plan import DecodingPlan


def _sparse(rows) -> str:
    """CUDA-Q QEC's sparse matrix: each row's columns, then -1."""
    return json.dumps([value for row in rows for value in (*row, -1)])


def to_qec_config(plan: DecodingPlan,
                  *,
                  decoder: str,
                  decoder_args: Mapping[str, object] | None = None) -> str:
    """Format a single-task plan as a ``decoding_server`` configuration.

    The task becomes one ``single_window`` task-graph node wrapping the
    ``decoder`` plugin, which must accept the task's fault columns: a matching
    decoder needs every fault to flip at most two detectors. ``decoder_args``
    are that plugin's own arguments, as JSON scalars or lists; the plan
    supplies ``error_rate_vec``. The server consumes the first
    ``plan.tasks[0].measurement_count`` measurements of each shot and returns
    one correction bit per plan observable.
    """
    if len(plan.tasks) != 1:
        raise ValueError("only single-task plans can be lowered")
    task, = plan.tasks
    arguments = {"error_rate_vec": list(task.priors), **(decoder_args or {})}
    lines = [
        "decoders:",
        "  - id: 0",
        f"    block_size: {len(task.priors)}",
        f"    syndrome_size: {len(task.checks)}",
        f"    H_sparse: {_sparse(task.checks)}",
        f"    O_sparse: {_sparse(task.observables)}",
        f"    D_sparse: {_sparse(task.detectors)}",
        "    task_graph:",
        "      type: single_window",
        f"      inner_type: {json.dumps(decoder)}",
        "    decoder_custom_args:",
        *(f"      {key}: {json.dumps(value)}"
          for key, value in arguments.items()),
    ]
    return "\n".join(lines) + "\n"


__all__ = ["to_qec_config"]
