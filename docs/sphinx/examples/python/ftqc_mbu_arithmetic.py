# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Fault-tolerant arithmetic and QROM with measurement-based uncomputation.

Implements generalized CUDA-Q kernels for:
  1. Modular Cuccaro ripple-carry addition (2(n - 1) CCX, 1 clean ancilla).
  2. Gidney measurement-based uncomputation (MBU) addition (n - 1 CCX,
     n - 1 clean ancillas reset to |0>).
  3. Data-driven Split-Address GF(2) Mobius ANF QROM (<= 2^k - k - 1 CCX
     across arbitrary K parallel output tables), compared against a standard
     unitary unary-iteration QROM baseline.
"""

from __future__ import annotations

import time
from typing import Sequence

import cudaq
import numpy as np


# [Begin CuccaroAdder]
@cudaq.kernel
def cuccaro_adder(a: cudaq.qview, b: cudaq.qview, carry_anc: cudaq.qubit):
    """In-place modular ripple-carry addition: |a>|b>|0> -> |a>|(a + b) mod 2^n>|0>.

    Uses 2(n - 1) CCX gates and 1 clean ancilla for arbitrary n >= 2.
    """
    n = len(a)
    cx(a[0], b[0])
    cx(a[0], carry_anc)
    x.ctrl([b[0], carry_anc], a[0])

    for i in range(1, n - 1):
        cx(a[i], b[i])
        cx(a[i], a[i - 1])
        x.ctrl([b[i], a[i - 1]], a[i])

    cx(a[n - 2], b[n - 1])
    cx(a[n - 1], b[n - 1])

    for i in range(n - 2, 0, -1):
        x.ctrl([b[i], a[i - 1]], a[i])
        cx(a[i], a[i - 1])
        cx(a[i - 1], b[i])

    x.ctrl([b[0], carry_anc], a[0])
    cx(a[0], carry_anc)
    cx(carry_anc, b[0])


# [End CuccaroAdder]


# [Begin GidneyMBUAdder]
@cudaq.kernel
def gidney_mbu_adder(a: cudaq.qview, b: cudaq.qview, anc: cudaq.qview):
    """In-place modular MBU addition: |a>|b>|0> -> |a>|(a + b) mod 2^n>|0>.

    Halves the Toffoli count to n - 1 CCX gates for arbitrary n >= 2 by
    uncomputing temporary logical-AND ancillas with X-basis measurement and
    conditional CZ phase correction, then resetting every ancilla to |0>.
    """
    n = len(a)
    x.ctrl([a[0], b[0]], anc[0])

    for i in range(1, n - 1):
        cx(anc[i - 1], a[i])
        cx(anc[i - 1], b[i])
        x.ctrl([a[i], b[i]], anc[i])
        cx(anc[i - 1], anc[i])

    cx(anc[n - 2], b[n - 1])
    cx(a[n - 1], b[n - 1])

    for i in range(n - 2, 0, -1):
        cx(anc[i - 1], anc[i])
        h(anc[i])
        m = mz(anc[i])
        if m:
            z.ctrl(a[i], b[i])
        reset(anc[i])
        cx(anc[i - 1], a[i])
        cx(a[i], b[i])

    h(anc[0])
    m0 = mz(anc[0])
    if m0:
        z.ctrl(a[0], b[0])
    reset(anc[0])
    cx(a[0], b[0])


# [End GidneyMBUAdder]


# [Begin CompileSplitANFQROM]
def _build_half_basis(num_bits: int) -> tuple[list[int], list[int], list[int]]:
    """Order linear and degree >= 2 monomial masks for an m-bit address half."""
    basis_masks = [1 << bit for bit in range(num_bits)]
    nl_masks = [
        mask for mask in range(1, 1 << num_bits) if mask.bit_count() >= 2
    ]
    nl_masks.sort(key=lambda mask: (mask.bit_count(), mask))
    basis_masks.extend(nl_masks)

    index_of = {mask: idx for idx, mask in enumerate(basis_masks)}
    p0: list[int] = []
    p1: list[int] = []
    for mask in nl_masks:
        lsb = mask & -mask
        rest = mask ^ lsb
        p0.append(index_of[rest])
        p1.append(index_of[lsb])
    return basis_masks, p0, p1


def compile_split_anf_qrom(
    tables: Sequence[Sequence[int]] | Sequence[int],
    num_addr_bits: int | None = None,
    bit_widths: int | Sequence[int] | None = None,
) -> dict[str, object]:
    """Compile parallel lookup tables into flat GF(2) Mobius ANF descriptors.

    Supports M <= 2^k rows and K >= 1 uniform or heterogeneous data columns,
    returning flat integer-list descriptors suitable for @cudaq.kernel arguments.
    """
    if len(tables) == 0:
        raise ValueError("tables must be non-empty")

    if isinstance(tables[0], (int, np.integer)):
        columns = [[int(val) for val in tables]]
    else:
        columns = [[int(val) for val in col] for col in tables]

    num_rows = len(columns[0])
    if num_rows == 0 or any(len(col) != num_rows for col in columns):
        raise ValueError(
            "all tables must be non-empty with matching row counts")

    if num_addr_bits is None:
        num_addr_bits = max(2, (num_rows - 1).bit_length())
    if num_addr_bits < 2:
        raise ValueError("num_addr_bits must be >= 2")
    if num_rows > (1 << num_addr_bits):
        raise ValueError(
            f"num_rows={num_rows} exceeds 2^{num_addr_bits} capacity")

    if bit_widths is None:
        widths = [max(1, max(col).bit_length()) for col in columns]
    elif isinstance(bit_widths, (int, np.integer)):
        widths = [int(bit_widths)] * len(columns)
    else:
        widths = [int(w) for w in bit_widths]
        if len(widths) != len(columns):
            raise ValueError("bit_widths length must match number of tables")

    if any(w < 1 for w in widths):
        raise ValueError("every column bit width must be >= 1")
    total_out_bits = sum(widths)
    if total_out_bits > 63:
        raise ValueError(
            "total packed output bits must be <= 63 for int64 kernel masks")

    col_offsets: list[int] = []
    offset = 0
    for width in widths:
        col_offsets.append(offset)
        offset += width

    domain_size = 1 << num_addr_bits
    packed = [0] * domain_size
    for row in range(num_rows):
        word = 0
        for col_idx, col in enumerate(columns):
            val = col[row]
            if val < 0 or val >= (1 << widths[col_idx]):
                raise ValueError(f"entry {val} at column {col_idx}, row {row} "
                                 f"does not fit in {widths[col_idx]} bits")
            word |= val << col_offsets[col_idx]
        packed[row] = word

    # Exact multilinear GF(2) Mobius transform across all packed output bits.
    anf = list(packed)
    for bit in range(num_addr_bits):
        step = 1 << bit
        for mask in range(domain_size):
            if mask & step:
                anf[mask] ^= anf[mask ^ step]

    k_lo = num_addr_bits // 2
    k_hi = num_addr_bits - k_lo
    lo_basis_masks, lo_p0, lo_p1 = _build_half_basis(k_lo)
    hi_basis_masks, hi_p0, hi_p1 = _build_half_basis(k_hi)

    const_mask = anf[0]
    lo_masks = [anf[s_lo] for s_lo in lo_basis_masks]
    hi_masks = [anf[s_hi << k_lo] for s_hi in hi_basis_masks]
    cross_masks = [
        anf[s_lo | (s_hi << k_lo)]
        for s_lo in lo_basis_masks
        for s_hi in hi_basis_masks
    ]

    num_lo_nl = len(lo_p0)
    num_hi_nl = len(hi_p0)
    num_active_cross = sum(1 for m in cross_masks if m != 0)
    return {
        "lo_p0": lo_p0,
        "lo_p1": lo_p1,
        "hi_p0": hi_p0,
        "hi_p1": hi_p1,
        "lo_masks": lo_masks,
        "hi_masks": hi_masks,
        "cross_masks": cross_masks,
        "const_mask": const_mask,
        "k_lo": k_lo,
        "k_hi": k_hi,
        "num_addr_bits": num_addr_bits,
        "num_rows": num_rows,
        "bit_widths": widths,
        "col_offsets": col_offsets,
        "num_out_bits": total_out_bits,
        "num_lo_nl": num_lo_nl,
        "num_hi_nl": num_hi_nl,
        "num_ancillas": num_lo_nl + num_hi_nl + 1,
        "num_active_cross_terms": num_active_cross,
        "expected_ccx": num_lo_nl + num_hi_nl + num_active_cross,
        "packed_table": packed,
    }


# [End CompileSplitANFQROM]


# [Begin SplitANFMBUQROM]
@cudaq.kernel
def _split_anf_mbu_core(
    lo_basis: cudaq.qview,
    hi_basis: cudaq.qview,
    out: cudaq.qview,
    lo_nl: cudaq.qview,
    hi_nl: cudaq.qview,
    ptmp: cudaq.qubit,
    lo_p0: list[int],
    lo_p1: list[int],
    hi_p0: list[int],
    hi_p1: list[int],
    lo_masks: list[int],
    hi_masks: list[int],
    cross_masks: list[int],
    const_mask: int,
):
    n_out = len(out)
    for b in range(n_out):
        if ((const_mask >> b) & 1) == 1:
            x(out[b])

    for r in range(len(lo_p0)):
        x.ctrl([lo_basis[lo_p0[r]], lo_basis[lo_p1[r]]], lo_nl[r])

    for r in range(len(hi_p0)):
        x.ctrl([hi_basis[hi_p0[r]], hi_basis[hi_p1[r]]], hi_nl[r])

    n_lo = len(lo_basis)
    for i in range(n_lo):
        mask = lo_masks[i]
        if mask != 0:
            for b in range(n_out):
                if ((mask >> b) & 1) == 1:
                    cx(lo_basis[i], out[b])

    n_hi = len(hi_basis)
    for j in range(n_hi):
        mask = hi_masks[j]
        if mask != 0:
            for b in range(n_out):
                if ((mask >> b) & 1) == 1:
                    cx(hi_basis[j], out[b])

    for i in range(n_lo):
        for j in range(n_hi):
            mask = cross_masks[i * n_hi + j]
            if mask != 0:
                x.ctrl([lo_basis[i], hi_basis[j]], ptmp)
                for b in range(n_out):
                    if ((mask >> b) & 1) == 1:
                        cx(ptmp, out[b])
                h(ptmp)
                mp = mz(ptmp)
                if mp:
                    z.ctrl(lo_basis[i], hi_basis[j])
                reset(ptmp)

    for r in range(len(hi_p0) - 1, -1, -1):
        h(hi_nl[r])
        mh = mz(hi_nl[r])
        if mh:
            z.ctrl(hi_basis[hi_p0[r]], hi_basis[hi_p1[r]])
        reset(hi_nl[r])

    for r in range(len(lo_p0) - 1, -1, -1):
        h(lo_nl[r])
        ml = mz(lo_nl[r])
        if ml:
            z.ctrl(lo_basis[lo_p0[r]], lo_basis[lo_p1[r]])
        reset(lo_nl[r])


@cudaq.kernel
def split_anf_mbu_qrom(
    addr: cudaq.qview,
    out: cudaq.qview,
    lo_nl: cudaq.qview,
    hi_nl: cudaq.qview,
    ptmp: cudaq.qubit,
    lo_p0: list[int],
    lo_p1: list[int],
    hi_p0: list[int],
    hi_p1: list[int],
    lo_masks: list[int],
    hi_masks: list[int],
    cross_masks: list[int],
    const_mask: int,
    k_lo: int,
):
    """Split-address GF(2) ANF multi-table QROM with MBU uncomputation.

    Uses at most 2^k - k - 1 CCX gates regardless of the number of parallel
    output columns K and returns all ancillas cleanly to |0>.
    """
    # Dispatch on whether each half-register has degree >= 2 monomial ancillas
    # so zero-length qviews are never sliced into subviews.
    if len(lo_p0) > 0 and len(hi_p0) > 0:
        lo_nl_view = lo_nl[:]
        hi_nl_view = hi_nl[:]
        lo_basis = [*addr[:k_lo], *lo_nl_view]
        hi_basis = [*addr[k_lo:], *hi_nl_view]
        _split_anf_mbu_core(
            lo_basis,
            hi_basis,
            out,
            lo_nl,
            hi_nl,
            ptmp,
            lo_p0,
            lo_p1,
            hi_p0,
            hi_p1,
            lo_masks,
            hi_masks,
            cross_masks,
            const_mask,
        )
    elif len(hi_p0) > 0:
        hi_nl_view = hi_nl[:]
        hi_basis = [*addr[k_lo:], *hi_nl_view]
        _split_anf_mbu_core(
            addr[:k_lo],
            hi_basis,
            out,
            lo_nl,
            hi_nl,
            ptmp,
            lo_p0,
            lo_p1,
            hi_p0,
            hi_p1,
            lo_masks,
            hi_masks,
            cross_masks,
            const_mask,
        )
    else:
        _split_anf_mbu_core(
            addr[:k_lo],
            addr[k_lo:],
            out,
            lo_nl,
            hi_nl,
            ptmp,
            lo_p0,
            lo_p1,
            hi_p0,
            hi_p1,
            lo_masks,
            hi_masks,
            cross_masks,
            const_mask,
        )


# [End SplitANFMBUQROM]


# [Begin UnitaryUnaryQROM]
@cudaq.kernel
def _toggle_unary_elbow(addr: cudaq.qview, anc: cudaq.qview, bit_idx: int):
    k = len(addr)
    elbow_idx = k - 2 - bit_idx
    if elbow_idx == 0:
        x.ctrl([addr[k - 1], addr[bit_idx]], anc[0])
    else:
        x.ctrl([anc[elbow_idx - 1], addr[bit_idx]], anc[elbow_idx])


@cudaq.kernel
def unitary_unary_qrom(
    addr: cudaq.qview,
    out: cudaq.qview,
    anc: cudaq.qview,
    packed_table: list[int],
):
    """Standard unitary unary-iteration QROM baseline (2(2^k - 2) CCX)."""
    k = len(addr)
    n_out = len(out)
    n_entries = len(packed_table)

    for j in range(k):
        x(addr[j])
    for j in range(k - 2, -1, -1):
        _toggle_unary_elbow(addr, anc, j)

    for idx in range(n_entries):
        word = packed_table[idx]
        if word != 0:
            for b in range(n_out):
                if ((word >> b) & 1) == 1:
                    cx(anc[k - 2], out[b])

        if idx < n_entries - 1:
            t = 0
            tmp = idx
            while (tmp & 1) == 1:
                t += 1
                tmp >>= 1

            for j in range(t):
                if j <= k - 2:
                    _toggle_unary_elbow(addr, anc, j)

            x(addr[t])
            if t < k - 1:
                elbow_t = k - 2 - t
                if elbow_t == 0:
                    cx(addr[k - 1], anc[0])
                else:
                    cx(anc[elbow_t - 1], anc[elbow_t])

            for j in range(t - 1, -1, -1):
                x(addr[j])
                if j <= k - 2:
                    _toggle_unary_elbow(addr, anc, j)

    for j in range(k - 1):
        _toggle_unary_elbow(addr, anc, j)


# [End UnitaryUnaryQROM]


# --------------------------------------------------------------------------- #
# Benchmark and verification driver kernels                                   #
# --------------------------------------------------------------------------- #
# [Begin DriverKernels]
@cudaq.kernel
def bench_cuccaro_adder(n: int):
    a = cudaq.qvector(n)
    b = cudaq.qvector(n)
    carry_anc = cudaq.qubit()
    cuccaro_adder(a, b, carry_anc)


@cudaq.kernel
def bench_gidney_mbu_adder(n: int):
    a = cudaq.qvector(n)
    b = cudaq.qvector(n)
    anc = cudaq.qvector(n - 1)
    gidney_mbu_adder(a, b, anc)


@cudaq.kernel
def run_gidney_adder_basis(n: int, a_val: int, b_val: int) -> list[int]:
    a = cudaq.qvector(n)
    b = cudaq.qvector(n)
    anc = cudaq.qvector(n - 1)
    for i in range(n):
        if ((a_val >> i) & 1) == 1:
            x(a[i])
        if ((b_val >> i) & 1) == 1:
            x(b[i])

    gidney_mbu_adder(a, b, anc)

    got_a = 0
    got_b = 0
    dirty_anc = 0
    for i in range(n):
        if mz(a[i]):
            got_a |= 1 << i
        if mz(b[i]):
            got_b |= 1 << i
    for i in range(n - 1):
        if mz(anc[i]):
            dirty_anc += 1
    return [got_a, got_b, dirty_anc]


@cudaq.kernel
def run_gidney_adder_interference(n: int) -> list[bool]:
    q = cudaq.qvector(3 * n - 1)
    a = q[:n]
    b = q[n:2 * n]
    anc = q[2 * n:]
    h(a)
    gidney_mbu_adder(a, b, anc)
    for i in range(n):
        cx(a[i], b[i])
    h(a)
    return mz(q)


@cudaq.kernel
def prep_adder_superposition(a: cudaq.qview, b: cudaq.qview):
    h(a)
    h(b)
    ry(0.37, a[0])
    rz(0.41, b[1])


@cudaq.kernel
def state_cuccaro_adder(n: int):
    q = cudaq.qvector(3 * n - 1)
    a = q[:n]
    b = q[n:2 * n]
    anc = q[2 * n:]
    prep_adder_superposition(a, b)
    cuccaro_adder(a, b, anc[0])


@cudaq.kernel
def state_gidney_mbu_adder(n: int):
    q = cudaq.qvector(3 * n - 1)
    a = q[:n]
    b = q[n:2 * n]
    anc = q[2 * n:]
    prep_adder_superposition(a, b)
    gidney_mbu_adder(a, b, anc)


@cudaq.kernel
def bench_split_anf_qrom(
    k: int,
    n_out: int,
    n_lo_nl: int,
    n_hi_nl: int,
    lo_p0: list[int],
    lo_p1: list[int],
    hi_p0: list[int],
    hi_p1: list[int],
    lo_masks: list[int],
    hi_masks: list[int],
    cross_masks: list[int],
    const_mask: int,
    k_lo: int,
):
    addr = cudaq.qvector(k)
    out = cudaq.qvector(n_out)
    lo_nl = cudaq.qvector(n_lo_nl)
    hi_nl = cudaq.qvector(n_hi_nl)
    ptmp = cudaq.qubit()
    split_anf_mbu_qrom(
        addr,
        out,
        lo_nl,
        hi_nl,
        ptmp,
        lo_p0,
        lo_p1,
        hi_p0,
        hi_p1,
        lo_masks,
        hi_masks,
        cross_masks,
        const_mask,
        k_lo,
    )


@cudaq.kernel
def bench_unitary_unary_qrom(k: int, n_out: int, packed_table: list[int]):
    addr = cudaq.qvector(k)
    out = cudaq.qvector(n_out)
    anc = cudaq.qvector(k - 1)
    unitary_unary_qrom(addr, out, anc, packed_table)


@cudaq.kernel
def run_split_anf_qrom_basis(
    x_val: int,
    k: int,
    n_out: int,
    n_lo_nl: int,
    n_hi_nl: int,
    lo_p0: list[int],
    lo_p1: list[int],
    hi_p0: list[int],
    hi_p1: list[int],
    lo_masks: list[int],
    hi_masks: list[int],
    cross_masks: list[int],
    const_mask: int,
    k_lo: int,
) -> list[int]:
    addr = cudaq.qvector(k)
    out = cudaq.qvector(n_out)
    lo_nl = cudaq.qvector(n_lo_nl)
    hi_nl = cudaq.qvector(n_hi_nl)
    ptmp = cudaq.qubit()

    for i in range(k):
        if ((x_val >> i) & 1) == 1:
            x(addr[i])

    split_anf_mbu_qrom(
        addr,
        out,
        lo_nl,
        hi_nl,
        ptmp,
        lo_p0,
        lo_p1,
        hi_p0,
        hi_p1,
        lo_masks,
        hi_masks,
        cross_masks,
        const_mask,
        k_lo,
    )

    got_addr = 0
    for i in range(k):
        if mz(addr[i]):
            got_addr |= 1 << i

    got_out = 0
    for b in range(n_out):
        if mz(out[b]):
            got_out |= 1 << b

    dirty_anc = 0
    for i in range(n_lo_nl):
        if mz(lo_nl[i]):
            dirty_anc += 1
    for i in range(n_hi_nl):
        if mz(hi_nl[i]):
            dirty_anc += 1
    if mz(ptmp):
        dirty_anc += 1

    return [got_addr, got_out, dirty_anc]


@cudaq.kernel
def prep_qrom_superposition(addr: cudaq.qview):
    h(addr)
    ry(0.31, addr[0])
    rz(0.47, addr[1])


@cudaq.kernel
def state_split_anf_qrom_superpos(
    k: int,
    n_out: int,
    n_lo_nl: int,
    n_hi_nl: int,
    lo_p0: list[int],
    lo_p1: list[int],
    hi_p0: list[int],
    hi_p1: list[int],
    lo_masks: list[int],
    hi_masks: list[int],
    cross_masks: list[int],
    const_mask: int,
    k_lo: int,
):
    q = cudaq.qvector(k + n_out + n_lo_nl + n_hi_nl + 1)
    addr = q[:k]
    out = q[k:k + n_out]
    lo_nl = q[k + n_out:k + n_out + n_lo_nl]
    hi_nl = q[k + n_out + n_lo_nl:k + n_out + n_lo_nl + n_hi_nl]
    ptmp = q[k + n_out + n_lo_nl + n_hi_nl]
    prep_qrom_superposition(addr)
    split_anf_mbu_qrom(
        addr,
        out,
        lo_nl,
        hi_nl,
        ptmp,
        lo_p0,
        lo_p1,
        hi_p0,
        hi_p1,
        lo_masks,
        hi_masks,
        cross_masks,
        const_mask,
        k_lo,
    )


@cudaq.kernel
def state_unitary_unary_qrom_superpos(
    k: int,
    n_out: int,
    total_anc: int,
    packed_table: list[int],
):
    q = cudaq.qvector(k + n_out + total_anc)
    addr = q[:k]
    out = q[k:k + n_out]
    anc = q[k + n_out:k + n_out + k - 1]
    prep_qrom_superposition(addr)
    unitary_unary_qrom(addr, out, anc, packed_table)


# [End DriverKernels]


def _qrom_kernel_args(plan: dict[str, object]) -> tuple[object, ...]:
    return (
        plan["num_addr_bits"],
        plan["num_out_bits"],
        plan["num_lo_nl"],
        plan["num_hi_nl"],
        plan["lo_p0"],
        plan["lo_p1"],
        plan["hi_p0"],
        plan["hi_p1"],
        plan["lo_masks"],
        plan["hi_masks"],
        plan["cross_masks"],
        plan["const_mask"],
        plan["k_lo"],
    )


# [Begin VerifyResources]
def verify_resources() -> None:
    """Check Toffoli/CZ counts via estimate_resources() and estimate()."""
    print("=== 1. Resource Estimation ===")
    for n in (4, 10):
        res_cuccaro = cudaq.estimate_resources(bench_cuccaro_adder, n)
        res_true = cudaq.estimate_resources(bench_gidney_mbu_adder,
                                            n,
                                            choice=lambda: True)
        res_false = cudaq.estimate_resources(bench_gidney_mbu_adder,
                                             n,
                                             choice=lambda: False)
        est_true = cudaq.estimate(bench_gidney_mbu_adder,
                                  n,
                                  choice=lambda: True).resources

        ccx_cuccaro = int(res_cuccaro.count_controls("x", 2))
        ccx_mbu_true = int(res_true.count_controls("x", 2))
        ccx_mbu_false = int(res_false.count_controls("x", 2))
        cz_true = int(res_true.count_controls("z", 1))
        cz_false = int(res_false.count_controls("z", 1))

        assert ccx_cuccaro == 2 * (n - 1)
        assert ccx_mbu_true == n - 1
        assert ccx_mbu_false == n - 1
        assert cz_true == n - 1
        assert cz_false == 0
        assert res_true.to_dict() == est_true.to_dict()
        print(f"  Adder n={n:2d}: Gidney MBU = {ccx_mbu_true:2d} CCX "
              f"(choice=True CZ={cz_true:2d}, choice=False CZ={cz_false}) vs "
              f"Cuccaro = {ccx_cuccaro:2d} CCX "
              f"({ccx_cuccaro / ccx_mbu_true:.1f}x reduction)")

    rng = np.random.default_rng(7)
    tables_6b = [
        rng.integers(0, 1 << 5, size=64).tolist(),
        rng.integers(0, 1 << 6, size=64).tolist(),
        rng.integers(0, 1 << 4, size=64).tolist(),
    ]
    plan_6b = compile_split_anf_qrom(tables_6b,
                                     num_addr_bits=6,
                                     bit_widths=[5, 6, 4])
    args_6b = _qrom_kernel_args(plan_6b)

    qrom_true = cudaq.estimate_resources(bench_split_anf_qrom,
                                         *args_6b,
                                         choice=lambda: True)
    qrom_false = cudaq.estimate_resources(bench_split_anf_qrom,
                                          *args_6b,
                                          choice=lambda: False)
    qrom_est = cudaq.estimate(bench_split_anf_qrom,
                              *args_6b,
                              choice=lambda: True).resources
    unary_shared = cudaq.estimate_resources(bench_unitary_unary_qrom, 6,
                                            plan_6b["num_out_bits"],
                                            plan_6b["packed_table"])

    per_table_ccx = 0
    for col, width in zip(tables_6b, plan_6b["bit_widths"]):
        per_table_ccx += int(
            cudaq.estimate_resources(bench_unitary_unary_qrom, 6, width,
                                     col).count_controls("x", 2))

    mbu_ccx = int(qrom_true.count_controls("x", 2))
    cz_qrom_true = int(qrom_true.count_controls("z", 1))
    cz_qrom_false = int(qrom_false.count_controls("z", 1))
    unary_ccx = int(unary_shared.count_controls("x", 2))
    assert mbu_ccx == int(qrom_false.count_controls("x", 2))
    assert mbu_ccx == plan_6b["expected_ccx"]
    assert mbu_ccx <= (1 << 6) - 6 - 1
    assert cz_qrom_true == mbu_ccx
    assert cz_qrom_false == 0
    assert plan_6b["num_ancillas"] == 9
    assert qrom_true.to_dict() == qrom_est.to_dict()
    assert unary_ccx == 2 * ((1 << 6) - 2)
    print(
        f"  QROM k=6 (3+3, M=64, K=3 tables / 15 bits): "
        f"Split-ANF MBU = {mbu_ccx} CCX, {plan_6b['num_ancillas']} ancillas "
        f"(CZ true={cz_qrom_true}, false={cz_qrom_false}) vs "
        f"Unitary Unary shared = {unary_ccx} CCX ({unary_ccx / mbu_ccx:.2f}x) / "
        f"per-table = {per_table_ccx} CCX ({per_table_ccx / mbu_ccx:.2f}x)")


# [End VerifyResources]


# [Begin VerifyBasis]
def verify_computational_basis() -> None:
    """Verify exact arithmetic and zero-ancilla restoration via cudaq.run()."""
    print("=== 2. Computational-Basis Verification (cudaq.run) ===")
    # Exhaustive 3-bit modular addition (64 pairs)
    checked_3b = 0
    for a_val in range(8):
        for b_val in range(8):
            got_a, got_b, dirty = cudaq.run(run_gidney_adder_basis,
                                            3,
                                            a_val,
                                            b_val,
                                            shots_count=1)[0]
            assert got_a == a_val
            assert got_b == (a_val + b_val) % 8
            assert dirty == 0
            checked_3b += 1

    # Spot-checked 4-bit and 5-bit wraparound and multi-bit carry-chain pairs
    wrap_4b = [
        (0, 0),
        (15, 1),
        (15, 15),
        (13, 11),
        (9, 7),
        (5, 11),
    ]
    for a_val, b_val in wrap_4b:
        got_a, got_b, dirty = cudaq.run(run_gidney_adder_basis,
                                        4,
                                        a_val,
                                        b_val,
                                        shots_count=1)[0]
        assert got_a == a_val and got_b == (a_val + b_val) % 16 and dirty == 0

    wrap_5b = [(31, 1), (29, 19)]
    for a_val, b_val in wrap_5b:
        got_a, got_b, dirty = cudaq.run(run_gidney_adder_basis,
                                        5,
                                        a_val,
                                        b_val,
                                        shots_count=1)[0]
        assert got_a == a_val and got_b == (a_val + b_val) % 32 and dirty == 0
    print(f"  Adders passed: 3-bit exhaustive ({checked_3b}/64 pairs), "
          f"4-bit wraparound ({len(wrap_4b)}/{len(wrap_4b)} pairs), "
          f"5-bit wraparound ({len(wrap_5b)}/{len(wrap_5b)} pairs); "
          f"all ancillas == 0")

    # Exhaustive k=4 (2+2 split, K=2 parallel tables: 2b + 2b = 4b)
    rng = np.random.default_rng(17)
    tbl_4a = rng.integers(0, 4, size=16).tolist()
    tbl_4b = rng.integers(0, 4, size=16).tolist()
    plan_4b = compile_split_anf_qrom([tbl_4a, tbl_4b],
                                     num_addr_bits=4,
                                     bit_widths=[2, 2])
    args_4b = _qrom_kernel_args(plan_4b)
    for x_val in range(16):
        got_addr, got_out, dirty = cudaq.run(run_split_anf_qrom_basis,
                                             x_val,
                                             *args_4b,
                                             shots_count=1)[0]
        out_a = got_out & 0b11
        out_b = (got_out >> 2) & 0b11
        assert got_addr == x_val
        assert out_a == tbl_4a[x_val] and out_b == tbl_4b[x_val]
        assert dirty == 0

    # Partial-domain k=3 (1+2 split, M=5 < 8 rows)
    tbl_3p = [5, 2, 7, 1, 6]
    plan_3p = compile_split_anf_qrom(tbl_3p, num_addr_bits=3)
    args_3p = _qrom_kernel_args(plan_3p)
    for x_val in range(len(tbl_3p)):
        got_addr, got_out, dirty = cudaq.run(run_split_anf_qrom_basis,
                                             x_val,
                                             *args_3p,
                                             shots_count=1)[0]
        assert got_addr == x_val and got_out == tbl_3p[x_val] and dirty == 0

    # Spot-checked k=6 (3+3 split, M=64, 1-bit table on 16 qubits)
    tbl_6_spot = rng.integers(0, 2, size=64).tolist()
    plan_6_spot = compile_split_anf_qrom([tbl_6_spot],
                                         num_addr_bits=6,
                                         bit_widths=[1])
    args_6_spot = _qrom_kernel_args(plan_6_spot)
    spot_rows = [19, 54]
    for x_val in spot_rows:
        got_addr, got_out, dirty = cudaq.run(run_split_anf_qrom_basis,
                                             x_val,
                                             *args_6_spot,
                                             shots_count=1)[0]
        assert got_addr == x_val and got_out == tbl_6_spot[x_val] and dirty == 0

    print(f"  Split-ANF MBU QROM passed: k=4 exhaustive (16/16 entries, K=2), "
          f"k=3 partial M=5 (5/5 entries), k=6 spot-check "
          f"({len(spot_rows)}/{len(spot_rows)} rows); all ancillas == 0")


# [End VerifyBasis]


# [Begin VerifyCoherence]
def verify_quantum_coherence() -> None:
    """Verify interference via cudaq.run() and full statevectors via get_state()."""
    print("=== 3. Quantum Superposition & Phase Coherence ===")
    shots = 200
    interference_runs = cudaq.run(run_gidney_adder_interference,
                                  3,
                                  shots_count=shots)
    for shot in interference_runs:
        assert not any(shot[:3]), f"Nonzero interference register: {shot[:3]}"
        assert not any(shot[3:6]), f"Nonzero target register: {shot[3:6]}"
        assert not any(shot[6:]), f"Nonzero ancilla register: {shot[6:]}"
    print(f"  Adder interference (n=3, cudaq.run): {shots}/{shots} shots "
          f"measured |0> on a, b, and all ancillas")

    ref_adder = np.array(cudaq.get_state(state_cuccaro_adder, 4))
    max_adder_diff = 0.0
    for seed in range(6):
        cudaq.set_random_seed(seed)
        got_adder = np.array(cudaq.get_state(state_gidney_mbu_adder, 4))
        diff = float(np.max(np.abs(got_adder - ref_adder)))
        max_adder_diff = max(max_adder_diff, diff)
        assert np.allclose(got_adder, ref_adder, atol=1e-12)

    rng = np.random.default_rng(23)
    tbl_q0 = rng.integers(0, 4, size=16).tolist()
    tbl_q1 = rng.integers(0, 4, size=16).tolist()
    plan_q = compile_split_anf_qrom([tbl_q0, tbl_q1],
                                    num_addr_bits=4,
                                    bit_widths=[2, 2])
    args_q = _qrom_kernel_args(plan_q)

    ref_qrom = np.array(
        cudaq.get_state(
            state_unitary_unary_qrom_superpos,
            4,
            plan_q["num_out_bits"],
            plan_q["num_ancillas"],
            plan_q["packed_table"],
        ))
    max_qrom_diff = 0.0
    for seed in range(6):
        cudaq.set_random_seed(seed)
        got_qrom = np.array(
            cudaq.get_state(state_split_anf_qrom_superpos, *args_q))
        diff = float(np.max(np.abs(got_qrom - ref_qrom)))
        max_qrom_diff = max(max_qrom_diff, diff)
        assert np.allclose(got_qrom, ref_qrom, atol=1e-12)

    print(f"  Multi-seed statevector coherence (6/6 seeds each, atol=1e-12): "
          f"4-bit MBU adder max_diff={max_adder_diff:.2e}, "
          f"4-bit Split-ANF MBU QROM max_diff={max_qrom_diff:.2e}")


# [End VerifyCoherence]


def main() -> None:
    t0 = time.perf_counter()
    verify_resources()
    verify_computational_basis()
    verify_quantum_coherence()
    print(
        f"All FTQC MBU arithmetic & QROM checks passed in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
