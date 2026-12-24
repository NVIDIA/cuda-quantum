.. _ftqc-mbu-arithmetic:

Fault-Tolerant Arithmetic and QROM with Measurement-Based Uncomputation
=======================================================================

In fault-tolerant quantum computing (``FTQC``), non-Clifford operations such
as ``T`` and ``CCX`` (Toffoli) gates dominate execution cost. Coherent
uncomputation of intermediate ancillas with extra Toffoli gates often doubles
the non-Clifford budget of arithmetic subroutines and table lookups.

Because CUDA-Q kernels support mid-circuit measurement (``mz``), classical
feedforward (``if m:``), and qubit reset (``reset``) natively, temporary
logical-AND ancillas can be uncomputed with measurement-based uncomputation
(``MBU``) using only Clifford gates:

.. :spellcheck-disable:

.. math::

   \text{Uncompute}\bigl(|x, y\rangle|x \land y\rangle_t\bigr):
   \quad H(t) \;\longrightarrow\; m = M_Z(t)
   \;\longrightarrow\; \text{if } m:\; CZ(x, y)
   \;\longrightarrow\; \text{reset}(t).

.. :spellcheck-enable:

Measuring the target qubit ``t`` in the X basis collapses it to
:math:`|0\rangle` or :math:`|1\rangle` while kicking back a phase factor
:math:`(-1)^{x \land y}` only when :math:`m = 1`. A classically controlled
``z.ctrl(x, y)`` cancels that phase factor, and ``reset(t)`` restores the
ancilla cleanly to :math:`|0\rangle` with zero Toffoli gates.

This example implements and verifies:

- **Modular ripple-carry addition with** ``MBU`` (Gidney,
  `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`__), reducing Toffoli
  count from :math:`2(n - 1)` in the ``cuccaro_adder`` baseline to :math:`n - 1`
  ``CCX`` gates.
- **Split-address multi-table QROM** using a ``GF(2)`` `Möbius` algebraic
  normal form (``ANF``) transform (`arXiv:2505.15917
  <https://arxiv.org/abs/2505.15917>`__), evaluating arbitrary :math:`K \ge 1`
  parallel lookup tables over :math:`M \le 2^k` rows using at most
  :math:`2^k - k - 1` ``CCX`` gates regardless of :math:`K`.

The complete runnable script is located at
``docs/sphinx/examples/python/ftqc_mbu_arithmetic.py``.

Modular Ripple-Carry Addition with ``MBU``
------------------------------------------

The baseline ``cuccaro_adder`` kernel performs in-place modular addition
:math:`|a\rangle|b\rangle|0\rangle \mapsto |a\rangle|(a + b) \bmod 2^n\rangle|0\rangle`
for any bit width :math:`n \ge 2` using one clean carry ancilla and
:math:`2(n - 1)` ``CCX`` gates:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin CuccaroAdder]
    :end-before: [End CuccaroAdder]

Replacing the coherent uncomputation pass with ``MBU`` yields
``gidney_mbu_adder``, which computes each carry into ``anc[i]`` with one
``CCX`` gate, computes the most-significant sum bit, and applies ``MBU`` in
reverse order via ``h``, ``mz``, conditional ``z.ctrl``, and ``reset`` to
uncompute every carry ancilla:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin GidneyMBUAdder]
    :end-before: [End GidneyMBUAdder]

For :math:`n = 10`, this halves the Toffoli count from ``18 CCX`` to
``9 CCX`` while returning all ``n - 1`` ancillas cleanly to :math:`|0\rangle`.

Split-Address ``GF(2)`` ``ANF`` Multi-Table QROM
------------------------------------------------

Standard unary-iteration ``QROM`` (`arXiv:1805.03662
<https://arxiv.org/abs/1805.03662>`__) uses :math:`2(2^k - 2)` ``CCX`` gates
for a unitary compute-and-uncompute prefix tree over :math:`k` address bits.
Alternatively, packing :math:`K \ge 1` parallel data tables (with uniform or
heterogeneous bit widths) into a single bitmask per row and applying the
multilinear ``GF(2)`` `Möbius` transform decomposes the lookup polynomial as

.. :spellcheck-disable:

.. math::

   F(x_{\text{lo}}, x_{\text{hi}}) =
   c_0 \oplus
   \bigoplus_{u \neq 0} L_u \, m_{\text{lo}}(u) \oplus
   \bigoplus_{v \neq 0} H_v \, m_{\text{hi}}(v) \oplus
   \bigoplus_{u \neq 0,\, v \neq 0} C_{u, v} \, m_{\text{lo}}(u) m_{\text{hi}}(v),

.. :spellcheck-enable:

where :math:`k_{\text{lo}} = \lfloor k/2 \rfloor` and
:math:`k_{\text{hi}} = k - k_{\text{lo}}`. Nonlinear monomials
:math:`m_{\text{lo}}(u)` and :math:`m_{\text{hi}}(v)` are synthesized once
into ``lo_nl`` and ``hi_nl`` ancillas, constant and single-half terms emit
only ``X`` and ``CNOT`` gates into ``out``, and each active cross-term
(:math:`C_{u, v} \neq 0`) reuses a single temporary ancilla ``ptmp`` via ``MBU``.
Applying ``MBU`` in reverse degree order to uncompute ``hi_nl`` and ``lo_nl``
leaves every ancilla in :math:`|0\rangle` with total ``CCX`` count bounded by

.. :spellcheck-disable:

.. math::

   \bigl(2^{k_{\text{lo}}} - k_{\text{lo}} - 1\bigr)
   + \bigl(2^{k_{\text{hi}}} - k_{\text{hi}} - 1\bigr)
   + \bigl(2^{k_{\text{lo}}} - 1\bigr)\bigl(2^{k_{\text{hi}}} - 1\bigr)
   = 2^k - k - 1.

.. :spellcheck-enable:

Precomputed Flat Kernel Descriptors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``compile_split_anf_qrom`` packs :math:`M \le 2^k` rows across :math:`K` tables,
evaluates the ``GF(2)`` `Möbius` transform, and emits flat ``list[int]``
descriptors compatible with ``@cudaq.kernel`` arguments:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin CompileSplitANFQROM]
    :end-before: [End CompileSplitANFQROM]

Pure-Device QROM and Unitary Unary Reference
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``split_anf_mbu_qrom`` constructs the low and high monomial bases, applies
constant, single-half, and active cross-term ``CNOT`` fans into ``out``, and
uses ``MBU`` to uncompute ``ptmp``, ``hi_nl``, and ``lo_nl``:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin SplitANFMBUQROM]
    :end-before: [End SplitANFMBUQROM]

For comparison and statevector verification, ``unitary_unary_qrom`` implements
the standard unitary unary-iteration baseline with :math:`k - 1` clean
ancillas and :math:`2(2^k - 2)` ``CCX`` gates:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin UnitaryUnaryQROM]
    :end-before: [End UnitaryUnaryQROM]

Resource Counting and Coherence Verification
--------------------------------------------

Because kernels using ``MBU`` branch on mid-circuit measurement outcomes
(``if m: z.ctrl(...)``), they must be executed with :func:`cudaq.run` rather
than :func:`cudaq.sample`, and inspected for gate counts with
:func:`cudaq.estimate_resources` or :func:`cudaq.estimate` using explicit
``choice`` callbacks (such as ``choice=lambda: True`` and
``choice=lambda: False``):

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin VerifyResources]
    :end-before: [End VerifyResources]

Computational-basis lookup and modular wraparound checks run via
:func:`cudaq.run`, confirming that every ancilla qubit returns cleanly to
:math:`|0\rangle`:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin VerifyBasis]
    :end-before: [End VerifyBasis]

Finally, quantum superposition coherence is verified both by Hadamard
interference over :math:`|+\rangle^{\otimes n}|0\rangle^{\otimes n}` using
:func:`cudaq.run` and by full multi-seed statevector comparison against unitary
references using :func:`cudaq.get_state`:

.. literalinclude:: ../../examples/python/ftqc_mbu_arithmetic.py
    :language: python
    :start-after: [Begin VerifyCoherence]
    :end-before: [End VerifyCoherence]

Running the example script prints:

.. code-block:: text

    === 1. Resource Estimation ===
      Adder n= 4: Gidney MBU =  3 CCX (choice=True CZ= 3, choice=False CZ=0) vs Cuccaro =  6 CCX (2.0x reduction)
      Adder n=10: Gidney MBU =  9 CCX (choice=True CZ= 9, choice=False CZ=0) vs Cuccaro = 18 CCX (2.0x reduction)
      QROM k=6 (3+3, M=64, K=3 tables / 15 bits): Split-ANF MBU = 57 CCX, 9 ancillas (CZ true=57, false=0) vs Unitary Unary shared = 124 CCX (2.18x) / per-table = 372 CCX (6.53x)
    === 2. Computational-Basis Verification (cudaq.run) ===
      Adders passed: 3-bit exhaustive (64/64 pairs), 4-bit wraparound (6/6 pairs), 5-bit wraparound (2/2 pairs); all ancillas == 0
      Split-ANF MBU QROM passed: k=4 exhaustive (16/16 entries, K=2), k=3 partial M=5 (5/5 entries), k=6 spot-check (2/2 rows); all ancillas == 0
    === 3. Quantum Superposition & Phase Coherence ===
      Adder interference (n=3, cudaq.run): 200/200 shots measured |0> on a, b, and all ancillas
      Multi-seed statevector coherence (6/6 seeds each, atol=1e-12): 4-bit MBU adder max_diff=5.58e-17, 4-bit Split-ANF MBU QROM max_diff=6.21e-17

Fault-Tolerant Arithmetic Literature
------------------------------------

.. :spellcheck-disable:

- C. Gidney, *Halving the cost of quantum addition*, Quantum 2, 74 (2018),
  `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`__.
- R. Babbush, C. Gidney, D. W. Berry, N. Wiebe, J. McClean, A. Paler,
  A. Fowler, and H. Neven, *Encoding Electronic Spectra in Quantum Circuits with
  Linear T Complexity*, Phys. Rev. X 8, 041015 (2018),
  `arXiv:1805.03662 <https://arxiv.org/abs/1805.03662>`__.
- T. Khattar, N. C. Rubin, and C. Gidney, *Rise of the QROMs: T-depth and
  Toffoli reductions via split-register algebraic normal form*,
  `arXiv:2505.15917 <https://arxiv.org/abs/2505.15917>`__.

.. :spellcheck-enable:
