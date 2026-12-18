# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""`cudaq.set_inlining` chooses whether a kernel keeps its calls to other
kernels when it is compiled."""

import re

import pytest

import cudaq


@pytest.fixture(autouse=True)
def restore_inlining():
    yield
    cudaq.set_inlining(True)


def make_caller():
    """Define a kernel that calls another kernel."""

    @cudaq.kernel
    def callee(q: cudaq.qubit):
        x(q)

    @cudaq.kernel
    def caller():
        q = cudaq.qubit()
        callee(q)
        mz(q)

    return caller


def keeps_the_callee(kernel):
    """True if the QIR of `kernel` has the callee as a function of its own."""
    qir = cudaq.translate(kernel, format="qir")
    return re.search(r"^define .*@__nvqpp__mlirgen__callee", qir,
                     re.MULTILINE) is not None


def test_inlining_is_on_by_default():
    assert cudaq.is_inlining_enabled()
    assert not keeps_the_callee(make_caller())


def test_calls_are_kept_when_inlining_is_off():
    cudaq.set_inlining(False)
    assert not cudaq.is_inlining_enabled()
    assert keeps_the_callee(make_caller())


def test_choice_can_be_reversed():
    cudaq.set_inlining(False)
    cudaq.set_inlining(True)
    assert cudaq.is_inlining_enabled()
    assert not keeps_the_callee(make_caller())


def test_kernel_that_keeps_its_calls_still_runs():
    cudaq.set_inlining(False)
    counts = cudaq.sample(make_caller(), shots_count=10)
    assert counts.count("1") == 10


def test_choice_is_read_when_the_kernel_is_translated():
    caller = make_caller()
    assert not keeps_the_callee(caller)
    cudaq.set_inlining(False)
    assert keeps_the_callee(caller)
