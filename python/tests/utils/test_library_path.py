# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""
Tests for `cudaq._packages.get_library_path`, which finds the directory of the
CUDA libraries that pip installed, from the file list of each package.

`nvidia-cuda-nvrtc` 13.5.79 moved its LICENSE file to `dist-info/licenses`.
The lookup took that directory for the package root, found no library
directory in it, and CUDA-Q silently left `libnvrtc` out of `CUDAQ_DYNLIBS`.
"""

import os

import pytest

from cudaq import _packages


class _File(str):
    """A file of a distribution; `locate` gives its path on disk."""

    def __new__(cls, root, name):
        obj = super().__new__(cls, name)
        obj.root = root
        return obj

    def locate(self):
        return self.root / str(self)


class _Distribution:

    def __init__(self, files):
        self.files = files


def _install(monkeypatch, tmp_path, package_name, names):
    """Create the files `names` under `tmp_path`, as pip would, and make
    `package_name` resolve to a distribution that lists them."""
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    files = [_File(tmp_path, name) for name in names]
    monkeypatch.setattr(_packages, "distribution",
                        lambda name: _Distribution(files))


def test_license_inside_dist_info(monkeypatch, tmp_path):
    # Layout of `nvidia-cuda-nvrtc` 13.5.79.
    _install(monkeypatch, tmp_path, "nvidia-cuda_nvrtc", [
        "nvidia/cu13/include/nvrtc.h",
        "nvidia/cu13/lib/libnvrtc.so.13",
        "nvidia/cu13/lib/libnvrtc-builtins.so.13.5",
        "nvidia_cuda_nvrtc-13.5.79.dist-info/METADATA",
        "nvidia_cuda_nvrtc-13.5.79.dist-info/licenses/LICENSE",
    ])
    libdir = _packages.get_library_path("nvidia-cuda_nvrtc")
    assert libdir == str(tmp_path / "nvidia/cu13/lib")


def test_license_not_named_license(monkeypatch, tmp_path):
    # Layout of `nvidia-cuda-nvrtc` 13.5.37.
    _install(monkeypatch, tmp_path, "nvidia-cuda_nvrtc", [
        "nvidia/cu13/include/nvrtc.h",
        "nvidia/cu13/lib/libnvrtc.so.13",
        "nvidia_cuda_nvrtc-13.5.37.dist-info/METADATA",
        "nvidia_cuda_nvrtc-13.5.37.dist-info/licenses/License.txt",
    ])
    libdir = _packages.get_library_path("nvidia-cuda_nvrtc")
    assert libdir == str(tmp_path / "nvidia/cu13/lib")


def test_license_next_to_library_directory(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, "custatevec-cu13", [
        "cuquantum/LICENSE",
        "cuquantum/lib/libcustatevec.so.1",
        "custatevec_cu13-1.15.1.dist-info/METADATA",
    ])
    libdir = _packages.get_library_path("custatevec-cu13")
    assert libdir == str(tmp_path / "cuquantum/lib")


def test_no_library_directory(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, "custatevec-cu13", [
        "cuquantum/LICENSE",
        "cuquantum/__init__.py",
        "custatevec_cu13-1.15.1.dist-info/METADATA",
    ])
    with pytest.raises(FileNotFoundError, match="custatevec-cu13"):
        _packages.get_library_path("custatevec-cu13")


# leave for gdb debugging
if __name__ == "__main__":
    loc = os.path.abspath(__file__)
    pytest.main([loc, "-rP"])
