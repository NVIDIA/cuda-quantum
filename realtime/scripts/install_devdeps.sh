#!/bin/bash

# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under    #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# This script installs the DOCA/HSB and daqiri dependencies needed to build
# CUDA-Q realtime, with apt (Ubuntu: the dev containers and CI) or dnf (the
# RHEL family: the installer's AlmaLinux image,
# realtime/docker/assets.Dockerfile). The CUDA toolkit and a C++ compiler must
# already be installed.
#
# From DOCA, apt installs only the GPUNetIO dev package, not doca-all, which
# pulls in kernel modules: that keeps it usable in plain CUDA images and in
# containers that already ship Mellanox OFED alike. dnf installs DOCA's
# userspace profile for the same reason.
#
# Usage:
# bash install_devdeps.sh
#
# Environment variables:
#   HSB_ROOT           Where to clone and build HSB.
#                      Default: /tmp/holoscan-sensor-bridge
#   CUDA_NATIVE_ARCH   CUDA architectures to compile HSB for.
#                      Default: derived from the CUDA toolkit version.
#   CUDAQ_REALTIME_HSB_REPO, CUDAQ_REALTIME_HSB_REF
#                      HSB repository and branch or tag to clone.
#                      Default: the pins in deps_common.sh.
#   CUDAQ_REALTIME_HSB_PATCH_DIR
#                      Patches applied to the HSB clone.
#                      Default: realtime/patches/hsb. Empty: none.
#   CUDAQ_REALTIME_BUILD_DAQIRI
#                      Build daqiri for the daqiri bridge provider. Default: 1.
#   DAQIRI_ROOT        Where to fetch and build daqiri. Default: /tmp/daqiri
#   DAQIRI_INSTALL_DIR Where to install daqiri. Default: $DAQIRI_ROOT/install
#   CUDAQ_REALTIME_DAQIRI_REPO, CUDAQ_REALTIME_DAQIRI_REF
#                      daqiri repository and commit to build.
#                      Default: the pins in deps_common.sh.
#   CUDAQ_REALTIME_DAQIRI_PATCH_DIR
#                      Patches applied to the daqiri checkout.
#                      Default: realtime/patches/daqiri. Empty: none.

set -e

. "$(dirname "$0")/deps_common.sh"

if [ -x "$(command -v apt-get)" ]; then
  package_manager=apt
elif [ -x "$(command -v dnf)" ]; then
  package_manager=dnf
else
  echo "install_devdeps.sh requires apt-get or dnf." >&2
  exit 1
fi

# Install packages with the image's package manager.
install_packages() {
  if [ "$package_manager" = apt ]; then
    retry apt-get install -y --no-install-recommends "$@"
  else
    retry dnf install -y --nobest --setopt=install_weak_deps=False "$@"
  fi
}

# Fail early if the CUDA toolkit is missing; the exact version is needed below.
CUDA_FULL_VERSION=$(cudaq_realtime_cuda_version)
CUDA_VER_DASH=$(echo $CUDA_FULL_VERSION | sed 's/\./-/')

if [ "$package_manager" = apt ]; then
  retry apt-get update
  install_packages git ninja-build curl pkg-config
else
  # epel and crb supply DOCA's dependencies (and Ninja, if the image has none).
  # hwloc-libs goes in before the DOCA repository exists: from 3.4.0 DOCA's
  # openmpi needs libhwloc.so.15, which DOCA itself only ships inside hpcx,
  # built for CUDA 13.
  install_packages epel-release hwloc-libs
  crb enable
  install_packages git pkgconfig
  [ -x "$(command -v ninja)" ] || install_packages ninja-build
fi

# [CMake]
cudaq_realtime_install_cmake

# [DOCA Host]
cudaq_realtime_add_doca_repo
if [ "$package_manager" = apt ]; then
  # Only the GPUNetIO dev package, not doca-all.
  install_packages libdoca-sdk-gpunetio-dev
else
  # The userspace profile, because doca-all pulls OFED kernel modules that
  # DKMS cannot build in a container; only headers and libraries are needed.
  install_packages doca-all-userspace doca-sdk-gpunetio doca-sdk-gpunetio-devel
fi

# hololink_core links CUDA::nvrtc -- must match the exact toolkit version.
# cudaq-realtime compiles against the nvJitLink header, which the dev package
# ships. Both are no-ops over a full toolkit install (the RHEL image's
# cuda-toolkit package); over a runfile install they re-add identical files.
if [ "$package_manager" = apt ]; then
  retry apt-get install -y cuda-nvrtc-dev-$CUDA_VER_DASH 2>/dev/null || true
  install_packages libnvjitlink-dev-$CUDA_VER_DASH
else
  install_packages cuda-nvrtc-devel-$CUDA_VER_DASH libnvjitlink-devel-$CUDA_VER_DASH
  # nvCOMP for HSB, from the CUDA repository.
  install_packages nvcomp
fi

# [Holoscan SDK]
cudaq_realtime_install_holoscan

cudaq_realtime_verify_sdks

# [Holoscan Sensor Bridge]
export CUDAQ_REALTIME_HSB_STRIP_OPERATORS=1
cudaq_realtime_build_hsb

# [daqiri]
# Static ibverbs engines for the daqiri bridge provider, built against rdma-core
# (libibverbs, librdmacm, libmlx5) and libnuma.
if [ "${CUDAQ_REALTIME_BUILD_DAQIRI:-1}" = 1 ]; then
  if [ "$package_manager" = apt ]; then
    install_packages libibverbs-dev librdmacm-dev libnuma-dev
  else
    install_packages rdma-core-devel numactl-devel
  fi
  cudaq_realtime_build_daqiri
fi
