#!/bin/sh

# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Retry a command, clearing package-manager metadata between attempts. The CUDA
# yum repo CDN intermittently serves a stale repomd.xml that points at rotated
# repodata files, producing 404s; clearing metadata forces a fresh fetch.
function retry {
  local n=0 max=5 delay=15
  until "$@"; do
    n=$((n+1))
    if [ "$n" -ge "$max" ]; then
      echo "Command failed after $max attempts: $*" >&2
      return 1
    fi
    echo "Attempt $n/$max failed; clearing repo metadata and retrying in ${delay}s..." >&2
    if [ -x "$(command -v dnf)" ]; then dnf clean all || true
    elif [ -x "$(command -v apt-get)" ]; then apt-get clean || true; fi
    sleep "$delay"
  done
}


# Version pins and helpers shared by the CUDA-Q Realtime dependency scripts,
# i.e., install_devdeps.sh and the RHEL assets image.
#
# Usage:
# This file is meant to be sourced, not executed:
#   . "$(dirname "$0")/deps_common.sh"

# Central repository of DOCA and Holoscan SDK versions for development and CI.
DOCA_VERSION=${DOCA_VERSION:-3.4.0}
HOLOSCAN_SDK_VERSION=${HOLOSCAN_SDK_VERSION:-4.6.0.0}
HOLOSCAN_SDK_INSTALL_PREFIX=${HOLOSCAN_SDK_INSTALL_PREFIX:-/opt/nvidia/holoscan}
CUDAQ_REALTIME_HSB_REPO=${CUDAQ_REALTIME_HSB_REPO:-https://github.com/nvidia-holoscan/holoscan-sensor-bridge.git}
CUDAQ_REALTIME_HSB_REF=${CUDAQ_REALTIME_HSB_REF:-EA_CUDAQ_10_26}

CMAKE_VERSION=4.0.7
CMAKE_LINUX_INSTALLER_URL_BASE="https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-"

# HSB changes CUDA-Q Realtime needs before HSB releases them, applied to every
# clone. Resolved from this file's location, since it is sourced. Set to an
# empty string to build HSB unpatched.
CUDAQ_REALTIME_HSB_PATCH_DIR=${CUDAQ_REALTIME_HSB_PATCH_DIR-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../patches/hsb}

# daqiri (https://github.com/NVIDIA/daqiri), the kernel-bypass network library
# behind the daqiri bridge provider (CUDAQ_REALTIME_ENABLE_DAQIRI), pinned to a
# commit. Patches in CUDAQ_REALTIME_DAQIRI_PATCH_DIR are applied as for HSB; set
# it to the empty string to build daqiri unpatched.
CUDAQ_REALTIME_DAQIRI_REPO=${CUDAQ_REALTIME_DAQIRI_REPO:-https://github.com/NVIDIA/daqiri.git}
CUDAQ_REALTIME_DAQIRI_REF=${CUDAQ_REALTIME_DAQIRI_REF:-865f1c9bec2922f2b61d55aa4783acb56c7c7a64}
CUDAQ_REALTIME_DAQIRI_PATCH_DIR=${CUDAQ_REALTIME_DAQIRI_PATCH_DIR-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../patches/daqiri}

# Major CUDA version reported by nvcc, e.g., 13.
cudaq_realtime_cuda_major() {
  _cudaq_realtime_cuda_major=$(nvcc --version 2>/dev/null |
    sed -n 's/^.*release \([0-9]\+\).*$/\1/p')
  if [ -z "$_cudaq_realtime_cuda_major" ]; then
    echo "Could not determine CUDA version from nvcc. Is the CUDA toolkit installed?" >&2
    echo "CUDA-Q Realtime requires CUDA toolkit to be installed." >&2
    return 1
  fi
  printf '%s' "$_cudaq_realtime_cuda_major"
}

# Full CUDA version reported by nvcc, e.g., 13.0.
cudaq_realtime_cuda_version() {
  _cudaq_realtime_cuda_version=$(nvcc --version 2>/dev/null |
    sed -n 's/^.*release \([0-9]\+\.[0-9]\+\).*$/\1/p')
  if [ -z "$_cudaq_realtime_cuda_version" ]; then
    echo "Could not determine CUDA version from nvcc. Is the CUDA toolkit installed?" >&2
    echo "CUDA-Q Realtime requires CUDA toolkit to be installed." >&2
    return 1
  fi
  printf '%s' "$_cudaq_realtime_cuda_version"
}

# CUDA architectures HSB is compiled for. A CUDA_NATIVE_ARCH set by the caller
# always wins.
cudaq_realtime_cuda_native_arch() {
  if [ -n "${CUDA_NATIVE_ARCH:-}" ]; then
    printf '%s' "$CUDA_NATIVE_ARCH"
    return 0
  fi
  _cudaq_realtime_arch_cuda_major=$(cudaq_realtime_cuda_major) || return 1
  if [ "$_cudaq_realtime_arch_cuda_major" = 12 ]; then
    printf '%s' "80-real;90"
  else
    printf '%s' "80-real;90-real;100f-real;110-real;120-real;100-virtual"
  fi
}

# Fetch a URL to a file with whichever downloader the image ships: the CI
# containers have curl, the RHEL assets image has wget.
cudaq_realtime_download() {
  if [ -x "$(command -v curl)" ]; then
    curl -fsSL "$1" -o "$2"
  elif [ -x "$(command -v wget)" ]; then
    wget -q "$1" -O "$2"
  else
    echo "Neither curl nor wget is available to download $1" >&2
    return 1
  fi
}

# Succeed if version $1 is $2 or newer. A $1 that is not a version, e.g., empty
# or apt's "(none)", is never new enough.
cudaq_realtime_version_at_least() {
  case "$1" in
    [0-9]*) ;;
    *) return 1 ;;
  esac
  [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]
}

# Install Kitware's CMake $CMAKE_VERSION into /usr/local, unless a cmake that
# new is already on PATH. /usr/local/bin comes ahead of a distro cmake that is
# too old, e.g., Ubuntu 24.04's 3.28.
cudaq_realtime_install_cmake() {
  _cudaq_realtime_cmake_installed=$(cmake --version 2>/dev/null | awk 'NR==1 {print $3}' || true)
  if cudaq_realtime_version_at_least "$_cudaq_realtime_cmake_installed" "$CMAKE_VERSION"; then
    echo "Using the installed CMake $_cudaq_realtime_cmake_installed."
    return 0
  fi

  _cudaq_realtime_cmake_url="${CMAKE_LINUX_INSTALLER_URL_BASE}$(uname -m).sh"
  echo "Installing CMake $CMAKE_VERSION from $_cudaq_realtime_cmake_url"
  _cudaq_realtime_cmake_tmp=$(mktemp -d)
  retry cudaq_realtime_download "$_cudaq_realtime_cmake_url" \
    "$_cudaq_realtime_cmake_tmp/cmake-install.sh" &&
    bash "$_cudaq_realtime_cmake_tmp/cmake-install.sh" \
      --skip-license --exclude-subdir --prefix=/usr/local
  _cudaq_realtime_cmake_status=$?
  rm -rf "$_cudaq_realtime_cmake_tmp"
  return $_cudaq_realtime_cmake_status
}

# Directory naming the DOCA repository uses for this distro. Ubuntu is named by
# id and version, while the RHEL family is served by major version alone under
# the id of the distro it is built for rather than the one running.
cudaq_realtime_doca_distro() {
  _cudaq_realtime_doca_id=$(. /etc/os-release && printf '%s' "$ID")
  _cudaq_realtime_doca_version_id=$(. /etc/os-release && printf '%s' "$VERSION_ID")
  case "$_cudaq_realtime_doca_id" in
    ubuntu) printf 'ubuntu%s' "$_cudaq_realtime_doca_version_id" ;; # e.g., ubuntu24.04
    rhel | almalinux | rocky | centos)
      printf 'rhel%s' "${_cudaq_realtime_doca_version_id%%.*}" ;;   # e.g., rhel8
    *)
      echo "No DOCA repository is published for $_cudaq_realtime_doca_id$_cudaq_realtime_doca_version_id" >&2
      return 1
      ;;
  esac
}

# Register the DOCA host package repository for this architecture and distro.
# The same repository serves apt and dnf, so both entry points and the RHEL
# assets image share one source: on RHEL this replaces fetching the ~640M
# doca-host package, which is itself only an offline copy of this repository.
cudaq_realtime_add_doca_repo() {
  echo "Installing DOCA version $DOCA_VERSION..."
  _cudaq_realtime_doca_arch=$(uname -m)
  case "$_cudaq_realtime_doca_arch" in
    aarch64 | arm64) _cudaq_realtime_doca_arch="arm64-sbsa" ;;
  esac
  _cudaq_realtime_distro=$(cudaq_realtime_doca_distro) || return 1
  export DOCA_URL="https://linux.mellanox.com/public/repo/doca/$DOCA_VERSION/$_cudaq_realtime_distro/$_cudaq_realtime_doca_arch/"
  echo "Using DOCA_REPO_LINK=${DOCA_URL}"
  _cudaq_realtime_doca_key=https://linux.mellanox.com/public/repo/doca/public_keys/nvidia-doca-rpm-gpg-public-key.asc

  if [ -x "$(command -v apt-get)" ]; then
    # apt reads the ASCII-armored key as is, so no gpg is needed. Later steps of
    # the install scripts download with curl too.
    if [ ! -x "$(command -v curl)" ]; then
      retry apt-get update
      retry apt-get install -y --no-install-recommends ca-certificates curl
    fi
    mkdir -p /etc/apt/keyrings
    curl -fsSL "$_cudaq_realtime_doca_key" -o /etc/apt/keyrings/doca.asc
    echo "deb [signed-by=/etc/apt/keyrings/doca.asc] $DOCA_URL ./" > /etc/apt/sources.list.d/doca.list
    retry apt-get update
  elif [ -x "$(command -v dnf)" ]; then
    # dnf fetches the keys itself, so nothing has to be installed to set this
    # up. The RPMs were re-signed in January 2026 with the NVIDIA DOCA Host
    # key, which is the only one dnf needs; from 3.4.0 on the repository
    # directories no longer serve the superseded Mellanox key at all.
    cat > /etc/yum.repos.d/doca.repo <<EOF
[doca]
name=NVIDIA DOCA $DOCA_VERSION
baseurl=$DOCA_URL
enabled=1
gpgcheck=1
gpgkey=$_cudaq_realtime_doca_key
EOF
    retry dnf -y makecache
  else
    echo "No supported package manager to register the DOCA repository with." >&2
    return 1
  fi
}

# Install the Holoscan SDK matching the CUDA toolkit in use, from the redist
# archive rather than from apt, the way realtime/docker/assets.Dockerfile
# already installs it on RHEL. The archive carries its own dependencies, so it
# neither pulls in the Ubuntu packages that conflict with a container's
# Mellanox OFED -- which is what the apt path needed a dependency-forced dpkg
# install to work around -- nor ties the version to what a distro repository
# happens to be serving.
cudaq_realtime_install_holoscan() {
  _cudaq_realtime_holoscan_cuda_major=$(cudaq_realtime_cuda_major) || return 1
  _cudaq_realtime_holoscan_arch=$(uname -m)
  case "$_cudaq_realtime_holoscan_arch" in
    aarch64 | arm64) _cudaq_realtime_holoscan_arch=sbsa ;;
    *) _cudaq_realtime_holoscan_arch=x86_64 ;;
  esac
  _cudaq_realtime_holoscan_archive="holoscan-linux-$_cudaq_realtime_holoscan_arch-${HOLOSCAN_SDK_VERSION}_cuda$_cudaq_realtime_holoscan_cuda_major-archive.tar.xz"
  _cudaq_realtime_holoscan_url="https://developer.download.nvidia.com/compute/holoscan/redist/holoscan/linux-$_cudaq_realtime_holoscan_arch/$_cudaq_realtime_holoscan_archive"

  echo "Installing Holoscan SDK $HOLOSCAN_SDK_VERSION from $_cudaq_realtime_holoscan_url"
  _cudaq_realtime_holoscan_tmp=$(mktemp -d)
  # Downloaded whole before it is unpacked, so a truncated transfer costs a
  # retry rather than leaving a half-populated prefix behind.
  # The archive stores most entries as 0700/0600 under its packager's uid, and
  # tar run as root reproduces both, leaving the SDK readable by root alone: an
  # unprivileged build then fails to find even fmt/format.h. Hence the chmod.
  retry cudaq_realtime_download "$_cudaq_realtime_holoscan_url" \
    "$_cudaq_realtime_holoscan_tmp/holoscan.tar.xz" &&
    mkdir -p "$HOLOSCAN_SDK_INSTALL_PREFIX" &&
    tar xf "$_cudaq_realtime_holoscan_tmp/holoscan.tar.xz" \
      --strip-components 1 --no-same-owner -C "$HOLOSCAN_SDK_INSTALL_PREFIX" &&
    chmod -R a+rX "$HOLOSCAN_SDK_INSTALL_PREFIX"
  _cudaq_realtime_holoscan_status=$?
  rm -rf "$_cudaq_realtime_holoscan_tmp"
  return $_cudaq_realtime_holoscan_status
}

# Fail early if DOCA or the Holoscan SDK did not land where HSB expects them.
cudaq_realtime_verify_sdks() {
  if [ ! -d /opt/mellanox/doca/include ]; then
    echo "ERROR: DOCA SDK installation failed" >&2
    return 1
  fi
  if [ ! -d "$HOLOSCAN_SDK_INSTALL_PREFIX/include" ]; then
    echo "ERROR: Holoscan SDK installation failed" >&2
    return 1
  fi
}

# Apply the patches in CUDAQ_REALTIME_HSB_PATCH_DIR to the HSB tree at
# $HSB_ROOT, in name order. Any patch that does not apply fails the build rather
# than leaving HSB silently unpatched -- including one the tree already
# contains, which is reported as such: it means the pinned ref has caught up
# and the patch must be deleted, not carried forward. A missing directory means
# there are no patches: git does not keep an empty realtime/patches/hsb.
cudaq_realtime_patch_hsb() {
  if [ -z "$CUDAQ_REALTIME_HSB_PATCH_DIR" ]; then
    echo "CUDAQ_REALTIME_HSB_PATCH_DIR is empty, building HSB unpatched."
    return 0
  fi
  if [ ! -d "$CUDAQ_REALTIME_HSB_PATCH_DIR" ]; then
    echo "No HSB patches to apply: $CUDAQ_REALTIME_HSB_PATCH_DIR does not exist."
    return 0
  fi
  local patch
  for patch in "$CUDAQ_REALTIME_HSB_PATCH_DIR"/*.patch; do
    [ -e "$patch" ] || continue
    if git -C "$HSB_ROOT" apply --check "$patch" 2>/dev/null; then
      git -C "$HSB_ROOT" apply "$patch" || return 1
      echo "Applied HSB patch $(basename "$patch")"
    elif git -C "$HSB_ROOT" apply --reverse --check "$patch" 2>/dev/null; then
      echo "ERROR: HSB $CUDAQ_REALTIME_HSB_REF already contains $(basename "$patch"); delete it from $CUDAQ_REALTIME_HSB_PATCH_DIR" >&2
      return 1
    else
      echo "ERROR: HSB patch $(basename "$patch") does not apply to $CUDAQ_REALTIME_HSB_REF" >&2
      return 1
    fi
  done
}

# Clone and build the Holoscan Sensor Bridge libraries CUDA-Q Realtime links
# against. HSB_ROOT selects the source tree (default /tmp/holoscan-sensor-bridge)
# and the build lands in $HSB_ROOT/build; callers pass both to CMake through
# HOLOSCAN_SENSOR_BRIDGE_SOURCE_DIR and HOLOSCAN_SENSOR_BRIDGE_BUILD_DIR.
# Set CUDAQ_REALTIME_HSB_STRIP_OPERATORS=1 to drop the operators CUDA-Q Realtime
# does not use.
cudaq_realtime_build_hsb() {
  export HSB_ROOT="${HSB_ROOT:-/tmp/holoscan-sensor-bridge}"
  export HSB_BUILD="${HSB_ROOT}/build"

  CUDA_NATIVE_ARCH=$(cudaq_realtime_cuda_native_arch) || return 1
  export CUDA_NATIVE_ARCH
  echo "Building holoscan-sensor-bridge $CUDAQ_REALTIME_HSB_REF for CUDA_NATIVE_ARCH=$CUDA_NATIVE_ARCH"

  rm -rf "$HSB_ROOT"
  git clone --depth 1 --branch "$CUDAQ_REALTIME_HSB_REF" \
    "$CUDAQ_REALTIME_HSB_REPO" "$HSB_ROOT"
  cudaq_realtime_patch_hsb || return 1

  # The CUDA-free HololinkRoce leaf exports its package during configure, but
  # no target below depends on it, so name it explicitly when the ref has it.
  local hololink_roce_targets=()
  if [ -d "$HSB_ROOT/src/hololink/transport/roce" ]; then
    hololink_roce_targets=(hololink_transport_roce)
  fi

  if [ "${CUDAQ_REALTIME_HSB_STRIP_OPERATORS:-0}" = 1 ]; then
    # Strip operators we don't need to avoid configure failures from missing deps
    sed -i '/add_subdirectory(audio_packetizer)/d; /add_subdirectory(compute_crc)/d;
            /add_subdirectory(csi_to_bayer)/d; /add_subdirectory(image_processor)/d;
            /add_subdirectory(iq_dec)/d; /add_subdirectory(iq_enc)/d;
            /add_subdirectory(linux_coe_receiver)/d; /add_subdirectory(linux_receiver)/d;
            /add_subdirectory(packed_format_converter)/d; /add_subdirectory(sub_frame_combiner)/d;
            /add_subdirectory(udp_transmitter)/d; /add_subdirectory(emulator)/d;
            /add_subdirectory(sig_gen)/d; /add_subdirectory(sig_viewer)/d' \
      "$HSB_ROOT/src/hololink/operators/CMakeLists.txt"
  fi

  # HSB ignores CUDA_NATIVE_ARCH and otherwise falls back to "native", which
  # without a visible GPU (docker build, CI) compiles for nvcc's default sm_75:
  # its GPU RoCE send path then runs but never reaches the wire.
  cmake -G Ninja -S "$HSB_ROOT" -B "$HSB_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_NATIVE_ARCH" \
    -DHOLOLINK_BUILD_ONLY_NATIVE=OFF \
    -DHOLOLINK_BUILD_PYTHON=OFF \
    -DHOLOLINK_BUILD_TESTS=OFF \
    -DHOLOLINK_BUILD_TOOLS=OFF \
    -DHOLOLINK_BUILD_EXAMPLES=OFF \
    -DHOLOLINK_BUILD_EMULATOR=OFF
  cmake --build "$HSB_BUILD" \
    --target roce_receiver gpu_roce_transceiver hololink_core \
    "${hololink_roce_targets[@]}"
  echo "holoscan-sensor-bridge built at $HSB_BUILD"
}

# Apply the patches in CUDAQ_REALTIME_DAQIRI_PATCH_DIR to the daqiri tree at
# $DAQIRI_ROOT, in name order, with the same rules as cudaq_realtime_patch_hsb:
# a patch that does not apply, or that the pinned commit already contains,
# fails the build.
cudaq_realtime_patch_daqiri() {
  if [ -z "$CUDAQ_REALTIME_DAQIRI_PATCH_DIR" ] ||
     [ ! -d "$CUDAQ_REALTIME_DAQIRI_PATCH_DIR" ]; then
    echo "No daqiri patches to apply."
    return 0
  fi
  local patch
  for patch in "$CUDAQ_REALTIME_DAQIRI_PATCH_DIR"/*.patch; do
    [ -e "$patch" ] || continue
    if git -C "$DAQIRI_ROOT" apply --check "$patch" 2>/dev/null; then
      git -C "$DAQIRI_ROOT" apply "$patch" || return 1
      echo "Applied daqiri patch $(basename "$patch")"
    elif git -C "$DAQIRI_ROOT" apply --reverse --check "$patch" 2>/dev/null; then
      echo "ERROR: daqiri $CUDAQ_REALTIME_DAQIRI_REF already contains $(basename "$patch"); delete it from $CUDAQ_REALTIME_DAQIRI_PATCH_DIR" >&2
      return 1
    else
      echo "ERROR: daqiri patch $(basename "$patch") does not apply to $CUDAQ_REALTIME_DAQIRI_REF" >&2
      return 1
    fi
  done
}

# Fetch daqiri at CUDAQ_REALTIME_DAQIRI_REF into $DAQIRI_ROOT (default
# /tmp/daqiri), patch it, and install its ibverbs engines (raw Ethernet and
# RDMA) as static libraries into $DAQIRI_INSTALL_DIR (default
# $DAQIRI_ROOT/install), which callers pass to CMake as DAQIRI_INSTALL_DIR. The
# daqiri bridge provider links them in, so nothing of daqiri is needed at run
# time beyond rdma-core. Needs libibverbs-dev, librdmacm-dev and libnuma-dev.
cudaq_realtime_build_daqiri() {
  export DAQIRI_ROOT="${DAQIRI_ROOT:-/tmp/daqiri}"
  export DAQIRI_INSTALL_DIR="${DAQIRI_INSTALL_DIR:-$DAQIRI_ROOT/install}"
  local daqiri_build="$DAQIRI_ROOT/build"

  CUDA_NATIVE_ARCH=$(cudaq_realtime_cuda_native_arch) || return 1
  export CUDA_NATIVE_ARCH
  echo "Building daqiri $CUDAQ_REALTIME_DAQIRI_REF for CUDA_NATIVE_ARCH=$CUDA_NATIVE_ARCH"

  # A commit, so init and fetch it rather than clone a branch.
  rm -rf "$DAQIRI_ROOT"
  git init -q "$DAQIRI_ROOT" &&
    git -C "$DAQIRI_ROOT" remote add origin "$CUDAQ_REALTIME_DAQIRI_REPO" &&
    retry git -C "$DAQIRI_ROOT" fetch -q --depth 1 origin "$CUDAQ_REALTIME_DAQIRI_REF" &&
    git -C "$DAQIRI_ROOT" checkout -q --detach FETCH_HEAD || return 1
  cudaq_realtime_patch_daqiri || return 1

  # Static and position-independent: linked into the provider's shared
  # library. No DPDK, examples, applications, Python bindings or tests.
  cmake -G Ninja -S "$DAQIRI_ROOT" -B "$daqiri_build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_NATIVE_ARCH" \
    -DCMAKE_INSTALL_PREFIX="$DAQIRI_INSTALL_DIR" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_TESTING=OFF \
    -DDAQIRI_ENGINE=ibverbs \
    -DDAQIRI_BUILD_EXAMPLES=OFF \
    -DDAQIRI_BUILD_APPLICATIONS=OFF \
    -DDAQIRI_BUILD_PYTHON=OFF || return 1
  cmake --build "$daqiri_build" --target install || return 1

  # The commit the provider reports (e.g. 865f1c9, or 865f1c9+patches).
  local daqiri_version
  daqiri_version=$(git -C "$DAQIRI_ROOT" rev-parse --short HEAD) || return 1
  if [ -n "$(git -C "$DAQIRI_ROOT" status --porcelain --untracked-files=no)" ]; then
    daqiri_version="$daqiri_version+patches"
  fi
  printf '%s\n' "$daqiri_version" > "$DAQIRI_INSTALL_DIR/cudaq-realtime-daqiri-version"
  echo "daqiri $daqiri_version installed at $DAQIRI_INSTALL_DIR"
}
