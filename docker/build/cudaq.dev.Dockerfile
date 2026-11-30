# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Usage:
# Build from the repo root with
#   docker build -t nvidia/cuda-quantum-dev:latest -f docker/build/cudaq.dev.Dockerfile .
#
# If a custom base image is used, then that image (i.e. the build environment) must 
# 1) have all the necessary build dependendencies installed
# 2) define the LLVM_INSTALL_PREFIX environment variable indicating where the 
#    the LLVM binaries that CUDA-Q depends on are installed
# 3) set the CC and CXX environment variable to use the same compiler toolchain
#    as the LLVM dependencies have been built with.

ARG base_image=ghcr.io/nvidia/cuda-quantum-devcontainer:cu12.6-gcc12-main
ARG qdmi_sdk=no-qdmi-sdk
# Default empty stage for ccache data. CI overrides this with
# --build-context ccache-data=<path> to inject a pre-populated cache,
# while the devcontainer builds get the scratch as a noop.
FROM scratch AS ccache-data
# Default empty stage for prebuilt wheels of the Logical test dependencies. CI
# overrides this with --build-context test-wheelhouse=<path> (see test-wheels).
FROM scratch AS test-wheelhouse
# Build the optional SDK separately so CUDA-Q uses only its installed C interface.
FROM ${base_image} AS build-mqt-core
RUN apt-get update && apt-get install -y --no-install-recommends curl
ARG mqt_core_revision=4c73b40a6a72f012b01d53b82c903cd87bb2343b
RUN git clone --filter=blob:none --no-checkout https://github.com/munich-quantum-toolkit/core.git /tmp/mqt-core && \
    git -C /tmp/mqt-core checkout --detach "$mqt_core_revision" && \
    cmake -S /tmp/mqt-core -B /tmp/mqt-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DDEPLOY=ON \
        -DCMAKE_INSTALL_PREFIX=/opt/mqt-core -DCMAKE_INSTALL_LIBDIR=lib \
        -DBUILD_MQT_CORE_TESTS=OFF -DBUILD_MQT_CORE_QDMI_COMPILER=ON && \
    cmake --build /tmp/mqt-build --target mqt-core mqt-core-qdmi-compiler \
        mqt-core-qdmi-ddsim-device mqt-core-qdmi-sc-device && \
    cmake --install /tmp/mqt-build --component mqt-core_Runtime && \
    cmake --install /tmp/mqt-build --component qdmi_Development

FROM scratch AS pinned-qdmi-sdk
COPY --from=build-mqt-core /opt/mqt-core/ /
FROM scratch AS no-qdmi-sdk
FROM ${qdmi_sdk} AS mqt-core-sdk
FROM $base_image AS devbuild

ENV CUDAQ_REPO_ROOT=/workspaces/cuda-quantum
ENV CUDAQ_INSTALL_PREFIX=/usr/local/cudaq
COPY --from=mqt-core-sdk / /usr/local/cudaq/
ENV PATH="$CUDAQ_INSTALL_PREFIX/bin:${PATH}"
ENV PYTHONPATH="$CUDAQ_INSTALL_PREFIX:${PYTHONPATH}"

# Install MPI before ADD so this layer is cached across source changes.
# mpich or openmpi
ARG mpi=
RUN if [ -n "$mpi" ]; \
    then \
        if [ ! -z "$MPI_PATH" ]; then \
            echo "Using a base image with MPI is not supported when passing a 'mpi' build argument." && exit 1; \
        else \
			apt update && apt install -y lib$mpi-dev ; \
		fi \
    fi

ARG workspace=.
ARG destination="$CUDAQ_REPO_ROOT"
ADD "$workspace" "$destination"
WORKDIR "$destination"

# Configuring a base image that contains the necessary dependencies for GPU
# accelerated components and passing a build argument 
#   install="CMAKE_BUILD_TYPE=Release CUDA_QUANTUM_VERSION=latest"
# creates a dev image that can be used as argument to docker/release/cudaq.Dockerfile
# to create the released cuda-quantum image.
ARG install=
ARG cudaq_enable_projects=
ARG git_source_sha=xxxxxxxx
ENV CCACHE_DIR=/root/.ccache
# Capped here, not by ccache-setup: that configures the runner host, which the
# build never sees. One build's working set is ~535 MiB.
ENV CCACHE_MAXSIZE=2G
ENV CCACHE_BASEDIR="$CUDAQ_REPO_ROOT"
ENV CCACHE_SLOPPINESS=include_file_mtime,include_file_ctime,time_macros,pch_defines
ENV CCACHE_COMPILERCHECK=content
ENV CCACHE_LOGFILE=/root/.ccache/ccache.log
RUN --mount=from=ccache-data,target=/tmp/ccache-import,rw \
    if [ -d /tmp/ccache-import ] && [ "$(ls -A /tmp/ccache-import 2>/dev/null)" ]; then \
        echo "Importing ccache data..." && \
        mkdir -p /root/.ccache && cp -a /tmp/ccache-import/. /root/.ccache/ && \
        ccache -s 2>/dev/null || true && \
        ccache -z 2>/dev/null || true && \
        find /root/.ccache -type f | wc -l | tr -d ' ' > /root/.ccache/_restore_file_count.txt; \
    else \
        echo "No ccache data injected using empty scratch stage." && \
        mkdir -p /root/.ccache; \
    fi

# Build core CUDA-Q first, tests in a separate layer below (test
# binaries are much larger and would otherwise bloat one layer).
RUN if [ -n "$install" ]; then \
        install=`echo $install | xargs` && export $install; \
        cudaq_cmake_args=(-DCUDAQ_TEST_OMP_SLOTS=2); \
        if [ -n "$cudaq_enable_projects" ]; then \
            cudaq_cmake_args+=("-DCUDAQ_ENABLE_PROJECTS=$cudaq_enable_projects"); \
        fi; \
        if [ -f "$CUDAQ_INSTALL_PREFIX/include/mqt-core/qdmi/Compiler.h" ]; then \
            cudaq_cmake_args+=("-DCUDAQ_ENABLE_QDMI_BACKEND=ON" "-DCMAKE_PREFIX_PATH=$CUDAQ_INSTALL_PREFIX"); \
        fi; \
        CUDAQ_BUILD_TESTS=FALSE bash scripts/build_cudaq.sh -v -- "${cudaq_cmake_args[@]}" || exit 1; \
    fi

# Add tests incrementally (-i) on top of the already-built core.
# Skipped for any CMake false constant (FALSE, OFF, NO, N, 0), any case.
RUN if [ -n "$install" ]; then \
        install=`echo $install | xargs` && export $install; \
        if ! echo "${CUDAQ_BUILD_TESTS:-TRUE}" | grep -qiE '^(false|off|no|n|0)$'; then \
            cudaq_cmake_args=(-DCUDAQ_TEST_OMP_SLOTS=2); \
            if [ -n "$cudaq_enable_projects" ]; then \
                cudaq_cmake_args+=("-DCUDAQ_ENABLE_PROJECTS=$cudaq_enable_projects"); \
            fi; \
            CUDAQ_BUILD_TESTS=TRUE bash scripts/build_cudaq.sh -v -i -- "${cudaq_cmake_args[@]}" || exit 1; \
        fi; \
    fi

RUN if [ -n "$install" ]; then \
        expected_prefix=$CUDAQ_INSTALL_PREFIX; \
        install=`echo $install | xargs` && export $install; \
        if [ "$CUDAQ_INSTALL_PREFIX" != "$expected_prefix" ]; then \
            mkdir -p "$expected_prefix"; \
            mv "$CUDAQ_INSTALL_PREFIX"/* "$expected_prefix"; \
            rmdir "$CUDAQ_INSTALL_PREFIX"; \
        fi; \
        echo "source-sha: $git_source_sha" > "$CUDAQ_INSTALL_PREFIX/build_info.txt"; \
    fi && \
    echo "=== ccache stats ===" && (ccache -s 2>/dev/null || true) && \
    (ccache --print-stats 2>/dev/null || ccache -s 2>/dev/null) > /root/.ccache/_build_stats.txt

# CI test stages. Build with --target test or --target test-mpi to run
# tests inside BuildKit without exporting the image. The run_tests arg
# defaults to false so non-CI builds skip these stages entirely.
FROM devbuild AS test
ARG run_tests=false
RUN if [ "$run_tests" = "true" ]; then \
        cd $CUDAQ_REPO_ROOT && \
        python3 -m pip install -r requirements-tests-backend.txt --break-system-packages && \
        bash scripts/run_tests.sh -v && \
        if [ -f "$CUDAQ_INSTALL_PREFIX/lib/libcudaq-qdmi-qpu.so" ]; then \
            python3 -m pip install iqm-qdmi==1.6.1 --break-system-packages && \
            export PYTHONPATH="build/python:${PYTHONPATH}" && \
            python3 -c 'import cudaq, iqm.qdmi, iqm.iqm_client; assert cudaq.has_target("qdmi")' && \
            python3 -m pytest -v python/tests/backends/test_IQM.py::test_qdmi_iqm_async_recovery; \
        fi; \
    fi

FROM test AS test-mpi
ARG run_tests=false
ARG mpi=
RUN if [ "$run_tests" = "true" ] && [ -n "$mpi" ]; then \
        has_ompiinfo=$(which ompi_info || true) && \
        if [ -n "$has_ompiinfo" ]; then \
            export MPI_PATH="/usr/lib/$(uname -m)-linux-gnu/openmpi/"; \
        else \
            export MPI_PATH="/usr/lib/$(uname -m)-linux-gnu/mpich/"; \
        fi && \
        source $CUDAQ_INSTALL_PREFIX/distributed_interfaces/activate_custom_mpi.sh && \
        cd $CUDAQ_REPO_ROOT && \
        ctest --test-dir build -R MPIApiTest -V; \
    fi

# CI stages for cudaq.logical (preview/logical). Both start from the freshly
# built devbuild and only run when run_tests=true. They are independent: each
# builds Logical one way into its own layer, so one never sees the other's
# files in the CUDA-Q installation prefix.
#
# qlx-python-tests is one long pytest process, slow on Debug builds on loaded
# runners; PYTEST_ADDOPTS makes pytest use xdist (workers capped as in
# test_in_devenv.yml to bound memory).
#
# Out-of-tree: configure Logical against the CUDA-Q *installation*, with the
# toolchain audit on, then run its ctest suite.
FROM devbuild AS test-logical
ARG run_tests=false
ARG install=
RUN --mount=from=test-wheelhouse,target=/wheelhouse \
    if [ "$run_tests" = "true" ] && [ -n "$install" ]; then \
        install=`echo $install | xargs` && export $install; \
        cd $CUDAQ_REPO_ROOT && \
        python3 -m pip install --find-links /wheelhouse -r preview/logical/requirements-test.txt --break-system-packages && \
        QLX_VERIFY_TOOLCHAIN=ON bash scripts/build_cudaq.sh -v -I -L || exit 1; \
        ctest_listing="$(ctest --test-dir build/preview/logical -N)" && \
        echo "$ctest_listing" && \
        grep -q 'qlx-filecheck-tests' <<< "$ctest_listing" || \
            { echo "qlx-filecheck-tests is not registered; lit/FileCheck missing at configure time." >&2; exit 1; }; \
        PYTEST_ADDOPTS="-n $(( ($(nproc) + 1) / 2 ))" OMP_NUM_THREADS=1 \
            ctest --test-dir build/preview/logical --output-on-failure -j "$(nproc)" || exit 1; \
    fi

# In-tree: reconfigure the CUDA-Q build with -DCUDAQ_ENABLE_LOGICAL=ON on top of
# the existing build tree, then run Logical's ctest suite from it.
FROM devbuild AS test-logical-intree
ARG run_tests=false
ARG install=
RUN --mount=from=test-wheelhouse,target=/wheelhouse \
    if [ "$run_tests" = "true" ] && [ -n "$install" ]; then \
        install=`echo $install | xargs` && export $install; \
        cd $CUDAQ_REPO_ROOT && \
        python3 -m pip install --find-links /wheelhouse -r preview/logical/requirements-test.txt --break-system-packages && \
        CUDAQ_BUILD_TESTS=FALSE bash scripts/build_cudaq.sh -v -i -- \
            -DCUDAQ_TEST_OMP_SLOTS=2 -DCUDAQ_ENABLE_LOGICAL=ON || exit 1; \
        PYTEST_ADDOPTS="-n $(( ($(nproc) + 1) / 2 ))" OMP_NUM_THREADS=1 \
            ctest --test-dir build -R '^qlx-' --output-on-failure -j "$(nproc)" || exit 1; \
    fi

# PyPI ships no aarch64 wheel of stim, so pip compiles it (~8 min) in each of the
# two stages above. CI builds the wheels once with
#   --target test-wheels-export --output type=local,dest=<path>
# keeps them in the Actions cache, and passes them back as test-wheelhouse.
FROM $base_image AS test-wheels
COPY preview/logical/requirements-test.txt /tmp/requirements-test.txt
RUN python3 -m pip wheel --no-deps -r /tmp/requirements-test.txt -w /wheelhouse

FROM scratch AS test-wheels-export
COPY --from=test-wheels /wheelhouse /

# CI coverage stage. Build with --target coverage to generate code
# coverage inside BuildKit. The run_coverage arg defaults to false
# so non-CI builds skip this stage entirely.
FROM devbuild AS coverage
ARG run_coverage=false
RUN if [ "$run_coverage" = "true" ]; then \
        cd $CUDAQ_REPO_ROOT && \
        bash scripts/generate_cc.sh -v -c -p; \
    fi

FROM scratch AS coverage-export
COPY --from=coverage /workspaces/cuda-quantum/build/ccoverage/coverage.txt /coverage.txt
COPY --from=coverage /workspaces/cuda-quantum/build/pycoverage/coverage.xml /coverage.xml

# Export ccache data so CI can extract it for persistence.
# Tar inside the container to export a single file instead of thousands of
# small ccache entries. This avoids pathological slowness in BuildKit's
# per-file gRPC export through the docker-container driver.
# Build with --target ccache-export --output type=local,dest=/tmp/ccache-export
FROM devbuild AS ccache-tar
RUN tar cf /ccache.tar -C /root/.ccache .

FROM scratch AS ccache-export
COPY --from=ccache-tar /ccache.tar /

FROM devbuild
