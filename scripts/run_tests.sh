#!/bin/bash

# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# Run CUDA-Q test suite (ctest + llvm-lit)
# Used by both Linux and macOS CI, and for local development.
#
# Usage: bash scripts/run_tests.sh [-v] [-B build_dir] [-j num_jobs]
#                                  [-t suites] [-s shard/shards]
#
# -t takes a comma-separated subset of: ctest, lit, runtime, targettests,
#    pymlir, interop (default: all).
# -s runs only shard N of M of the targettests suite, e.g. -s 2/3.
#
# Note: GPU tests will fail gracefully on macOS (no CUDA available)

this_file_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$this_file_dir/set_env_defaults.sh"

build_dir="build"
verbose=""
num_jobs=""
suites="ctest,lit,runtime,targettests,pymlir,interop"
shard_args=""

while getopts ":vB:j:t:s:" opt; do
  case $opt in
    v) verbose="-v" ;;
    B) build_dir="$OPTARG" ;;
    j) num_jobs="$OPTARG" ;;
    t) suites="$OPTARG" ;;
    s)
      if ! [[ "$OPTARG" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] ||
         [ "${BASH_REMATCH[1]}" -gt "${BASH_REMATCH[2]}" ]; then
        echo "::error::-s requires shard/shards with shard <= shards, got: $OPTARG"
        exit 1
      fi
      shard_args="--run-shard ${BASH_REMATCH[1]} --num-shards ${BASH_REMATCH[2]}"
      ;;
    :)
      echo "::error::Option -$OPTARG requires an argument"
      exit 1
      ;;
    \?)
      echo "::error::Invalid option: -$OPTARG"
      exit 1
      ;;
  esac
done

# Verify required environment variables
if [ -z "${LLVM_INSTALL_PREFIX:-}" ]; then
  echo "::error::LLVM_INSTALL_PREFIX is not set"
  exit 1
fi

status_sum=0

# True if suite $1 was selected with -t.
want() { [[ ",$suites," == *",$1,"* ]]; }

for suite in ${suites//,/ }; do
  case $suite in
    ctest|lit|runtime|targettests|pymlir|interop) ;;
    *)
      echo "::error::Unknown suite '$suite' in -t"
      exit 1
      ;;
  esac
done

# Set PYTHONPATH to find the built cudaq module
export PYTHONPATH="$build_dir/python:${PYTHONPATH:-}"

# Determine number of parallel jobs (use all available CPUs unless -j is set)
if [ "$(uname)" = "Darwin" ]; then
  max_jobs=$(sysctl -n hw.ncpu)
else
  # nproc would return OMP_NUM_THREADS if set, which defeats our purpose.
  # Unset OMP_NUM_THREADS and OMP_THREAD_LIMIT to get the real number of cores.
  max_jobs=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc --all)
fi
if [ -n "$num_jobs" ]; then
  if ! [[ "$num_jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "::error::-j requires a positive integer, got: $num_jobs"
    exit 1
  fi
  # Allow some oversubscription to 2 * max_jobs
  if [ "$num_jobs" -gt $((2 * max_jobs)) ]; then
    num_jobs=$((2 * max_jobs))
  fi
else
  num_jobs=$max_jobs
fi
if [ "$num_jobs" -lt 1 ]; then num_jobs=1; fi

# Thread budget to avoid OpenMP oversubscription.
# OpenMP-parallel tests (qpp, dm simulators) each use OMP_NUM_THREADS cores.
# For ctest, the PROCESSORS property handles scheduling for a given -j $num_jobs.
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  omp_from_caller=false
  if [ "$num_jobs" -le 4 ]; then
    omp_threads=1
    parallel_jobs=$num_jobs
  else
    omp_threads=2
    parallel_jobs=$((num_jobs / omp_threads))
  fi
  export OMP_NUM_THREADS=$omp_threads
else
  omp_from_caller=true
  omp_threads=$OMP_NUM_THREADS
  parallel_jobs=$((num_jobs / omp_threads))
  if [ "$parallel_jobs" -lt 1 ]; then parallel_jobs=1; fi
fi
echo "Thread budget: $parallel_jobs parallel jobs x $omp_threads OMP threads (${num_jobs} cores)"

# These lit suites are dominated by single-threaded nvq++ compilation, so one
# thread across every core beats $omp_threads threads across half of them.
if [ "$omp_from_caller" = true ]; then
  lit_jobs=$parallel_jobs
  lit_omp=$omp_threads
else
  lit_jobs=$num_jobs
  lit_omp=1
fi
echo "lit budget: $lit_jobs parallel jobs x $lit_omp OMP threads"

# Detect GPU availability for ctest label filtering. Query the device
# list rather than the nvidia-smi header, whose format varies by driver.
gpu_excludes=""
if [ "$(uname)" = "Darwin" ]; then
  gpu_excludes="--label-exclude gpu_required"
elif ! gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || [ -z "$gpus" ]; then
  gpu_excludes="--label-exclude gpu_required"
fi

# 1. CTest: all gtest tests in parallel.
# Exclude lit test suites from ctest -- they are run individually below.
# Keep ctest-cudaq-unit in this pass; it wraps gtest-based cudaq/unittests.
# GPU tests serialize automatically via RESOURCE_LOCK "gpu" in CMakeLists.txt.
# On machines without a GPU, $gpu_excludes skips gpu_required tests.
if want ctest; then
  echo "=== Running ctest ==="
  ctest --output-on-failure --test-dir "$build_dir" -j "$num_jobs" \
    -E "^(ctest-cudaq|ctest-targettests|ctest-runtime|pycudaq-mlir)$" $gpu_excludes
  ctest_status=$?
  if [ $ctest_status -ne 0 ]; then
    echo "::error::ctest failed with status $ctest_status"
    status_sum=$((status_sum + 1))
  fi
fi

# 2. Main lit tests
if want lit; then
  echo "=== Running llvm-lit (build/cudaq/test) ==="
  "$LLVM_INSTALL_PREFIX/bin/llvm-lit" $verbose --time-tests -j "$num_jobs" \
    --param cudaq_site_config="$build_dir/cudaq/test/lit.site.cfg.py" \
    "$build_dir/cudaq/test"
  lit_status=$?
  if [ $lit_status -ne 0 ]; then
    echo "::error::llvm-lit (build/cudaq/test) failed with status $lit_status"
    status_sum=$((status_sum + 1))
  fi
fi

# 3. Runtime tests
if want runtime; then
  echo "=== Running llvm-lit (build/runtime/test) ==="
  OMP_NUM_THREADS=$lit_omp "$LLVM_INSTALL_PREFIX/bin/llvm-lit" $verbose --time-tests -j "$lit_jobs" \
    --param cudaq_site_config="$build_dir/runtime/test/lit.site.cfg.py" \
    "$build_dir/runtime/test"
  runtime_status=$?
  if [ $runtime_status -ne 0 ]; then
    echo "::error::llvm-lit (build/runtime/test) failed with status $runtime_status"
    status_sum=$((status_sum + 1))
  fi
fi

# 4. Target tests
if want targettests; then
  echo "=== Running llvm-lit (build/targettests) ==="
  OMP_NUM_THREADS=$lit_omp "$LLVM_INSTALL_PREFIX/bin/llvm-lit" $verbose --time-tests -j "$lit_jobs" \
    $shard_args \
    --param cudaq_site_config="$build_dir/targettests/lit.site.cfg.py" \
    "$build_dir/targettests"
  targ_status=$?
  if [ $targ_status -ne 0 ]; then
    echo "::error::llvm-lit (targettests) failed with status $targ_status"
    status_sum=$((status_sum + 1))
  fi
fi

# 5. Python MLIR tests
if want pymlir; then
  echo "=== Running llvm-lit (python/tests/mlir) ==="
  OMP_NUM_THREADS=$lit_omp "$LLVM_INSTALL_PREFIX/bin/llvm-lit" $verbose --time-tests -j "$lit_jobs" \
    --param cudaq_site_config="$build_dir/python/tests/mlir/lit.site.cfg.py" \
    "$build_dir/python/tests/mlir"
  pymlir_status=$?
  if [ $pymlir_status -ne 0 ]; then
    echo "::error::llvm-lit (python/tests/mlir) failed with status $pymlir_status"
    status_sum=$((status_sum + 1))
  fi
fi

# 6. Python interop tests
if want interop; then
  echo "=== Running pytest (interop tests) ==="
  python3 -m pytest $verbose --durations=0 "$build_dir/python/tests/interop/"
  pytest_status=$?
  if [ $pytest_status -ne 0 ]; then
    echo "::error::pytest (interop tests) failed with status $pytest_status"
    status_sum=$((status_sum + 1))
  fi
fi

exit $((status_sum > 0 ? 1 : 0))
