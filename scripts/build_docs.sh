#!/bin/bash

# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# This scripts is used to generate html documentation using sphinx. 
# By default, this script only builds the code if this is needed to generate documentation.
# For Python documentation, this means that any changes to the doc comments in the Python
# source code are not automatically reflected in the docs when running this script.
# The -u argument allows to force a rebuild of the Python package such that changes become 
# visible in the generated docs.
#
# Usage:
# bash scripts/build_docs.sh
# -or-
# bash scripts/build_docs.sh -u python
# -or-
# bash scripts/build_docs.sh -L
# -or-
# CUDAQ_INSTALL_PREFIX=/cudaq/installation/path bash scripts/build_docs.sh -i -L
# -or-
# CUDAQ_INSTALL_PREFIX=/cudaq/installation/path/ bash scripts/build_docs.sh
# -or-
# DOCS_INSTALL_PREFIX=/path/to/put/docs/ CUDAQ_INSTALL_PREFIX=/cudaq/installation/path bash scripts/build_docs.sh
#
# The -i option selects an incremental build, as in build_cudaq.sh.
# It reuses the existing CMake configuration and installed Python package.
# Doxygen and Sphinx output is still rebuilt from scratch.
# It never calls build_cudaq.sh or changes the configured build type.
# Missing prerequisites cause an error instead of an automatic rebuild.
# Use -B /absolute/build/path to select an existing build directory.
#
# Prerequisites:
# All tools required to run this script are installed when using the dev container definition
# in this repository. If you are not using this dev container, you may need to install
# wget, unzip, make, flex, and bison (available via apt install) in addition to the requirements listed in the 
# $CUDAQ_REPO_ROOT/docs/requirements.txt file. The -L option additionally requires uv.

# The script prints the url to the index of the generated docs at the end. Open that url in
# the browser to preview the docs. If you are working within a dev container, you can use
# the Live Server extension in VS Code to view the docs in a Browser:
#   https://marketplace.visualstudio.com/items?itemName=ritwickdey.LiveServer
# After building the docs, go to the build/docs/sphinx directory, right click on index.html, and 
# select "Open With Live Server".

CUDAQ_INSTALL_PREFIX=${CUDAQ_INSTALL_PREFIX:-"$HOME/.cudaq"}
DOCS_INSTALL_PREFIX=${DOCS_INSTALL_PREFIX:-"$CUDAQ_INSTALL_PREFIX/docs"}
export PYTHONPATH="$CUDAQ_INSTALL_PREFIX:${PYTHONPATH}"

# Process command line arguments
force_update=""
build_logical=false
incremental_build=false
repo_root=$(git rev-parse --show-toplevel)
build_dir=${repo_root}/build

__optind__=$OPTIND
OPTIND=1
while getopts ":u:B:Li" opt; do
  case $opt in
    u) force_update="$OPTARG"
    ;;
    B) build_dir="$OPTARG"
    ;;
    L) build_logical=true
    ;;
    i) incremental_build=true
    ;;
    \?) echo "Invalid command line option -$OPTARG" >&2
    (return 0 2>/dev/null) && return 1 || exit 1
    ;;
  esac
done
OPTIND=$__optind__

if $incremental_build; then
    if [ -n "$force_update" ]; then
        echo "The -i option cannot be combined with -u." >&2
        (return 0 2>/dev/null) && return 1 || exit 1
    fi
    if [ ! -f "$build_dir/CMakeCache.txt" ]; then
        echo "The -i option requires an existing CMake build in $build_dir." >&2
        (return 0 2>/dev/null) && return 2 || exit 2
    fi
fi

# Need to know the top-level of the repo
working_dir=`pwd`
docs_exit_code=0 # updated in each step

# Make sure these are full path so that it doesn't matter where we use them
docs_build_output="$build_dir/docs"
sphinx_output_dir="$docs_build_output/sphinx"
doxygen_output_dir="$docs_build_output/doxygen"
dialect_output_dir="$docs_build_output/Dialects"
dialect_reference_names=(Quake CC QEC CodeGen)
build_compiler_developer_docs="${CUDAQ_BUILD_COMPILER_DEVELOPER_DOCS:-0}"
compiler_pass_reference_names=(Transforms CodeGenPasses)

# Check if the cudaq Python package is installed and if not, build and install it
build_include_dir="$build_dir/cudaq/include"
python3 -c "import cudaq" 2>/dev/null
cudaq_import_exit_code=$?
if [ ! "$cudaq_import_exit_code" -eq "0" ] || [ ! -d "$build_include_dir" ] || [ "${force_update,,}" = "python" ] || [ "${force_update,,}" = "py" ]; then
    if $incremental_build; then
        if [ ! "$cudaq_import_exit_code" -eq "0" ]; then
            echo "Cannot import cudaq. Set CUDAQ_INSTALL_PREFIX to the existing installation." >&2
        fi
        if [ ! -d "$build_include_dir" ]; then
            echo "Generated headers are missing: $build_include_dir." >&2
        fi
        echo "No rebuild was started." >&2
        (return 0 2>/dev/null) && return 2 || exit 2
    fi
    echo "Building cudaq package."
    CUDAQ_INSTALL_PREFIX="$CUDAQ_INSTALL_PREFIX" \
    CUDAQ_BUILD_TESTS=OFF \
    bash "$repo_root/scripts/build_cudaq.sh"
    cudaq_build_exit_code=$?

    python3 -c "import cudaq" 2>/dev/null
    if [ ! "$?" -eq "0" ] || [ ! "$cudaq_build_exit_code" -eq "0" ]; then
        echo "Failed to build and install the CUDA-Q Python package needed for docs generation."
        cd "$working_dir" && (return 0 2>/dev/null) && return 2 || exit 2
    else 
        echo "Python package has been installed in $CUDAQ_INSTALL_PREFIX."
        echo "You may need to add it to your PYTHONPATH to use it outside this script."
    fi
fi

# The parent docs directory also contains compiled documentation tests.
# Remove generated references so the checks below cannot accept stale files.
rm -rf "$sphinx_output_dir" "$doxygen_output_dir" "$dialect_output_dir" \
    "$docs_build_output/inventories"
for pass_reference_name in "${compiler_pass_reference_names[@]}"; do
    rm -f "$docs_build_output/$pass_reference_name.md"
done

# Extract documentation from tablegen files
mkdir -p "$build_dir" && cd "$build_dir" && mkdir -p logs
logs_dir=`pwd`/logs
if $incremental_build; then
    cmake --build . --target cudaq-doc 1>/dev/null
else
    cmake "$working_dir" 1>/dev/null && cmake --build . --target cudaq-doc 1>/dev/null
fi
cmake_exit_code=$?
if [ ! "$cmake_exit_code" -eq "0" ]; then
    echo "Failed to generate documentation from the cudaq-doc build target."
    echo "CMake exit code: $cmake_exit_code"
    docs_exit_code=10
elif [ "$build_compiler_developer_docs" = "1" ]; then
    for pass_reference_name in "${compiler_pass_reference_names[@]}"; do
        pass_reference_file="$docs_build_output/$pass_reference_name.md"
        if [ ! -f "$pass_reference_file" ]; then
            echo "Failed to generate the $pass_reference_name pass reference at $pass_reference_file."
            docs_exit_code=10
        fi
    done
    for dialect_name in "${dialect_reference_names[@]}"; do
        dialect_reference_file="$dialect_output_dir/$dialect_name.md"
        if [ ! -f "$dialect_reference_file" ]; then
            echo "Failed to generate the $dialect_name reference at $dialect_reference_file."
            docs_exit_code=10
        fi
    done
fi
if [ ! "$docs_exit_code" -eq "0" ]; then
    cd "$working_dir" && (return 0 2>/dev/null) && return $docs_exit_code || exit $docs_exit_code
fi

# Check if a new enough version of doxygen is installed, and otherwise build it from source
doxygen_version=`doxygen --version 2>/dev/null | grep -o '^1\.9\.[0-9]*' | cut -d ' ' -f 3`
doxygen_revision=`echo $doxygen_version | cut -d '.' -f 3`
if [ "$doxygen_version" = "" ] || [ "$doxygen_revision" -lt "7" ]; then
    echo "A suitable doxygen installation was not found."
    echo "Attempting to build one from source."
    mkdir -p "$build_dir/doxygen" && cd "$build_dir/doxygen"

    wget https://github.com/doxygen/doxygen/archive/9a5686aeebff882ebda518151bc5df9d757ea5f7.zip -q -O repo.zip
    (unzip repo.zip && mv doxygen* repo && rm repo.zip) 1> /dev/null
    echo "The progress of the build is being logged to $logs_dir/docstools_output.txt."

    (cmake -G "Unix Makefiles" repo -DCMAKE_INSTALL_PREFIX="$CUDAQ_INSTALL_PREFIX" \
        && cmake --build . --target install -j $(nproc) --config Release \
        && rm -rf repo) \
        2> "$logs_dir/docstools_error.txt" 1> "$logs_dir/docstools_output.txt"
    if [ ! "$?" -eq "0" ]; then
        echo "Build failed. The build logs can be found in the $logs_dir directory."
        echo "You may need to install the prerequisites listed in the comment at the top of this file."
        cd "$working_dir" && (return 0 2>/dev/null) && return 3 || exit 3
    else
        doxygen_exe="$CUDAQ_INSTALL_PREFIX/bin/doxygen"
    fi
else
    doxygen_exe=doxygen
fi

# Generate API documentation using Doxygen
echo "Generating XML documentation using Doxygen..."
mkdir -p "${doxygen_output_dir}"
sed 's@${DOXYGEN_OUTPUT_PREFIX}@'"${doxygen_output_dir}"'@' "$repo_root/docs/Doxyfile.in" | \
sed 's@${CUDAQ_BUILD_INCLUDE_DIR}@'"${build_include_dir}"'@' | \
sed 's@${CUDAQ_REPO_ROOT}@'"${repo_root}"'@' > "${doxygen_output_dir}/Doxyfile"
echo "Running doxygen in $PWD"
set -x
"$doxygen_exe" "${doxygen_output_dir}/Doxyfile" 2> "$logs_dir/doxygen_error.txt" 1> "$logs_dir/doxygen_output.txt"
doxygen_exit_code=$?
set +x
if [ ! "$doxygen_exit_code" -eq "0" ]; then
    cat "$logs_dir/doxygen_output.txt" "$logs_dir/doxygen_error.txt"
    echo "Failed to generate documentation using doxygen."
    echo "Doxygen exit code: $doxygen_exit_code"
    docs_exit_code=11
fi

# Create Python readme from template
echo "Creating README.md for cudaq package"
package_name=cudaq
cuda_version_requirement="12.x or 13.x"
cuda_version_conda=12.4.0 # only used as example in the install script
deprecation_notice=""
cat "$repo_root/python/README.md.in" > "$repo_root/python/README.md"
for variable in package_name cuda_version_requirement cuda_version_conda deprecation_notice; do
    sed -i "s/.{{[ ]*$variable[ ]*}}/${!variable}/g" "$repo_root/python/README.md"
done
if [ -n "$(cat "$repo_root/python/README.md" | grep -e '.{{.*}}')" ]; then 
    echo "Incomplete template substitutions in README."
    docs_exit_code=1
fi

echo "Building CUDA-Q documentation using Sphinx..."
cd "$repo_root/docs"

# Run staging and Sphinx in a subshell so the EXIT trap also works when this
# script is sourced.
build_sphinx_docs() (
    cleanup_staged_docs() {
        rm -rf "$repo_root/docs/sphinx/_doxygen/"
        rm -rf "$repo_root/docs/sphinx/_mdgen/"
    }
    trap cleanup_staged_docs EXIT

    # The docs build so far is fast such that we do not care about the cached
    # outputs. Revisit this when caching becomes necessary.
    cleanup_staged_docs
    if ! cp -r "$doxygen_output_dir" sphinx/_doxygen/; then
        echo "Failed to stage the Doxygen reference."
        return 10
    fi
    # The realtime pages include copies of realtime/docs staged here. Their
    # diagrams are rendered beforehand, where Docker is available, with
    # `realtime/scripts/stage_sphinx_docs.py render`.
    if ! python3 "$repo_root/realtime/scripts/stage_sphinx_docs.py" stage \
        --diagrams "${CUDAQ_REALTIME_DIAGRAMS:-$build_dir/docs/realtime-diagrams}" \
        --out sphinx/_mdgen/realtime; then
        echo "Failed to stage the realtime docs."
        return 10
    fi
    if [ "$build_compiler_developer_docs" = "1" ]; then
        mkdir -p sphinx/_mdgen/Dialects
        for pass_reference_name in "${compiler_pass_reference_names[@]}"; do
            pass_reference_file="$docs_build_output/$pass_reference_name.md"
            if ! cp "$pass_reference_file" "sphinx/_mdgen/$pass_reference_name.md"; then
                echo "Failed to stage the $pass_reference_name pass reference."
                return 10
            fi
        done
        for dialect_name in "${dialect_reference_names[@]}"; do
            dialect_reference_file="$dialect_output_dir/$dialect_name.md"
            if ! cp "$dialect_reference_file" "sphinx/_mdgen/Dialects/$dialect_name.md"; then
                echo "Failed to stage the $dialect_name reference."
                return 10
            fi
        done
    fi

    # Fetch the intersphinx inventories up front so a transient failure at an
    # upstream host does not fail the warnings-as-errors build. conf.py uses
    # whatever lands here and falls back to the network for the rest.
    inventory_dir="$docs_build_output/inventories"
    mkdir -p "$inventory_dir"
    retry() { for n in 1 2 3; do "$@" && return 0; [ $n -lt 3 ] && sleep $((15*n*n)); done; return 1; }
    fetch_inventory() {
        if ! retry wget -q --timeout=30 -O "$inventory_dir/$1.inv" "$2"; then
            rm -f "$inventory_dir/$1.inv"
            echo "Could not fetch the $1 inventory; sphinx will try to retrieve it."
        fi
    }
    fetch_inventory python https://docs.python.org/3/objects.inv
    fetch_inventory numpy https://numpy.org/doc/stable/objects.inv
    export CUDAQ_INTERSPHINX_INVENTORIES="$inventory_dir"

    rm -rf "$sphinx_output_dir"
    echo "Running sphinx in $PWD"
    set -x
    sphinx-build -v -n -W --keep-going -b html sphinx "$sphinx_output_dir" -j auto 2> "$logs_dir/sphinx_error.txt" 1> "$logs_dir/sphinx_output.txt"
    sphinx_exit_code=$?
    set +x
    return "$sphinx_exit_code"
)

build_sphinx_docs
sphinx_exit_code=$?
if [ "$sphinx_exit_code" -eq "10" ]; then
    docs_exit_code=10
elif [ ! "$sphinx_exit_code" -eq "0" ]; then
    echo "Failed to generate documentation using sphinx-build."
    echo "Sphinx exit code: $sphinx_exit_code"
    echo "======== logs ========"
    cat "$logs_dir/sphinx_output.txt" "$logs_dir/sphinx_error.txt"
    echo "======================"
    docs_exit_code=12
fi

logical_docs_output="$repo_root/preview/logical/docs/_build/html"
if [ "$docs_exit_code" -eq "0" ] && $build_logical; then
    echo "Building CUDA-Q Logical documentation using Sphinx..."
    if ! command -v uv >/dev/null 2>&1; then
        echo "uv is required to build CUDA-Q Logical documentation."
        docs_exit_code=14
    elif ! uv run --directory "$repo_root/preview/logical/docs" \
        --extra build-deps build-docs; then
        echo "Failed to generate CUDA-Q Logical documentation."
        docs_exit_code=14
    elif [ ! -d "$logical_docs_output" ]; then
        echo "CUDA-Q Logical documentation output was not found at $logical_docs_output."
        docs_exit_code=14
    fi
fi

mkdir -p "$DOCS_INSTALL_PREFIX"
if [ "$docs_exit_code" -eq "0" ]; then
    cp -r "$sphinx_output_dir"/* "$DOCS_INSTALL_PREFIX"

    if $build_logical; then
        mkdir -p "$DOCS_INSTALL_PREFIX/preview/logical"
        cp -r "$logical_docs_output"/* "$DOCS_INSTALL_PREFIX/preview/logical"
        echo "CUDA-Q Logical documentation was copied to $DOCS_INSTALL_PREFIX/preview/logical."
    fi

    touch "$DOCS_INSTALL_PREFIX/.nojekyll"
    echo "Documentation was generated in $DOCS_INSTALL_PREFIX."
    echo "To browse it, open this url in a browser: file://$DOCS_INSTALL_PREFIX/index.html"

    # Generate markdown files from HTML using pandoc
    echo "Converting HTML documentation to Markdown using pandoc..."

    # Verify that pandoc is installed
    if ! command -v pandoc &> /dev/null; then
        echo "pandoc is required but not installed. Please install pandoc to convert HTML to Markdown."
        exit 4
    fi

    # Convert each html file to markdown
    find "$DOCS_INSTALL_PREFIX" -type f -name "*.html" | while read -r html_file; do
        md_file="${html_file%.html}.md"
        pandoc "$html_file" -f html -t markdown -o "$md_file"
        if [ "$?" -ne "0" ]; then
            echo "Failed to convert $html_file"
            docs_exit_code=13
        fi
    done

    if [ "$docs_exit_code" -eq "0" ]; then
        echo "Markdown documentation generated successfully."
        find "$sphinx_output_dir" -type f -name "*.md" \
            -exec cp --parents '{}' "$DOCS_INSTALL_PREFIX" \;
        echo "Markdown files copied successfully to $DOCS_INSTALL_PREFIX."

        # Copy llms.txt from the repository root to the docs install prefix.
        # Links are relative to the directory the file is served from, so drop
        # the version prefix here; the site root copy adds it back.
        if [ -f "$repo_root/llms.txt" ]; then
            sed -E 's|\]\((latest/)?([^):]+)\)|](\2)|g' \
                "$repo_root/llms.txt" > "$DOCS_INSTALL_PREFIX/llms.txt"
            echo "Copied llms.txt to $DOCS_INSTALL_PREFIX."
        else
            echo "Warning: llms.txt not found in $repo_root, skipping copy."
        fi

        # Generate llms-full.txt from the markdown llms.txt links to. Paths are
        # read with or without a version prefix, so either link style works.
        # Links containing a colon (external URLs such as https://...) are skipped.
        if [ -f "$DOCS_INSTALL_PREFIX/llms.txt" ]; then
            llms_full_file="$DOCS_INSTALL_PREFIX/llms-full.txt"
            rm -f "$llms_full_file"
            grep -oE '\]\([^):]+\.md\)' "$DOCS_INSTALL_PREFIX/llms.txt" | \
            sed -e 's|^](||' -e 's|)$||' -e 's|^latest/||' | while read -r md_path; do
                if [ -f "$DOCS_INSTALL_PREFIX/$md_path" ]; then
                    printf '\n\n<!-- Source: %s -->\n\n' "$md_path" >> "$llms_full_file"
                    cat "$DOCS_INSTALL_PREFIX/$md_path" >> "$llms_full_file"
                else
                    echo "Warning: $md_path is referenced in llms.txt but was not found, skipping it in llms-full.txt."
                fi
            done
            if [ -f "$llms_full_file" ]; then
                echo "Generated llms-full.txt in $DOCS_INSTALL_PREFIX."
            else
                echo "Warning: no markdown files were found to generate llms-full.txt."
            fi
        fi
    else
        echo "Markdown documentation encountered issues."
    fi
else
    echo "Documentation generation failed with exit code $docs_exit_code."
    echo "Check the logs in $logs_dir, and the documentation build output in $docs_build_output."
fi

cd "$working_dir" && (return 0 2>/dev/null) && return $docs_exit_code || exit $docs_exit_code
