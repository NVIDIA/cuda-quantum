# Welcome to the CUDA-Q repository

<img align="right" width="200"
src="https://developer.nvidia.com/sites/default/files/akamai/nvidia-cuquantum-icon.svg"
/>

<img align="left"
src="https://github.com/NVIDIA/cuda-quantum/actions/workflows/deployments.yml/badge.svg?event=workflow_dispatch&branch=main"
/>

<img align="left"
src="https://github.com/NVIDIA/cuda-quantum/actions/workflows/validation.yml/badge.svg?branch=main"
/>

<img align="left"
src="https://github.com/NVIDIA/cuda-quantum/actions/workflows/documentation.yml/badge.svg?branch=main"
/> <br/>

<a href="https://doi.org/10.5281/zenodo.8092233"><img align="left"
src="https://zenodo.org/badge/DOI/10.5281/zenodo.8092233.svg" alt="DOI"></a><br/>

The CUDA-Q Platform for hybrid quantum-classical computers enables integration
and programming of quantum processing units (QPUs), GPUs, and CPUs in one
system. This repository contains the source code for all C++ and Python tools
provided by the CUDA-Q toolkit, including the `nvq++` compiler, the CUDA-Q
runtime, as well as a selection of integrated CPU and GPU backends for rapid
application development and testing.

## Getting Started

To learn more about how to work with CUDA-Q, please take a look at the [CUDA-Q
Documentation][cuda_quantum_docs]. The page also contains [installation
instructions][official_install] for officially released packages.

If you would like to install the latest iteration under development in this
repository and/or add your own modifications, take a look at the [latest
packages][github_packages] deployed on the GitHub Container Registry. For more
information about building CUDA-Q from source, see [these
instructions](./Building.md).

[cuda_quantum_docs]: https://nvidia.github.io/cuda-quantum/latest
[official_install]: https://nvidia.github.io/cuda-quantum/latest/using/quick_start.html#install-cuda-q
[github_packages]:
    https://github.com/orgs/NVIDIA/packages?repo_name=cuda-quantum

## Agent Skills

CUDA-Q publishes NVIDIA-verified (scanned, evaluated, and signed)
[Agent Skills][agent_skills_spec] for Claude Code, Codex, Cursor, and other
compatible coding agents in the
[NVIDIA Agent Skills catalog][nvidia_skills_repo]:

- [`cudaq-guide`][cudaq_guide_skill]: CUDA-Q setup, CPU/GPU simulation targets,
  QPU access, multi-GPU execution, and `@cudaq.kernel` authoring.
- [`cudaq-importing`][cudaq_importing_skill]: Porting quantum circuits from
  Qiskit and other frameworks into CUDA-Q Python kernels.
- [`cudaq-algorithms`][cudaq_algorithms_skill]: Using the CUDA-Q Algorithms
  library for state preparation, chemistry, dynamics, and fault-tolerant
  primitives.

Install skills without cloning this repository:

```bash
npx skills add nvidia/skills --skill cudaq-guide
npx skills add nvidia/skills --skill cudaq-importing
npx skills add nvidia/skills --skill cudaq-algorithms
```

Requires Node.js and the `skills` CLI 1.5.16 or newer. See the
[NVIDIA Agent Skills docs][nvidia_skills_docs] for `--agent` and verification
options.

For machine-readable API documentation and links to each skill's entry point,
see [`llms.txt`][cudaq_llms_txt].

[agent_skills_spec]: https://agentskills.io
[nvidia_skills_repo]: https://github.com/NVIDIA/skills
[nvidia_skills_docs]: https://docs.nvidia.com/skills
[cudaq_guide_skill]: https://github.com/NVIDIA/skills/blob/main/skills/cudaq-guide/SKILL.md
[cudaq_importing_skill]: https://github.com/NVIDIA/skills/blob/main/skills/cudaq-importing/SKILL.md
[cudaq_algorithms_skill]: https://github.com/NVIDIA/skills/blob/main/skills/cudaq-algorithms/SKILL.md
[cudaq_llms_txt]: https://nvidia.github.io/cuda-quantum/latest/llms.txt

## Research Preview: Pulse-Level Programming

CUDA-Q pulse is a new research-preview package for programming at the pulse
level. It provides a Python kernel DSL, pulse and operator dialects, compiler
passes, and an experimental GPU execution path. Because it is a research
preview, its APIs and behavior may change incompatibly or be removed without
notice, and it is not a product-supported CUDA-Q feature.

See the [CUDA-Q pulse README][pulse_readme] for a quick example, build
instructions, and the current scope and limitations.

CUDA-Q pulse is also released on PyPI as `cudaq-pulse`
(`pip install cudaq-pulse`).
See its [documentation][pulse_docs] and [repository][pulse_repo].

[pulse_readme]: https://github.com/NVIDIA/cuda-quantum/blob/feature/pulse/pulse/README.md
[pulse_docs]: https://nvidia.github.io/cudaq-pulse/
[pulse_repo]: https://github.com/NVIDIA/cudaq-pulse

## Contributing

There are many ways in which you can get involved with CUDA-Q. If you are
interested in developing quantum applications with CUDA-Q, this repository is a
great place to get started! For more information about contributing to the
CUDA-Q platform, please take a look at [Contributing.md](./Contributing.md).

## License

The code in this repository is licensed under [Apache License 2.0](./LICENSE).

Contributing a pull request to this repository requires accepting the
Contributor License Agreement (CLA) declaring that you have the right to, and
actually do, grant us the rights to use your contribution. A CLA-bot will
automatically determine whether you need to provide a CLA and decorate the PR
appropriately. Simply follow the instructions provided by the bot. You will only
need to do this once.

## Feedback

Please let us know your feedback and ideas for the CUDA-Q platform in the
[Discussions][cuda_quantum_discussions] tab of this repository, or file an
[issue][cuda_quantum_issues]. To report security concerns or [Code of
Conduct](./Code_of_Conduct.md) violations, please reach out to
[cuda-quantum@nvidia.com](mailto:cuda-quantum@nvidia.com).

[cuda_quantum_discussions]: https://github.com/NVIDIA/cuda-quantum/discussions
[cuda_quantum_issues]: https://github.com/NVIDIA/cuda-quantum/issues
