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

## AI Coding Agent Skills and LLM Documentation

CUDA-Q publishes official Agent Skills for AI coding harnesses (Claude Code,
Codex, Cursor, and other [Agent Skills][agent_skills_spec]-compatible tools)
through the [NVIDIA Agent Skills catalog][nvidia_skills_repo].

Install individual skills without cloning this repository:

```bash
npx skills@latest add nvidia/skills --skill cudaq-guide --yes
npx skills@latest add nvidia/skills --skill cudaq-importing --yes
npx skills@latest add nvidia/skills --skill cudaq-algorithms --yes
```

Pass `--agent claude-code`, `--agent codex`, or `--agent cursor` to target a
specific harness (see [NVIDIA Agent Skills documentation][nvidia_skills_docs]
for advanced installation and verification options).

For web-based AI assistants or environments without a local clone, direct
file URLs are listed below (GitHub's `robots.txt` disallows `/tree/` directory
views for automated fetchers, so link to individual files or the hosted docs
instead):

- **`cudaq-guide`**: CUDA-Q setup, CPU/GPU simulation targets, QPU access,
  multi-GPU execution, and `@cudaq.kernel` authoring
  ([`SKILL.md`][cudaq_guide_skill],
  [`onboarding.md`][cudaq_guide_onboarding],
  [`authoring.md`][cudaq_guide_authoring]).
- **`cudaq-importing`**: Porting quantum circuits from Qiskit and other
  frameworks into CUDA-Q Python kernels
  ([`SKILL.md`][cudaq_importing_skill],
  [`porting-reference.md`][cudaq_importing_ref]).
- **`cudaq-algorithms`**: CUDA-Q Algorithms contracts including `state_prep`,
  QSP/QSVT, chemistry, dynamics, and fault-tolerant circuit primitives
  ([`SKILL.md`][cudaq_algorithms_skill] in `NVIDIA/skills`).

For LLM-friendly API and documentation lookup, use the hosted
[`llms.txt`][cudaq_llms_txt] index or concatenated
[`llms-full.txt`][cudaq_llms_full_txt]. To browse examples or skills locally:

```bash
git clone https://github.com/NVIDIA/cuda-quantum.git
# or: gh repo clone NVIDIA/cuda-quantum
```

[agent_skills_spec]: https://agentskills.io
[nvidia_skills_repo]: https://github.com/NVIDIA/skills
[nvidia_skills_docs]: https://docs.nvidia.com/skills
[cudaq_guide_skill]: https://github.com/NVIDIA/cuda-quantum/blob/main/skills/cudaq-guide/SKILL.md
[cudaq_guide_onboarding]: https://github.com/NVIDIA/cuda-quantum/blob/main/skills/cudaq-guide/references/onboarding.md
[cudaq_guide_authoring]: https://github.com/NVIDIA/cuda-quantum/blob/main/skills/cudaq-guide/references/authoring.md
[cudaq_importing_skill]: https://github.com/NVIDIA/cuda-quantum/blob/main/skills/cudaq-importing/SKILL.md
[cudaq_importing_ref]: https://github.com/NVIDIA/cuda-quantum/blob/main/skills/cudaq-importing/references/porting-reference.md
[cudaq_algorithms_skill]: https://github.com/NVIDIA/skills/blob/main/skills/cudaq-algorithms/SKILL.md
[cudaq_llms_txt]: https://nvidia.github.io/cuda-quantum/latest/llms.txt
[cudaq_llms_full_txt]: https://nvidia.github.io/cuda-quantum/latest/llms-full.txt

## Research Preview: Pulse-Level Programming

CUDA-Q pulse is a new research-preview package for programming at the pulse
level. It provides a Python kernel DSL, pulse and operator dialects, compiler
passes, and an experimental GPU execution path. Because it is a research
preview, its APIs and behavior may change incompatibly or be removed without
notice, and it is not a product-supported CUDA-Q feature.

See the [CUDA-Q pulse README][pulse_readme] for a quick example, build
instructions, and the current scope and limitations.

[pulse_readme]: https://github.com/NVIDIA/cuda-quantum/blob/feature/pulse/pulse/README.md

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
