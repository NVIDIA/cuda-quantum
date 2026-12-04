# CUDA-Q Community Projects

Each project listed on the CUDA-Q Community documentation page lives in its own
folder under `docs/sphinx/community/`. The page discovers projects
automatically, so listing a new one does not require editing any existing file.

## Listing a project

Add a folder `docs/sphinx/community/<project_name>/` containing:

- `index.rst`: the project's documentation page. It must begin with the field
  list below, followed by the page title.
- The example script referenced by the `:example:` field.

```rst
:repository: https://github.com/<org>/<project>
:maintainers: Jane Doe, John Roe
:license: Apache-2.0
:example: example.py
:summary: One-line description shown in the project list.

Project Title
=============
```

All five fields above are required. A project missing any of them, or a title,
is reported as a warning during the docs build and is left out of the list.

One optional field is also supported:

- `:install:` the arguments to `pip install` that the example needs before it
  runs, for example `:install: cudaq-mock-project==1.2`. Only package specifiers
  and pip options are supported, not arbitrary shell commands.

## Daily integration testing

The [Nightly community integration tests](../../../.github/workflows/community_integration_tests.yml)
workflow runs every day at 4 AM UTC and can also be started manually. It runs
independently of the provider integration tests.

Each run discovers projects from this directory, installs their optional
`:install:` dependencies, and runs each `:example:` script in a separate job
inside the configured nightly CUDA-Q image. A project failure does not stop the
other projects. Results appear in each job's summary, and workflow failures use
the existing CI notification channel.

The image defaults to the `cudaq_test_image` repository/environment variable and
is pinned to its digest for the run. Examples are checked out at the source
commit recorded in that image. Manual runs can override the image with
`cudaq_test_image` and the examples commit with `commit_sha`.

To check project discovery locally, run from the repository root:

```bash
python3 -I docs/sphinx/_ext/community_metadata.py docs/sphinx/community --json
```
