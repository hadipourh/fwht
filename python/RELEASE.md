# Preparing a pyfwht release

We publish source distributions; users compile for their own CPU/CUDA environment.

## Local preparation

From the repository root, choose a version in `X.Y.Z` format and prepare the
build environment once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install build setuptools wheel pybind11 numpy pytest
bash python/tools/run_release.sh X.Y.Z
```

The script updates local version files, runs C tests, builds the source archive,
and installs it into a temporary directory outside the checkout for Python tests.
It uses installed dependencies without downloading packages, leaves the existing
Python installation intact, and performs no Git operations or uploads. Set
`VENV_PY=/absolute/path/to/python` to use another prepared environment.

The build automatically includes C sources, headers and `build_config.mk` in the
archive. For CPU-only preparation, set `NO_CUDA=1 USE_CUDA=0` when running the script.
For GPU release validation, also run the [required GPU tests](README.md#running-tests).
Review the version changes and [compatibility notes](../docs/api.md#upgrading-existing-applications)
before choosing a release commit.

## Explicit publication

Committing, tagging and pushing are separate decisions: review the changes and
confirm the intended branch and remote first. The preparation script does none
of these, and a successful validation does not publish a release.

After approving the release, check and upload only its specific archive, replacing
`X.Y.Z` with the chosen version:

```bash
.venv/bin/python -m pip install twine
.venv/bin/python -m twine check python/dist/pyfwht-X.Y.Z.tar.gz
.venv/bin/python -m twine upload python/dist/pyfwht-X.Y.Z.tar.gz
```
