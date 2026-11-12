#!/usr/bin/env bash
set -euo pipefail

# Prepare and validate a source release locally; no Git or upload operations.
# Usage: bash python/tools/run_release.sh X.Y.Z

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <version>" >&2
  exit 1
fi

VERSION="$1"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
VENV_PY="${VENV_PY:-$REPO_ROOT/.venv/bin/python}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Error: expected virtual environment python at $VENV_PY" >&2
  exit 1
fi

log() {
  printf '\n==> %s\n' "$1"
}

log "Checking local build and test dependencies"
"$VENV_PY" -c 'import build.__main__, numpy, pip, pybind11, pytest, setuptools, wheel'

cd "$REPO_ROOT"

log "Updating version to $VERSION"
./tools/update_version.sh "$VERSION"

log "Building and testing C library"
make test

log "Preparing source distribution"
pushd python >/dev/null
"$VENV_PY" -m build --sdist --no-isolation
popd >/dev/null
SDIST="$REPO_ROOT/python/dist/pyfwht-$VERSION.tar.gz"

log "Installing and testing the source archive outside the checkout"
VALIDATION_DIR="$(mktemp -d)"
trap 'rm -rf "$VALIDATION_DIR"' EXIT
"$VENV_PY" -m pip install --no-index --no-deps --no-build-isolation --no-cache-dir \
  --target "$VALIDATION_DIR/site" "$SDIST"
cd "$VALIDATION_DIR"
PYTHONPATH="$VALIDATION_DIR/site" "$VENV_PY" -m pytest "$REPO_ROOT/python/tests" -q

log "Validated source archive: $SDIST"
