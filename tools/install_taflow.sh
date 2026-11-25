#!/usr/bin/env bash
# Installs taflow's prebuilt private wheel into the Python you choose (Linux or macOS).
# No Rust toolchain is needed: pip only unpacks a compiled wheel.
#
# taflow is not on PyPI. Its wheels are assets of a release in the private GitHub repository
# manojvermamv/taflow, so this needs the GitHub CLI logged in with access (`gh auth login`).
# All wheels of the release are downloaded and pip picks the one for this platform; if none
# fits, pip fails (it never tries to compile taflow).
#
# Usage:   bash install_taflow.sh [python] [tag]
#   bash install_taflow.sh /path/to/project/.venv/bin/python          # latest release
#   bash install_taflow.sh python3 v0.2.0
set -euo pipefail

PYTHON="${1:-python3}"
TAG="${2:-}"
REPO="${TAFLOW_REPO:-manojvermamv/taflow}"

dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
# shellcheck disable=SC2086
gh release download ${TAG} -R "$REPO" -p "taflow-*.whl" -D "$dir"
"$PYTHON" -m pip install --only-binary=:all: numpy
"$PYTHON" -m pip install --force-reinstall --no-deps --no-index --only-binary=:all: --find-links "$dir" taflow
"$PYTHON" -c "import taflow; print('taflow', taflow.__version__, 'installed:', taflow.__file__)"
