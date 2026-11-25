#!/usr/bin/env bash
# Builds taflow's prebuilt Python wheels on one Linux build host. Where they are installed,
# nothing needs Rust: pip only unpacks the compiled extension.
#
# Every wheel is "abi3" (CPython's stable ABI): one file per platform serves CPython 3.10, 3.11,
# ... 3.14 and later. No source distribution is built on purpose, so pip can never fall back to
# compiling taflow (which would need Rust) on a platform without a wheel; it fails instead.
#
# Targets (zig is the cross linker; nothing is installed system-wide):
#   linux   x86_64  glibc 2.17+  manylinux2014   (most Linux servers, Debian/Ubuntu/RHEL/...)
#   linux   aarch64 glibc 2.17+  manylinux2014   (ARM servers: AWS Graviton, Ampere, Raspberry Pi 64-bit)
#   linux   x86_64  musl 1.2+    musllinux_1_2   (Alpine Linux images)
#   linux   aarch64 musl 1.2+    musllinux_1_2
#   windows x86_64               win_amd64
#   macos   x86_64 and arm64     (attempted with zig; see the summary at the end)
#
# Usage, from the crate directory:   bash tools/build_wheels.sh
# Output: dist/*.whl. Then check them with tools/verify_wheels.sh.
# Settings (environment variables, all optional):
#   PYTHON            Python used to create the build venv          (default: python3)
#   BUILD_VENV        venv holding maturin and zig                 (default: $TMPDIR/taflow-build-venv)
#   CARGO_TARGET_DIR  Rust build folder, kept out of the checkout   (default: $TMPDIR/taflow-wheel-target)
#   LOG_DIR           one build log per target                      (default: $TMPDIR)
set -uo pipefail

cd "$(dirname "$0")/.."
TMP="${TMPDIR:-/tmp}"
PYTHON="${PYTHON:-python3}"
BUILD_VENV="${BUILD_VENV:-$TMP/taflow-build-venv}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$TMP/taflow-wheel-target}"
LOG_DIR="${LOG_DIR:-$TMP}"

# Use the cargo on PATH; if there is none, load a default rustup install's environment.
if ! command -v cargo >/dev/null 2>&1 && [ -f "${CARGO_HOME:-$HOME/.cargo}/env" ]; then
  . "${CARGO_HOME:-$HOME/.cargo}/env"
fi
command -v cargo >/dev/null 2>&1 || { echo "Rust not found: install it from https://rustup.rs" >&2; exit 1; }

if [ ! -x "$BUILD_VENV/bin/maturin" ]; then
  "$PYTHON" -m venv "$BUILD_VENV"
  "$BUILD_VENV/bin/pip" install -q maturin ziglang
fi
. "$BUILD_VENV/bin/activate"

rm -rf dist
mkdir -p dist

ok=()
failed=()
build() {  # build <label> <rust target> [extra maturin args...]
  local label="$1" target="$2"
  shift 2
  rustup target add "$target" >/dev/null 2>&1 || true
  echo "=== $label ($target)"
  if maturin build --release --zig --target "$target" --out dist "$@" >"$LOG_DIR/taflow-wheel-$label.log" 2>&1; then
    ok+=("$label")
  else
    failed+=("$label")
    tail -5 "$LOG_DIR/taflow-wheel-$label.log"
  fi
}

build linux-x86_64        x86_64-unknown-linux-gnu   --compatibility manylinux2014
build linux-aarch64       aarch64-unknown-linux-gnu  --compatibility manylinux2014
build musllinux-x86_64    x86_64-unknown-linux-musl  --compatibility musllinux_1_2
build musllinux-aarch64   aarch64-unknown-linux-musl --compatibility musllinux_1_2
build windows-x86_64      x86_64-pc-windows-gnu
build macos-x86_64        x86_64-apple-darwin
build macos-arm64         aarch64-apple-darwin

echo
echo "built:  ${ok[*]:-none}"
echo "failed: ${failed[*]:-none}"
ls -l dist
