#!/usr/bin/env bash
# Checks the wheels in dist/ (made by tools/build_wheels.sh) on the build host:
#
# 1. Self-contained: each Linux wheel passes `auditwheel show` for its manylinux/musllinux tag
#    (no shared library beyond what the tag guarantees on every such system); the Windows
#    wheel imports only Windows system DLLs and python3.dll.
# 2. No Rust where installed: in clean Docker containers that have no Rust toolchain, pip picks
#    the right wheel itself (`--no-index --find-links dist`, binary only) and every
#    examples/*_test.py script passes. Containers: the oldest supported Python (3.10, Debian
#    glibc), the newest (3.14), and Alpine (musl).
#
# Usage, from the crate directory (Docker needed):   bash tools/verify_wheels.sh
# Settings (environment variables, all optional):
#   BUILD_VENV  the venv made by build_wheels.sh   (default: $TMPDIR/taflow-build-venv)
#   IMAGES      Docker images to test in           (default: the three above)
set -euo pipefail

cd "$(dirname "$0")/.."
BUILD_VENV="${BUILD_VENV:-${TMPDIR:-/tmp}/taflow-build-venv}"
IMAGES="${IMAGES:-python:3.10-slim python:3.14-slim python:3.12-alpine}"
"$BUILD_VENV/bin/pip" install -q auditwheel pefile

echo "=== 1. self-contained"
for w in dist/*manylinux*.whl; do
  [ -e "$w" ] || continue
  echo "--- $(basename "$w")"
  "$BUILD_VENV/bin/auditwheel" show "$w" | grep -E "is consistent|following external|constrained by|^ *lib" || true
done
# Every Linux wheel (any architecture, glibc or musl): the shared libraries the extension needs.
# Only the C library itself (libc, libm, libdl, libpthread, librt, libgcc_s, the loader) may appear.
for w in dist/*linux*.whl; do
  [ -e "$w" ] || continue
  "$BUILD_VENV/bin/python" - "$w" <<'PY'
import io, re, sys, zipfile
from elftools.elf.elffile import ELFFile
z = zipfile.ZipFile(sys.argv[1])
name = next(n for n in z.namelist() if n.endswith(".so"))
elf = ELFFile(io.BytesIO(z.read(name)))
needed = [t.needed for t in elf.get_section_by_name(".dynamic").iter_tags() if t.entry.d_tag == "DT_NEEDED"]
ok = re.compile(r"^(libc|libm|libdl|libpthread|librt|libgcc_s|ld-linux[\w.-]*|ld-musl[\w.-]*)(\.so)")
bad = [n for n in needed if not ok.match(n)]
print(f"{sys.argv[1].split('/')[-1]}: {elf['e_machine']} needs {', '.join(needed) or 'nothing'}")
assert not bad, f"unexpected shared libraries: {bad}"
PY
done
for w in dist/*win_amd64.whl; do
  [ -e "$w" ] || continue
  echo "--- $(basename "$w")"
  "$BUILD_VENV/bin/python" - "$w" <<'PY'
import sys, zipfile, pefile
z = zipfile.ZipFile(sys.argv[1])
name = next(n for n in z.namelist() if n.endswith(".pyd"))
pe = pefile.PE(data=z.read(name))
dlls = sorted({e.dll.decode() for e in pe.DIRECTORY_ENTRY_IMPORT})
print(name, "imports:", ", ".join(dlls))
system = {"kernel32.dll", "ntdll.dll", "msvcrt.dll", "ws2_32.dll", "userenv.dll", "bcrypt.dll",
          "bcryptprimitives.dll", "advapi32.dll", "python3.dll", "synchronization.dll"}
extra = [d for d in dlls if d.lower() not in system and not d.lower().startswith("api-ms-win-")]
assert not extra, f"non-system DLLs: {extra}"
print("only Windows system DLLs and python3.dll")
PY
done

echo "=== 2. install and run with no Rust"
run_in() {  # run_in <image>
  echo "--- $1"
  docker run --rm -v "$PWD:/src:ro" "$1" sh -c '
    set -e
    if command -v cargo >/dev/null || command -v rustc >/dev/null; then echo "Rust found in image"; exit 1; fi
    python -m pip install -q --disable-pip-version-check --root-user-action=ignore --only-binary=:all: numpy
    python -m pip install -q --disable-pip-version-check --root-user-action=ignore --no-index --only-binary=:all: --find-links /src/dist taflow
    python -c "import sys, taflow; print(sys.version.split()[0], \"taflow\", taflow.__version__, \"from\", taflow.__file__)"
    cd /tmp
    for t in /src/examples/*_test.py; do
      # A failing script must fail the whole check, not just print its last line.
      if out=$(python "$t" 2>&1); then echo "$out" | tail -1
      else echo "$out" | tail -20; echo "FAILED: $t"; exit 1; fi
    done'
}
for image in $IMAGES; do run_in "$image"; done
echo "verify_wheels: done"
