"""Turns a folder of wheels into a local package index (PEP 503 "simple" layout).

Use it in a project that depends on taflow (or any wheel that is not on PyPI), so its lock file records
the hash of *every* platform's wheel, as it does for packages on PyPI:

    vendor/wheels/   taflow-*.whl (all platforms of one release)
    vendor/simple/   written by this script: index.html files with each wheel's sha256

    python make_wheelhouse.py vendor/wheels vendor/simple

Lock with the index (an absolute file URL, only needed when locking):

    uv pip compile pyproject.toml --extra-index-url file:///<absolute path>/vendor/simple \
        --generate-hashes --universal ...

Install anywhere with the wheel folder (no Rust, no network access to GitHub):

    pip install --only-binary=:all: --require-hashes --find-links vendor/wheels -r requirements.lock

Why: with `--find-links` alone, `uv pip compile --universal` records the hash of only one
wheel of a local folder, so `--require-hashes` would reject the wheel of every other platform.
Standard library only.
"""
from __future__ import annotations

import hashlib
import html
import os
import re
import sys
from pathlib import Path


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main(wheels: Path, simple: Path) -> None:
    files = sorted(wheels.glob("*.whl"))
    if not files:
        sys.exit(f"no wheels in {wheels}")
    projects: dict[str, list[Path]] = {}
    for f in files:
        projects.setdefault(normalize(f.name.split("-")[0]), []).append(f)
    simple.mkdir(parents=True, exist_ok=True)
    root = ['<!DOCTYPE html><html><body>']
    for project, wheel_files in sorted(projects.items()):
        page_dir = simple / project
        page_dir.mkdir(exist_ok=True)
        links = []
        for f in wheel_files:
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            href = Path(os.path.relpath(f, page_dir)).as_posix()
            links.append(f'<a href="{html.escape(href)}#sha256={digest}">{html.escape(f.name)}</a><br/>')
        (page_dir / "index.html").write_text(
            "<!DOCTYPE html><html><body>\n" + "\n".join(links) + "\n</body></html>\n", encoding="utf-8")
        root.append(f'<a href="{project}/">{project}</a><br/>')
        print(f"{project}: {len(wheel_files)} wheels")
    root.append("</body></html>")
    (simple / "index.html").write_text("\n".join(root) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python make_wheelhouse.py <wheel folder> <index folder>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
