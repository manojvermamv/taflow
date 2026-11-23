"""Checks the Python functions of the indicators ported from mihakralj/pinescript.

Runs the `run(ind, np)` function of every file in examples/extra/. Each file checks its
family's functions: defaults work, output length matches input, a known value matches the
Rust result, and bad parameters raise ValueError.
Run it from outside the crate directory so the installed package is imported.
"""
import importlib.util
import pathlib

import numpy as np
import taflow as ind

here = pathlib.Path(__file__).resolve().parent / "extra"
files = sorted(here.glob("*.py"))
assert files, "no family check files found"
for path in files:
    spec = importlib.util.spec_from_file_location(f"extra_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run(ind, np)
    print(f"{path.stem}: ok")

print("extra_test: OK")
