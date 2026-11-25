"""README.md checks: its Python examples run, and its counts match the code.

Counts are read from the README itself (never hard-coded here), then compared with:
the installed package, the per-category headings, and the stated totals.
Run from outside the repo after `pip install .`:  python <repo>/examples/readme_test.py
"""
import contextlib
import io
import pathlib
import re

import taflow as ind

readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def stated(label):
    """Bold number in the README table row whose first cell contains `label`."""
    m = re.search(r"^\|[^|\n]*" + re.escape(label) + r"[^|\n]*\|\s*\*\*(\d+)\*\*", readme, re.M)
    assert m, f"README row not found: {label}"
    return int(m.group(1))


# 1. Every ```python block in the README runs as written (no copies kept here).
blocks = re.findall(r"^```python\n(.*?)^```", readme, re.M | re.S)
assert blocks, "no python blocks found in README"
for k, code in enumerate(blocks, 1):
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, f"README python block {k}", "exec"), {"__name__": "__readme__"})
print(f"ok  all {len(blocks)} README Python blocks run")

# 2. Python counts in the README match the installed package.
classes = [n for n in dir(ind) if isinstance(getattr(ind, n), type) and n != "Bar"]
functions = [n for n in dir(ind) if n.startswith("py_")]
assert stated("Streaming classes") == len(classes), (stated("Streaming classes"), len(classes))
assert stated("Vectorized functions") == len(functions), (stated("Vectorized functions"), len(functions))
listed = re.findall(r"`(\w+)`", readme[readme.index("**Streaming classes ("):readme.index("**Vectorized functions (")])
assert sorted(listed) == sorted(classes), set(listed) ^ set(classes)
print(f"ok  Python counts match the package: {len(classes)} classes, {len(functions)} functions")

# 3. Library counts in the README are consistent with each other.
indicators = stated("Indicators (every one")
headings = [int(n) for n in re.findall(r"^### [^:\n]+: (\d+)$", readme, re.M)]
assert sum(headings) == indicators, (headings, indicators)
parts = [indicators, stated("Price transform functions"), stated("Signal helper functions"), stated("Pivot point types")]
totals = [int(n) for n in re.findall(r"^\| \*\*Total\*\* \| \*\*(\d+)\*\* \|", readme, re.M)]
assert totals == [sum(parts), len(classes) + len(functions)], (totals, parts)
headline = [int(n) for n in re.findall(r"^### (\d+) technical indicators", readme, re.M)]
badge = [int(n) for n in re.findall(r"img\.shields\.io/badge/indicators-(\d+)-", readme)]
assert headline == [indicators] and badge == [indicators], (headline, badge, indicators)
# Ported count in prose = the "Ported (N)" lines plus the categories that are all ported.
ported = sum(int(n) for n in re.findall(r"^Ported[^(\n]*\((\d+)\):", readme, re.M))
ported += sum(int(n) for n in re.findall(r"^### [^:\n]+: (\d+)\n\nAll ported:", readme, re.M))
prose = [int(n) for n in re.findall(r"\b(\d+) (?:of the )?indicators are (?:Rust )?ports", readme)]
assert prose and all(n == ported for n in prose), (prose, ported)
# The "Added in ..." streaming-class bullet: its count equals the names it lists.
m = re.search(r"^- Added in [^(\n]*\((\d+)\): (.*)$", readme, re.M)
assert m and int(m.group(1)) == len(re.findall(r"`(\w+)`", m.group(2))), m and m.group(1)
print(f"ok  README totals consistent: {indicators} indicators, {sum(parts)} overall")
print("ALL README CHECKS OK")
