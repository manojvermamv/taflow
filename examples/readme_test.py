"""README.md checks: its Python examples run, and its counts match the code.

Counts are read from the README itself (never hard-coded here), then compared with:
the installed package, the per-category headings, and the stated totals.
Run from outside the repo after `pip install .`:  python /path/to/taflow/examples/readme_test.py
"""
import pathlib
import re

import numpy as np
import taflow as ind

readme = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def stated(label):
    """Bold number in the README table row whose first cell contains `label`."""
    m = re.search(r"^\|[^|\n]*" + re.escape(label) + r"[^|\n]*\|\s*\*\*(\d+)\*\*", readme, re.M)
    assert m, f"README row not found: {label}"
    return int(m.group(1))


# 1. Python examples from the README.
rsi = ind.RSI()
for price in [100.0, 101.5, 101.0, 102.3]:
    rsi.update(price)
st = ind.Supertrend()
line, direction = st.update(high=105.0, low=98.0, close=103.5)
close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
high, low = close + 1, close - 1
ind.py_sma(close, period=3)
ind.py_rsi(close, period=14)
ind.py_macd(close)
ind.py_supertrend(high, low, close)
print("ok  README Python examples run")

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
parts = [indicators, stated("Price transforms"), stated("Signal helpers"), stated("Pivot point")]
totals = [int(n) for n in re.findall(r"^\| \*\*Total\*\* \| \*\*(\d+)\*\* \|", readme, re.M)]
assert totals == [sum(parts), len(classes) + len(functions)], (totals, parts)
assert f"= **{sum(parts)}**" in readme, "grand-total sentence out of date"
print(f"ok  README totals consistent: {indicators} indicators, {sum(parts)} overall")
print("ALL README CHECKS OK")
