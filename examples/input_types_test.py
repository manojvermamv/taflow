"""Checks that vectorized functions accept any NumPy array-like, not just contiguous float64."""
import numpy as np
import indicators as ind

rng = np.random.default_rng(1)
base = 100 + np.cumsum(rng.normal(0, 1, 400))  # contiguous float64
ref = ind.py_sma(base, period=10)

frame = np.asfortranarray(np.column_stack([base, base * 2]))  # Fortran-order 2-D
cases = {
    "strided view": (np.repeat(base, 2)[::2], ref),
    "reversed view": (base[::-1][::-1], ref),
    "Fortran column": (frame[:, 0], ref),
    "C-order 2-D column": (np.column_stack([base, base])[:, 1], ref),
    "float32": (base.astype(np.float32), ind.py_sma(base.astype(np.float32).astype(np.float64), period=10)),
    "int64": (np.round(base).astype(np.int64), ind.py_sma(np.round(base), period=10)),
    "python list": (base.tolist(), ref),
}
for name, (data, expected) in cases.items():
    out = ind.py_sma(data, period=10)
    assert np.allclose(out, expected, equal_nan=True), name
    print(f"ok  {name}")

# Multi-input functions with mixed layouts.
high, low, close = base + 1, base - 1, base
atr_ref = ind.py_atr(high, low, close, period=14)
atr_mix = ind.py_atr(np.repeat(high, 2)[::2], frame[:, 0] - 1, close.tolist(), period=14)
assert np.allclose(atr_ref, atr_mix, equal_nan=True)
print("ok  mixed layouts (py_atr)")

# Input must not be modified.
before = base.copy()
ind.py_rsi(base, period=14)
assert np.array_equal(base, before)
print("ALL INPUT TYPES OK")
