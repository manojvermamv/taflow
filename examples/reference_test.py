"""Python parity with the reference fixtures in tests/fixtures/reference/.

Checks the reference-matching options through the Python API, bit for bit where the Rust
test does, plus streaming classes against the batch functions and that every default is
unchanged. Run from outside the crate directory after `pip install .`:

    python /path/to/taflow/examples/reference_test.py
"""
import pathlib

import numpy as np
import taflow as ind

FIX = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "reference"


def load(name):
    out = {}
    for line in (FIX / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, *vals = line.split()
            out[key] = np.array([float(v) for v in vals])
    return out


def same(a, b):
    """Bit-identical, NaN positions included."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn} accepted {args} {kwargs}")


m = load("market")
o, h, l, c, v = m["open"], m["high"], m["low"], m["close"], m["volume"]
n = len(c)

# EMA: first-value seed and alpha form; the default is still the SMA seed.
e = load("ema")
for p in (9, 21):
    assert same(ind.py_ema(c, p, seed="first"), e[f"ema_first_{p}"]), p
    assert same(ind.py_ema(c, p, seed="first"), e[f"provider_ema_{p}"]), p
    assert np.isnan(ind.py_ema(c, p)[p - 2]) and same(ind.py_ema(c, p), ind.py_ema(c, p, seed="sma"))
    s = ind.EMA(p, seed="first")
    assert same([s.update(x) for x in c], e[f"ema_first_{p}"])
ewa = [ind.py_ema_alpha(c[max(0, i - 4):i + 1], 0.4)[-1] for i in range(n)]
assert same(ewa, e["ewa_0.4_last5"])
s = ind.EMA.from_alpha(0.4)
assert s.update(5.0) == 5.0 and s.update(10.0) == 0.4 * 10.0 + (1 - 0.4) * 5.0
expect_value_error(ind.py_ema, c, 9, seed="ema")
expect_value_error(ind.EMA.from_alpha, 1.5)
print("ok  EMA first-value seed and alpha form")

r = load("rsi")
assert same(ind.py_rsi(c, 14, flat_value=100.0, divided_smoothing=True), r["rsi_14"])
assert same(ind.py_rsi(r["flat_input"], 14, flat_value=100.0, divided_smoothing=True), r["rsi_flat_14"])
assert ind.py_rsi(r["flat_input"], 14)[20] == 50.0
s = ind.RSI(14, flat_value=100.0, divided_smoothing=True)
stream = [s.update(x) for x in c]
assert same(stream[14:], r["rsi_14"][14:])
print("ok  RSI flat value and Wilder division")

a = load("atr")
got = ind.py_atr(h, l, c, 14, first_bar_range=True, divided_smoothing=True)
assert same(got, a["trail_atr_14"]) and same(got, a["sdk_atr_14"])
assert np.isnan(ind.py_atr(h, l, c, 14)[13]) and not np.isnan(got[13])
s = ind.ATR(14, first_bar_range=True, divided_smoothing=True)
stream = [s.update(hi, lo, cl) for hi, lo, cl in zip(h, l, c)]
assert same(stream[13:], a["trail_atr_14"][13:])
print("ok  ATR first-bar range and Wilder division")

assert same(ind.py_er(c, 14, undefined_value=1.0, partial_window=True), load("er")["er_trail"])
assert ind.py_er(c, 14)[0] == 0.0
expect_value_error(ind.py_er, c, 14, undefined_value=float("nan"), partial_window=True)
print("ok  ER undefined value and partial window")

assert same(ind.py_rvol(v, 14, include_current=False), load("rvol")["rvol_prev_14"])
assert not same(ind.py_rvol(v, 14), ind.py_rvol(v, 14, include_current=False))
print("ok  RVOL without the current bar")

z = load("robustz")
x = z["oi_input"]
assert same(ind.py_robust_zscore(x), z["z_30_default"])
assert same(ind.py_robust_zscore(x, 30, min_samples=3), z["z_30_3"])
assert same(ind.py_robust_zscore(x, 8), z["z_8_default"])
rz = ind.RobustZScore(30)
stream = []
for val in x:
    stream.append(rz.score(val))
    rz.add(val)
assert same(stream, z["z_30_default"]) and len(rz) == 30 and rz.min_samples == 10
rz2 = ind.RobustZScore()
assert same([rz2.update(val) for val in x], z["z_30_default"])
expect_value_error(ind.RobustZScore, 30, 31)
expect_value_error(ind.RobustZScore, 30, None, "median")
print("ok  robust z-score")

assert same(ind.py_slope_sign(c, 5, 1e-9), load("slope")["slope_last5"])
print("ok  slope sign")

rg = load("range")
hi, lo = ind.py_expanding_range(c, include_current=False)
mask = ~np.isnan(rg["breakout_high"])
assert mask.sum() > 10 and same(hi[mask], rg["breakout_high"][mask]) and same(lo[mask], rg["breakout_low"][mask])
er_ = ind.ExpandingRange(include_current=False)
assert same([er_.update(val)[0] for val in c], hi)
print("ok  expanding range")

sw = load("swings")
for k in (1, 2, 3):
    fh, fl = ind.py_swing_points(h, l, k, strict=True)
    assert same(fh, sw[f"swing_high_k{k}"]) and same(fl, sw[f"swing_low_k{k}"]), k
assert same(ind.py_swings(h, l, 3), ind.py_swings(h, l, 3, strict=False))
print("ok  strict swings")

vw = load("vwap")
s = ind.VWAP()
assert same([s.update(hi, lo, cl, vol) for hi, lo, cl, vol in zip(h, l, c, v)], vw["vwap_hlc3"])
s = ind.VWAP()
assert same([s.update(hi, lo, cl, 1.0) for hi, lo, cl in zip(h, l, c)], vw["vwap_hlc3_unit_volume"])
print("ok  session VWAP (existing type, unchanged)")
print("reference_test: OK")
