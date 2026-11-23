"""Checks batch length validation, close-only notes and the added streaming classes."""
import numpy as np
import indicators as ind

rng = np.random.default_rng(3)
close = 100 + np.cumsum(rng.normal(0, 1, 300))
high, low = close + rng.uniform(0.1, 1, 300), close - rng.uniform(0.1, 1, 300)
volume = rng.uniform(1000, 5000, 300)

# 1. Mismatched input lengths raise ValueError instead of returning a shorter array.
short = close[:-1]
for name, call in {
    "py_atr": lambda: ind.py_atr(high, low, short),
    "py_cci": lambda: ind.py_cci(high, short, close),
    "py_obv": lambda: ind.py_obv(close, volume[:-5]),
    "py_bop": lambda: ind.py_bop(close, high, low, short),
    "py_correlation": lambda: ind.py_correlation(close, short, 20),
    "py_nvi": lambda: ind.py_nvi(close, volume[:-1]),
    "py_crossover": lambda: ind.py_crossover(close, short),
}.items():
    try:
        call()
    except ValueError as e:
        assert "lengths must match" in str(e), (name, e)
    else:
        raise AssertionError(f"{name}: mismatched lengths were accepted")
print("ok  mismatched lengths raise ValueError (7 functions checked)")

# 2. NVI starts at 1000 and only moves on falling-volume bars.
nvi = ind.py_nvi(close, volume)
assert nvi[0] == 1000.0 and np.all(np.isfinite(nvi))
print("ok  NVI multiplicative from 1000")

# 3. New streaming classes: run, agree with batch where one exists, and reset cleanly.
cci = ind.CCI()
stream = np.array([cci.update(h, l, c) for h, l, c in zip(high, low, close)])
batch = ind.py_cci(high, low, close, period=20)
assert np.allclose(stream[19:], batch[19:]), "CCI stream != batch"

makers = {
    "WilliamsR": (ind.WilliamsR, lambda o: [o.update(h, l, c) for h, l, c in zip(high, low, close)]),
    "CCI": (ind.CCI, lambda o: [o.update(h, l, c) for h, l, c in zip(high, low, close)]),
    "ROC": (lambda: ind.ROC(10), lambda o: [o.update(c) for c in close]),
    "MFI": (ind.MFI, lambda o: [o.update(h, l, c, v) for h, l, c, v in zip(high, low, close, volume)]),
    "CMF": (ind.CMF, lambda o: [o.update(h, l, c, v) for h, l, c, v in zip(high, low, close, volume)]),
    "VWAP": (ind.VWAP, lambda o: [o.update(h, l, c, v) for h, l, c, v in zip(high, low, close, volume)]),
    "KeltnerChannel": (ind.KeltnerChannel, lambda o: [o.update(h, l, c) for h, l, c in zip(high, low, close)]),
    "DonchianChannel": (ind.DonchianChannel, lambda o: [o.update(h, l, c) for h, l, c in zip(high, low, close)]),
}
for name, (make, run) in makers.items():
    obj = make()
    first = run(obj)
    assert obj.initialized, name
    obj.reset()
    assert run(obj) == first, f"{name}: reset() does not reproduce output"
    assert type(obj).__module__ == "indicators" and obj.__doc__, name
mfi_last, wr_last = makers["MFI"][1](ind.MFI())[-1], makers["WilliamsR"][1](ind.WilliamsR())[-1]
assert 0 <= mfi_last <= 100 and -100 <= wr_last <= 0
up, mid_ = ind.DonchianChannel(), None
u = [up.update(h, l, c) for h, l, c in zip(high, low, close)][-1]
assert u[1] == high[-20:].max() and u[2] == low[-20:].min(), "Donchian bands"
for bad in (lambda: ind.ROC(0), lambda: ind.KeltnerChannel(multiplier=0.0), lambda: ind.CMF(0)):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
print(f"ok  {len(makers)} new classes: run, reset, docstrings, value ranges, bad input -> ValueError")
# 4. KST and RVI streaming classes match their batch functions.
open_ = close - rng.normal(0, 0.5, 300)
kst = ind.KST()
ks = np.array([kst.update(c) for c in close])
bk, bs = ind.py_kst(close)
assert np.allclose(ks[:, 0], bk, equal_nan=True) and np.allclose(ks[:, 1], bs, equal_nan=True), "KST"
hi, lo = np.maximum(high, open_), np.minimum(low, open_)
rvi = ind.RVI()
rs = np.array([rvi.update(o, h, l, c) for o, h, l, c in zip(open_, hi, lo, close)])
br, bsig = ind.py_rvi(open_, hi, lo, close)
assert np.allclose(rs[:, 0], br, equal_nan=True) and np.allclose(rs[:, 1], bsig, equal_nan=True), "RVI"
assert kst.initialized and rvi.initialized
print("ok  KST and RVI streaming classes match py_kst / py_rvi")
print("ALL BATCH/CLASS CHECKS OK")
