"""Each streaming class added for a former batch-only indicator must match its py_* function."""
import numpy as np
import indicators as ind

rng = np.random.default_rng(11)
n = 600
close = 100 + np.cumsum(rng.normal(0, 1, n))
high, low = close + rng.uniform(0.1, 1, n), close - rng.uniform(0.1, 1, n)
volume = rng.uniform(1000, 5000, n)
volume[::7] = np.roll(volume, 1)[::7]  # some unchanged volumes


def stream(obj, rows):
    out = np.array([obj.update(*r) for r in rows], dtype=float)
    return out if out.ndim == 2 else out[:, None]


def same(name, got, *expected, tol=1e-9):
    for k, exp in enumerate(expected):
        assert np.allclose(got[:, k], exp, rtol=tol, atol=tol, equal_nan=True), f"{name} column {k}"


p, hlc, hlcv, cv = list(zip(close)), list(zip(high, low, close)), list(zip(high, low, close, volume)), list(zip(close, volume))
same("STC", stream(ind.STC(), p), ind.py_stc(close))
same("FastStochastic", stream(ind.FastStochastic(), hlc), *ind.py_stochf(high, low, close))
same("StochRSI", stream(ind.StochRSI(), p), *ind.py_stochrsi(close))
same("TRIX", stream(ind.TRIX(), p), ind.py_trix(close))
same("TSI", stream(ind.TSI(), p), *ind.py_tsi(close))
same("UltimateOscillator", stream(ind.UltimateOscillator(), hlc), ind.py_ultimate_oscillator(high, low, close))
same("Vortex", stream(ind.Vortex(), hlc), *ind.py_vortex(high, low, close))
same("RVIVolatility", stream(ind.RVIVolatility(), p), ind.py_rvi_volatility(close))
same("DirectionalMovement", stream(ind.DirectionalMovement(), hlc),
     ind.py_plus_dm(high, low), ind.py_minus_dm(high, low), ind.py_dx(high, low, close))
same("ADXR", stream(ind.ADXR(), hlc), ind.py_adxr(high, low, close))
same("MedianBands", stream(ind.MedianBands(), hlc), *ind.py_median_bands(high, low, close))
same("RWI", stream(ind.RWI(), hlc), *ind.py_rwi(high, low, close))
same("KVO", stream(ind.KVO(), hlcv), *ind.py_kvo(high, low, close, volume))
same("NVI", stream(ind.NVI(), cv), *ind.py_nvi_with_ema(close, volume))
same("PVI", stream(ind.PVI(), cv), *ind.py_pvi_with_signal(close, volume))
same("SmoothedOBV SMA", stream(ind.SmoothedOBV(), cv), ind.py_obv_smoothed(close, volume))
same("SmoothedOBV EMA", stream(ind.SmoothedOBV("EMA"), cv), ind.py_obv_smoothed(close, volume, ma_type="EMA"))
same("RollingVariance", stream(ind.RollingVariance(), p), ind.py_variance(close))
same("RollingMedian", stream(ind.RollingMedian(), p), ind.py_median(close))
same("RollingMode", stream(ind.RollingMode(), p), ind.py_mode(close))
print("ok  19 new streaming classes match their py_* functions")

v = ind.RollingVariance()
for x in close:
    v.update(x)
assert np.isclose(v.stdev, ind.py_stdev(close)[-1])
for bad in (lambda: ind.TRIX(0), lambda: ind.SmoothedOBV("WMA"), lambda: ind.MedianBands(atr_mult=0.0)):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
print("ok  stdev getter, bad parameters -> ValueError")
print("ALL STREAMING PARITY CHECKS OK")
