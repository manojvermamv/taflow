"""Numeric transforms, distributions, pivots, reversal signals and Heikin-Ashi (group numerics2)."""
import math


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def same(a, b):
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a.shape == b.shape and ((a == b) | ((a != a) & (b != b))).all()


def run(ind, np):
    n = 300
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + 0.5 + 0.2 * np.abs(np.sin(t * 1.7))
    low = np.minimum(open_, close) - 0.5 - 0.2 * np.abs(np.cos(t * 1.3))
    time = 1_700_000_000 + np.arange(n, dtype=np.int64) * 86_400

    # (function, kwargs equal to the defaults, bad kwargs, first finite index)
    single = [
        (ind.py_normdist, dict(period=50, mu=0.0, sigma=1.0), dict(sigma=0.0), 0),
        (ind.py_poissondist, dict(period=50, threshold=5, lambda_scale=10.0), dict(threshold=1001), 0),
        (ind.py_tdist, dict(period=50, df=5.0), dict(df=0.05), 0),
        (ind.py_weibulldist, dict(period=50, shape=2.0, scale=0.5), dict(period=0), 0),
        (ind.py_sigmoid, dict(steepness=0.5), dict(steepness=float("nan")), 199),
        (ind.py_tanh, dict(steepness=0.5), dict(steepness=0.05), 199),
    ]
    for fn, kwargs, bad, first in single:
        out = fn(close)  # defaults
        assert out.shape == (n,), f"{fn.__name__}: shape"
        assert np.isfinite(out[first:]).all(), f"{fn.__name__}: not finite after warm-up"
        if first > 0:
            assert np.isnan(out[first - 1]), f"{fn.__name__}: warm-up"
        assert same(out, fn(list(close), **kwargs)), f"{fn.__name__}: list input"
        expect_value_error(fn, close, **bad)

    # Parameterless transforms.
    s = ind.py_sqrt(close)
    assert s.shape == (n,) and np.allclose(s, np.sqrt(close), rtol=1e-15)
    assert math.isnan(ind.py_sqrt(np.array([-1.0]))[0])
    up, down = ind.py_relu(close)
    assert up.shape == down.shape == (n,) and np.isnan(up[18]) and np.isfinite(up[19:]).all()
    assert ((up >= 0) | np.isnan(up)).all() and ((down <= 0) | np.isnan(down)).all()
    assert same((up, down), ind.py_relu(list(close)))
    assert np.allclose(ind.py_oc2(open_, close), (open_ + close) / 2.0, rtol=1e-15)
    assert np.allclose(ind.py_ohl3(open_, high, low), (open_ + high + low) * 0.333333, rtol=1e-15)
    expect_value_error(ind.py_oc2, open_, close[:-1])

    # Heikin-Ashi: the close is ohlc4 and the high covers the open and close.
    ho, hh, hl, hc = ind.py_ha(open_, high, low, close)
    assert np.allclose(hc, (open_ + high + low + close) / 4.0, rtol=1e-15)
    assert (hh >= np.maximum(ho, hc)).all() and (hl <= np.minimum(ho, hc)).all()
    assert same((ho, hh, hl, hc), ind.py_ha(list(open_), list(high), list(low), list(close)))
    expect_value_error(ind.py_ha, open_, high, low, close[:-1])

    # Period pivots: daily bars, so each bar reads the previous bar.
    pivots = [
        (ind.py_pivotcam, (high, low, close, time), 9),
        (ind.py_pivotdem, (open_, high, low, close, time), 3),
        (ind.py_pivotext, (high, low, close, time), 11),
        (ind.py_pivotwood, (high, low, close, time), 7),
    ]
    for fn, args, k in pivots:
        out = fn(*args)
        assert len(out) == k and all(o.shape == (n,) for o in out), fn.__name__
        assert np.isnan(out[0][0]) and np.isfinite(out[0][1:]).all(), fn.__name__
        assert same(out, fn(*[list(a) for a in args], timeframe="D")), fn.__name__
        for tf in ("W", "M"):
            assert len(fn(*args, timeframe=tf)) == k
        expect_value_error(fn, *args, timeframe="Q")
        expect_value_error(fn, *args[:-1], -args[-1])
        expect_value_error(fn, *args[:-2], args[-2][:-1], args[-1])
    pp = ind.py_pivotwood(high, low, close, time)[0]
    assert np.allclose(pp[1:], (high[:-1] + low[:-1] + 2 * close[:-1]) / 4.0, rtol=1e-15)

    # Reversal signals.
    sh, sl = ind.py_swings(high, low)
    assert sh.shape == sl.shape == (n,) and np.isnan(sh[:10]).all()
    assert same((sh, sl), ind.py_swings(list(high), list(low), lookback=5))
    expect_value_error(ind.py_swings, high, low, lookback=0)
    expect_value_error(ind.py_swings, high, low, lookback=101)
    ph, pl = ind.py_ttmscalper(high, low, close)
    assert ph.shape == pl.shape == (n,) and np.isfinite(ph).any() and np.isfinite(pl).any()
    assert same((ph, pl), ind.py_ttmscalper(list(high), list(low), list(close), use_closes=False))
    i = int(np.where(np.isfinite(ph))[0][0])
    assert ph[i] == high[i - 1] and high[i - 1] > high[i - 2] and high[i - 1] > high[i]
    above, below = ind.py_psar_sr(open_, high, low, close)
    assert above.shape == below.shape == (n,) and (np.isfinite(above) | np.isfinite(below)).any()
    assert not (np.isfinite(above) & np.isfinite(below)).any()
    assert same((above, below), ind.py_psar_sr(list(open_), list(high), list(low), list(close), af_start=0.02, af_increment=0.02, af_max=0.2))
    expect_value_error(ind.py_psar_sr, open_, high, low, close, af_start=0.0)
    expect_value_error(ind.py_psar_sr, open_, high, low, close, af_start=0.3, af_max=0.2)

    # Non-finite input gives NaN there and is skipped.
    c = close.copy()
    c[5] = np.nan
    out = ind.py_normdist(c, 5)
    assert np.isnan(out[5]) and np.isfinite(out[6])
