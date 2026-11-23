"""Volume indicators (family L)."""


def market(np, n=200):
    """Small deterministic OHLCV series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = np.minimum(open_, close) - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    volume = 1000.0 + 500.0 * np.cos(t / 4.0) ** 2
    time = 1_700_000_000 + np.arange(n, dtype=np.int64) * 3600
    return open_, high, low, close, volume, time


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def as_tuple(out):
    return out if isinstance(out, tuple) else (out,)


def check_outputs(np, name, outs, n, finite_from=0):
    for k, o in enumerate(outs):
        assert o.shape == (n,), f"{name} output {k}: shape"
        assert np.isfinite(o[finite_from:]).all(), f"{name} output {k}: not finite after warm-up"


def same(a, b):
    return all(x.shape == y.shape and ((x == y) | ((x != x) & (y != y))).all() for x, y in zip(a, b))


def run(ind, np):
    open_, high, low, close, volume, time = market(np)
    n = close.shape[0]

    # Price and volume pairs: (function, kwargs equal to the defaults, bad kwargs, outputs).
    pairs = [
        (ind.py_aobv, dict(), None, 2),
        (ind.py_evwma, dict(period=20), dict(period=0), 1),
        (ind.py_pvd, dict(price_period=14, volume_period=14, smoothing=3), dict(smoothing=21), 1),
        (ind.py_pvr, dict(), None, 1),
        (ind.py_tvi, dict(min_tick=0.125), dict(min_tick=0.0), 1),
        (ind.py_vf, dict(length=14), dict(length=0), 1),
    ]
    for fn, kwargs, bad, k in pairs:
        out = as_tuple(fn(close, volume))  # defaults
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n)
        assert same(out, as_tuple(fn(list(close), list(volume), **kwargs))), fn.__name__
        if bad is not None:
            expect_value_error(fn, close, volume, **bad)
        expect_value_error(fn, close[:-1], volume)

    # Volume only: (function, kwargs equal to the defaults, bad kwargs, outputs, warm-up).
    single = [
        (ind.py_pvo, dict(fast_period=12, slow_period=26, signal_period=9), dict(slow_period=12), 3, 0),
        (ind.py_vo, dict(short_period=5, long_period=10, signal_period=10), dict(long_period=1), 2, 0),
        (ind.py_vroc_mode, dict(period=12, mode="Point"), dict(mode="Ratio"), 1, 12),
    ]
    for fn, kwargs, bad, k, warm in single:
        out = as_tuple(fn(volume))
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n, warm)
        assert same(out, as_tuple(fn(list(volume), **kwargs))), fn.__name__
        expect_value_error(fn, volume, **bad)
    assert np.isnan(ind.py_vroc_mode(volume)[:12]).all()
    pct = ind.py_vroc_mode(volume, period=3, mode="Percent")
    assert np.allclose(pct[3:], (volume[3:] - volume[:-3]) / volume[:-3] * 100.0)

    # High, low, close, volume: (function, kwargs equal to the defaults, bad kwargs, outputs).
    hlcv = [
        (ind.py_iii, dict(period=14, cumulative=False), dict(period=101), 1),
        (ind.py_va, dict(), None, 1),
        (ind.py_wad, dict(), None, 1),
        (ind.py_vwad, dict(period=20), dict(period=5001), 1),
        (ind.py_kvo_comp, dict(fast_period=34, slow_period=55, signal_period=13), dict(signal_period=0), 3),
    ]
    for fn, kwargs, bad, k in hlcv:
        out = as_tuple(fn(high, low, close, volume))
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n)
        assert same(out, as_tuple(fn(list(high), list(low), list(close), list(volume), **kwargs))), fn.__name__
        if bad is not None:
            expect_value_error(fn, high, low, close, volume, **bad)
        expect_value_error(fn, high, low, close, volume[:-1])
    assert not same((ind.py_iii(high, low, close, volume),), (ind.py_iii(high, low, close, volume, cumulative=True),))

    # Session TWAP: hourly bars, so a daily session spans 24 bars.
    out = ind.py_twap(open_, high, low, close, time)
    check_outputs(np, "py_twap", (out,), n)
    assert same((out,), (ind.py_twap(list(open_), list(high), list(low), list(close), list(time), session="1D", source="ohlc4"),))
    ohlc4 = (open_ + high + low + close) / 4.0
    # Bar 0 is at 22:13 UTC, so the second day runs from bar 2 to bar 25.
    assert np.isclose(out[1], ohlc4[:2].mean()) and np.isclose(out[25], ohlc4[2:26].mean())
    for s in ["15m", "4H", "1W", "1M", "3M", "6M", "12M", "Never"]:
        check_outputs(np, "py_twap " + s, (ind.py_twap(open_, high, low, close, time, session=s),), n)
    assert np.isclose(ind.py_twap(open_, high, low, close, time, session="Never", source="close")[-1], close.mean())
    expect_value_error(ind.py_twap, open_, high, low, close, time, session="2D")
    expect_value_error(ind.py_twap, open_, high, low, close, time, session="0m")
    expect_value_error(ind.py_twap, open_, high, low, close, time, source="hl3")
    expect_value_error(ind.py_twap, open_, high, low, close, -time)
    expect_value_error(ind.py_twap, open_, high, low, close[:-1], time)
