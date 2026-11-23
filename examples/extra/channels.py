"""Price channels and bands (family E)."""


def market(np, n=200):
    """Small deterministic OHLCV series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    high = close + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = close - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    volume = 1000.0 + 500.0 * np.cos(t / 4.0) ** 2
    time = 1_700_000_000 + np.arange(n, dtype=np.int64) * 3600
    return high, low, close, volume, time


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def check_outputs(np, name, outs, n, finite_from=0):
    for k, o in enumerate(outs):
        assert o.shape == (n,), f"{name} output {k}: shape"
        assert np.isfinite(o[finite_from:]).all(), f"{name} output {k}: not finite after warm-up"


def same(a, b):
    return all(x.shape == y.shape and ((x == y) | ((x != x) & (y != y))).all() for x, y in zip(a, b))


def run(ind, np):
    high, low, close, volume, time = market(np)
    n = close.shape[0]

    # Single-input functions: (function, kwargs equal to the defaults, bad kwargs, warm-up).
    single = [
        (ind.py_aberr, dict(period=20, ma_type="SMA", multiplier=2.0), dict(ma_type="XMA"), 19),
        (ind.py_regchannel, dict(period=20, multiplier=2.0), dict(period=1), 19),
        (ind.py_ubands, dict(length=20, multiplier=1.0), dict(multiplier=0.0), 0),
        (ind.py_maenv, dict(period=20, percentage=1.0, ma_type="EMA"), dict(percentage=0.0), 0),
    ]
    for fn, kwargs, bad, warm in single:
        out = fn(close)  # defaults
        assert len(out) == 3, fn.__name__
        check_outputs(np, fn.__name__, out, n, warm)
        assert same(out, fn(list(close), **kwargs)), fn.__name__
        expect_value_error(fn, close, **bad)
        expect_value_error(fn, close, **{"length" if fn is ind.py_ubands else "period": 0})

    # Bar functions taking high, low, close: (function, kwargs equal to the defaults, bad, outputs).
    hlc = [
        (ind.py_apchannel, dict(p1_back=45, p2_back=30, p3_back=15), dict(p1_back=0), 3),
        (ind.py_apz, dict(period=20, band_mult=2.0, source="close"), dict(period=5001), 3),
        (ind.py_jbands, dict(period=10, source="close"), dict(source="open"), 2),
        (ind.py_stbands, dict(period=10, multiplier=3.0, source="close"), dict(multiplier=0.0), 2),
        (ind.py_uchannel, dict(str_length=20, length=20, multiplier=1.0, source="close"), dict(length=0), 3),
        (ind.py_accbands_range, dict(period=20, factor=2.0), dict(factor=0.0), 3),
    ]
    for fn, kwargs, bad, k in hlc:
        out = fn(high, low, close)
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n)
        assert same(out, fn(list(high), list(low), list(close), **kwargs)), fn.__name__
        expect_value_error(fn, high, low, close, **bad)
        expect_value_error(fn, high[:-1], low, close)

    for fn, kwargs in [(ind.py_decaychannel, dict(period=100)), (ind.py_fcb, dict(period=20))]:
        out = fn(high, low)
        assert len(out) == 2, fn.__name__
        check_outputs(np, fn.__name__, out, n)
        assert same(out, fn(list(high), list(low), **kwargs)), fn.__name__
        expect_value_error(fn, high, low, period=0)
        expect_value_error(fn, high[:-1], low)

    # Session VWAPs: hourly bars, so a daily session spans 24 bars.
    out = ind.py_vwapbands(high, low, close, volume, time)
    assert len(out) == 5
    check_outputs(np, "py_vwapbands", out, n)
    assert same(out, ind.py_vwapbands(list(high), list(low), list(close), list(volume), list(time), session="1D", multiplier=1.0, source="hlc3"))
    assert (out[1] >= out[0]).all() and (out[3] >= out[1]).all() and (out[1] > out[0]).any()
    for s in ["15m", "4H", "1W", "1M", "3M", "6M", "12M", "Never"]:
        check_outputs(np, "py_vwapbands " + s, ind.py_vwapbands(high, low, close, volume, time, session=s), n)
    expect_value_error(ind.py_vwapbands, high, low, close, volume, time, session="2D")
    expect_value_error(ind.py_vwapbands, high, low, close, volume, time, multiplier=0.0)
    expect_value_error(ind.py_vwapbands, high, low, close, volume, -time)
    expect_value_error(ind.py_vwapbands, high, low, close, volume[:-1], time)

    out = ind.py_vwapsd(high, low, close, volume, time)
    assert len(out) == 3
    check_outputs(np, "py_vwapsd", out, n)
    assert same(out, ind.py_vwapsd(list(high), list(low), list(close), list(volume), list(time), session="1D", num_devs=2.0, source="hlc3"))
    expect_value_error(ind.py_vwapsd, high, low, close, volume, time, num_devs=6.0)
    expect_value_error(ind.py_vwapsd, high, low, close, volume, time, session="0m")
    expect_value_error(ind.py_vwapsd, high, low, close, volume, time, source="ohlc4")
