"""Trend dynamics indicators."""


def market(np, n=200):
    """Small deterministic OHLC series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    open_ = close - 0.2 * np.cos(t / 4.0)
    high = np.maximum(open_, close) + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = np.minimum(open_, close) - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    return open_, high, low, close


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def run(ind, np):
    def same(a, b):
        """Equal arrays, with NaN in the same places."""
        return a.shape == b.shape and np.allclose(a, b, equal_nan=True)

    open_, high, low, close = market(np)

    # Single-input functions with one output: (function, kwargs, bad kwargs, first finite).
    single = [
        (ind.py_ht_trendmode, dict(), None, 0),
        (ind.py_pfe, dict(period=10, smooth=5), dict(period=1), 10),
        (ind.py_ravi, dict(short_period=7, long_period=65), dict(short_period=65), 64),
        (ind.py_vhf, dict(period=28), dict(period=1), 28),
    ]
    for fn, kwargs, bad, first in single:
        out = fn(close)  # defaults
        assert out.shape == close.shape, fn.__name__
        assert np.isnan(out[:first]).all() and np.isfinite(out[first:]).all(), fn.__name__
        assert same(out, fn(list(close), **kwargs)), fn.__name__
        if bad is not None:
            expect_value_error(fn, close, **bad)

    trend, strength = ind.py_amat(close)
    assert trend.shape == close.shape and np.isfinite(strength).all()
    assert set(np.unique(trend)) <= {-1.0, 0.0, 1.0}
    t2, s2 = ind.py_amat(list(close), fast=10, slow=50)
    assert same(trend, t2) and same(strength, s2)
    expect_value_error(ind.py_amat, close, slow=1)

    outs = ind.py_ttm(close)
    assert len(outs) == 4 and all(o.shape == close.shape and np.isfinite(o).all() for o in outs)
    assert all(same(a, b) for a, b in zip(outs, ind.py_ttm(list(close), period=6)))
    expect_value_error(ind.py_ttm, close, period=0)

    out = ind.py_dmx(high, low)
    assert out.shape == close.shape and np.isfinite(out).all()
    assert same(out, ind.py_dmx(list(high), list(low), period=14))
    expect_value_error(ind.py_dmx, high, low, period=0)
    expect_value_error(ind.py_dmx, high[:-1], low)

    line, state = ind.py_ghla(high, low, close)
    assert line.shape == close.shape and np.isnan(line[:2]).all() and np.isfinite(line[2:]).all()
    assert set(np.unique(state)) <= {-1.0, 1.0}
    l2, st2 = ind.py_ghla(list(high), list(low), list(close), period=3)
    assert same(line, l2) and same(state, st2)
    expect_value_error(ind.py_ghla, high, low, close, period=101)
    expect_value_error(ind.py_ghla, high, low[:-1], close)

    out = ind.py_qstick(open_, close)
    assert out.shape == close.shape and np.isfinite(out).all()
    assert same(out, ind.py_qstick(list(open_), list(close), length=14, ma_type="SMA"))
    assert np.isfinite(ind.py_qstick(open_, close, ma_type="EMA")).all()
    expect_value_error(ind.py_qstick, open_, close, ma_type="WMA")
    expect_value_error(ind.py_qstick, open_, close, length=0)
    expect_value_error(ind.py_qstick, open_[:-1], close)

    outs = ind.py_adxr_capped(high, low, close)
    assert len(outs) == 4
    for o in outs:
        assert o.shape == close.shape and np.isnan(o[0]) and np.isfinite(o[1:]).all()
    assert all(same(a, b) for a, b in zip(outs, ind.py_adxr_capped(list(high), list(low), list(close), period=14, rating_period=14)))
    expect_value_error(ind.py_adxr_capped, high, low, close, rating_period=0)

    up, down = ind.py_aroon_pw(high, low)
    osc = ind.py_aroonosc_pw(high, low)
    assert up.shape == close.shape and np.isnan(up[:24]).all() and np.isfinite(up[24:]).all()
    assert same(osc, up - down)
    u2, d2 = ind.py_aroon_pw(list(high), list(low), period=25)
    assert same(up, u2) and same(down, d2)
    expect_value_error(ind.py_aroon_pw, high, low, period=0)
    expect_value_error(ind.py_aroonosc_pw, high[:-1], low)
