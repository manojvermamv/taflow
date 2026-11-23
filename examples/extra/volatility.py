"""Volatility indicators (family K)."""


def market(np, n=200):
    """Small deterministic OHLC series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    open_ = np.concatenate(([close[0]], close[:-1])) + 0.1 * np.sin(t / 2.0)
    high = np.maximum(open_, close) + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = np.minimum(open_, close) - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    return open_, high, low, close


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def same(a, b):
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    return all(x.shape == y.shape and ((x == y) | ((x != x) & (y != y))).all() for x, y in zip(a, b))


def check_outputs(np, name, out, n, finite_from):
    outs = out if isinstance(out, tuple) else (out,)
    for k, o in enumerate(outs):
        assert o.shape == (n,), f"{name} output {k}: shape"
        assert np.isfinite(o[finite_from:]).all(), f"{name} output {k}: not finite after warm-up"


def run(ind, np):
    open_, high, low, close = market(np)
    n = close.shape[0]
    inputs = {"o": open_, "h": high, "l": low, "c": close}

    # (function, input keys, kwargs equal to the defaults, bad kwargs, first finite index)
    cases = [
        (ind.py_adr, "hl", dict(length=14, method="SMA"), dict(method="XMA"), 0),
        (ind.py_atrn, "hlc", dict(length=14), dict(length=0), 0),
        (ind.py_bbw, "c", dict(period=20, multiplier=2.0), dict(period=1), 1),
        (ind.py_bbwn, "c", dict(period=20, multiplier=2.0, lookback=252), dict(lookback=0), 0),
        (ind.py_bbwp, "c", dict(period=20, multiplier=2.0, lookback=252), dict(multiplier=0.0), 0),
        (ind.py_ccv, "c", dict(length=20, method="SMA"), dict(method="HMA"), 1),
        (ind.py_cv, "c", dict(length=20, alpha=0.2, beta=0.7), dict(alpha=0.5, beta=0.5), 0),
        (ind.py_etherm, "hl", dict(period=22), dict(period=0), 0),
        (ind.py_ewma, "c", dict(length=20, annualize=True, annual_periods=252), dict(annual_periods=0), 0),
        (ind.py_gkv, "ohlc", dict(length=20, annualize=True, annual_periods=252), dict(length=0), 0),
        (ind.py_hlv, "hl", dict(length=20, annualize=True, annual_periods=252), dict(length=0), 0),
        (ind.py_jvolty, "c", dict(period=10), dict(period=0), 0),
        (ind.py_jvoltyn, "c", dict(period=10), dict(period=0), 0),
        (ind.py_rsv, "ohlc", dict(length=20, annualize=True, annual_periods=252), dict(length=0), 19),
        (ind.py_rv, "c", dict(length=20, annualize=True, annual_periods=252), dict(length=0), 20),
        (ind.py_vov, "c", dict(volatility_period=20, vov_period=10), dict(vov_period=0), 0),
        (ind.py_vr, "hlc", dict(period=14), dict(period=0), 0),
        (ind.py_yzv, "ohlc", dict(length=20), dict(length=0), 0),
        (ind.py_hvpop, "c", dict(length=20, annualize=True, annual_periods=252), dict(length=1), 1),
        (ind.py_uirh, "c", dict(period=14), dict(period=0), 13),
    ]
    for fn, keys, kwargs, bad, warm in cases:
        args = [inputs[k] for k in keys]
        out = fn(*args)  # defaults
        check_outputs(np, fn.__name__, out, n, warm)
        assert same(out, fn(*[list(a) for a in args], **kwargs)), f"{fn.__name__}: list input"
        expect_value_error(fn, *args, **bad)
        if len(args) > 1:
            expect_value_error(fn, *args[:-1], args[-1][:-1], **kwargs)

    # Other settings run, and positional arguments follow the documented order.
    check_outputs(np, "py_adr EMA", ind.py_adr(high, low, 9, "EMA"), n, 0)
    check_outputs(np, "py_ccv WMA", ind.py_ccv(close, 10, "WMA"), n, 1)
    expect_value_error(ind.py_adr, high, low, length=501)
    assert same(ind.py_bbwn(close), ind.py_bbwn(close, 20, 2.0, 252))
    assert same(ind.py_gkv(open_, high, low, close), ind.py_gkv(open_, high, low, close, 20, True, 252))

    # Non-finite input gives NaN there and is skipped.
    c = close.copy()
    c[5] = np.nan
    out = ind.py_vov(c)
    assert np.isnan(out[5]) and np.isfinite(out[6])

    # Known values: VR's first bar is 1 / period; JVOLTYN is 0.5 on the first value.
    assert abs(ind.py_vr(high, low, close, 14)[0] - 1.0 / 14.0) < 1e-12
    assert ind.py_jvoltyn(close)[0] == 0.5
