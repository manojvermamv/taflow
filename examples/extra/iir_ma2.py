"""IIR moving averages (family A, second group)."""


def market(np, n=200):
    """Small deterministic price series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    return 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def check_single(ind, np, name, defaults, bad):
    """Defaults run, shape matches, list input and explicit defaults agree, bad params raise."""
    close = market(np)
    fn = getattr(ind, name)
    out = fn(close)
    assert out.shape == close.shape, name
    assert np.isfinite(out).all(), name
    assert np.allclose(out, fn(list(close), **defaults), equal_nan=True), name
    for kwargs in bad:
        expect_value_error(fn, close, **kwargs)


def run(ind, np):
    close = market(np)
    opn = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(opn, close) + 0.5
    low = np.minimum(opn, close) - 0.5

    check_single(ind, np, "py_mcnma", {"period": 14}, [{"period": 0}])
    check_single(ind, np, "py_nma", {"period": 40}, [{"period": 0}])
    check_single(ind, np, "py_qema", {"period": 20}, [{"period": 0}])
    check_single(ind, np, "py_rema", {"period": 10, "lambda_": 0.5}, [{"period": 0}, {"lambda_": 1.5}, {"lambda_": float("nan")}])
    check_single(ind, np, "py_rgma", {"period": 10, "passes": 3}, [{"period": 0}, {"passes": 0}, {"passes": 11}])
    check_single(ind, np, "py_zltema", {"period": 10}, [{"period": 0}])

    # MAMA returns (mama, fama); a few early bars may be NaN while the recursion restarts.
    mama, fama = ind.py_mama(close)  # defaults 0.5, 0.05
    assert mama.shape == close.shape and fama.shape == close.shape
    assert np.isfinite(mama[-100:]).all() and np.array_equal(np.isnan(mama), np.isnan(fama))
    m2, f2 = ind.py_mama(list(close), fast_limit=0.5, slow_limit=0.05)
    assert np.allclose(mama, m2, equal_nan=True) and np.allclose(fama, f2, equal_nan=True)
    expect_value_error(ind.py_mama, close, fast_limit=1.0)
    expect_value_error(ind.py_mama, close, slow_limit=0.0)
    expect_value_error(ind.py_mama, close, fast_limit=0.3, slow_limit=0.4)

    # MAVP takes a per-bar period series.
    periods = np.full_like(close, 10.0)
    out = ind.py_mavp(close, periods)  # defaults 2, 30
    assert out.shape == close.shape and np.isfinite(out).all()
    assert np.allclose(out, ind.py_mavp(list(close), list(periods), min_period=2, max_period=30))
    expect_value_error(ind.py_mavp, close, periods, min_period=0)
    expect_value_error(ind.py_mavp, close, periods, min_period=5, max_period=4)
    expect_value_error(ind.py_mavp, close, periods[:-1])

    # TRAMA takes high, low and close; its warm-up alternates between values and NaN.
    out = ind.py_trama(high, low, close)  # default period 14
    assert out.shape == close.shape and np.isfinite(out[13:]).all() and np.isnan(out[1])
    assert np.allclose(out, ind.py_trama(list(high), list(low), list(close), period=14), equal_nan=True)
    expect_value_error(ind.py_trama, high, low, close, period=0)
    expect_value_error(ind.py_trama, high[:-1], low, close)

    vama_defaults = {"base_length": 20, "short_atr": 10, "long_atr": 50, "min_length": 5, "max_length": 100}
    out = ind.py_vama(high, low, close)
    assert out.shape == close.shape and np.isfinite(out).all()
    assert np.allclose(out, ind.py_vama(list(high), list(low), list(close), **vama_defaults))
    expect_value_error(ind.py_vama, high, low, close, base_length=0)
    expect_value_error(ind.py_vama, high, low, close, min_length=50, max_length=40)
    expect_value_error(ind.py_vama, high, low[:-1], close)

    yz_defaults = {"yzv_short": 3, "yzv_long": 50, "percentile_lookback": 100, "min_length": 5, "max_length": 100}
    out = ind.py_yzvama(opn, high, low, close)
    assert out.shape == close.shape and np.isfinite(out).all()
    assert np.allclose(out, ind.py_yzvama(list(opn), list(high), list(low), list(close), **yz_defaults))
    expect_value_error(ind.py_yzvama, opn, high, low, close, yzv_short=0)
    expect_value_error(ind.py_yzvama, opn, high, low, close, min_length=50, max_length=40)
    expect_value_error(ind.py_yzvama, opn[:-1], high, low, close)
