"""FIR moving averages and forecasts (family B)."""


def market(np, n=200):
    """Small deterministic OHLC series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    high = close + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = close - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    return high, low, close


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def run(ind, np):
    high, low, close = market(np)

    # Single-input functions: (function, default call kwargs, bad kwargs).
    single = [
        (ind.py_crma, dict(period=14), dict(period=3)),
        (ind.py_dwma, dict(period=10), dict(period=0)),
        (ind.py_ilrs, dict(period=14), dict(period=1)),
        (ind.py_nlma, dict(period=14), dict(period=201)),
        (ind.py_nyqma, dict(period=89, nyquist_period=21), dict(period=20, nyquist_period=11)),
        (ind.py_qrma, dict(period=14), dict(period=2)),
        (ind.py_rain, dict(period=2), dict(period=0)),
        (ind.py_sgma, dict(period=9, degree=2), dict(period=8)),
        (ind.py_afirma, dict(period=20, window_type=4, least_squares=False), dict(window_type=5)),
        (ind.py_hma_rounded, dict(period=10), dict(period=0)),
        (ind.py_hend_exact, dict(period=7), dict(period=8)),
        (ind.py_parzen_window, dict(period=14), dict(period=2)),
    ]
    for fn, kwargs, bad in single:
        out = fn(close)  # defaults
        assert out.shape == close.shape and np.isfinite(out).all(), fn.__name__
        assert np.allclose(out, fn(list(close), **kwargs)), fn.__name__
        expect_value_error(fn, close, **bad)

    pma, trigger = ind.py_pma(close)  # default period 7
    assert pma.shape == close.shape and trigger.shape == close.shape
    assert np.isfinite(pma).all() and np.isfinite(trigger).all()
    p2, t2 = ind.py_pma(list(close), period=7)
    assert np.allclose(pma, p2) and np.allclose(trigger, t2)
    expect_value_error(ind.py_pma, close, period=0)

    out = ind.py_rwma(high, low, close)  # default period 14
    assert out.shape == close.shape and np.isfinite(out).all()
    assert np.allclose(out, ind.py_rwma(list(high), list(low), list(close), period=14))
    expect_value_error(ind.py_rwma, high, low, close, period=0)
    expect_value_error(ind.py_rwma, high[:-1], low, close)

    out = ind.py_mlp(high, low, close)
    assert out.shape == close.shape
    assert np.isnan(out[:100]).all() and np.isfinite(out[150:]).all()
    assert np.allclose(out[150:], ind.py_mlp(list(high), list(low), list(close))[150:])
    expect_value_error(ind.py_mlp, high[:-1], low, close)
