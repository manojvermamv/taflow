"""Statistics indicators, group 1."""


def series(np, n=200):
    """Small deterministic series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05 + np.cos(t * 1.3) * 0.4
    other = 50.0 + np.cos(t / 5.0) * 2.0 + np.sin(t * 0.9) * 0.7
    volume = np.floor(1000.0 + 500.0 * np.cos(t / 4.0) ** 2)
    return close, other, volume


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def same(a, b):
    return a.shape == b.shape and ((a == b) | ((a != a) & (b != b))).all()


def check(np, name, out, n, finite_from):
    assert out.shape == (n,), f"{name}: shape"
    assert np.isfinite(out[finite_from:]).all(), f"{name}: not finite after warm-up"


def run(ind, np):
    close, other, volume = series(np)
    n = close.shape[0]

    # One series: (function, kwargs equal to the defaults, bad kwargs, warm-up).
    single = [
        (ind.py_cma, dict(), None, 0),
        (ind.py_entropy, dict(length=14), dict(length=0), 1),
        (ind.py_geomean, dict(length=14), dict(length=0), 0),
        (ind.py_harmean, dict(length=14), dict(length=0), 0),
        (ind.py_hurst, dict(length=100), dict(length=19), 100),
        (ind.py_iqr, dict(length=20), dict(length=1), 0),
        (ind.py_jb, dict(length=20), dict(length=201), 19),
        (ind.py_kurtosis, dict(period=14), dict(period=3), 3),
    ]
    for fn, kwargs, bad, warm in single:
        out = fn(close)  # defaults
        check(np, fn.__name__, out, n, warm)
        assert same(out, fn(list(close), **kwargs)), fn.__name__
        if bad is not None:
            expect_value_error(fn, close, **bad)
    assert np.allclose(ind.py_cma(close), np.cumsum(close) / np.arange(1, n + 1))

    # Exact-value mode: volume repeats, so there is a mode on most bars.
    mode = ind.py_mode_exact(volume)
    assert mode.shape == (n,) and same(mode, ind.py_mode_exact(list(volume), length=14))
    assert np.isin(mode[np.isfinite(mode)], volume).all()
    assert same(ind.py_mode_exact([1.0, 2.0, 1.0, 2.0, 3.0], length=5), np.array([1.0, np.nan, 1.0, 2.0, 2.0]))
    expect_value_error(ind.py_mode_exact, volume, length=0)

    # Two series: (function, kwargs equal to the defaults, bad kwargs, warm-up).
    pairs = [
        (ind.py_covariance, dict(period=20), dict(period=5001), 1),
        (ind.py_cointegration, dict(period=20), dict(period=1), 2),
        (ind.py_granger, dict(period=20), dict(period=3), 5),
        (ind.py_kendall, dict(period=20), dict(period=61), 19),
    ]
    for fn, kwargs, bad, warm in pairs:
        out = fn(close, other)  # defaults
        check(np, fn.__name__, out, n, warm)
        assert same(out, fn(list(close), list(other), **kwargs)), fn.__name__
        expect_value_error(fn, close, other, **bad)
        expect_value_error(fn, close[:-1], other)
    cov = ind.py_covariance(close, other, period=5)
    assert np.isclose(cov[-1], np.cov(close[-5:], other[-5:], bias=True)[0, 1])
