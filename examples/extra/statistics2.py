"""Statistics indicators, group 2."""


def series(np, n=200):
    """Small deterministic series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05 + np.cos(t * 1.3) * 0.4
    other = 50.0 + np.cos(t / 5.0) * 2.0 + np.sin(t * 0.9) * 0.7
    return close, other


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
    close, other = series(np)
    n = close.shape[0]

    # One series: (function, kwargs equal to the defaults, bad kwargs, warm-up).
    single = [
        (ind.py_meandev, dict(period=14), dict(period=0), 0),
        (ind.py_percentile, dict(length=14, percentile=25.0), dict(percentile=100.5), 0),
        (ind.py_polyfit, dict(period=20, degree=2), dict(degree=7), 3),
        (ind.py_skew, dict(length=20), dict(length=2), 0),
        (ind.py_stderr, dict(period=14), dict(period=2), 2),
        (ind.py_sum, dict(length=14), dict(length=0), 0),
        (ind.py_theil, dict(length=14), dict(length=0), 0),
        (ind.py_trim, dict(period=20, trim_pct=10), dict(trim_pct=50), 0),
        (ind.py_wins, dict(period=20, win_pct=10), dict(period=2), 19),
        (ind.py_ztest, dict(period=30, mu0=0.0), dict(mu0=float("nan")), 1),
    ]
    for fn, kwargs, bad, warm in single:
        out = fn(close)  # defaults
        check(np, fn.__name__, out, n, warm)
        assert same(out, fn(list(close), **kwargs)), fn.__name__
        expect_value_error(fn, close, **bad)

    # Known values.
    assert np.allclose(ind.py_sum(close, length=5)[4:], np.convolve(close, np.ones(5), "valid"))
    assert np.allclose(ind.py_percentile(close, length=9, percentile=50.0)[8:],
                       [np.median(close[i - 8:i + 1]) for i in range(8, n)])
    sd = np.std(close[-10:], ddof=1)
    assert np.isclose(ind.py_ztest(close, period=10, mu0=100.0)[-1], (close[-10:].mean() - 100.0) / (sd / np.sqrt(10)))

    # Two series.
    rho = ind.py_spearman(close, other)
    check(np, "py_spearman", rho, n, 19)
    assert same(rho, ind.py_spearman(list(close), list(other), length=20))
    assert np.all(np.abs(rho[19:]) <= 1.0)
    assert ind.py_spearman(close, close * 3.0 + 1.0)[-1] == 1.0
    expect_value_error(ind.py_spearman, close, other, length=61)
    expect_value_error(ind.py_spearman, close[:-1], other)
