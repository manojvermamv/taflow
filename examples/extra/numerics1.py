"""Numeric transforms and distributions (group numerics1)."""
import math


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {args[1:]} {kwargs}")


def same(a, b):
    return a.shape == b.shape and ((a == b) | ((a != a) & (b != b))).all()


def run(ind, np):
    n = 300
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    high = close + 0.5
    low = close - 0.5

    # (function, kwargs equal to the defaults, bad kwargs, first finite index)
    single = [
        (ind.py_accel, dict(period=14), dict(period=1), 2),
        (ind.py_jerk, dict(period=14), dict(period=1), 3),
        (ind.py_betadist, dict(period=50, alpha=2.0, beta=2.0), dict(alpha=0.0), 0),
        (ind.py_binomdist, dict(period=50, trials=20, threshold=10), dict(trials=0), 0),
        (ind.py_expdist, dict(period=50, lambda_=3.0), dict(period=5001), 0),
        (ind.py_fdist, dict(period=50, d1=5.0, d2=5.0), dict(d1=0.05), 0),
        (ind.py_gammadist, dict(period=50, shape=2.0, rate=3.0), dict(rate=float("nan")), 0),
        (ind.py_lognormdist, dict(period=50, mu=0.0, sigma=1.0), dict(sigma=0.0), 0),
        (ind.py_linear, dict(period=200, scale=2.0, offset=20.0), dict(period=0), 0),
        (ind.py_fft, dict(window=64, min_period=4, max_period=32), dict(window=50), 64),
        (ind.py_ifft, dict(window=64, harmonics=5), dict(harmonics=33), 0),
        (ind.py_cwt, dict(scale=10.0, omega=6.0), dict(scale=0.1), 0),
        (ind.py_dwt, dict(levels=4, output=0), dict(output=5), 0),
        (ind.py_standardize, dict(period=20), dict(period=1), 1),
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
    for fn, ref in [(ind.py_exp, np.exp), (ind.py_log, np.log)]:
        out = fn(close)
        assert out.shape == (n,) and np.allclose(out, ref(close), rtol=1e-12), fn.__name__
        assert same(out, fn(list(close)))
    assert np.isnan(ind.py_log(np.array([0.0, -1.0]))).all()
    assert np.isnan(ind.py_exp(np.array([710.0])))[0]

    # Two series: the angle of (high - low, (high + low) / 2).
    a = ind.py_atan2(high - low, (high + low) / 2.0)
    assert a.shape == (n,) and np.allclose(a, np.arctan2(high - low, (high + low) / 2.0), rtol=1e-12)
    assert same(a, ind.py_atan2(list(high - low), list((high + low) / 2.0)))
    expect_value_error(ind.py_atan2, close, close[:-1])
    assert math.isnan(ind.py_atan2(np.array([0.0]), np.array([0.0]))[0])

    # Other settings and positional order.
    assert same(ind.py_fft(close, 128, 6, 40), ind.py_fft(close, window=128, min_period=6, max_period=40))
    assert same(ind.py_binomdist(close, 20, 30, 25), ind.py_binomdist(close, period=20, trials=30, threshold=25))

    # Non-finite input gives NaN there and is skipped.
    c = close.copy()
    c[5] = np.nan
    out = ind.py_standardize(c, 5)
    assert np.isnan(out[5]) and np.isfinite(out[6])

    # Known values: a flat series has a flat linear transform (sma + offset), and the DWT
    # trend plus every detail rebuilds the source.
    assert np.allclose(ind.py_linear(np.full(10, 5.0), 3, 2.0, 1.0), 6.0)
    total = ind.py_dwt(close, 3, 0) + sum(ind.py_dwt(close, 3, k) for k in (1, 2, 3))
    assert np.allclose(total, close, rtol=0, atol=1e-9)
