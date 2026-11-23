"""Error metrics (family M)."""
import math


def market(np, n=200):
    """Small deterministic actual and predicted series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    actual = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    predicted = np.concatenate(([actual[0]], actual[:-1])) + 0.1 * np.sin(t / 2.0)
    volume = 1000.0 + 500.0 * np.cos(t / 3.0) ** 2
    return actual, predicted, volume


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
    actual, predicted, volume = market(np)
    n = actual.shape[0]

    # Single source compared with its own EMA: (function, kwargs equal to the defaults,
    # bad kwargs, first finite index of the metric with period 100).
    single = [
        (ind.py_emamae, dict(period=100), dict(period=0), 99),
        (ind.py_emarmse, dict(period=100), dict(period=0), 99),
        (ind.py_huber, dict(period=100, delta=1.345), dict(delta=0.05), 99),
        (ind.py_mapd, dict(period=100), dict(period=0), 99),
        (ind.py_mape, dict(period=100), dict(period=0), 99),
        (ind.py_me, dict(period=100), dict(period=5001), 99),
        (ind.py_mpe, dict(period=100), dict(period=0), 99),
        (ind.py_mse, dict(period=100), dict(period=0), 99),
        (ind.py_msle, dict(period=100), dict(period=4001), 99),
        (ind.py_rmsle, dict(period=100), dict(period=0), 99),
        (ind.py_smape, dict(period=100), dict(period=0), 99),
        (ind.py_rae, dict(period=100), dict(period=0), 99),
        (ind.py_rse, dict(period=100), dict(period=0), 99),
        (ind.py_rsquared, dict(period=100), dict(period=0), 99),
    ]
    for fn, kwargs, bad, warm in single:
        out = fn(actual)  # defaults
        assert isinstance(out, tuple) and len(out) == 2, f"{fn.__name__}: (metric, ema)"
        check_outputs(np, fn.__name__, out, n, warm)
        if fn is not ind.py_smape:  # SMAPE counts 0 while the EMA warms up
            assert np.isnan(out[0][warm - 1]), f"{fn.__name__}: warm-up"
        assert same(out, fn(list(actual), **kwargs)), f"{fn.__name__}: list input"
        expect_value_error(fn, actual, **bad)

    # Actual against predicted: (function, kwargs equal to the defaults, bad kwargs).
    pairs = [
        (ind.py_logcosh, dict(length=14), dict(length=0)),
        (ind.py_maape, dict(length=14), dict(length=0)),
        (ind.py_mdae, dict(length=14), dict(length=0)),
        (ind.py_mdape, dict(length=14), dict(length=0)),
        (ind.py_mrae, dict(length=14), dict(length=0)),
        (ind.py_pseudohuber, dict(length=14, delta=1.0), dict(delta=0.0)),
        (ind.py_quantileloss, dict(length=14, quantile=0.5), dict(quantile=1.0)),
        (ind.py_theilu, dict(length=14), dict(length=0)),
        (ind.py_tukeybiweight, dict(length=14, c=4.685), dict(c=0.0)),
        (ind.py_wmape, dict(length=14), dict(length=0)),
        (ind.py_wrmse, dict(length=14), dict(length=0)),
    ]
    for fn, kwargs, bad in pairs:
        out = fn(actual, predicted)  # defaults
        check_outputs(np, fn.__name__, out, n, 13)
        assert np.isnan(out[12]), f"{fn.__name__}: warm-up"
        assert same(out, fn(list(actual), list(predicted), **kwargs)), f"{fn.__name__}: list input"
        expect_value_error(fn, actual, predicted, **bad)
        expect_value_error(fn, actual, predicted[:-1], **kwargs)

    # Other settings run, and positional arguments follow the documented order.
    check_outputs(np, "py_huber 20", ind.py_huber(actual, 20, 0.5), n, 19)
    assert same(ind.py_quantileloss(actual, predicted), ind.py_quantileloss(actual, predicted, 14, 0.5))
    weighted = ind.py_wrmse(actual, predicted, 9, volume)
    check_outputs(np, "py_wrmse weighted", weighted, n, 8)
    assert same(ind.py_wrmse(actual, predicted, 9, np.ones(n)), ind.py_wrmse(actual, predicted, 9))
    expect_value_error(ind.py_wrmse, actual, predicted, 9, volume[:-1])

    # Non-finite input gives NaN there and is skipped.
    a = actual.copy()
    a[5] = np.nan
    out = ind.py_mdae(a, predicted, 3)
    assert np.isnan(out[5]) and np.isfinite(out[6])
    m, e = ind.py_mse(a, 3)
    assert np.isnan(m[5]) and np.isnan(e[5]) and np.isfinite(m[6])

    # Known values: a perfect forecast scores 0; MSE with period 1 is 0 (the EMA is the source).
    assert ind.py_theilu(actual, actual)[-1] == 0.0
    assert ind.py_mse(actual, 1)[0][-1] == 0.0
    # Huber equals half the squared error when every error is within delta.
    h = ind.py_huber(actual, 5, 1000.0)[0]
    m = ind.py_mse(actual, 5)[0]
    assert math.isclose(h[-1], 0.5 * m[-1], rel_tol=1e-12)
