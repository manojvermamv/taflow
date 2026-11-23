"""Oscillators, group 1 (family I)."""


def market(np, n=200):
    """Small deterministic OHLCV series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    open_ = close - 0.2 * np.cos(t / 2.0)
    high = np.maximum(open_, close) + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = np.minimum(open_, close) - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    volume = 1000.0 + 500.0 * np.cos(t / 4.0) ** 2
    return open_, high, low, close, volume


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
    open_, high, low, close, volume = market(np)
    n = close.shape[0]

    # Single-input functions: (function, kwargs equal to the defaults, bad kwargs, outputs, warm-up).
    single = [
        (ind.py_bbi, dict(p1=3, p2=6, p3=12, p4=24), dict(p4=5001), 1, 0),
        (ind.py_cfo, dict(period=14), dict(period=1), 1, 13),
        (ind.py_cti, dict(period=20), dict(period=1), 1, 1),
        (ind.py_deco, dict(short_period=30, long_period=60), dict(short_period=60), 1, 0),
        (ind.py_dosc, dict(rsi_period=14, ema1_period=5, ema2_period=3, sig_period=9), dict(sig_period=0), 1, 0),
        (ind.py_dymoi, dict(base_period=14, short_period=5, long_period=10, min_period=3, max_period=30), dict(long_period=5), 1, 0),
        (ind.py_er, dict(period=10), dict(period=501), 1, 0),
        (ind.py_fisher_ema, dict(period=10), dict(period=0), 2, 0),
        (ind.py_inertia, dict(length=20), dict(length=0), 1, 0),
        (ind.py_kri, dict(period=14), dict(period=0), 1, 0),
        (ind.py_lrsi, dict(gamma=0.5), dict(gamma=1.5), 1, 0),
        (ind.py_stc_comp, dict(cycle_length=12, fast_length=26, slow_length=50, smoothing="sigmoid"), dict(smoothing="x"), 1, 0),
        (ind.py_crsi_comp, dict(rsi_period=3, streak_period=2, rank_period=100), dict(rank_period=1001), 1, 0),
    ]
    for fn, kwargs, bad, k, warm in single:
        out = as_tuple(fn(close))  # defaults
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n, warm)
        assert same(out, as_tuple(fn(list(close), **kwargs))), fn.__name__
        expect_value_error(fn, close, **bad)

    # Bar functions: (function, input arrays, kwargs equal to the defaults, bad kwargs, outputs).
    bar_fns = [
        (ind.py_bbs, (high, low, close), dict(bb_period=20, bb_mult=2.0, kc_period=20, kc_mult=1.5, source="close"), dict(source="open"), 7),
        (ind.py_brar, (open_, high, low, close), dict(period=26), dict(period=0), 2),
        (ind.py_dem, (high, low), dict(period=14), dict(period=5001), 1),
        (ind.py_fisher04, (high, low), dict(length=10), dict(length=0), 2),
        (ind.py_imi, (open_, close), dict(period=14), dict(period=0), 1),
        (ind.py_kdj, (high, low, close), dict(length=9, signal=3), dict(signal=51), 3),
        (ind.py_marketfi, (high, low, volume), dict(), None, 1),
    ]
    for fn, arrays, kwargs, bad, k in bar_fns:
        out = as_tuple(fn(*arrays))
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n)
        assert same(out, as_tuple(fn(*[list(a) for a in arrays], **kwargs))), fn.__name__
        if bad is not None:
            expect_value_error(fn, *arrays, **bad)
        expect_value_error(fn, *([arrays[0][:-1]] + list(arrays[1:])))

    # Known values.
    assert abs(ind.py_marketfi(high, low, volume)[7] - (high[7] - low[7]) / volume[7]) < 1e-15
    assert ind.py_kri(np.full(10, 5.0))[9] == 0.0
    assert ind.py_er(np.arange(30, dtype=float), period=5)[29] == 1.0
    squeeze = ind.py_bbs(high, low, close)[6]
    assert set(np.unique(squeeze)) <= {0.0, 1.0}
