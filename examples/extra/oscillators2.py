"""Oscillators, group 2 (family J)."""


def market(np, n=200):
    """Small deterministic OHLC series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    open_ = close - 0.2 * np.cos(t / 2.0)
    high = np.maximum(open_, close) + 0.5 + 0.3 * np.cos(t / 3.0) ** 2
    low = np.minimum(open_, close) - 0.5 - 0.2 * np.sin(t / 5.0) ** 2
    return open_, high, low, close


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
    open_, high, low, close = market(np)
    n = close.shape[0]

    # Single-input functions: (function, kwargs equal to the defaults, bad kwargs, outputs, warm-up).
    single = [
        (ind.py_mstoch, dict(stoch_length=20, hp_length=48, ss_length=10), dict(stoch_length=1), 1, 0),
        (ind.py_psl, dict(period=12), dict(period=0), 1, 0),
        (ind.py_qqe, dict(rsi_period=14, smooth_factor=5, qqe_factor=4.236), dict(qqe_factor=0.0), 2, 0),
        (ind.py_reflex, dict(period=20), dict(period=1), 1, 0),
        (ind.py_reverseema, dict(period=20), dict(period=0), 1, 0),
        (ind.py_trendflex, dict(period=20), dict(period=0), 1, 0),
        (ind.py_bias, dict(length=20), dict(length=0), 1, 0),
        (ind.py_pmo, dict(roc_length=35, smooth1=20, smooth2=10, signal_length=10), dict(smooth2=0), 2, 0),
        (ind.py_rsx, dict(length=14), dict(length=0), 1, 1),
        (ind.py_sam, dict(alpha=0.07, cutoff=8), dict(alpha=1.5), 1, 0),
        (ind.py_vel, dict(length=10), dict(length=0), 1, 10),
        (ind.py_ppo_comp, dict(fast_length=12, slow_length=26, signal_length=9), dict(slow_length=0), 3, 0),
        (ind.py_tsi_comp, dict(long_length=25, short_length=13, signal_length=13), dict(long_length=0), 2, 0),
    ]
    for fn, kwargs, bad, k, warm in single:
        out = as_tuple(fn(close))  # defaults
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n, warm)
        assert same(out, as_tuple(fn(list(close), **kwargs))), fn.__name__
        expect_value_error(fn, close, **bad)

    # Bar functions: (function, input arrays, kwargs equal to the defaults, bad kwargs, outputs).
    bar_fns = [
        (ind.py_pgo, (high, low, close), dict(period=14, source="close"), dict(source="open"), 1),
        (ind.py_smi, (high, low, close), dict(k_period=10, k_smooth=3, d_smooth=3, source="close", blau=True), dict(k_period=101), 2),
        (ind.py_squeeze, (high, low, close), dict(period=20, bb_mult=2.0, kc_mult=1.5, source="close"), dict(kc_mult=0.0), 2),
        (ind.py_td_seq, (high, low, close), dict(compare_period=4), dict(compare_period=0), 2),
        (ind.py_cfb, (high, low, close), dict(depth=10, length=8, jma_period=5, jma_phase=0, source="hlcc4"), dict(jma_phase=101), 1),
        (ind.py_asi, (open_, high, low, close), dict(limit_move=3.0), dict(limit_move=0.0), 1),
        (ind.py_bop_comp, (open_, high, low, close), dict(smoothing=14), dict(smoothing=100_001), 1),
    ]
    for fn, arrays, kwargs, bad, k in bar_fns:
        out = as_tuple(fn(*arrays))
        assert len(out) == k, fn.__name__
        check_outputs(np, fn.__name__, out, n)
        assert same(out, as_tuple(fn(*[list(a) for a in arrays], **kwargs))), fn.__name__
        expect_value_error(fn, *arrays, **bad)
        expect_value_error(fn, *([arrays[0][:-1]] + list(arrays[1:])))

    # Known values.
    raw = ind.py_bop_comp(open_, high, low, close, smoothing=0)
    assert abs(raw[7] - (close[7] - open_[7]) / (high[7] - low[7])) < 1e-15
    assert ind.py_psl(np.arange(30, dtype=float), period=5)[29] == 100.0
    assert ind.py_bias(np.full(10, 5.0))[9] == 0.0
    squeeze = ind.py_squeeze(high, low, close)[1]
    assert set(np.unique(squeeze)) <= {0.0, 1.0}
    setup = ind.py_td_seq(high, low, close)[0]
    assert (np.abs(setup) <= 9).all()
