"""Digital filters, group 2."""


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


def single(ind, np, close, fn, kwargs, bad, nan_at=()):
    """Defaults run, shapes match, list input with explicit parameters agrees, bad input raises."""
    out = fn(close)
    assert out.shape == close.shape, fn.__name__
    nan = np.zeros(close.shape, dtype=bool)
    nan[list(nan_at)] = True
    assert np.isnan(out[nan]).all() and np.isfinite(out[~nan]).all(), fn.__name__
    assert np.allclose(out, fn(list(close), **kwargs), equal_nan=True), fn.__name__
    expect_value_error(fn, close, **bad)


def run(ind, np):
    close = market(np)

    single(ind, np, close, ind.py_lms, {"order": 16, "mu": 0.5}, {"order": 1}, nan_at=range(16))
    single(ind, np, close, ind.py_loess, {"length": 7}, {"length": 8}, nan_at=[1])
    single(ind, np, close, ind.py_modf, {"period": 14, "beta": 0.8, "feedback": False, "fb_weight": 0.5}, {"beta": 2.0})
    single(ind, np, close, ind.py_notch, {"period": 14, "bandwidth": 0.3}, {"period": 1})
    single(ind, np, close, ind.py_nw, {"period": 64, "bandwidth": 8.0}, {"period": 0})
    single(ind, np, close, ind.py_oneeuro, {"min_cutoff": 1.0, "beta": 0.007, "d_cutoff": 1.0}, {"beta": -1.0})
    single(ind, np, close, ind.py_rls, {"order": 16, "lambda_": 0.99}, {"lambda_": 1.5}, nan_at=[0, 1])
    single(ind, np, close, ind.py_rmed, {"period": 12}, {"period": 0})
    single(ind, np, close, ind.py_roofing, {"hp_length": 48, "ss_length": 10}, {"hp_length": 0})
    single(ind, np, close, ind.py_sak, {"filter_type": "BP", "period": 20, "n": 10, "delta": 0.1}, {"period": 1})
    single(ind, np, close, ind.py_sgf, {"window": 21, "order": 2}, {"window": 20})
    single(ind, np, close, ind.py_usf, {"length": 20}, {"length": 0})
    single(ind, np, close, ind.py_wavelet, {"levels": 4, "threshold": 1.0}, {"levels": 9})
    single(ind, np, close, ind.py_wiener, {"length": 20, "smooth": 10}, {"length": 4}, nan_at=range(18))

    sma = ind.py_sak(close, filter_type="SMA", n=10)
    assert np.isclose(sma[-1], close[-10:].mean())
    expect_value_error(ind.py_sak, close, filter_type="XYZ")
    expect_value_error(ind.py_sak, close, filter_type="EMA", period=4)

    pb, up, lo = ind.py_spbf(close)
    assert pb.shape == close.shape and np.isfinite(pb).all() and np.allclose(up, -lo) and (up >= 0).all()
    p2, u2, l2 = ind.py_spbf(list(close), short_period=40, long_period=60, rms_period=50)
    assert np.allclose(pb, p2) and np.allclose(up, u2) and np.allclose(lo, l2)
    expect_value_error(ind.py_spbf, close, rms_period=0)

    voss, filt = ind.py_voss(close)
    assert voss.shape == close.shape and np.isfinite(voss).all() and (filt[:6] == 0).all()
    v2, f2 = ind.py_voss(list(close), period=20, predict=3, bandwidth=0.25)
    assert np.allclose(voss, v2) and np.allclose(filt, f2)
    expect_value_error(ind.py_voss, close, predict=0)
