"""Digital filters, group 1."""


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


def single(ind, np, close, fn, kwargs, bad, warmup=0):
    """Defaults run, shapes match, list input with explicit parameters agrees, bad input raises."""
    out = fn(close)
    assert out.shape == close.shape, fn.__name__
    assert np.isnan(out[:warmup]).all() and np.isfinite(out[warmup:]).all(), fn.__name__
    assert np.allclose(out, fn(list(close), **kwargs), equal_nan=True), fn.__name__
    expect_value_error(fn, close, **bad)


def run(ind, np):
    close = market(np)

    single(ind, np, close, ind.py_butter, {"length": 20}, {"length": 1})
    single(ind, np, close, ind.py_butter3, {"length": 20}, {"length": 1})
    single(ind, np, close, ind.py_bessel, {"length": 20}, {"length": 1})
    single(ind, np, close, ind.py_elliptic, {"length": 20}, {"length": 1})
    single(ind, np, close, ind.py_cheby1, {"length": 20, "ripple": 1.0}, {"ripple": 0.0})
    single(ind, np, close, ind.py_cheby2, {"length": 10, "attenuation": 5.0}, {"attenuation": 0.0})
    single(ind, np, close, ind.py_ssf2, {"length": 20}, {"length": 0})
    single(ind, np, close, ind.py_ssf3, {"length": 20}, {"length": 0})
    single(ind, np, close, ind.py_hpf, {"length": 40}, {"length": 0})
    single(ind, np, close, ind.py_bpf, {"lower": 10, "upper": 20}, {"lower": 0})
    single(ind, np, close, ind.py_alaguerre, {"length": 20, "median_length": 5}, {"length": 201})
    single(ind, np, close, ind.py_baxterking, {"p_low": 6, "p_high": 32, "k": 12}, {"p_high": 6}, warmup=24)
    single(ind, np, close, ind.py_cfitz, {"p_low": 6, "p_high": 32, "max_lookback": 500}, {"max_lookback": 5})
    single(ind, np, close, ind.py_gauss, {"sigma": 1.0}, {"sigma": 0.0})
    single(ind, np, close, ind.py_bilateral, {"length": 20, "sigma_s_ratio": 0.5, "sigma_r_mult": 1.0}, {"length": 1}, warmup=19)
    single(ind, np, close, ind.py_edcf, {"length": 15}, {"length": 51})

    agc, filt = ind.py_agc(close)
    assert agc.shape == close.shape and filt.shape == close.shape
    assert np.isfinite(agc).all() and np.isfinite(filt).all() and (np.abs(agc) <= 1.0).all()
    a2, f2 = ind.py_agc(list(close), decay=0.991, hp_length=48, ss_length=10)
    assert np.allclose(agc, a2) and np.allclose(filt, f2)
    expect_value_error(ind.py_agc, close, decay=0.5)

    trend, cycle = ind.py_hp(close)
    assert trend.shape == close.shape and np.allclose(trend + cycle, close)
    t2, c2 = ind.py_hp(list(close), lambda_=677.0)
    assert np.allclose(trend, t2) and np.allclose(cycle, c2)
    expect_value_error(ind.py_hp, close, lambda_=0.0)
