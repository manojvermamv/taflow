"""IIR moving averages (family A)."""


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


def check_single(ind, np, name, defaults, bad, warmup=0):
    """Defaults run, shape matches, list input and explicit defaults agree, bad params raise."""
    close = market(np)
    fn = getattr(ind, name)
    out = fn(close)
    assert out.shape == close.shape, name
    assert np.isnan(out[:warmup]).all() and np.isfinite(out[warmup:]).all(), name
    assert np.allclose(out, fn(list(close), **defaults), equal_nan=True), name
    for kwargs in bad:
        expect_value_error(fn, close, **kwargs)


def run(ind, np):
    close = market(np)

    out = ind.py_zldema(close)  # default period 10
    assert out.shape == close.shape and np.isfinite(out).all()
    assert np.allclose(out, ind.py_zldema(list(close), period=10))
    expect_value_error(ind.py_zldema, close, period=0)

    check_single(ind, np, "py_ahrens", {"period": 9}, [{"period": 0}])
    check_single(ind, np, "py_coral", {"period": 21, "cd": 0.4}, [{"period": 0}, {"cd": 1.5}, {"cd": float("nan")}])
    check_single(ind, np, "py_decycler2", {"period": 60}, [{"period": 0}])
    check_single(ind, np, "py_dsma", {"period": 25, "scale": 0.9}, [{"period": 1}, {"scale": 0.0}, {"scale": 0.95}])
    check_single(ind, np, "py_gdema", {"period": 10, "vfactor": 1.0}, [{"period": 0}, {"vfactor": -0.1}, {"vfactor": 3.5}])
    check_single(ind, np, "py_hema", {"period": 10}, [{"period": 1}])
    check_single(ind, np, "py_holt", {"period": 10, "gamma": 0.0}, [{"period": 0}, {"gamma": 1.5}])
    check_single(ind, np, "py_htit", {}, [], warmup=18)
    check_single(ind, np, "py_hwma", {"period": 10}, [{"period": 0}])
    check_single(
        ind, np, "py_jma", {"period": 10, "phase": 0.0, "power": 0.45},
        [{"period": 0}, {"phase": 150.0}, {"power": 0.0}],
    )
    check_single(ind, np, "py_lema", {"period": 14}, [{"period": 0}])
    check_single(ind, np, "py_vidya_sd", {"period": 10, "std_period": 0}, [{"period": 0}])

    # ADXVMA takes high, low and close.
    high, low = close + 0.5, close - 0.5
    out = ind.py_adxvma(high, low, close)  # default period 14
    assert out.shape == close.shape and np.isfinite(out).all()
    assert np.allclose(out, ind.py_adxvma(list(high), list(low), list(close), period=14))
    expect_value_error(ind.py_adxvma, high, low, close, period=0)
    expect_value_error(ind.py_adxvma, high[:-1], low, close)

    # A non-finite input gives NaN at that position only.
    gap = close.copy()
    gap[50] = np.nan
    out = ind.py_jma(gap)
    assert np.isnan(out[50]) and np.isfinite(np.delete(out, 50)).all()
