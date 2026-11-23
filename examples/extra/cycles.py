"""Cycle indicators (family G)."""


def market(np, n=200):
    """Small deterministic price series shared by the checks in this file."""
    t = np.arange(n, dtype=float)
    close = 100.0 + np.sin(t / 7.0) * 3.0 + t * 0.05
    return close


def expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} accepted bad input {kwargs}")


def run(ind, np):
    close = market(np)

    # (function, number of outputs, default call kwargs, bad kwargs or None).
    funcs = [
        (ind.py_ccor, 4, dict(period=20, threshold=9.0), dict(period=1)),
        (ind.py_ccyc, 2, dict(alpha=0.07), dict(alpha=1.5)),
        (ind.py_dsp, 1, dict(period=40), dict(period=3)),
        (ind.py_eacp, 2, dict(min_period=8, max_period=48, avg_length=3, enhance=True), dict(min_period=8, max_period=8)),
        (ind.py_homod, 1, dict(min_period=6.0, max_period=50.0), dict(min_period=0.5)),
        (ind.py_ht_dcperiod, 1, dict(), None),
        (ind.py_ht_dcphase, 1, dict(), None),
        (ind.py_ht_phasor, 2, dict(), None),
        (ind.py_ht_sine, 2, dict(), None),
        (ind.py_phasor, 3, dict(period=28), dict(period=0)),
        (ind.py_sine, 1, dict(hp_length=40, ssf_length=10), dict(hp_length=0)),
        (ind.py_ssfdsp, 1, dict(period=40), dict(period=201)),
        (ind.py_ebsw_norm, 1, dict(hp_length=40, ssf_length=10), dict(ssf_length=0)),
        (ind.py_cg_centered, 1, dict(length=10), dict(length=0)),
    ]
    for fn, k, kwargs, bad in funcs:
        out = fn(close)  # defaults
        again = fn(list(close), **kwargs)
        if k == 1:
            out, again = (out,), (again,)
        assert len(out) == k, fn.__name__
        for a, b in zip(out, again):
            assert a.shape == close.shape and np.isfinite(a).all(), fn.__name__
            assert np.array_equal(a, b), fn.__name__
        if bad is not None:
            expect_value_error(fn, close, **bad)

    # Calendar cycles take integer UTC seconds.
    times = 1_700_000_000 + np.arange(30, dtype=np.int64) * 86_400
    for fn, lo, hi in [(ind.py_lunar, 0.0, 1.0), (ind.py_solar, -1.0, 1.0)]:
        out = fn(times)
        assert out.shape == times.shape and np.isfinite(out).all(), fn.__name__
        assert ((out >= lo) & (out <= hi)).all(), fn.__name__
        assert np.array_equal(out, fn(list(int(t) for t in times))), fn.__name__
    # Known value: the first bar of the shared test market (checked against the reference).
    assert abs(ind.py_lunar(times[:1])[0] - 0.036369690515656194) < 1e-12
    assert abs(ind.py_solar(times[:1])[0] - (-0.7910442880201811)) < 1e-12
