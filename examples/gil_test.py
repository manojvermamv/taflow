"""Checks that batch functions release the GIL for long inputs without changing results.

1. Results: for several functions of different shapes, the output on an input of length
   GIL_RELEASE_MIN_LEN + 1000 (GIL released) equals, bit for bit and with NaN positions,
   the output of the same call on the first GIL_RELEASE_MIN_LEN - 1 values (GIL held).
   Only causal indicators are used, so a prefix of the output does not depend on later input.
2. Release: while a heavy call runs on the main thread, a Python thread keeps counting.

Run from outside the crate directory, after `pip install .`.
"""
import threading
import time

import numpy as np

import taflow as ta

N_LONG = ta.GIL_RELEASE_MIN_LEN + 1000
N_SHORT = ta.GIL_RELEASE_MIN_LEN - 1
assert N_SHORT > 0 and N_LONG > ta.GIL_RELEASE_MIN_LEN

rng = np.random.default_rng(7)
close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, N_LONG))
high = close + rng.uniform(0.1, 1.0, N_LONG)
low = close - rng.uniform(0.1, 1.0, N_LONG)
volume = rng.uniform(100.0, 1000.0, N_LONG)
close[5] = np.nan  # a non-finite value, to compare NaN handling on both paths


def same_bits(a, b, label):
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    if a.dtype.kind == "f":
        assert np.array_equal(a.view(np.uint64), b.view(np.uint64)), label
    else:
        assert np.array_equal(a, b), label


def as_tuple(r):
    return r if isinstance(r, tuple) else (r,)


# (name, function, input arrays, keyword arguments)
CASES = [
    ("sma (single input)", ta.py_sma, [close], {"period": 20}),
    ("ema (single input)", ta.py_ema, [close], {"period": 20}),
    ("rsi (single input, options)", ta.py_rsi, [close], {"period": 14, "divided_smoothing": True}),
    ("macd (single input, 3 outputs)", ta.py_macd, [close], {}),
    ("bollinger_bands (3 outputs)", ta.py_bollinger_bands, [close], {}),
    ("obv (two inputs)", ta.py_obv, [close, volume], {}),
    ("cci (three inputs)", ta.py_cci, [high, low, close], {"period": 20}),
    ("adx (three inputs)", ta.py_adx, [high, low, close], {"period": 14}),
    ("atr (options branch)", ta.py_atr, [high, low, close], {"period": 14, "first_bar_range": True}),
    ("supertrend (bars, float and int outputs)", ta.py_supertrend, [high, low, close], {}),
    ("crossover (bool output)", ta.py_crossover, [close, np.roll(close, 3)], {}),
    ("apz (extra, bars, 3 outputs)", ta.py_apz, [high, low, close], {}),
    ("robust_zscore (extra, single input)", ta.py_robust_zscore, [close], {}),
]


def check_results():
    for label, fn, arrays, kwargs in CASES:
        long_out = as_tuple(fn(*arrays, **kwargs))
        short_out = as_tuple(fn(*[a[:N_SHORT] for a in arrays], **kwargs))
        assert len(long_out) == len(short_out), label
        for k, (lo, sh) in enumerate(zip(long_out, short_out)):
            assert len(lo) == N_LONG and len(sh) == N_SHORT, (label, k)
            same_bits(lo[:N_SHORT], sh, "%s, output %d" % (label, k))
        print("  same on both paths: " + label)
    # Lists and float32 arrays take the same copy path for long inputs.
    ref = ta.py_sma(close, period=20)
    same_bits(ta.py_sma(list(close), period=20), ref, "sma from a list")
    same_bits(ta.py_sma(close.astype(np.float32).astype(np.float64), period=20),
              ta.py_sma(close.astype(np.float32), period=20), "sma from float32")
    same_bits(ta.py_sma(close[::-1][::-1], period=20), ref, "sma from a strided view")


def check_errors():
    # Errors are still raised, and before any work, for long inputs.
    for bad in (lambda: ta.py_sma(close, period=0),
                lambda: ta.py_cci(high, low[:-1], close, period=20),
                lambda: ta.py_obv(close, volume[:-1])):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    print("  errors still raised for long inputs")


def check_gil_released():
    big = np.random.default_rng(1).normal(100.0, 1.0, 5_000_000)
    ta.py_sma(big, period=50)  # warm up
    state = {"count": 0, "stop": False}

    def spin():
        c = 0
        while not state["stop"]:
            c += 1
            state["count"] = c

    t = threading.Thread(target=spin, daemon=True)
    t.start()
    time.sleep(0.05)  # let the thread start counting
    before = state["count"]
    t0 = time.perf_counter()
    for _ in range(5):
        ta.py_sma(big, period=50)
    elapsed = time.perf_counter() - t0
    gained = state["count"] - before
    state["stop"] = True
    t.join(5)
    print("  counter advanced by %d during 5 calls (%.3f s)" % (gained, elapsed))
    assert gained > 1000, "the other thread barely ran: the GIL does not look released (%d)" % gained


print("gil_test: results")
check_results()
check_errors()
print("gil_test: GIL release")
check_gil_released()
print("gil_test: OK")
