"""Checks for py_sweep and catalog(). Prints "catalog_test: OK" when everything passes.

Run from outside the crate directory so the installed package is imported:
    python <repo>/examples/catalog_test.py   (from any folder outside the repo)
"""
import math

import numpy as np

import taflow as ta


def same_bits(a, b):
    """True when two float arrays are equal bit for bit (NaN positions included)."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64), b.view(np.uint64))


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc as e:
        return str(e)
    raise AssertionError(f"{fn.__name__}{args!r} did not raise {exc.__name__}")


rng = np.random.default_rng(7)
data = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 600))
data[100] = np.nan  # a non-finite input must behave the same in sweep and single calls
periods = [2, 3, 5, 14, 30, 100, 250, 500]  # 1 is rejected by hma and zscore, > 500 by er


# --- single-period reference for each sweep name -------------------------------------------
def stream_ref(cls, x, p):
    ind = cls(p)
    out = np.empty(len(x))
    for i, v in enumerate(x):
        r = ind.update(float(v))
        out[i] = r if ind.initialized else math.nan
    return out


SINGLE = {
    "sma": lambda x, p: ta.py_sma(x, p),
    "ema": lambda x, p: ta.py_ema(x, p),
    "wma": lambda x, p: ta.py_wma(x, p),
    "hma": lambda x, p: ta.py_hma(x, p),
    "rsi": lambda x, p: ta.py_rsi(x, p),
    "cmo": lambda x, p: ta.py_cmo(x, p),
    "er": lambda x, p: ta.py_er(x, p),
    "trix": lambda x, p: ta.py_trix(x, p),
    "dema": lambda x, p: stream_ref(ta.DEMA, x, p),
    "tema": lambda x, p: stream_ref(ta.TEMA, x, p),
    "zlema": lambda x, p: stream_ref(ta.ZLEMA, x, p),
}
# Other names: use a py_<name> function when the module has one.
OTHER = ["rma", "roc", "zscore", "blma", "hamma", "hanma", "hend", "fwma", "lanczos", "pwma",
         "parzen", "sinema", "swma", "lsma"]
for n in OTHER:
    if hasattr(ta, "py_" + n):
        SINGLE[n] = (lambda f: lambda x, p: f(x, p))(getattr(ta, "py_" + n))

names = list(SINGLE) + [n for n in OTHER if n not in SINGLE]
compared = 0
for name in names:
    out = ta.py_sweep(name, data, periods)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64, name
    assert out.shape == (len(periods), len(data)), (name, out.shape)
    for i, p in enumerate(periods):
        # A one-period sweep gives the same row as the multi-period sweep (order, no mixing).
        assert same_bits(ta.py_sweep(name, data, [p])[0], out[i]), (name, p)
        if name in SINGLE:
            ref = SINGLE[name](data, p)
            assert same_bits(out[i], ref), (name, p)
            compared += 1
assert compared >= 11 * len(periods), compared

# order is kept and numpy / tuple inputs work
a = ta.py_sweep("sma", data, [5, 20])
b = ta.py_sweep("sma", data, np.array([20, 5]))
assert same_bits(a[0], b[1]) and same_bits(a[1], b[0])
assert same_bits(ta.py_sweep("sma", data.astype(np.float32), (5,))[0],
                 ta.py_sma(data.astype(np.float32), 5))

# empty periods, empty data
assert ta.py_sweep("sma", data, []).shape == (0, len(data))
assert ta.py_sweep("sma", np.array([]), [3]).shape in {(1, 0)}

# long input (GIL released path) gives the same numbers as the single call
big = 100.0 + np.cumsum(rng.normal(0.0, 1.0, ta.GIL_RELEASE_MIN_LEN + 500))
big_out = ta.py_sweep("rsi", big, [7, 14, 21])
for i, p in enumerate([7, 14, 21]):
    assert same_bits(big_out[i], ta.py_rsi(big, p))

# errors
msg = raises(ValueError, ta.py_sweep, "nope", data, [5])
for n in ("sma", "rsi", "trix", "lsma"):
    assert n in msg, msg
raises(ValueError, ta.py_sweep, "SMA", data, [5])
raises(ValueError, ta.py_sweep, "sma", data, [5, 0])
raises(ValueError, ta.py_sweep, "trix", data, [0])
# a period the indicator itself rejects gives the single call's ValueError
assert raises(ValueError, ta.py_sweep, "hma", data, [1]) == raises(ValueError, ta.py_hma, data, 1)
raises(ValueError, ta.py_sweep, "sma", data, [-3])

# --- catalog() -----------------------------------------------------------------------------
cat = ta.catalog()
assert isinstance(cat, list) and all(isinstance(e, dict) for e in cat)
keys = {"name", "kind", "signature", "inputs", "params", "summary", "returns"}
assert all(set(e) == keys for e in cat)
by_name = {}
for e in cat:
    assert e["name"] not in by_name, "duplicate " + e["name"]
    by_name[e["name"]] = e

fn_names = {n for n in dir(ta) if n.startswith("py_")}
cls_names = {n for n in dir(ta) if isinstance(getattr(ta, n), type)}
assert fn_names and cls_names
assert {n for n, e in by_name.items() if e["kind"] == "function"} == fn_names
assert {n for n, e in by_name.items() if e["kind"] == "class"} == cls_names
assert len(cat) == len(fn_names) + len(cls_names)
assert "catalog" not in by_name and "GIL_RELEASE_MIN_LEN" not in by_name
assert "py_sweep" in by_name

rsi = by_name["py_rsi"]
assert rsi["inputs"] == ["data"], rsi
assert rsi["params"] == {"period": 14, "flat_value": 50.0, "divided_smoothing": False}, rsi
assert rsi["signature"].startswith("(data") and "period=14" in rsi["signature"], rsi
assert by_name["py_sma"]["inputs"] == ["data"] and by_name["py_sma"]["params"] == {"period": 14}
atr = by_name["py_atr"]
assert atr["inputs"] == ["high", "low", "close"], atr
assert atr["params"]["period"] == 14 and atr["params"]["first_bar_range"] is False, atr
assert by_name["py_obv"]["inputs"] == ["close", "volume"]
assert by_name["py_ema"]["params"] == {"period": 14, "seed": "sma"}
assert by_name["py_sweep"]["inputs"] == ["name", "data", "periods"]
assert by_name["SMA"]["kind"] == "class" and by_name["SMA"]["inputs"] == ["period"], by_name["SMA"]
for e in cat:
    assert e["signature"].startswith("("), e
    assert isinstance(e["summary"], str) and isinstance(e["returns"], str)
    assert "\n" not in e["summary"]
assert by_name["py_sweep"]["summary"].startswith("Runs one single-input")
assert "Shape (len(periods), len(data))" in by_name["py_sweep"]["returns"]
assert any(e["returns"] for e in cat if e["kind"] == "function")

print("catalog_test: OK")
