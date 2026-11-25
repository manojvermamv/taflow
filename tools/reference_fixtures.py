"""Writes the reference fixtures in tests/fixtures/reference/ (inputs and expected outputs).

The expected values come from running the reference implementations themselves, never
from hand-typed numbers:

- the `openalgo` Python SDK, version 2.0.5 (its `ta` module), and
- a trading system's own Python functions (EMA, EWA, ATR, efficiency ratio, relative
  volume, robust z-score, slope sign, breakout range, swings), imported read-only from its
  source tree.

Regenerate (both arguments are required; nothing is written outside --out):

    <python with openalgo==2.0.5, numpy, pandas> -I -B tools/reference_fixtures.py \
        --system-src <path to the system's src folder> --out tests/fixtures/reference

`-B` keeps Python from writing bytecode into the read-only source tree.

File format: one series per line, `name v1 v2 ...`, values as Python `repr` floats and
`NaN` for "no value". Lines starting with `#` are comments.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd

N = 400


def fmt(v) -> str:
    if v is None:
        return "NaN"
    v = float(v)
    return "NaN" if math.isnan(v) else repr(v)


def write(out: pathlib.Path, name: str, header: str, series: dict) -> None:
    lines = [f"# {line}" for line in header.strip().splitlines()]
    for key, values in series.items():
        lines.append(key + " " + " ".join(fmt(v) for v in values))
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {name}.txt ({len(series)} series)")


def market():
    """A 400-bar one-minute session: random walk on a 0.05 tick, so ties and flat stretches occur."""
    rng = np.random.default_rng(20261125)
    close = np.round((24000 + np.cumsum(rng.normal(0, 3, N))) / 0.05) * 0.05
    close[100:112] = close[100]  # a flat stretch (zero path, equal values)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.round((np.maximum(open_, close) + rng.uniform(0, 4, N)) / 0.05) * 0.05
    low = np.round((np.minimum(open_, close) - rng.uniform(0, 4, N)) / 0.05) * 0.05
    volume = np.floor(rng.uniform(500, 5000, N))
    volume[7] = volume[6]
    idx = pd.date_range("2026-11-24 09:15", periods=N, freq="1min")
    return idx, open_, high, low, close, volume


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system-src", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.system_src))
    sys.dont_write_bytecode = True

    import openalgo
    from openalgo import ta
    from autonomous_trading.cognition import providers
    from autonomous_trading.kernel import trail
    from autonomous_trading.market.canvas import algorithms
    from autonomous_trading.strategies import buyer_edge as be
    from autonomous_trading.strategies import ema_cross

    assert openalgo.__version__ == "2.0.5", openalgo.__version__
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    idx, o, h, l, c, v = market()
    cl = [float(x) for x in c]

    write(out, "market", "Shared input: 400 one-minute bars of one session.", {
        "open": o, "high": h, "low": l, "close": c, "volume": v,
    })

    # EMA, first-value seed (reference SDK and the system's own helpers).
    ewa = [be._ewa(cl[max(0, i - 4):i + 1], alpha=0.4) for i in range(N)]
    cross9 = [ema_cross._ema(cl[max(0, i - 63):i + 1], 9) for i in range(N)]
    cross21 = [ema_cross._ema(cl[max(0, i - 63):i + 1], 21) for i in range(N)]
    write(out, "ema", """
ema_first_9/21: reference SDK ta.ema(close, n), seeded on the first value.
ewa_0.4_last5: the system's _ewa(alpha=0.4) over the last (up to) 5 closes at each bar.
provider_ema_9/21: the system's cognition _ema(closes, n) over all closes (first-value seed).
cross_ema_9/21_last64: the system's ema_cross _ema (SMA seed) over the last (up to) 64 closes.
""", {
        "ema_first_9": ta.ema(c, 9), "ema_first_21": ta.ema(c, 21), "ewa_0.4_last5": ewa,
        "provider_ema_9": providers._ema(cl, 9), "provider_ema_21": providers._ema(cl, 21),
        "cross_ema_9_last64": cross9, "cross_ema_21_last64": cross21,
    })

    flat = np.full(30, 7.0)
    write(out, "rsi", "Reference SDK ta.rsi(close, 14); and on a flat 30-value series.", {
        "rsi_14": ta.rsi(c, 14), "flat_input": flat, "rsi_flat_14": ta.rsi(flat, 14),
    })

    write(out, "atr", "trail true_range and wilder_atr(14); reference SDK ta.atr(14).", {
        "true_range": trail.true_range(list(h), list(l), cl),
        "trail_atr_14": trail.wilder_atr(list(h), list(l), cl, 14),
        "sdk_atr_14": ta.atr(h, l, c, 14),
    })

    bars = [trail.Bar(ts=t.to_pydatetime(), open=float(a), high=float(b), low=float(d), close=float(e))
            for t, a, b, d, e in zip(idx, o, h, l, c)]
    er = [trail.efficiency_ratio(bars[:i + 1])[0] for i in range(N)]
    write(out, "er", f"trail efficiency_ratio over the last KER_LOOKBACK={trail.KER_LOOKBACK} same-day closes.", {
        "er_trail": er,
    })

    cfg = SimpleNamespace(signal=SimpleNamespace(rvol_lookback=14))
    df = pd.DataFrame({"volume": v}, index=idx)
    rv = []
    for i in range(N):
        r = be._compute_rvol_simple(df.iloc[:i + 1], cfg)
        rv.append(None if r is None else r["rvol"])
    write(out, "rvol", "The system's RVOL: current volume / mean of the previous 14 (current bar left out).", {
        "rvol_prev_14": rv,
    })

    ones = np.ones(N)
    hs, ls, cs = (pd.Series(x, index=idx) for x in (h, l, c))
    write(out, "vwap", "Reference SDK ta.vwap(anchor='Session', source='hlc3') on one session.", {
        "vwap_hlc3": ta.vwap(hs, ls, cs, pd.Series(v, index=idx), anchor="Session", source="hlc3"),
        "vwap_hlc3_unit_volume": ta.vwap(hs, ls, cs, pd.Series(ones, index=idx), anchor="Session", source="hlc3"),
    })

    # Robust z-score: score each value against the buffer, then add it (the system's order).
    rng = np.random.default_rng(7)
    oi = np.round(rng.normal(0, 5000, 300) / 50) * 50
    oi[40:70] = 1200.0           # a constant stretch: IQR 0, the sample-std fallback
    oi[150:160] = oi[149]        # equal values inside a moving window
    series = {"oi_input": oi}
    for maxlen, min_samples in ((30, None), (30, 3), (8, None)):
        buf = be.RollingZ(maxlen=maxlen, min_samples=min_samples)
        zs = []
        for x in oi:
            zs.append(buf.z_score(float(x)))
            buf.add(float(x))
        series[f"z_{maxlen}_{'default' if min_samples is None else min_samples}"] = zs
    write(out, "robustz", "The system's RollingZ: z_score(x) then add(x), for each x.", series)

    # Slope sign over the last (up to) 5 values, like the chain flow classifier.
    sl = [be._series_slope(cl[max(0, i - 4):i + 1]) for i in range(N)]
    write(out, "slope", "The system's _series_slope over the last (up to) 5 closes at each bar.", {
        "slope_last5": sl,
    })

    # Breakout range: the high and low of all prior closes (expanding), where the provider reports them.
    bh, bl = [], []
    for i in range(N):
        view = providers.breakout([{"close": x} for x in cl[:i + 1]])
        tags = getattr(view, "tags", None) or {}
        bh.append(tags.get("high"))
        bl.append(tags.get("low"))
    write(out, "range", "Cognition breakout: prior-close high and low on bars where it reports a break.", {
        "breakout_high": bh, "breakout_low": bl,
    })

    hd = [Decimal(repr(float(x))) for x in h]
    ld = [Decimal(repr(float(x))) for x in l]
    sw = {}
    for k in (1, 2, 3):
        hi_flags, lo_flags = [0.0] * N, [0.0] * N
        for kind, i in algorithms.swings(hd, ld, k):
            (hi_flags if kind == algorithms.HIGH else lo_flags)[i] = 1.0
        sw[f"swing_high_k{k}"] = hi_flags
        sw[f"swing_low_k{k}"] = lo_flags
    write(out, "swings", "Canvas swings(high, low, k): 1.0 at the index of each strict swing.", sw)


if __name__ == "__main__":
    main()
