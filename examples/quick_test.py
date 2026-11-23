import numpy as np, indicators as ind
close = 100 + np.cumsum(np.random.default_rng(7).normal(0, 1, 300)); high, low = close + 1, close - 1
sma, rsi = ind.py_sma(close, period=20), ind.py_rsi(close, period=14)
st_vals, st_dirs = ind.py_supertrend(high, low, close, period=10, multiplier=3.0)
s = ind.SMA(20); stream = [s.update(x) for x in close]
assert np.allclose(stream[19:], sma[19:]) and np.isnan(sma[18]), "streaming != vectorized"
t = ind.Supertrend(period=10, multiplier=3.0); last = [t.update(h, l, c) for h, l, c in zip(high, low, close)][-1]
assert last == (st_vals[-1], st_dirs[-1]) and 0 <= rsi[-1] <= 100
print(f"SMA={sma[-1]:.3f} RSI={rsi[-1]:.2f} Supertrend={last[0]:.3f} dir={last[1]:+d} | {type(s).__module__}.{type(s).__name__}")
print("OK: import, streaming and vectorized indicators all agree")
