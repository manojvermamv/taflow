"""Checks Python constructor defaults, docstrings and error handling."""
import inspect
import indicators as ind

# Defaults: callable with no arguments, and help()/inspect show the real numbers.
expected = {
    ind.RSI: {"period": 14}, ind.ATR: {"period": 14}, ind.ADX: {"period": 14},
    ind.CHOP: {"period": 14}, ind.BollingerBands: {"period": 20, "k": 2.0},
    ind.MACD: {"fast_period": 12, "slow_period": 26, "signal_period": 9},
    ind.Supertrend: {"period": 10, "multiplier": 3.0},
    ind.Stochastic: {"k_period": 14, "d_period": 3},
    ind.KAMA: {"period": 10, "fast_period": 2, "slow_period": 30},
    ind.McGinleyDynamic: {"period": 14, "k": 0.6},
    ind.CRSI: {"rsi_period": 3, "streak_period": 2, "rank_period": 100},
    ind.IctDisplacement: {"atr_period": 14, "multiplier": 1.5},
}
for cls, params in expected.items():
    cls()  # must not raise
    sig = inspect.signature(cls)
    shown = {k: sig.parameters[k].default for k in params}
    assert shown == params, f"{cls.__name__}: signature shows {shown}, expected {params}"
print("ok  defaults:", len(expected), "classes callable with no arguments; signatures show real values")

# Every class has a docstring.
classes = [getattr(ind, n) for n in dir(ind) if isinstance(getattr(ind, n), type)]
missing = [c.__name__ for c in classes if not (c.__doc__ or "").strip()]
assert not missing, f"missing docstrings: {missing}"
print(f"ok  docstrings on all {len(classes)} classes")

# Invalid input raises ValueError (never a Rust panic).
for make in (lambda: ind.RSI(0), lambda: ind.SMA(0), lambda: ind.MACD(26, 12),
             lambda: ind.CRSI(rank_period=0), lambda: ind.BollingerBands(k=-1.0)):
    try:
        make()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
print("ok  invalid parameters raise ValueError (CRSI(rank_period=0) no longer panics)")

# Documented legacy fallbacks are unchanged (no behaviour downgrade).
ind.IctDisplacement(multiplier=-1.0)
ind.McGinleyDynamic(k=0.0)
print("ok  documented fallbacks unchanged")
print("ALL CONSTRUCTOR CHECKS OK")
