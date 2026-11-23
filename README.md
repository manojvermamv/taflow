# taflow

Fast technical indicators for **Rust** and **Python**, written in pure Rust.

> The project is called **taflow**. The Rust crate and the Python module are currently
> named `indicators`, so you write `use indicators::...` and `import indicators`.

Use them two ways:

- **Streaming:** feed one price or bar at a time (live trading, tick data).
- **Batch:** pass a whole array and get a whole array back (backtests, pandas).

Both ways give the same numbers. Most batch functions run the streaming code itself, and every one that has its own code is tested against the streaming version bar by bar.

---

## At a glance

| What | Count |
|---|---|
| Indicators (every one supports streaming **and** batch) | **131** |
| Price transforms (typical price, true range, ...) | **11** |
| Signal helpers (crossover, rising, highest, ...) | **13** |
| Pivot point calculators (classic, Fibonacci) | **2** |
| **Total** | **157** |

| Python | Count |
|---|---|
| Streaming classes | **51** (+ `Bar`) |
| Vectorized functions (`py_*`) | **83** |
| **Total** | **134** |

- Pure Rust. No C code, no JavaScript engine, no framework lock-in.
- Streaming updates use fixed memory (ring buffers), and most are O(1) per update. (Window min/max, median and mode scan the window.)
- Indicators with separate batch code (the FIR window averages, Balance of Power, KST, RVI and the 28 that used to be batch-only) are tested against their streaming version bar by bar. The core indicators (SMA, EMA, WMA, RSI, MACD, Bollinger, ATR, ADX, CCI, Williams %R, OBV) are also cross-checked against an independent reference implementation.

---

## Install

The repository is private for now, so you need read access to
`github.com/manojvermamv/taflow` (for example, be logged in with `gh auth login`).

**Rust**, in `Cargo.toml`:

```toml
[dependencies]
indicators = { git = "https://github.com/manojvermamv/taflow" }
```

**Python** (Python 3.8 or newer, plus a Rust toolchain; pip installs the build tool for you):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install "git+https://github.com/manojvermamv/taflow"
```

From a local clone, use `indicators = { path = "path/to/taflow" }` in Rust, or `pip install .`
inside the clone for Python.

Tested with Rust 1.100 and Python 3.12 on Linux.

---

## Quick start: Python

### Streaming: one value at a time

```python
import indicators as ind

rsi = ind.RSI()                 # defaults: period=14
for price in [100.0, 101.5, 101.0, 102.3]:
    value = rsi.update(price)
print(rsi.initialized, rsi.value)

st = ind.Supertrend()           # defaults: period=10, multiplier=3.0
line, direction = st.update(high=105.0, low=98.0, close=103.5)
```

Every class has `update(...)`, `initialized`, `reset()` and built-in help: `help(ind.RSI)`.

### Vectorized: whole arrays

```python
import numpy as np
import indicators as ind

close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
high, low = close + 1, close - 1

sma = ind.py_sma(close, period=3)               # NaN during warm-up
rsi = ind.py_rsi(close, period=14)
macd, signal, hist = ind.py_macd(close)
line, direction = ind.py_supertrend(high, low, close)
```

- Input can be any array-like: NumPy arrays, pandas columns, lists, int or float32 arrays, sliced views.
- If inputs have different lengths, you get a `ValueError`, not a silently shorter result.
- Bad parameters (for example `period=0`) raise `ValueError`.

---

## Quick start: Rust

### Streaming

```rust
use indicators::{Bar, BarIndicator, Indicator, ValueIndicator, RSI, Supertrend};

let mut rsi = RSI::new(14);
for price in [100.0, 101.5, 101.0, 102.3] {
    rsi.update_raw(price);
}
if rsi.initialized() {
    println!("RSI = {:.2}", rsi.value());
}

let mut st = Supertrend::default(); // period 10, multiplier 3.0
st.update_bar(&Bar::new(100.0, 105.0, 98.0, 103.5, 1500.0)); // open, high, low, close, volume
println!("Supertrend = {:.2}, direction = {}", st.supertrend(), st.direction());
```

### Batch

```rust
use indicators::{Batch, SMA};

let close = vec![10.0, 11.5, 12.0, 11.8, 13.0, 14.2];
let sma = Batch::sma(&close, 3)?;               // same as SMA::compute_slice(&close, 3)
let (macd, signal, hist) = Batch::macd(&close, 12, 26, 9)?;
// `?` works inside any function that returns Result<_, IndicatorError>.
```

### Creating indicators

| Call | What happens on bad input |
|---|---|
| `X::new_checked(..)` | Returns an `Err`. Every indicator with parameters has it. |
| `X::new(..)` | Older types only. Either panics, or returns a `Result` (see each type's docs). |
| `X::default()` | Textbook settings, e.g. RSI 14, Bollinger 20 / 2.0, MACD 12 / 26 / 9. Available where such settings exist (plain moving averages have none). |

Use `new_checked` when parameters come from users or config files.

---

## All indicators

Every indicator below works both ways: streaming (tick / bar-by-bar) and batch.
**131 indicators in total**: 33 + 27 + 15 + 17 + 17 + 6 + 13 + 3.

### Moving averages: 33

SMA, EMA, WMA, HMA, ALMA, KAMA, RMA (Wilder), DEMA, TEMA, ZLEMA, T3, McGinley Dynamic, Ehlers Decycler, VWAP, VWMA, FRAMA, VIDYA

Window (FIR) averages: Blackman, Hamming, Hann, Henderson, Fibonacci (FWMA), Lanczos, Pascal (PWMA), Parzen, Sine (SINEMA), Symmetric (SWMA), Least Squares (LSMA), Kaiser, Tukey, Bessel (BWMA), Spencer 15, plus a generic FIR filter with your own weights

### Momentum and oscillators: 27

RSI, MACD, Stochastic, Fast Stochastic, Stochastic RSI, Williams %R, CCI, ROC, APO, PPO, Balance of Power, CMO, DPO, Elder Ray, KST, RVI, Relative Volatility Index, Connors RSI, Awesome Oscillator, Accelerator Oscillator, Coppock Curve, Fisher Transform, Schaff Trend Cycle, TRIX, TSI, Ultimate Oscillator, Vortex

### Trend: 15

ADX, ADXR, DMI (+DI / -DI), DX, +DM, -DM, Aroon, Aroon Oscillator, Alligator, Gator Oscillator, Ichimoku, Parabolic SAR, Supertrend, Chandelier Exit, Chande Kroll Stop

### Volatility and channels: 17

ATR (and NATR), Bollinger Bands, Bollinger %B, Bollinger Bandwidth, Keltner Channel, Donchian Channel, Acceleration Bands, Moving Average Envelope, STARC Bands, Median Bands, Choppiness Index, Random Walk Index, Parkinson Volatility, Historical Volatility, Ulcer Index, Chaikin Volatility, Mass Index

### Volume: 17

OBV, Smoothed OBV (SMA or EMA), Accumulation/Distribution Line, Chaikin Money Flow, Money Flow Index, Ease of Movement, Force Index, Volume Price Trend, Chaikin Oscillator, Klinger Volume Oscillator, NVI, NVI with EMA, PVI, PVI with signal, Relative Volume, Volume Oscillator, Volume Rate of Change

### Cycles and filters: 6

Center of Gravity, Even Better Sinewave, Ehlers Super Smoother, Ehlers Butterworth (2-pole), Laguerre Filter, Kalman Filter

### Statistics: 13

Z-Score, Correlation, Beta, Linear Regression (slope, intercept, angle, forecast), rolling Variance, Standard Deviation, Median, Mode, Change, Percent Rank, Min-Max Normalization, MAE, RMSE

### Patterns: 3

ICT Displacement Candles, ICT Fair Value Gap, Williams Fractals

### Also included

- **Price transforms (11):** typical price, median price, weighted close, average price, midpoint, midprice, true range, momentum, ROCP, ROCR, ROCR100
- **Signal helpers (13):** crossover, crossunder, cross, rising, falling, highest, lowest, flip, exrem, valuewhen (several in scalar and slice forms)
- **Pivot points (2):** classic and Fibonacci levels

Grand total: 131 indicators + 11 price transforms + 13 signal helpers + 2 pivot calculators = **157**.

---

## Python reference

**Streaming classes (51):**

- Moving averages: `SMA`, `EMA`, `WMA`, `HMA`, `ALMA`, `KAMA`, `DEMA`, `TEMA`, `ZLEMA`, `McGinleyDynamic`, `SuperSmoother`, `VWAP`
- Momentum: `RSI`, `CRSI`, `MACD`, `Stochastic`, `FastStochastic`, `StochRSI`, `WilliamsR`, `CCI`, `ROC`, `KST`, `RVI`, `RVIVolatility`, `STC`, `TRIX`, `TSI`, `UltimateOscillator`, `Vortex`
- Trend: `ADX`, `ADXR`, `DirectionalMovement`, `Supertrend`
- Volatility: `ATR`, `BollingerBands`, `KeltnerChannel`, `DonchianChannel`, `MedianBands`, `RWI`, `CHOP`
- Volume: `OBV`, `SmoothedOBV`, `MFI`, `CMF`, `KVO`, `NVI`, `PVI`
- Statistics: `RollingVariance`, `RollingMedian`, `RollingMode`
- Patterns: `IctDisplacement`

Every other indicator streams in Rust; in Python use its `py_*` function.

**Vectorized functions (83):** every name starts with `py_`, for example `py_sma`, `py_rsi`, `py_macd`, `py_bollinger_bands`, `py_atr`, `py_supertrend`, `py_kst`, `py_rvi`, `py_vortex`, `py_nvi`, `py_correlation`, `py_crossover`. To list them all:

```python
import indicators as ind
print([name for name in dir(ind) if name.startswith("py_")])
```

---

## Good to know

- **Warm-up:** values are `NaN` (batch) or `initialized == False` (streaming) until there is enough data.
- **EMA** (and anything built on it, such as MACD, DEMA and TEMA) starts from the average of the first `period` values.
- **ATR and ADX** use Wilder smoothing, starting from the second bar.
- **OBV** starts at the first bar's volume. **NVI** starts at 1000.
- **RSI** of a completely flat series is 50.
- **FIR window averages** (Blackman, Hann, Kaiser, ...): during warm-up the streaming version already gives an early estimate from the bars it has, while batch gives `NaN`. After warm-up both are identical.
- **Bar-only indicators** (ADX, OBV, MFI, ...) also accept a single number through `update_raw`, but that is only a close-only shortcut. Use `update_bar` for real results; each type's docs explain the difference.
- Some older `new` constructors quietly replace bad values (for example a negative multiplier). Their docs list this under "Fallbacks". `new_checked` never does this.

---

## Run the tests

```bash
cargo test                      # Rust tests, including reference cross-checks
cargo test --features python    # same, with the Python bindings compiled

# After `pip install .`:
python examples/quick_test.py
python examples/input_types_test.py
python examples/constructors_test.py
python examples/batch_and_classes_test.py
python examples/streaming_parity_test.py
```

---

## License

MIT or Apache-2.0, at your option.
