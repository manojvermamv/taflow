# taflow

Fast technical indicators for **Rust** and **Python**, written in pure Rust.
The Rust crate and the Python module are both called `taflow`.

Use every indicator two ways:

- **Streaming:** feed one price or bar at a time (live trading, tick data).
- **Batch:** pass a whole array, get a whole array back (backtests, pandas).

Both ways give the same numbers, and the test suite checks this.

---

## At a glance

| Rust library | Count |
|---|---|
| Indicators (every one supports streaming **and** batch) | **405** |
| Price transform functions | **18** |
| Signal helper functions | **15** |
| Pivot point types | **7** |
| **Total** | **445** |

| Python module | Count |
|---|---|
| Streaming classes | **53** (+ `Bar`) |
| Vectorized functions (`py_*`) | **363** |
| **Total** | **416** |

- Pure Rust: no C code, no JavaScript engine, no framework lock-in.
- Streaming uses fixed memory, and most updates are O(1).
- Core indicators are cross-checked against an independent reference implementation.
- 272 indicators are ports of [mihakralj/pinescript](https://github.com/mihakralj/pinescript) (MIT); each is checked against reference values from the original. See [Credits](#credits).

---

## Install

While the repository is private, you need read access to
`github.com/manojvermamv/taflow` and a git login that can clone it
(for example `gh auth login`, then `gh auth setup-git`).

**Rust**, in `Cargo.toml`:

```toml
[dependencies]
taflow = { git = "https://github.com/manojvermamv/taflow" }
```

**Python** 3.8 or newer. A Rust toolchain is also needed; pip fetches the build tool itself.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install "git+https://github.com/manojvermamv/taflow"
```

From a local clone: `taflow = { path = "path/to/taflow" }` in Rust, or `pip install .` for Python.

Tested with Rust 1.100 and Python 3.12 on Linux.

---

## Quick start: Python

### Streaming: one value at a time

```python
import taflow as ind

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
import taflow as ind

close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
high, low = close + 1, close - 1

sma = ind.py_sma(close, period=3)               # NaN during warm-up
rsi = ind.py_rsi(close, period=14)
macd, signal, hist = ind.py_macd(close)
line, direction = ind.py_supertrend(high, low, close)
```

- Input can be any array-like: NumPy arrays, pandas columns, lists, int or float32 arrays, sliced views.
- Inputs of different lengths raise `ValueError` (you never get a silently shorter result).
- Bad parameters, such as `period=0`, raise `ValueError`.

---

## Quick start: Rust

### Streaming

```rust
use taflow::{Bar, BarIndicator, Indicator, ValueIndicator, RSI, Supertrend};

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
use taflow::{Batch, SMA};

let close = vec![10.0, 11.5, 12.0, 11.8, 13.0, 14.2];
let sma = Batch::sma(&close, 3).unwrap();       // same as SMA::compute_slice(&close, 3)
let (macd, signal, hist) = Batch::macd(&close, 12, 26, 9).unwrap();
// In your own functions you can use `?` instead of `unwrap()`.
```

### Creating indicators

| Call | On bad input |
|---|---|
| `X::new_checked(..)` | Returns an `Err`. Every indicator with parameters has it. |
| `X::new(..)` | Older types only. Panics, or returns a `Result`; see the type's docs. |
| `X::default()` | Textbook settings, such as RSI 14, Bollinger 20 / 2.0, MACD 12 / 26 / 9. Only where such settings exist (plain moving averages have none). |

Use `new_checked` when parameters come from users or config files.

---

## All indicators

Every indicator below works both ways: streaming (tick / bar-by-bar) and batch.

### Moving averages: 73

SMA, EMA, WMA, HMA, ALMA, KAMA, RMA (Wilder), DEMA, TEMA, ZLEMA, T3, McGinley Dynamic, Ehlers Decycler, VWAP, VWMA, FRAMA, VIDYA

Window (FIR) averages: Blackman, Hamming, Hann, Henderson, Fibonacci (FWMA), Lanczos, Pascal (PWMA), Parzen, Sine (SINEMA), Symmetric (SWMA), Least Squares (LSMA), Kaiser, Tukey, Bessel (BWMA), Spencer 15, plus a generic FIR filter with your own weights

Ported (40): ADXVMA, AHRENS, CORAL, DECYCLER2 (2-pole), DSMA, GDEMA, HEMA, HOLT, HTIT, HWMA, JMA, LEMA, MAMA, MAVP, MCNMA, NMA, QEMA, REMA, RGMA, TRAMA, VAMA, VIDYA_SD, YZVAMA, ZLDEMA, ZLTEMA, AFIRMA, CRMA, DWMA, HENDX, HMAR, ILRS, MLP, NLMA, NYQMA, PARZENW, PMA, QRMA, RAIN, RWMA, SGMA

### Momentum and oscillators: 67

RSI, MACD, Stochastic, Fast Stochastic, Stochastic RSI, Williams %R, CCI, ROC, APO, PPO, Balance of Power, CMO, DPO, Elder Ray, KST, RVI, Relative Volatility Index, Connors RSI, Awesome Oscillator, Accelerator Oscillator, Coppock Curve, Fisher Transform, Schaff Trend Cycle, TRIX, TSI, Ultimate Oscillator, Vortex

Ported (40): ASI, BBI, BBS (Bollinger squeeze), BIAS, BOP_COMP, BRAR, CFB, CFO, CRSI_COMP, CTI, DECO, DEM, DOSC, DYMOI, ER, FISHER04, FISHER_EMA, IMI, INERTIA, KDJ, KRI, LRSI, MARKETFI, MSTOCH, PGO, PMO, PPO_COMP, PSL, QQE, REFLEX, REVERSEEMA, RSX, SAM, SMI, SQUEEZE, STC_COMP, TD_SEQ, TRENDFLEX, TSI_COMP, VEL

### Trend: 28

ADX, ADXR, DMI (+DI / -DI), DX, +DM, -DM, Aroon, Aroon Oscillator, Alligator, Gator Oscillator, Ichimoku, Parabolic SAR, Supertrend, Chandelier Exit, Chande Kroll Stop

Ported (13): ADXR_CAPPED, AMAT, AROON_PW (Aroon and Aroon Oscillator), DMX, GHLA, HT_TRENDMODE, PFE, PSAR_SR, QSTICK, RAVI, TTM, VHF

### Volatility and channels: 51

ATR (and NATR), Bollinger Bands, Bollinger %B, Bollinger Bandwidth, Keltner Channel, Donchian Channel, Acceleration Bands, Moving Average Envelope, STARC Bands, Median Bands, Choppiness Index, Random Walk Index, Parkinson Volatility, Historical Volatility, Ulcer Index, Chaikin Volatility, Mass Index

Ported (34): ADR, ATRN, BBW, BBWN, BBWP, CCV, CV, ETHERM, EWMA, GKV, HLV, HVPOP, JVOLTY, JVOLTYN, RSV, RV, UIRH, VOV, VR, YZV, ABERR, ACCBANDS_RANGE, APCHANNEL, APZ, DECAYCHANNEL, FCB, JBANDS, MAENV, REGCHANNEL, STBANDS, UBANDS, UCHANNEL, VWAPBANDS, VWAPSD

### Volume: 32

OBV, Smoothed OBV (SMA or EMA), Accumulation/Distribution Line, Chaikin Money Flow, Money Flow Index, Ease of Movement, Force Index, Volume Price Trend, Chaikin Oscillator, Klinger Volume Oscillator, NVI, NVI with EMA, PVI, PVI with signal, Relative Volume, Volume Oscillator, Volume Rate of Change

Ported (15): AOBV, EVWMA, III, KVO_COMP, PVD, PVO, PVR, TVI, TWAP, VA, VF, VO, VROC_MODE, VWAD, WAD

### Cycles and filters: 56

Center of Gravity, Even Better Sinewave, Ehlers Super Smoother, Ehlers Butterworth (2-pole), Laguerre Filter, Kalman Filter

Ported cycles (16): CCOR, CCYC, CG_CENTERED, DSP, EACP, EBSW_NORM, HOMOD, HT_DCPERIOD, HT_DCPHASE, HT_PHASOR, HT_SINE, LUNAR, PHASOR, SINE, SOLAR, SSFDSP

Ported filters (34): AGC, ALAGUERRE, BAXTERKING, BESSEL, BILATERAL, BPF, BUTTER, BUTTER3, CFITZ, CHEBY1, CHEBY2, EDCF, ELLIPTIC, GAUSS, HP, HPF, LMS, LOESS, MODF, NOTCH, NW, ONEEURO, RLS, RMED, ROOFING, SAK, SGF, SPBF, SSF2, SSF3, USF, VOSS, WAVELET, WIENER

### Statistics: 39

Z-Score, Correlation, Beta, Linear Regression (slope, intercept, angle, forecast), rolling Variance, Standard Deviation, Median, Mode, Change, Percent Rank, Min-Max Normalization, MAE, RMSE, Robust Z-Score (midhinge and IQR, score before add), Expanding Range (session high and low)

Ported (24): CMA, COINTEGRATION, COVARIANCE, ENTROPY, GEOMEAN, GRANGER, HARMEAN, HURST, IQR, JB, KENDALL, KURTOSIS, MEANDEV, MODE_EXACT, PERCENTILE, POLYFIT, SKEW, SPEARMAN, STDERR, SUM, THEIL, TRIM, WINS, ZTEST

### Forecast error metrics: 25

All ported: EMAMAE, EMARMSE, HUBER, MAPD, MAPE, ME, MPE, MSE, MSLE, RAE, RMSLE, RSE, RSQUARED, SMAPE (each scores a series against its own EMA); LOGCOSH, MAAPE, MDAE, MDAPE, MRAE, PSEUDOHUBER, QUANTILELOSS, THEILU, TUKEYBIWEIGHT, WMAPE, WRMSE (each scores actual against predicted)

### Transforms and distributions: 27

All ported: ACCEL, ATAN2, BETADIST, BINOMDIST, CWT, DWT, EXP, EXPDIST, FDIST, FFT, GAMMADIST, IFFT, JERK, LINEAR, LOG, LOGNORMDIST, NORMDIST, OC2, OHL3, POISSONDIST, RELU, SIGMOID, SQRT, STANDARDIZE, TANH, TDIST, WEIBULLDIST

### Patterns and pivots: 7

ICT Displacement Candles, ICT Fair Value Gap, Williams Fractals

Ported (4): HA (Heikin-Ashi), PERIODPIVOTS (daily, weekly or monthly pivots in six styles), SWINGS, TTMSCALPER

Names in capitals are the short Rust aliases; each one's documentation gives the full name and formula, and its Python function is `py_<name in lower case>`, except HMAR (`py_hma_rounded`), HENDX (`py_hend_exact`), PARZENW (`py_parzen_window`) and PERIODPIVOTS (one function per new style: `py_pivotcam`, `py_pivotdem`, `py_pivotext`, `py_pivotwood`). AROON_PW also has `py_aroonosc_pw`.

A suffix such as `_COMP`, `_SD` or `_PW` marks a ported indicator whose formula differs from the taflow indicator of the same name; the older one is unchanged.

### Helper functions and pivot points

- **Price transform functions (18):** for one bar `typical_price`, `median_price`, `weighted_close_price`, `average_price`; for bars `extract_hl2`, `extract_hlc3`, `extract_ohlc4`; for arrays `typprice_slice`, `medprice_slice`, `wclprice_slice`, `avgprice_slice`, `midpoint_slice`, `midprice_slice`, `true_range_slice`, `mom_slice`, `rocp_slice`, `rocr_slice`, `rocr100_slice`
- **Signal helper functions (15):** for one bar `crossover`, `crossunder`, `cross`; for arrays `crossover_slice`, `crossunder_slice`, `cross_slice`, `rising`, `falling`, `highest_slice`, `lowest_slice`, `flip`, `exrem`, `valuewhen`, `slope_sign_slice`; for one window `slope_sign`
- **Pivot point types (7):** `ClassicPivotLevels`, `FibonacciPivotLevels`, `PivotPoints` (both styles), and the ported `CamarillaPivotLevels`, `DemarkPivotLevels`, `ExtendedPivotLevels`, `WoodiePivotLevels`

---

## Python reference

**Streaming classes (53):**

- Moving averages: `SMA`, `EMA`, `WMA`, `HMA`, `ALMA`, `KAMA`, `DEMA`, `TEMA`, `ZLEMA`, `McGinleyDynamic`, `SuperSmoother`, `VWAP`
- Momentum: `RSI`, `CRSI`, `MACD`, `Stochastic`, `FastStochastic`, `StochRSI`, `WilliamsR`, `CCI`, `ROC`, `KST`, `RVI`, `RVIVolatility`, `STC`, `TRIX`, `TSI`, `UltimateOscillator`, `Vortex`
- Trend: `ADX`, `ADXR`, `DirectionalMovement`, `Supertrend`
- Volatility: `ATR`, `BollingerBands`, `KeltnerChannel`, `DonchianChannel`, `MedianBands`, `RWI`, `CHOP`
- Volume: `OBV`, `SmoothedOBV`, `MFI`, `CMF`, `KVO`, `NVI`, `PVI`
- Statistics: `RollingVariance`, `RollingMedian`, `RollingMode`, `RobustZScore`, `ExpandingRange`
- Patterns: `IctDisplacement`

**Vectorized functions (363):** all start with `py_`, such as `py_sma`, `py_rsi`, `py_macd`, `py_bollinger_bands`, `py_atr`, `py_supertrend`, `py_kst`, `py_vortex`, `py_nvi`, `py_correlation`, `py_crossover`, and one for each ported indicator, such as `py_jma`, `py_mama` or `py_squeeze`. To list them all:

```python
import taflow as ind
print([name for name in dir(ind) if name.startswith("py_")])
```

Not every Rust indicator is in Python yet. For example, the window (FIR) averages,
Ichimoku, Parabolic SAR, Z-Score and MAE are Rust-only for now.
The ported indicators have a vectorized function each, but no streaming class.

---

## Good to know

- **Warm-up:** values are `NaN` (batch) or `initialized == False` (streaming) until there is enough data.
- **EMA**, and everything built on it (MACD, DEMA, TEMA, ...), starts from the average of the first `period` values.
- **ATR and ADX** use Wilder smoothing, starting from the second bar.
- **OBV** starts at the first bar's volume. **NVI** starts at 1000.
- **RSI** of a completely flat series is 50.
- **Window (FIR) averages** give an early estimate during warm-up when streaming; batch gives `NaN` there. After warm-up both match.
- **Bar-based indicators** (ADX, OBV, MFI, ...) also accept a single number through `update_raw`, but that is only a close-only shortcut. Use `update_bar` for real results.
- **Matching other implementations.** These options reproduce other common conventions number for number; every default stays as above:

  | Need | Rust | Python |
  |---|---|---|
  | EMA started from the first value | `EMA::with_seed(p, EmaSeed::FirstValue)` | `EMA(p, seed="first")`, `py_ema(x, p, seed="first")` |
  | EMA from a smoothing factor | `EMA::from_alpha(0.4)` | `EMA.from_alpha(0.4)`, `py_ema_alpha(x, 0.4)` |
  | RSI: flat series reads 100, Wilder's own division | `RSI::with_options(p, RsiOptions { flat_value: 100.0, divided_smoothing: true })` | `RSI(p, flat_value=100, divided_smoothing=True)` |
  | ATR that counts the first bar's range | `ATR::with_options(p, AtrOptions { first_bar_range: true, divided_smoothing: true })` | `ATR(p, first_bar_range=True, divided_smoothing=True)` |
  | Efficiency ratio: 1.0 when undefined, partial window | `ER::with_options(p, ErOptions { undefined_value: 1.0, partial_window: true })` | `py_er(x, p, undefined_value=1.0, partial_window=True)` |
  | Relative volume against the previous bars only | `RVOL::with_include_current(p, false)` | `py_rvol(v, p, include_current=False)` |
  | Swings where an equal neighbour makes no swing | `SwingHighLow::with_strict(k, true)` | `py_swings(h, l, k, strict=True)`, `py_swing_points(...)` |

  `tests/test_reference.rs` and `examples/reference_test.py` check them against fixtures made by `tools/reference_fixtures.py`.
- **Ported indicators** keep the original warm-up: many start from the first bar, using an EMA that is corrected for its missing history instead of an SMA seed. They are `NaN` exactly where the original has no value. Their `new_checked` rejects values the original would quietly clamp.
- A few older `new` constructors quietly replace bad values (for example a negative multiplier); their docs say so under "Fallbacks". `new_checked` never does this.

---

## Run the tests

```bash
cargo test                      # all Rust tests, including the README examples
cargo test --features python    # the same, with the Python bindings compiled

# After `pip install .`:
python examples/quick_test.py
python examples/input_types_test.py
python examples/constructors_test.py
python examples/batch_and_classes_test.py
python examples/streaming_parity_test.py
python examples/readme_test.py
python examples/extra_test.py
python examples/reference_test.py
```

---

## License

Licensed under either of these, at your option:

- MIT license ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

## Credits

272 of the indicators are Rust ports of [mihakralj/pinescript](https://github.com/mihakralj/pinescript),
Copyright (c) mihakralj, MIT license. They were ported from a JavaScript port of that work
(Copyright (c) 2026 marketcalls, MIT license). Each ported type says so in its documentation.
The full notices are in [NOTICE](NOTICE).
