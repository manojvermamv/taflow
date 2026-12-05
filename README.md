<div align="center">

# taflow

### 405 technical indicators. One engine for backtests and live trading. Same numbers in both.

Fast indicators for **Rust** and **Python**, written in pure Rust.

![indicators](https://img.shields.io/badge/indicators-405-6f42c1)
![Rust](https://img.shields.io/badge/Rust-pure-dea584?logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)
![Platforms](https://img.shields.io/badge/wheels-Windows%20%7C%20Linux%20%7C%20macOS-2ea44f)
![No Rust needed](https://img.shields.io/badge/install-no%20Rust%20needed-2ea44f)
![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue)

[Why taflow](#why-taflow) · [Install](#install) · [Quick start](#quick-start-python) · [Cheatsheet](#cheatsheet) · [All indicators](#all-indicators) · [Python reference](#python-reference)

</div>

---

## Why taflow

Most trading code computes an indicator twice: once over a whole history for the backtest,
and again bar by bar in the live loop. The two copies drift apart, and the strategy that
looked good in the backtest trades differently live.

**taflow computes every indicator one way, in two modes, with the same numbers:**

```python
import numpy as np
import taflow as ind

close = 100 + np.cumsum(np.random.default_rng(7).normal(size=200))

backtest = ind.py_rsi(close, period=14)   # batch: the whole history at once

live = ind.RSI(14)                        # streaming: one price at a time
for price in close:
    live.update(price)

assert abs(live.value - backtest[-1]) < 1e-9   # same number, checked bar by bar in the tests
```

<table>
<tr>
<td width="33%" valign="top">

**⚡ Fast**<br>
Compiled Rust. Most streaming updates are O(1). Long arrays release Python's lock; period sweeps use all CPU cores.

</td>
<td width="33%" valign="top">

**🎯 Trustworthy**<br>
Core indicators are cross-checked against an independent reference; ported ones against the original code's values.

</td>
<td width="33%" valign="top">

**🧩 Wide**<br>
Moving averages, momentum, trend, volatility, volume, cycles, filters, statistics, error metrics and patterns.

</td>
</tr>
<tr>
<td width="33%" valign="top">

**📦 Easy to ship**<br>
Prebuilt Python wheels for Windows, Linux and macOS. No Rust is needed to install or deploy.

</td>
<td width="33%" valign="top">

**🧠 Agent-ready**<br>
`catalog()` describes every function and class: inputs, defaults, outputs. Tools and AI agents can find and call them.

</td>
<td width="33%" valign="top">

**🔒 Safe by default**<br>
In Python, and with `new_checked` in Rust, bad parameters give a clear error, never a silent fallback. Inputs of different lengths are refused.

</td>
</tr>
</table>

> [!TIP]
> - **Match another tool's numbers:** `EMA(p, seed="first")` or `RSI(p, flat_value=100)` reproduce
>   other common conventions exactly. See [Good to know](#good-to-know).
> - **Try many settings at once:** `py_sweep("ema", close, range(5, 50))` runs every period in
>   one call, on all CPU cores.
> - **Need help on one indicator?** `help(ind.RSI)` shows its parameters, defaults and outputs.

> [!NOTE]
> taflow is not on PyPI or crates.io yet: install a prebuilt wheel from a GitHub release, or build
> from source. See [Install](#install).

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
| Streaming classes | **281** (+ `Bar`) |
| Vectorized functions (`py_*`) | **364** |
| **Total** | **645** |

- Pure Rust: no C code, no JavaScript engine, no framework lock-in.
- Streaming uses fixed memory, and most updates are O(1).
- Python: one wheel per platform serves Python 3.10 and newer (abi3); no Rust needed to install.
- Core indicators are cross-checked against an independent reference implementation.
- 272 indicators are ports of [mihakralj/pinescript](https://github.com/mihakralj/pinescript) (MIT); each is checked against reference values from the original. See [Credits](#credits).

---

## Install

taflow is not on PyPI or crates.io. Prebuilt wheels are attached to each release of
`github.com/manojvermamv/taflow`; the install scripts below fetch them with the GitHub CLI
(`gh auth login`).

### Python: prebuilt wheel (recommended, no Rust anywhere)

A project that uses taflow, and every machine it is deployed to, needs **no Rust**: pip installs
a prebuilt wheel, which is just the compiled extension in a zip file. Each wheel is "abi3"
(CPython's stable ABI), so one file per platform serves Python 3.10, 3.11, ... 3.14 and later.

| Platform | Wheel | Tested |
|---|---|---|
| Windows x86-64 (10, 11, Server) | `win_amd64` | Python 3.14 on Windows: all check scripts pass |
| Linux x86-64, glibc 2.17+ (Ubuntu, Debian, RHEL, ...) | `manylinux2014_x86_64` | Python 3.10 and 3.14 in clean Debian containers: all pass |
| Linux x86-64, musl (Alpine) | `musllinux_1_2_x86_64` | Python 3.12 in a clean Alpine container: all pass |
| Linux ARM64, glibc or musl (Graviton, Ampere, Raspberry Pi OS 64-bit) | `manylinux2014_aarch64`, `musllinux_1_2_aarch64` | Built and checked self-contained; not run (no ARM test machine) |
| macOS Intel and Apple Silicon | `macosx_10_12_x86_64`, `macosx_11_0_arm64` | Built; not run (no Mac test machine) |

Every wheel links only to the operating system's C library (on Windows, system DLLs and
`python3.dll`); `tools/verify_wheels.sh` checks this. No source distribution is published, so
pip never tries to compile taflow: on a platform without a wheel it stops with an error instead.
Not covered: 32-bit systems, PyPy, and the free-threaded CPython builds (`3.13t`, `3.14t`).

**Install** into any project's virtual environment with the script in `tools/` (it downloads
the release's wheels with `gh` and lets pip pick the right one):

```powershell
# Windows (PowerShell), latest release
.\tools\install_taflow.ps1 -Python <project>\.venv\Scripts\python.exe
```

```bash
# Linux or macOS
bash tools/install_taflow.sh <project>/.venv/bin/python
```

**Pin it in a project (the standard way, for deployments).** Proven end to end with Python 3.14
on Windows and in a clean Linux container, both without Rust:

1. Put all wheels of one release in a folder of the project, for example `vendor/wheels/`, and
   run `python tools/make_wheelhouse.py vendor/wheels vendor/simple` (standard library only).
   It writes a small local package index with every wheel's sha256.
2. Require the release's version (for example `taflow==X.Y.Z`) and lock with that index, so every platform's hash is recorded:
   `uv pip compile pyproject.toml --extra-index-url file:///<absolute path>/vendor/simple --generate-hashes --universal ...`
   (with `--find-links` alone, uv records the hash of only one wheel of a local folder).
3. Install on any machine in binary-only, hash-checked mode, like any other dependency:

```bash
pip install --only-binary=:all: --require-hashes --find-links vendor/wheels -r requirements.lock
```

The deployment machine needs only Python and the project's files: no Rust, no `gh`, no network
access to GitHub. A changed or corrupted wheel is refused by its hash. In code: `import taflow`
(check `taflow.__version__`).

**When a new release comes out.** Only when the library code changes. A commit that changes
only documentation, tests or examples gets no new version and no new wheels, so the latest
release (and your pinned hashes) stay valid.

### From source (needs a Rust toolchain)

pip and cargo clone the public repository directly; no extra access is needed.

**Rust**, in `Cargo.toml`:

```toml
[dependencies]
taflow = { git = "https://github.com/manojvermamv/taflow" }
```

**Python** 3.10 or newer. A Rust toolchain is also needed; pip fetches the build tool itself.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install "git+https://github.com/manojvermamv/taflow"
```

From a local clone: `taflow = { path = "path/to/taflow" }` in Rust, or `pip install .` for Python.

Tested with Rust 1.100; Python 3.12 on Linux and Python 3.14 on Windows (prebuilt wheel).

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

## Cheatsheet

The common tasks on one page. In Python, `import taflow as ind`.

### Python

| I want to ... | Code |
|---|---|
| Compute an indicator over an array | `ind.py_rsi(close, period=14)` |
| Get several outputs | `macd, signal, hist = ind.py_macd(close)` |
| Use high, low, close | `ind.py_atr(high, low, close, period=14)` |
| Get Bollinger Bands | `middle, upper, lower = ind.py_bollinger_bands(close, 20)` |
| Update live, one value at a time | `rsi = ind.RSI(14)` then `rsi.update(price)` |
| Update live, one bar at a time | `st = ind.Supertrend()` then `st.update(high=h, low=l, close=c)` |
| Know when warm-up is over | `rsi.initialized` (streaming) or `~np.isnan(out)` (batch) |
| Start again from scratch | `rsi.reset()` |
| Find crossings | `ind.py_crossover(fast, slow)` (True on the bar where `fast` goes above `slow`) |
| Run one indicator for many periods | `ind.py_sweep("sma", close, [10, 20, 50])` (one row per period) |
| List every function and class | `ind.catalog()` (name, inputs, defaults, outputs) |
| Read the help for one | `help(ind.RSI)` or `help(ind.py_rsi)` |
| Check the version | `ind.__version__` |
| Match another tool's EMA | `ind.EMA(9, seed="first")` or `ind.EMA.from_alpha(0.4)` |
| Score a value against recent ones | `ind.RobustZScore(30).update(x)` |
| Track a session high and low | `ind.ExpandingRange()` then `high, low = r.update(price)` |

```python
import numpy as np
import taflow as ind

close = np.cumsum(np.random.default_rng(1).normal(size=500)) + 100

fast, slow = ind.py_ema(close, 9), ind.py_ema(close, 21)
buy = ind.py_crossover(fast, slow)              # one bool per bar
grid = ind.py_sweep("sma", close, [10, 20, 50]) # shape (3, 500)
assert grid.shape == (3, 500)

live = ind.EMA(9)                               # the streaming class gives the same numbers
for price in close:
    live.update(price)
assert abs(live.value - fast[-1]) < 1e-9

names = [entry["name"] for entry in ind.catalog()]
assert "py_rsi" in names and "RSI" in names
```

### Rust

| I want to ... | Code |
|---|---|
| Compute an indicator over a slice | `Batch::rsi(&close, 14)?` or `RSI::compute_slice(&close, 14)?` |
| Update live, one value | `let mut rsi = RSI::new(14);` then `rsi.update_raw(price)` |
| Update live, one bar | `st.update_bar(&Bar::new(open, high, low, close, volume))` |
| Read the value | `rsi.value()`, once `rsi.initialized()` is true |
| Check parameters from users | `RSI::new_checked(period)?` (an `Err`, never a panic) |
| Use textbook settings | `RSI::default()`, `Supertrend::default()` |
| Find crossings | `crossover_slice(&fast, &slow)` |
| Run many periods | `sweep::sweep_periods(&close, &[10, 20, 50], Batch::sma)?` |
| Use all CPU cores for sweeps | `taflow = { ..., features = ["parallel"] }` in `Cargo.toml` |

```rust
use taflow::{crossover_slice, sweep::sweep_periods, Batch};

let close: Vec<f64> = (1..=100).map(|i| 100.0 + (f64::from(i) * 0.3).sin() * 5.0).collect();
let fast = Batch::ema(&close, 9).unwrap();
let slow = Batch::ema(&close, 21).unwrap();
let buy = crossover_slice(&fast, &slow);
let grid = sweep_periods(&close, &[10, 20, 50], Batch::sma).unwrap();
assert_eq!((buy.len(), grid.len()), (100, 3));
```

### Words used in this README

| Word | Meaning |
|---|---|
| Streaming | Feed one value or bar at a time; the indicator keeps its own state. |
| Batch / vectorized | Pass a whole array; get a whole array back. |
| Warm-up | The first values, before there is enough data. They are `NaN` (batch) or `initialized == False` (streaming). |
| Bar | One candle: open, high, low, close, volume. |
| Ported | Rewritten in Rust from another open-source library, and checked against its numbers. |
| Wheel | The file pip installs. taflow's wheels are already compiled, so no Rust is needed. |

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

**Streaming classes (281):**

- Moving averages: `SMA`, `EMA`, `WMA`, `HMA`, `ALMA`, `KAMA`, `DEMA`, `TEMA`, `ZLEMA`, `McGinleyDynamic`, `SuperSmoother`, `VWAP`
- Momentum: `RSI`, `CRSI`, `MACD`, `Stochastic`, `FastStochastic`, `StochRSI`, `WilliamsR`, `CCI`, `ROC`, `KST`, `RVI`, `RVIVolatility`, `STC`, `TRIX`, `TSI`, `UltimateOscillator`, `Vortex`
- Trend: `ADX`, `ADXR`, `DirectionalMovement`, `Supertrend`
- Volatility: `ATR`, `BollingerBands`, `KeltnerChannel`, `DonchianChannel`, `MedianBands`, `RWI`, `CHOP`
- Volume: `OBV`, `SmoothedOBV`, `MFI`, `CMF`, `KVO`, `NVI`, `PVI`
- Statistics: `RollingVariance`, `RollingMedian`, `RollingMode`, `RobustZScore`, `ExpandingRange`
- Patterns: `IctDisplacement`
- Added in 0.2.0, one per single-input indicator that had only a batch function (228): `ABERR`, `ACCEL`, `AFIRMA`, `AGC`, `AHRENS`, `ALAGUERRE`, `AMAT`, `APO`, `BAXTERKING`, `BBI`, `BBW`, `BBWN`, `BBWP`, `BESSEL`, `BETADIST`, `BIAS`, `BILATERAL`, `BINOMDIST`, `BLMA`, `BPF`, `BUTTER`, `BUTTER3`, `BWMA`, `Butterworth`, `CCOR`, `CCV`, `CCYC`, `CFITZ`, `CFO`, `CG`, `CG_CENTERED`, `CHEBY1`, `CHEBY2`, `CMA`, `CMO`, `CORAL`, `CRMA`, `CRSI_COMP`, `CTI`, `CV`, `CWT`, `Change`, `Coppock`, `DECO`, `DECYCLER2`, `DOSC`, `DSMA`, `DSP`, `DWMA`, `DWT`, `DYMOI`, `Decycler`, `EACP`, `EBSW`, `EBSW_NORM`, `EDCF`, `ELLIPTIC`, `EMAMAE`, `EMARMSE`, `ENTROPY`, `ER`, `EWMA`, `EXP`, `EXPDIST`, `FDIST`, `FFT`, `FISHER_EMA`, `FWMA`, `FisherTransform`, `GAMMADIST`, `GAUSS`, `GDEMA`, `GEOMEAN`, `HAMMA`, `HANMA`, `HARMEAN`, `HEMA`, `HEND`, `HENDX`, `HMAR`, `HOLT`, `HOMOD`, `HP`, `HPF`, `HTIT`, `HT_DCPERIOD`, `HT_DCPHASE`, `HT_PHASOR`, `HT_SINE`, `HT_TRENDMODE`, `HUBER`, `HURST`, `HV`, `HVPOP`, `HWMA`, `IFFT`, `ILRS`, `INERTIA`, `IQR`, `JB`, `JERK`, `JMA`, `JVOLTY`, `JVOLTYN`, `KAISER`, `KRI`, `KURTOSIS`, `Kalman`, `LANCZOS`, `LEMA`, `LINEAR`, `LMS`, `LOESS`, `LOG`, `LOGNORMDIST`, `LRSI`, `LSMA`, `Laguerre`, `LinReg`, `MAENV`, `MAMA`, `MAPD`, `MAPE`, `MCNMA`, `ME`, `MEANDEV`, `MODE_EXACT`, `MODF`, `MPE`, `MSE`, `MSLE`, `MSTOCH`, `MinMax`, `NLMA`, `NMA`, `NORMDIST`, `NOTCH`, `NW`, `NYQMA`, `ONEEURO`, `PARZEN`, `PARZENW`, `PERCENTILE`, `PFE`, `PHASOR`, `PMA`, `PMO`, `POISSONDIST`, `POLYFIT`, `PPO`, `PPO_COMP`, `PSL`, `PVO`, `PWMA`, `PercentRank`, `QEMA`, `QQE`, `QRMA`, `RAE`, `RAIN`, `RAVI`, `REFLEX`, `REGCHANNEL`, `RELU`, `REMA`, `REVERSEEMA`, `RGMA`, `RLS`, `RMA`, `RMED`, `RMSLE`, `ROOFING`, `RSE`, `RSQUARED`, `RSX`, `RV`, `RVOL`, `SAK`, `SAM`, `SGF`, `SGMA`, `SIGMOID`, `SINE`, `SINEMA`, `SKEW`, `SMAPE`, `SP15`, `SPBF`, `SQRT`, `SSF2`, `SSF3`, `SSFDSP`, `STANDARDIZE`, `STC_COMP`, `STDERR`, `SUM`, `SWMA`, `T3`, `TANH`, `TDIST`, `THEIL`, `TRENDFLEX`, `TRIM`, `TSI_COMP`, `TTM`, `TUKEY`, `UBANDS`, `UI`, `UIRH`, `USF`, `VEL`, `VHF`, `VIDYA`, `VIDYA_SD`, `VO`, `VOLOSC`, `VOSS`, `VOV`, `VROC`, `VROC_MODE`, `WAVELET`, `WEIBULLDIST`, `WIENER`, `WINS`, `ZLDEMA`, `ZLTEMA`, `ZScore`, `ZTEST`

Indicators that need bars (high, low, close, ...) or two series stay batch-only (`py_*`) for now.

**Vectorized functions (364):** all start with `py_`, such as `py_sma`, `py_rsi`, `py_macd`, `py_bollinger_bands`, `py_atr`, `py_supertrend`, `py_kst`, `py_vortex`, `py_nvi`, `py_correlation`, `py_crossover`, and one for each ported indicator, such as `py_jma`, `py_mama` or `py_squeeze`. `py_sweep(name, data, periods)` runs one indicator for many periods in one call (all CPU cores), and `catalog()` describes every function and class (inputs, parameters, defaults, outputs) for tool registries and AI agents. To list them all:

```python
import taflow as ind
print([name for name in dir(ind) if name.startswith("py_")])
```

Every single-input indicator has a streaming class. A few Rust indicators are still Rust-only in
Python, for example Ichimoku and Parabolic SAR (they need bars), and bar-input or two-series
indicators have a vectorized function but no streaming class yet.

**Long arrays do not block other threads.** Every `py_*` function releases the GIL (Python's
global lock) for inputs of `taflow.GIL_RELEASE_MIN_LEN` (20,000) values or more, after copying
the input, so other Python threads keep running and your array is never read while it could
change. Shorter inputs run with the GIL held, because the release would cost more than it saves.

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
cargo test --features python,parallel   # what the published wheels are built with

# After `pip install .`:
python examples/quick_test.py
python examples/input_types_test.py
python examples/constructors_test.py
python examples/batch_and_classes_test.py
python examples/streaming_parity_test.py
python examples/readme_test.py
python examples/extra_test.py
python examples/reference_test.py
python examples/gil_test.py
python examples/streams_test.py
python examples/catalog_test.py
```

To build and check the release wheels (Linux with Docker; see `AGENTS.md`):

```bash
bash tools/build_wheels.sh      # one wheel per platform into dist/
bash tools/verify_wheels.sh     # self-contained, and all checks pass in clean containers without Rust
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
