#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::types::{Bar, PriceType};
use crate::oscillators::extra::*;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(BullsBearsIndex::DEFAULT_P1 == 3);
    assert!(BullsBearsIndex::DEFAULT_P2 == 6);
    assert!(BullsBearsIndex::DEFAULT_P3 == 12);
    assert!(BullsBearsIndex::DEFAULT_P4 == 24);
    assert!(BollingerBandSqueeze::DEFAULT_BB_PERIOD == 20);
    assert!(BollingerBandSqueeze::DEFAULT_BB_MULT == 2.0);
    assert!(BollingerBandSqueeze::DEFAULT_KC_PERIOD == 20);
    assert!(BollingerBandSqueeze::DEFAULT_KC_MULT == 1.5);
    assert!(BullBearPowerRatio::DEFAULT_PERIOD == 26);
    assert!(ChandeForecastOscillator::DEFAULT_PERIOD == 14);
    assert!(CorrelationTrendIndicator::DEFAULT_PERIOD == 20);
    assert!(EhlersDecyclerOscillator::DEFAULT_SHORT_PERIOD == 30);
    assert!(EhlersDecyclerOscillator::DEFAULT_LONG_PERIOD == 60);
    assert!(DeMarkerOscillator::DEFAULT_PERIOD == 14);
    assert!(DerivativeOscillator::DEFAULT_RSI_PERIOD == 14);
    assert!(DerivativeOscillator::DEFAULT_EMA1_PERIOD == 5);
    assert!(DerivativeOscillator::DEFAULT_EMA2_PERIOD == 3);
    assert!(DerivativeOscillator::DEFAULT_SIG_PERIOD == 9);
    assert!(DynamicMomentumIndex::DEFAULT_BASE_PERIOD == 14);
    assert!(DynamicMomentumIndex::DEFAULT_SHORT_PERIOD == 5);
    assert!(DynamicMomentumIndex::DEFAULT_LONG_PERIOD == 10);
    assert!(DynamicMomentumIndex::DEFAULT_MIN_PERIOD == 3);
    assert!(DynamicMomentumIndex::DEFAULT_MAX_PERIOD == 30);
    assert!(EfficiencyRatio::DEFAULT_PERIOD == 10);
    assert!(EhlersFisherTransform2004::DEFAULT_LENGTH == 10);
    assert!(FisherTransformEmaSignal::DEFAULT_PERIOD == 10);
    assert!(IntradayMomentumIndex::DEFAULT_PERIOD == 14);
    assert!(InertiaOscillator::DEFAULT_LENGTH == 20);
    assert!(KdjOscillator::DEFAULT_LENGTH == 9);
    assert!(KdjOscillator::DEFAULT_SIGNAL == 3);
    assert!(KairiRelativeIndex::DEFAULT_PERIOD == 14);
    assert!(LaguerreRsi::DEFAULT_GAMMA == 0.5);
    assert!(SchaffTrendCycleCompensated::DEFAULT_CYCLE_LENGTH == 12);
    assert!(SchaffTrendCycleCompensated::DEFAULT_FAST_LENGTH == 26);
    assert!(SchaffTrendCycleCompensated::DEFAULT_SLOW_LENGTH == 50);
    assert!(matches!(SchaffTrendCycleCompensated::DEFAULT_SMOOTHING, StcSmoothing::Sigmoid));
    assert!(ConnorsRsiCompensated::DEFAULT_RSI_PERIOD == 3);
    assert!(ConnorsRsiCompensated::DEFAULT_STREAK_PERIOD == 2);
    assert!(ConnorsRsiCompensated::DEFAULT_RANK_PERIOD == 100);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

fn bad(what: &str, got: &str, allowed: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what} {got:?}; use one of {allowed}"))
}

/// Bars from optional OHLCV columns: missing fields are set to 0 (the functions here never
/// read a field they were not given).
fn make_bars(cols: [Option<&ArrayIn<'_>>; 5]) -> PyResult<Vec<Bar>> {
    let vals: Vec<Option<Vec<f64>>> = cols.iter().map(|c| c.map(|a| as_f64(a).into_owned())).collect();
    let lens: Vec<usize> = vals.iter().flatten().map(Vec::len).collect();
    check_same_len(&lens)?;
    let n = lens.first().copied().unwrap_or(0);
    let get = |k: usize, i: usize| vals[k].as_ref().map_or(0.0, |v| v[i]);
    Ok((0..n).map(|i| Bar::new(get(0, i), get(1, i), get(2, i), get(3, i), get(4, i))).collect())
}

fn arrays<'py, const K: usize>(py: Python<'py>, cols: [Vec<f64>; K]) -> [Arr<'py>; K] {
    cols.map(|c| c.into_pyarray(py))
}

/// Bulls Bears Index (BBI): the average of four simple moving averages of the price.
///
/// Args:
///     data (array-like): Prices.
///     p1 (int): Ultra-short length (1..=5000).
///     p2 (int): Short length (1..=5000).
///     p3 (int): Medium length (1..=5000).
///     p4 (int): Long length (1..=5000).
///
/// Returns:
///     numpy.ndarray: One value per input (no warm-up gap); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a length is out of range.
#[pyfunction]
#[pyo3(signature = (data, p1=3, p2=6, p3=12, p4=24))]
pub fn py_bbi<'py>(py: Python<'py>, data: ArrayIn<'py>, p1: usize, p2: usize, p3: usize, p4: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BBI::compute_slice(s[0], p1, p2, p3, p4))?;
    Ok(out.into_pyarray(py))
}

/// Bollinger Band Squeeze (BBS): Bollinger Bands, Keltner Channels and a squeeze flag that
/// is 1.0 while the Bollinger Bands lie inside the Keltner Channels.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     bb_period (int): Bollinger window (>= 1).
///     bb_mult (float): Bollinger width in standard deviations (>= 0.1).
///     kc_period (int): Keltner window and ATR length (>= 1).
///     kc_mult (float): Keltner width in ATRs (>= 0.1).
///     source (str): Price for the means: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, ...]: (bb_upper, bb_middle, bb_lower, kc_upper, kc_middle,
///     kc_lower, squeeze), one value per bar; NaN where high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a parameter is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, bb_period=20, bb_mult=2.0, kc_period=20, kc_mult=1.5, source="close"))]
pub fn py_bbs<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    bb_period: usize,
    bb_mult: f64,
    kc_period: usize,
    kc_mult: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let src = match source {
        "close" => PriceType::Close,
        "high" => PriceType::High,
        "low" => PriceType::Low,
        "hl2" => PriceType::Median,
        "hlc3" => PriceType::Typical,
        "hlcc4" => PriceType::Weighted,
        _ => return Err(bad("source", source, "close, high, low, hl2, hlc3, hlcc4")),
    };
    let bars = make_bars([Some(&close), Some(&high), Some(&low), Some(&close), None])?;
    let (a, b, c, d, e, f, g) = gil_free_owned(py, bars.len(), || BBS::compute_bars(&bars, bb_period, bb_mult, kc_period, kc_mult, src))?;
    let [a, b, c, d, e, f, g] = arrays(py, [a, b, c, d, e, f, g]);
    Ok((a, b, c, d, e, f, g))
}

/// Bull-Bear Power Ratio (BRAR): BR and AR, rolling buying-to-selling pressure ratios
/// measured from the previous close and from the open, scaled to 100.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Window in bars (1..=5000).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (br, ar), one value per bar; NaN where open, high
///     or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, period=26))]
pub fn py_brar<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = make_bars([Some(&open), Some(&high), Some(&low), Some(&close), None])?;
    let (br, ar) = gil_free_owned(py, bars.len(), || BRAR::compute_bars(&bars, period))?;
    let [br, ar] = arrays(py, [br, ar]);
    Ok((br, ar))
}

/// Chande Forecast Oscillator (CFO): percentage distance of the price from its linear
/// regression forecast for the current bar.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Regression length (2..=5000).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first period - 1 inputs, where the
///     price is 0 and where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_cfo<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CFO::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Correlation Trend Indicator (CTI): correlation of the price with a straight time index.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window (>= 2).
///
/// Returns:
///     numpy.ndarray: Values in [-1, 1], one per input; NaN for the first input and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is below 2.
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_cti<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CTI::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Decycler Oscillator (DECO): difference of two two-pole high-pass filters.
///
/// Args:
///     data (array-like): Prices.
///     short_period (int): Short cutoff period (>= 1, below long_period).
///     long_period (int): Long cutoff period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a period is out of range or short_period >= long_period.
#[pyfunction]
#[pyo3(signature = (data, short_period=30, long_period=60))]
pub fn py_deco<'py>(py: Python<'py>, data: ArrayIn<'py>, short_period: usize, long_period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| DECO::compute_slice(s[0], short_period, long_period))?;
    Ok(out.into_pyarray(py))
}

/// DeMarker oscillator (DEM): share of upward high extensions in all extensions, 0..1.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Window in bars (1..=5000).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_dem<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let bars = make_bars([None, Some(&high), Some(&low), None, None])?;
    let out = gil_free_owned(py, bars.len(), || DEM::compute_bars(&bars, period))?;
    Ok(out.into_pyarray(py))
}

/// Derivative Oscillator (DOSC): double-smoothed RSI minus its simple moving average.
///
/// Args:
///     data (array-like): Prices.
///     rsi_period (int): RSI period (>= 1).
///     ema1_period (int): First EMA period (>= 1).
///     ema2_period (int): Second EMA period (>= 1).
///     sig_period (int): Signal SMA period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a period is 0.
#[pyfunction]
#[pyo3(signature = (data, rsi_period=14, ema1_period=5, ema2_period=3, sig_period=9))]
pub fn py_dosc<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    rsi_period: usize,
    ema1_period: usize,
    ema2_period: usize,
    sig_period: usize,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| DOSC::compute_slice(s[0], rsi_period, ema1_period, ema2_period, sig_period))?;
    Ok(out.into_pyarray(py))
}

/// Dynamic Momentum Index (DYMOI): an RSI whose period adapts to the ratio of a short to a
/// long standard deviation.
///
/// Args:
///     data (array-like): Prices.
///     base_period (int): Base RSI period (>= 2).
///     short_period (int): Short deviation window (>= 2).
///     long_period (int): Long deviation window (> short_period).
///     min_period (int): Smallest RSI period (>= 2).
///     max_period (int): Largest RSI period (>= min_period).
///
/// Returns:
///     numpy.ndarray: Values in [0, 100], one per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a period is out of range.
#[pyfunction]
#[pyo3(signature = (data, base_period=14, short_period=5, long_period=10, min_period=3, max_period=30))]
pub fn py_dymoi<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    base_period: usize,
    short_period: usize,
    long_period: usize,
    min_period: usize,
    max_period: usize,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| DYMOI::compute_slice(s[0], base_period, short_period, long_period, min_period, max_period))?;
    Ok(out
        .into_pyarray(py))
}

/// Kaufman Efficiency Ratio (ER): net move over the period divided by the sum of all
/// bar-to-bar moves, 0..1.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window (1..=500).
///     undefined_value (float): Value where the ratio is undefined (flat path, under two
///         prices, or a window not yet full without partial_window). Default 0.
///     partial_window (bool): Use the prices seen so far until the window is full. With
///         undefined_value=1.0 and partial_window=True the path is summed afresh each bar and
///         nothing is clamped. Default False.
///
/// Returns:
///     numpy.ndarray: One value per input (0 for the first period inputs); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=10, undefined_value=0.0, partial_window=false))]
pub fn py_er<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, undefined_value: f64, partial_window: bool) -> PyResult<Arr<'py>> {
    let opts = ErOptions { undefined_value, partial_window };
    let out = gil_free(py, &[&*as_f64(&data)], |s| {
        if opts == ErOptions::default() {
            ER::compute_slice(s[0], period)
        } else {
            ER::compute_slice_with_options(s[0], period, opts)
        }
    })?;
    Ok(out.into_pyarray(py))
}

/// Ehlers' 2004 Fisher Transform (FISHER04) of the bar midpoint, with the previous Fisher
/// value as signal line.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     length (int): Range window (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (fisher, signal), one value per bar; NaN where
///     high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (high, low, length=10))]
pub fn py_fisher04<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, length: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = make_bars([None, Some(&high), Some(&low), None, None])?;
    let (f, s) = gil_free_owned(py, bars.len(), || FISHER04::compute_bars(&bars, length))?;
    let [f, s] = arrays(py, [f, s]);
    Ok((f, s))
}

/// Fisher Transform with an exponential signal line (FISHER_EMA). The usual input is the
/// bar midpoint (high + low) / 2.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Range window (1..=500).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (fisher, signal), one value per input; NaN where
///     the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_fisher_ema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (f, s) = gil_free(py, &[&*as_f64(&data)], |s| FISHER_EMA::compute_slice(s[0], period))?;
    let [f, s] = arrays(py, [f, s]);
    Ok((f, s))
}

/// Intraday Momentum Index (IMI): up bodies as a percentage of all bodies over the window.
///
/// Args:
///     open (array-like): Bar opens.
///     close (array-like): Bar closes.
///     period (int): Window in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: Values in [0, 100], one per bar; NaN where open or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (open, close, period=14))]
pub fn py_imi<'py>(py: Python<'py>, open: ArrayIn<'py>, close: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let bars = make_bars([Some(&open), None, None, Some(&close), None])?;
    let out = gil_free_owned(py, bars.len(), || IMI::compute_bars(&bars, period))?;
    Ok(out.into_pyarray(py))
}

/// Inertia oscillator: price minus its least-squares regression value for the current bar.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Regression length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_inertia<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| INERTIA::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// KDJ oscillator: smoothed stochastic K, its smoothing D, and J = 3K - 2D.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     length (int): Stochastic window (1..=500).
///     signal (int): Smoothing period (1..=50).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (k, d, j), one value per bar; NaN
///     where high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, length=9, signal=3))]
pub fn py_kdj<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    length: usize,
    signal: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = make_bars([None, Some(&high), Some(&low), Some(&close), None])?;
    let (k, d, j) = gil_free_owned(py, bars.len(), || KDJ::compute_bars(&bars, length, signal))?;
    let [k, d, j] = arrays(py, [k, d, j]);
    Ok((k, d, j))
}

/// Kairi Relative Index (KRI): percentage distance of the price from its simple moving
/// average.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Average length (1..=5000).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_kri<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| KRI::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Laguerre RSI (LRSI): an RSI over four cascaded Laguerre stages, 0..1.
///
/// Args:
///     data (array-like): Prices (closes).
///     gamma (float): Damping factor in [0, 1]; higher is smoother.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If gamma is NaN or outside [0, 1].
#[pyfunction]
#[pyo3(signature = (data, gamma=0.5))]
pub fn py_lrsi<'py>(py: Python<'py>, data: ArrayIn<'py>, gamma: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| LRSI::compute_slice(s[0], gamma))?;
    Ok(out.into_pyarray(py))
}

/// Market Facilitation Index (MARKETFI): bar range divided by volume (0 at zero volume).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     volume (array-like): Bar volumes.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high, low or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (high, low, volume))]
pub fn py_marketfi<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, volume: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let bars = make_bars([None, Some(&high), Some(&low), None, Some(&volume)])?;
    let out = gil_free_owned(py, bars.len(), || MARKETFI::compute_bars(&bars));
    Ok(out.into_pyarray(py))
}

/// Schaff Trend Cycle with bias-corrected averages (STC_COMP): a double stochastic of the
/// MACD line followed by a final step.
///
/// Args:
///     data (array-like): Prices.
///     cycle_length (int): Stochastic window (>= 2).
///     fast_length (int): Fast average length (>= 2).
///     slow_length (int): Slow average length (>= 2).
///     smoothing (str): Final step: "none", "ema", "sigmoid" or "digital".
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite (and, for
///     "digital", until the first crossing of 25 or 75).
///
/// Raises:
///     ValueError: If a length is below 2 or smoothing is unknown.
#[pyfunction]
#[pyo3(signature = (data, cycle_length=12, fast_length=26, slow_length=50, smoothing="sigmoid"))]
pub fn py_stc_comp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    cycle_length: usize,
    fast_length: usize,
    slow_length: usize,
    smoothing: &str,
) -> PyResult<Arr<'py>> {
    let s = match smoothing {
        "none" => StcSmoothing::None,
        "ema" => StcSmoothing::Ema,
        "sigmoid" => StcSmoothing::Sigmoid,
        "digital" => StcSmoothing::Digital,
        _ => return Err(bad("smoothing", smoothing, "none, ema, sigmoid, digital")),
    };
    let out = gil_free(py, &[&*as_f64(&data)], |sl| STC_COMP::compute_slice(sl[0], cycle_length, fast_length, slow_length, s))?;
    Ok(out.into_pyarray(py))
}

/// Connors RSI with bias-corrected RSIs and a previous-values percent rank (CRSI_COMP).
///
/// Args:
///     data (array-like): Prices.
///     rsi_period (int): Price RSI period (1..=500).
///     streak_period (int): Streak RSI period (1..=500).
///     rank_period (int): Percent-rank lookback (1..=1000).
///
/// Returns:
///     numpy.ndarray: Values in [0, 100], one per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a period is out of range.
#[pyfunction]
#[pyo3(signature = (data, rsi_period=3, streak_period=2, rank_period=100))]
pub fn py_crsi_comp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    rsi_period: usize,
    streak_period: usize,
    rank_period: usize,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CRSI_COMP::compute_slice(s[0], rsi_period, streak_period, rank_period))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_bbi, m)?)?;
    m.add_function(wrap_pyfunction!(py_bbs, m)?)?;
    m.add_function(wrap_pyfunction!(py_brar, m)?)?;
    m.add_function(wrap_pyfunction!(py_cfo, m)?)?;
    m.add_function(wrap_pyfunction!(py_cti, m)?)?;
    m.add_function(wrap_pyfunction!(py_deco, m)?)?;
    m.add_function(wrap_pyfunction!(py_dem, m)?)?;
    m.add_function(wrap_pyfunction!(py_dosc, m)?)?;
    m.add_function(wrap_pyfunction!(py_dymoi, m)?)?;
    m.add_function(wrap_pyfunction!(py_er, m)?)?;
    m.add_function(wrap_pyfunction!(py_fisher04, m)?)?;
    m.add_function(wrap_pyfunction!(py_fisher_ema, m)?)?;
    m.add_function(wrap_pyfunction!(py_imi, m)?)?;
    m.add_function(wrap_pyfunction!(py_inertia, m)?)?;
    m.add_function(wrap_pyfunction!(py_kdj, m)?)?;
    m.add_function(wrap_pyfunction!(py_kri, m)?)?;
    m.add_function(wrap_pyfunction!(py_lrsi, m)?)?;
    m.add_function(wrap_pyfunction!(py_marketfi, m)?)?;
    m.add_function(wrap_pyfunction!(py_stc_comp, m)?)?;
    m.add_function(wrap_pyfunction!(py_crsi_comp, m)?)?;
    Ok(())
}
