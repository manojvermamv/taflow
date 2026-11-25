#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::channels::extra::VwapSession;
use crate::core::types::{Bar, PriceType};
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};
use crate::volume::extra::*;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(IntradayIntensityIndex::DEFAULT_PERIOD == 14);
    assert!(!IntradayIntensityIndex::DEFAULT_CUMULATIVE);
    assert!(PriceVolumeDivergence::DEFAULT_PRICE_PERIOD == 14);
    assert!(PriceVolumeDivergence::DEFAULT_VOLUME_PERIOD == 14);
    assert!(PriceVolumeDivergence::DEFAULT_SMOOTHING == 3);
    assert!(PercentageVolumeOscillator::DEFAULT_FAST_PERIOD == 12);
    assert!(PercentageVolumeOscillator::DEFAULT_SLOW_PERIOD == 26);
    assert!(PercentageVolumeOscillator::DEFAULT_SIGNAL_PERIOD == 9);
    assert!(TradeVolumeIndex::DEFAULT_MIN_TICK == 0.125);
    assert!(VolumeForce::DEFAULT_LENGTH == 14);
    assert!(VolumeWeightedAccumulationDistribution::DEFAULT_PERIOD == 20);
    assert!(KlingerCompensatedOscillator::DEFAULT_FAST_PERIOD == 34);
    assert!(KlingerCompensatedOscillator::DEFAULT_SLOW_PERIOD == 55);
    assert!(KlingerCompensatedOscillator::DEFAULT_SIGNAL_PERIOD == 13);
    assert!(SmaVolumeOscillator::DEFAULT_SHORT_PERIOD == 5);
    assert!(SmaVolumeOscillator::DEFAULT_LONG_PERIOD == 10);
    assert!(SmaVolumeOscillator::DEFAULT_SIGNAL_PERIOD == 10);
    assert!(VolumeRateOfChangeWithMode::DEFAULT_PERIOD == 12);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type IntArrayIn<'py> = numpy::PyArrayLike1<'py, i64, numpy::AllowTypeChange>;

fn bad(what: &str, got: &str, allowed: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what} {got:?}; use one of {allowed}"))
}

/// Bars from high, low, close and volume arrays (open set to the close).
fn hlcv_bars(high: &ArrayIn<'_>, low: &ArrayIn<'_>, close: &ArrayIn<'_>, volume: &ArrayIn<'_>) -> PyResult<Vec<Bar>> {
    let (h, l, c, v) = (as_f64(high), as_f64(low), as_f64(close), as_f64(volume));
    check_same_len(&[h.len(), l.len(), c.len(), v.len()])?;
    Ok((0..c.len()).map(|i| Bar::new(c[i], h[i], l[i], c[i], v[i])).collect())
}

/// Archer On-Balance Volume (AOBV): On-Balance Volume smoothed by bias-corrected
/// exponential averages of the fixed lengths 4 (fast) and 14 (slow).
///
/// Args:
///     data (array-like): Prices (for example closes).
///     volume (array-like): Volumes.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (fast, slow), one value per input; NaN where the
///     price or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (data, volume))]
pub fn py_aobv<'py>(py: Python<'py>, data: ArrayIn<'py>, volume: ArrayIn<'py>) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (p, v) = (as_f64(&data), as_f64(&volume));
    check_same_len(&[p.len(), v.len()])?;
    let (f, s) = gil_free(py, &[&*p, &*v], |s| AOBV::compute_pair(s[0], s[1]))?;
    Ok((f.into_pyarray(py), s.into_pyarray(py)))
}

/// Elastic Volume Weighted Moving Average (EVWMA): moves towards the price by the bar's share
/// of the last `period` volumes.
///
/// Args:
///     data (array-like): Prices (for example closes).
///     volume (array-like): Volumes.
///     period (int): Volume window (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the price or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (data, volume, period=20))]
pub fn py_evwma<'py>(py: Python<'py>, data: ArrayIn<'py>, volume: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (p, v) = (as_f64(&data), as_f64(&volume));
    check_same_len(&[p.len(), v.len()])?;
    let out = gil_free(py, &[&*p, &*v], |s| EVWMA::compute_pair(s[0], s[1], period))?;
    Ok(out.into_pyarray(py))
}

/// Intraday Intensity Index (III): volume signed and scaled by where the close sits in the
/// bar's range, smoothed over `period` bars or summed.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///     period (int): Smoothing period, 1..=100.
///     cumulative (bool): Return the running total instead of the smoothed value.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, period=14, cumulative=false))]
pub fn py_iii<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    period: usize,
    cumulative: bool,
) -> PyResult<Arr<'py>> {
    let bars = hlcv_bars(&high, &low, &close, &volume)?;
    let out = gil_free_owned(py, bars.len(), || III::compute_bars(&bars, period, cumulative))?;
    Ok(out.into_pyarray(py))
}

/// Price Volume Divergence (PVD): positive when price and volume momentum point in opposite
/// directions, scaled by the size of both moves, then averaged.
///
/// Args:
///     close (array-like): Closes.
///     volume (array-like): Volumes.
///     price_period (int): Price lookback, 1..=100.
///     volume_period (int): Volume lookback, 1..=100.
///     smoothing (int): Averaging length, 1..=20.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the close or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (close, volume, price_period=14, volume_period=14, smoothing=3))]
pub fn py_pvd<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    price_period: usize,
    volume_period: usize,
    smoothing: usize,
) -> PyResult<Arr<'py>> {
    let (c, v) = (as_f64(&close), as_f64(&volume));
    check_same_len(&[c.len(), v.len()])?;
    let out = gil_free(py, &[&*c, &*v], |s| PVD::compute_pair(s[0], s[1], price_period, volume_period, smoothing))?;
    Ok(out.into_pyarray(py))
}

/// Percentage Volume Oscillator (PVO): the gap between a fast and a slow exponential average
/// of volume in percent of the slow one, with a signal line and histogram.
///
/// Args:
///     volume (array-like): Volumes.
///     fast_period (int): Fast length (>= 1).
///     slow_period (int): Slow length (> fast_period).
///     signal_period (int): Signal length (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (pvo, signal, histogram), one value
///     per input; NaN where the volume is not finite.
///
/// Raises:
///     ValueError: If a period is 0 or slow_period is not above fast_period.
#[pyfunction]
#[pyo3(signature = (volume, fast_period=12, slow_period=26, signal_period=9))]
pub fn py_pvo<'py>(
    py: Python<'py>,
    volume: ArrayIn<'py>,
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (p, s, h) = gil_free(py, &[&*as_f64(&volume)], |s| PVO::compute_slice(s[0], fast_period, slow_period, signal_period))?;
    Ok((p.into_pyarray(py), s.into_pyarray(py), h.into_pyarray(py)))
}

/// Price Volume Rank (PVR): 1 price and volume up, 2 price up and volume not up, 3 price and
/// volume down, 4 price down and volume not down, 0 price unchanged.
///
/// Args:
///     data (array-like): Prices (for example closes).
///     volume (array-like): Volumes.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the price or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (data, volume))]
pub fn py_pvr<'py>(py: Python<'py>, data: ArrayIn<'py>, volume: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let (p, v) = (as_f64(&data), as_f64(&volume));
    check_same_len(&[p.len(), v.len()])?;
    let out = gil_free(py, &[&*p, &*v], |s| PVR::compute_pair(s[0], s[1]))?;
    Ok(out.into_pyarray(py))
}

/// Trade Volume Index (TVI): a running total of volume signed by the price direction, which
/// changes only on moves larger than `min_tick`.
///
/// Args:
///     data (array-like): Prices (for example closes).
///     volume (array-like): Volumes.
///     min_tick (float): Minimum price move that changes the direction (>= 0.0001).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the price or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or min_tick is out of range.
#[pyfunction]
#[pyo3(signature = (data, volume, min_tick=0.125))]
pub fn py_tvi<'py>(py: Python<'py>, data: ArrayIn<'py>, volume: ArrayIn<'py>, min_tick: f64) -> PyResult<Arr<'py>> {
    let (p, v) = (as_f64(&data), as_f64(&volume));
    check_same_len(&[p.len(), v.len()])?;
    let out = gil_free(py, &[&*p, &*v], |s| TVI::compute_pair(s[0], s[1], min_tick))?;
    Ok(out.into_pyarray(py))
}

/// Session Time Weighted Average Price (TWAP): the plain mean of the source price over the
/// bars of the current session.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     time (array-like of int): Bar times in UTC seconds.
///     session (str): Session reset: "Nm" or "NH" (N minutes or hours, for example "45m" or "4H") (counted from the first bar of each UTC
///         day), "1D", "1W", "1M", "3M", "6M", "12M" or "Never".
///         Any minute length from 1 to 1440 works; the original offered only 1m, 2m, 3m, 5m,
///         10m, 15m, 30m, 45m, 1H, 2H, 3H and 4H.
///     source (str): Averaged price: "open", "high", "low", "close", "hl2", "hlc3", "hlcc4"
///         or "ohlc4".
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where the source price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, or session or source
///     is unknown or out of range.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, time, session="1D", source="ohlc4"))]
pub fn py_twap<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    session: &str,
    source: &str,
) -> PyResult<Arr<'py>> {
    let s = parse_session(session)?;
    let src = match source {
        "open" => PriceType::Open,
        "high" => PriceType::High,
        "low" => PriceType::Low,
        "close" => PriceType::Close,
        "hl2" => PriceType::Median,
        "hlc3" => PriceType::Typical,
        "hlcc4" => PriceType::Weighted,
        "ohlc4" => PriceType::Average,
        _ => return Err(bad("source", source, "open, high, low, close, hl2, hlc3, hlcc4, ohlc4")),
    };
    let (o, h, l, c) = (as_f64(&open), as_f64(&high), as_f64(&low), as_f64(&close));
    let t = time.as_array();
    check_same_len(&[o.len(), h.len(), l.len(), c.len(), t.len()])?;
    let bars = (0..c.len())
        .map(|i| {
            let ts = u64::try_from(t[i]).map_err(|_| PyValueError::new_err("time must be >= 0 (UTC seconds)"))?;
            Ok(Bar::with_ts(o[i], h[i], l[i], c[i], 0.0, ts))
        })
        .collect::<PyResult<Vec<Bar>>>()?;
    let out = gil_free_owned(py, bars.len(), || TWAP::compute_bars(&bars, s, src))?;
    Ok(out.into_pyarray(py))
}

fn parse_session(s: &str) -> PyResult<VwapSession> {
    Ok(match s {
        "1D" => VwapSession::Day,
        "1W" => VwapSession::Week,
        "1M" => VwapSession::Month,
        "3M" => VwapSession::Quarter,
        "6M" => VwapSession::HalfYear,
        "12M" => VwapSession::Year,
        "Never" => VwapSession::Never,
        _ => {
            let minutes = s
                .strip_suffix('m')
                .and_then(|n| n.parse::<u32>().ok())
                .or_else(|| s.strip_suffix('H').and_then(|n| n.parse::<u32>().ok()).and_then(|h| h.checked_mul(60)));
            match minutes {
                Some(m) => VwapSession::Minutes(m),
                None => return Err(bad("session", s, "'<n>m', '<n>H', 1D, 1W, 1M, 3M, 6M, 12M, Never")),
            }
        }
    })
}

/// Volume Accumulation (VA): a running total of `volume * (close - (high + low) / 2)`.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume))]
pub fn py_va<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, volume: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let bars = hlcv_bars(&high, &low, &close, &volume)?;
    let out = gil_free_owned(py, bars.len(), || VA::compute_bars(&bars));
    Ok(out.into_pyarray(py))
}

/// Williams Accumulation/Distribution (WAD): a running total of the true-range price move
/// times volume.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume))]
pub fn py_wad<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, volume: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let bars = hlcv_bars(&high, &low, &close, &volume)?;
    let out = gil_free_owned(py, bars.len(), || WAD::compute_bars(&bars));
    Ok(out.into_pyarray(py))
}

/// Volume Weighted Accumulation/Distribution (VWAD): a running total of money flow volume
/// weighted by each bar's share of the last `period` volumes.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///     period (int): Volume window, 1..=5000.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, period=20))]
pub fn py_vwad<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    period: usize,
) -> PyResult<Arr<'py>> {
    let bars = hlcv_bars(&high, &low, &close, &volume)?;
    let out = gil_free_owned(py, bars.len(), || VWAD::compute_bars(&bars, period))?;
    Ok(out.into_pyarray(py))
}

/// Volume Force (VF): a bias-corrected exponential average of
/// `(close - previous close) * volume`.
///
/// Args:
///     close (array-like): Closes.
///     volume (array-like): Volumes.
///     length (int): Smoothing length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the close or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (close, volume, length=14))]
pub fn py_vf<'py>(py: Python<'py>, close: ArrayIn<'py>, volume: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (c, v) = (as_f64(&close), as_f64(&volume));
    check_same_len(&[c.len(), v.len()])?;
    let out = gil_free(py, &[&*c, &*v], |s| VF::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Klinger Volume Oscillator with a range multiplier and bias-corrected averages
/// (KVO_COMP), with a signal line and histogram.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///     fast_period (int): Fast length (>= 1).
///     slow_period (int): Slow length (>= 1).
///     signal_period (int): Signal length (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (kvo, signal, histogram), one value
///     per bar; NaN where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, fast_period=34, slow_period=55, signal_period=13))]
pub fn py_kvo_comp<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = hlcv_bars(&high, &low, &close, &volume)?;
    let (k, s, h) = gil_free_owned(py, bars.len(), || KVO_COMP::compute_bars(&bars, fast_period, slow_period, signal_period))?;
    Ok((k.into_pyarray(py), s.into_pyarray(py), h.into_pyarray(py)))
}

/// Volume Oscillator with simple averages (VO): the gap between a short and a long simple
/// average of volume in percent of the long one, with a simple-average signal line.
///
/// Args:
///     volume (array-like): Volumes.
///     short_period (int): Short length (>= 1).
///     long_period (int): Long length (>= 2).
///     signal_period (int): Signal length (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (vo, signal), one value per input; NaN where the
///     volume is not finite.
///
/// Raises:
///     ValueError: If a period is out of range.
#[pyfunction]
#[pyo3(signature = (volume, short_period=5, long_period=10, signal_period=10))]
pub fn py_vo<'py>(
    py: Python<'py>,
    volume: ArrayIn<'py>,
    short_period: usize,
    long_period: usize,
    signal_period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (o, s) = gil_free(py, &[&*as_f64(&volume)], |s| VO::compute_slice(s[0], short_period, long_period, signal_period))?;
    Ok((o.into_pyarray(py), s.into_pyarray(py)))
}

/// Volume Rate of Change as a point difference or a percent change (VROC_MODE).
///
/// Args:
///     volume (array-like): Volumes.
///     period (int): Lookback (>= 1).
///     mode (str): "Point" (difference) or "Percent" (percent change).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first `period` values, where the
///     volume is not finite, and in percent mode against an earlier volume of 0.
///
/// Raises:
///     ValueError: If period is 0 or mode is unknown.
#[pyfunction]
#[pyo3(signature = (volume, period=12, mode="Point"))]
pub fn py_vroc_mode<'py>(py: Python<'py>, volume: ArrayIn<'py>, period: usize, mode: &str) -> PyResult<Arr<'py>> {
    let m = match mode {
        "Point" => VolumeChangeMode::Point,
        "Percent" => VolumeChangeMode::Percent,
        _ => return Err(bad("mode", mode, "Point, Percent")),
    };
    let out = gil_free(py, &[&*as_f64(&volume)], |s| VROC_MODE::compute_slice(s[0], period, m))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_aobv, m)?)?;
    m.add_function(wrap_pyfunction!(py_evwma, m)?)?;
    m.add_function(wrap_pyfunction!(py_iii, m)?)?;
    m.add_function(wrap_pyfunction!(py_pvd, m)?)?;
    m.add_function(wrap_pyfunction!(py_pvo, m)?)?;
    m.add_function(wrap_pyfunction!(py_pvr, m)?)?;
    m.add_function(wrap_pyfunction!(py_tvi, m)?)?;
    m.add_function(wrap_pyfunction!(py_twap, m)?)?;
    m.add_function(wrap_pyfunction!(py_va, m)?)?;
    m.add_function(wrap_pyfunction!(py_wad, m)?)?;
    m.add_function(wrap_pyfunction!(py_vwad, m)?)?;
    m.add_function(wrap_pyfunction!(py_vf, m)?)?;
    m.add_function(wrap_pyfunction!(py_kvo_comp, m)?)?;
    m.add_function(wrap_pyfunction!(py_vo, m)?)?;
    m.add_function(wrap_pyfunction!(py_vroc_mode, m)?)?;
    Ok(())
}
