#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::channels::extra::*;
use crate::core::types::{Bar, PriceType};
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(AberrationBands::DEFAULT_PERIOD == 20);
    assert!(AberrationBands::DEFAULT_MULTIPLIER == 2.0);
    assert!(AndrewsPitchforkChannel::DEFAULT_P1_BACK == 45);
    assert!(AndrewsPitchforkChannel::DEFAULT_P2_BACK == 30);
    assert!(AndrewsPitchforkChannel::DEFAULT_P3_BACK == 15);
    assert!(AdaptivePriceZone::DEFAULT_PERIOD == 20);
    assert!(AdaptivePriceZone::DEFAULT_BAND_MULT == 2.0);
    assert!(DecayMinMaxChannel::DEFAULT_PERIOD == 100);
    assert!(FractalChaosBands::DEFAULT_PERIOD == 20);
    assert!(JurikVolatilityBands::DEFAULT_PERIOD == 10);
    assert!(LinearRegressionChannel::DEFAULT_PERIOD == 20);
    assert!(LinearRegressionChannel::DEFAULT_MULTIPLIER == 2.0);
    assert!(SuperTrendBands::DEFAULT_PERIOD == 10);
    assert!(SuperTrendBands::DEFAULT_MULTIPLIER == 3.0);
    assert!(UltimateBands::DEFAULT_LENGTH == 20);
    assert!(UltimateBands::DEFAULT_MULTIPLIER == 1.0);
    assert!(UltimateChannel::DEFAULT_STR_LENGTH == 20);
    assert!(UltimateChannel::DEFAULT_LENGTH == 20);
    assert!(UltimateChannel::DEFAULT_MULTIPLIER == 1.0);
    assert!(SessionVwapBands::DEFAULT_MULTIPLIER == 1.0);
    assert!(SessionVwapDeviationBands::DEFAULT_NUM_DEVS == 2.0);
    assert!(RangeAccelerationBands::DEFAULT_PERIOD == 20);
    assert!(RangeAccelerationBands::DEFAULT_FACTOR == 2.0);
    assert!(MaTypeEnvelope::DEFAULT_PERIOD == 20);
    assert!(MaTypeEnvelope::DEFAULT_PERCENTAGE == 1.0);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type IntArrayIn<'py> = numpy::PyArrayLike1<'py, i64, numpy::AllowTypeChange>;

fn bad(what: &str, got: &str, allowed: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what} {got:?}; use one of {allowed}"))
}

/// Price source names accepted by the bar functions (they take no open prices).
fn parse_source(s: &str) -> PyResult<PriceType> {
    Ok(match s {
        "close" => PriceType::Close,
        "high" => PriceType::High,
        "low" => PriceType::Low,
        "hl2" => PriceType::Median,
        "hlc3" => PriceType::Typical,
        "hlcc4" => PriceType::Weighted,
        _ => return Err(bad("source", s, "close, high, low, hl2, hlc3, hlcc4")),
    })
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

/// Bars from high, low and close arrays (open set to the close, no volume).
fn hlc_bars(high: &ArrayIn<'_>, low: &ArrayIn<'_>, close: &ArrayIn<'_>) -> PyResult<Vec<Bar>> {
    let (h, l, c) = (as_f64(high), as_f64(low), as_f64(close));
    check_same_len(&[h.len(), l.len(), c.len()])?;
    Ok((0..c.len()).map(|i| Bar::new(c[i], h[i], l[i], c[i], 0.0)).collect())
}

fn arrays<'py, const K: usize>(py: Python<'py>, cols: [Vec<f64>; K]) -> [Arr<'py>; K] {
    cols.map(|c| c.into_pyarray(py))
}

/// Aberration bands (ABERR): a moving average with bands at a multiple of the average
/// absolute deviation from it.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback of the average and of the deviation average (>= 1).
///     ma_type (str): "SMA", "EMA", "WMA", "RMA" or "HMA".
///     multiplier (float): Band distance in average deviations (>= 0.1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (upper, lower, middle), one value
///     per input; NaN during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range or ma_type is unknown.
#[pyfunction]
#[pyo3(signature = (data, period=20, ma_type="SMA", multiplier=2.0))]
pub fn py_aberr<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    ma_type: &str,
    multiplier: f64,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let t = match ma_type {
        "SMA" => AberrationMaType::Sma,
        "EMA" => AberrationMaType::Ema,
        "WMA" => AberrationMaType::Wma,
        "RMA" => AberrationMaType::Rma,
        "HMA" => AberrationMaType::Hma,
        _ => return Err(bad("ma_type", ma_type, "SMA, EMA, WMA, RMA, HMA")),
    };
    let (u, l, m) = gil_free(py, &[&*as_f64(&data)], |s| ABERR::compute_slice(s[0], period, t, multiplier))?;
    let [u, l, m] = arrays(py, [u, l, m]);
    Ok((u, l, m))
}

/// Rolling Andrews' pitchfork (APCHANNEL): median, upper and lower lines through a close,
/// a high and a low taken a fixed number of bars back.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     p1_back (int): Bars back to pivot 1, a close (>= 1).
///     p2_back (int): Bars back to pivot 2, a high (>= 1).
///     p3_back (int): Bars back to pivot 3, a low (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (median, upper, lower), one value
///     per bar; NaN where high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a lookback is 0.
#[pyfunction]
#[pyo3(signature = (high, low, close, p1_back=45, p2_back=30, p3_back=15))]
pub fn py_apchannel<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    p1_back: usize,
    p2_back: usize,
    p3_back: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = hlc_bars(&high, &low, &close)?;
    let (m, u, l) = gil_free_owned(py, bars.len(), || APCHANNEL::compute_bars(&bars, p1_back, p2_back, p3_back))?;
    let [m, u, l] = arrays(py, [m, u, l]);
    Ok((m, u, l))
}

/// Adaptive Price Zone (APZ): double-smoothed price with bands at a multiple of the
/// double-smoothed bar range.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Smoothing period, 1..=5000; the smoothing uses sqrt(period).
///     band_mult (float): Band distance in smoothed ranges (>= 0.001).
///     source (str): Smoothed price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (middle, upper, lower), one value
///     per bar; NaN where an input used is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a parameter is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=20, band_mult=2.0, source="close"))]
pub fn py_apz<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    band_mult: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let src = parse_source(source)?;
    let bars = hlc_bars(&high, &low, &close)?;
    let (m, u, l) = gil_free_owned(py, bars.len(), || APZ::compute_bars(&bars, period, band_mult, src))?;
    let [m, u, l] = arrays(py, [m, u, l]);
    Ok((m, u, l))
}

/// Decay min-max channel (DECAYCHANNEL): high and low lines that jump to new extremes and
/// otherwise decay towards their midpoint with a half-life of `period` bars.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Half-life and window in bars (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (upper, lower), one value per bar; NaN where high
///     or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, period=100))]
pub fn py_decaychannel<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = hlc_bars(&high, &low, &low)?;
    let (u, l) = gil_free_owned(py, bars.len(), || DECAYCHANNEL::compute_bars(&bars, period))?;
    let [u, l] = arrays(py, [u, l]);
    Ok((u, l))
}

/// Fractal Chaos Bands (FCB): highest fractal high and lowest fractal low over a window.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Window in bars (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (upper, lower), one value per bar; NaN where high
///     or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, period=20))]
pub fn py_fcb<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = hlc_bars(&high, &low, &low)?;
    let (u, l) = gil_free_owned(py, bars.len(), || FCB::compute_bars(&bars, period))?;
    let [u, l] = arrays(py, [u, l]);
    Ok((u, l))
}

/// Jurik volatility bands (JBANDS): the adaptive envelope of the Jurik moving average.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Period (>= 1).
///     source (str): Price that seeds both bands: "close", "high", "low", "hl2", "hlc3" or
///         "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (upper, lower), one value per bar; NaN where an
///     input used is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, period is 0 or source is unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=10, source="close"))]
pub fn py_jbands<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let src = parse_source(source)?;
    let bars = hlc_bars(&high, &low, &close)?;
    let (u, l) = gil_free_owned(py, bars.len(), || JBANDS::compute_bars(&bars, period, src))?;
    let [u, l] = arrays(py, [u, l]);
    Ok((u, l))
}

/// Linear regression channel (REGCHANNEL): least-squares line over a window with bands at a
/// multiple of the RMS residual.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (>= 2).
///     multiplier (float): Band distance in RMS residuals (>= 0.1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (upper, middle, lower), one value
///     per input; NaN during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=20, multiplier=2.0))]
pub fn py_regchannel<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    multiplier: f64,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (u, m, l) = gil_free(py, &[&*as_f64(&data)], |s| REGCHANNEL::compute_slice(s[0], period, multiplier))?;
    let [u, m, l] = arrays(py, [u, m, l]);
    Ok((u, m, l))
}

/// SuperTrend bands (STBANDS): both trailing SuperTrend bands, with a simple-mean ATR.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): ATR period (>= 1).
///     multiplier (float): ATR multiplier (>= 0.001).
///     source (str): Price used as the previous close: "close", "high", "low", "hl2",
///         "hlc3" or "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (upper, lower), one value per bar; NaN where an
///     input used is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a parameter is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=10, multiplier=3.0, source="close"))]
pub fn py_stbands<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    multiplier: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let src = parse_source(source)?;
    let bars = hlc_bars(&high, &low, &close)?;
    let (u, l) = gil_free_owned(py, bars.len(), || STBANDS::compute_bars(&bars, period, multiplier, src))?;
    let [u, l] = arrays(py, [u, l]);
    Ok((u, l))
}

/// Ehlers' Ultimate Bands (UBANDS): ultrasmooth filter with bands at a multiple of the RMS
/// residual.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Filter length and RMS window (>= 1).
///     multiplier (float): Band distance in RMS residuals (>= 0.01).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (middle, upper, lower), one value
///     per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, length=20, multiplier=1.0))]
pub fn py_ubands<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    length: usize,
    multiplier: f64,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (m, u, l) = gil_free(py, &[&*as_f64(&data)], |s| UBANDS::compute_slice(s[0], length, multiplier))?;
    let [m, u, l] = arrays(py, [m, u, l]);
    Ok((m, u, l))
}

/// Ehlers' Ultimate Channel (UCHANNEL): ultrasmooth filter of the price with a half-width of
/// smoothed true ranges.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     str_length (int): Smoothing length of the true range (>= 1).
///     length (int): Smoothing length of the centre line (>= 1).
///     multiplier (float): Smoothed true ranges in the half-width (>= 0.01).
///     source (str): Centre-line price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (middle, upper, lower), one value
///     per bar; NaN where an input used is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a parameter is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, str_length=20, length=20, multiplier=1.0, source="close"))]
pub fn py_uchannel<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    str_length: usize,
    length: usize,
    multiplier: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let src = parse_source(source)?;
    let bars = hlc_bars(&high, &low, &close)?;
    let (m, u, l) = gil_free_owned(py, bars.len(), || UCHANNEL::compute_bars(&bars, str_length, length, multiplier, src))?;
    let [m, u, l] = arrays(py, [m, u, l]);
    Ok((m, u, l))
}

/// Bars with volume and UTC-second timestamps for the session VWAPs.
fn vwap_bars(
    high: &ArrayIn<'_>,
    low: &ArrayIn<'_>,
    close: &ArrayIn<'_>,
    volume: &ArrayIn<'_>,
    time: &IntArrayIn<'_>,
) -> PyResult<Vec<Bar>> {
    let (h, l, c, v) = (as_f64(high), as_f64(low), as_f64(close), as_f64(volume));
    let t = time.as_array();
    check_same_len(&[h.len(), l.len(), c.len(), v.len(), t.len()])?;
    (0..c.len())
        .map(|i| {
            let ts = u64::try_from(t[i]).map_err(|_| PyValueError::new_err("time must be >= 0 (UTC seconds)"))?;
            Ok(Bar::with_ts(c[i], h[i], l[i], c[i], v[i], ts))
        })
        .collect()
}

/// Session VWAP with bands at one and two multiples of the volume-weighted standard
/// deviation (VWAPBANDS).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///     time (array-like of int): Bar times in UTC seconds.
///     session (str): Session reset: "Nm" or "NH" (N minutes or hours, for example "45m" or "4H") (counted from the first bar of each UTC
///         day), "1D", "1W", "1M", "3M", "6M", "12M" or "Never".
///         Any minute length from 1 to 1440 works; the original offered only 1m, 2m, 3m, 5m,
///         10m, 15m, 30m, 45m, 1H, 2H, 3H and 4H.
///     multiplier (float): Standard deviation multiplier (>= 0.1).
///     source (str): Averaged price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     tuple of 5 numpy.ndarray: (vwap, upper1, lower1, upper2, lower2), one value per bar;
///     NaN where the price or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, a parameter is out of
///     range, or session or source is unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, time, session="1D", multiplier=1.0, source="hlc3"))]
pub fn py_vwapbands<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    session: &str,
    multiplier: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (s, src) = (parse_session(session)?, parse_source(source)?);
    let bars = vwap_bars(&high, &low, &close, &volume, &time)?;
    let (v, u1, l1, u2, l2) = gil_free_owned(py, bars.len(), || VWAPBANDS::compute_bars(&bars, s, multiplier, src))?;
    let [v, u1, l1, u2, l2] = arrays(py, [v, u1, l1, u2, l2]);
    Ok((v, u1, l1, u2, l2))
}

/// Session VWAP with standard deviation bands (VWAPSD).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     volume (array-like): Bar volumes.
///     time (array-like of int): Bar times in UTC seconds.
///     session (str): Session reset: "Nm" or "NH" (N minutes or hours, for example "45m" or "4H") (counted from UTC midnight), "1D",
///         "1W", "1M", "3M", "6M", "12M" or "Never".
///         Any minute length from 1 to 1440 works; the original offered only 1m, 2m, 3m, 5m,
///         10m, 15m, 30m, 45m, 1H, 2H, 3H and 4H.
///     num_devs (float): Band distance in standard deviations, 0.1..=5.
///     source (str): Averaged price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (vwap, upper, lower), one value per
///     bar; NaN where the price or volume is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, a parameter is out of
///     range, or session or source is unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, time, session="1D", num_devs=2.0, source="hlc3"))]
pub fn py_vwapsd<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    session: &str,
    num_devs: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (s, src) = (parse_session(session)?, parse_source(source)?);
    let bars = vwap_bars(&high, &low, &close, &volume, &time)?;
    let (v, u, l) = gil_free_owned(py, bars.len(), || VWAPSD::compute_bars(&bars, s, num_devs, src))?;
    let [v, u, l] = arrays(py, [v, u, l]);
    Ok((v, u, l))
}

/// Acceleration bands from the average bar range: mean close, with bands `factor` times
/// `mean(high) - mean(low)` outside the mean high and low.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Window in bars (>= 1).
///     factor (float): Width factor (>= 0.001).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (middle, upper, lower), one value
///     per bar; NaN where high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=20, factor=2.0))]
pub fn py_accbands_range<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    factor: f64,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = hlc_bars(&high, &low, &close)?;
    let (m, u, l) = gil_free_owned(py, bars.len(), || ACCBANDS_RANGE::compute_bars(&bars, period, factor))?;
    let [m, u, l] = arrays(py, [m, u, l]);
    Ok((m, u, l))
}

/// Moving average envelope with a selectable average (MAENV): bands a percentage above and
/// below the average.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Average length (>= 1).
///     percentage (float): Band distance in percent of the average (>= 0.001; 1.0 = 1 %).
///     ma_type (str): "EMA", "SMA" or "WMA".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (middle, upper, lower), one value
///     per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range or ma_type is unknown.
#[pyfunction]
#[pyo3(signature = (data, period=20, percentage=1.0, ma_type="EMA"))]
pub fn py_maenv<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    percentage: f64,
    ma_type: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let t = match ma_type {
        "SMA" => EnvelopeMaType::Sma,
        "EMA" => EnvelopeMaType::Ema,
        "WMA" => EnvelopeMaType::Wma,
        _ => return Err(bad("ma_type", ma_type, "SMA, EMA, WMA")),
    };
    let (m, u, l) = gil_free(py, &[&*as_f64(&data)], |s| MAENV::compute_slice(s[0], period, percentage, t))?;
    let [m, u, l] = arrays(py, [m, u, l]);
    Ok((m, u, l))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_aberr, m)?)?;
    m.add_function(wrap_pyfunction!(py_apchannel, m)?)?;
    m.add_function(wrap_pyfunction!(py_apz, m)?)?;
    m.add_function(wrap_pyfunction!(py_decaychannel, m)?)?;
    m.add_function(wrap_pyfunction!(py_fcb, m)?)?;
    m.add_function(wrap_pyfunction!(py_jbands, m)?)?;
    m.add_function(wrap_pyfunction!(py_regchannel, m)?)?;
    m.add_function(wrap_pyfunction!(py_stbands, m)?)?;
    m.add_function(wrap_pyfunction!(py_ubands, m)?)?;
    m.add_function(wrap_pyfunction!(py_uchannel, m)?)?;
    m.add_function(wrap_pyfunction!(py_vwapbands, m)?)?;
    m.add_function(wrap_pyfunction!(py_vwapsd, m)?)?;
    m.add_function(wrap_pyfunction!(py_accbands_range, m)?)?;
    m.add_function(wrap_pyfunction!(py_maenv, m)?)?;
    Ok(())
}
