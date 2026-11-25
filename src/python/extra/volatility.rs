#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::types::Bar;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};
use crate::volatility::extra::*;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(AverageDailyRange::DEFAULT_LENGTH == 14);
    assert!(AverageTrueRangeNormalized::DEFAULT_LENGTH == 14);
    assert!(BollingerBandWidth::DEFAULT_PERIOD == 20);
    assert!(BollingerBandWidth::DEFAULT_MULTIPLIER == 2.0);
    assert!(BollingerBandWidthNormalized::DEFAULT_PERIOD == 20);
    assert!(BollingerBandWidthNormalized::DEFAULT_MULTIPLIER == 2.0);
    assert!(BollingerBandWidthNormalized::DEFAULT_LOOKBACK == 252);
    assert!(BollingerBandWidthPercentile::DEFAULT_PERIOD == 20);
    assert!(BollingerBandWidthPercentile::DEFAULT_MULTIPLIER == 2.0);
    assert!(BollingerBandWidthPercentile::DEFAULT_LOOKBACK == 252);
    assert!(CloseToCloseVolatility::DEFAULT_LENGTH == 20);
    assert!(ConditionalVolatility::DEFAULT_LENGTH == 20);
    assert!(ConditionalVolatility::DEFAULT_ALPHA == 0.2);
    assert!(ConditionalVolatility::DEFAULT_BETA == 0.7);
    assert!(ElderThermometer::DEFAULT_PERIOD == 22);
    assert!(EwmaVolatility::DEFAULT_LENGTH == 20);
    assert!(EwmaVolatility::DEFAULT_ANNUALIZE);
    assert!(EwmaVolatility::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(GarmanKlassVolatility::DEFAULT_LENGTH == 20);
    assert!(GarmanKlassVolatility::DEFAULT_ANNUALIZE);
    assert!(GarmanKlassVolatility::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(HighLowVolatility::DEFAULT_LENGTH == 20);
    assert!(HighLowVolatility::DEFAULT_ANNUALIZE);
    assert!(HighLowVolatility::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(JurikVolatility::DEFAULT_PERIOD == 10);
    assert!(NormalizedJurikVolatility::DEFAULT_PERIOD == 10);
    assert!(RogersSatchellVolatility::DEFAULT_LENGTH == 20);
    assert!(RogersSatchellVolatility::DEFAULT_ANNUALIZE);
    assert!(RogersSatchellVolatility::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(RealizedVolatility::DEFAULT_LENGTH == 20);
    assert!(RealizedVolatility::DEFAULT_ANNUALIZE);
    assert!(RealizedVolatility::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(VolatilityOfVolatility::DEFAULT_VOLATILITY_PERIOD == 20);
    assert!(VolatilityOfVolatility::DEFAULT_VOV_PERIOD == 10);
    assert!(VolatilityRatio::DEFAULT_PERIOD == 14);
    assert!(YangZhangVolatility::DEFAULT_LENGTH == 20);
    assert!(PopulationHistoricalVolatility::DEFAULT_LENGTH == 20);
    assert!(PopulationHistoricalVolatility::DEFAULT_ANNUALIZE);
    assert!(PopulationHistoricalVolatility::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(RollingHighUlcerIndex::DEFAULT_PERIOD == 14);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

fn bad(what: &str, got: &str, allowed: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {what} {got:?}; use one of {allowed}"))
}

/// Bars from high and low plus optional open and close arrays (all the same length). A
/// missing close is NaN and a missing open copies the close; the caller's indicator never
/// reads a field it was not given.
fn make_bars(open: Option<&ArrayIn<'_>>, high: &ArrayIn<'_>, low: &ArrayIn<'_>, close: Option<&ArrayIn<'_>>) -> PyResult<Vec<Bar>> {
    let (h, l) = (as_f64(high), as_f64(low));
    let o = open.map(as_f64);
    let c = close.map(as_f64);
    let mut lens = vec![h.len(), l.len()];
    lens.extend(o.as_ref().map(|x| x.len()));
    lens.extend(c.as_ref().map(|x| x.len()));
    check_same_len(&lens)?;
    Ok((0..h.len())
        .map(|i| {
            let ci = c.as_ref().map_or(f64::NAN, |c| c[i]);
            let oi = o.as_ref().map_or(ci, |o| o[i]);
            Bar::new(oi, h[i], l[i], ci, 0.0)
        })
        .collect())
}

fn arr<'py>(py: Python<'py>, v: Vec<f64>) -> Arr<'py> {
    v.into_pyarray(py)
}

/// Average Daily Range (ADR): the bar range high - low, smoothed.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     length (int): Smoothing length, 1..=500.
///     method (str): "SMA" (mean of the ranges so far), "EMA" (bias-corrected Wilder
///         average) or "WMA" (fixed divisor; early bars count as 0).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, length is out of range or method is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, length=14, method="SMA"))]
pub fn py_adr<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, length: usize, method: &str) -> PyResult<Arr<'py>> {
    let m = match method {
        "SMA" => AdrSmoothing::Sma,
        "EMA" => AdrSmoothing::Ema,
        "WMA" => AdrSmoothing::Wma,
        _ => return Err(bad("method", method, "SMA, EMA, WMA")),
    };
    let bars = make_bars(None, &high, &low, None)?;
    let out = gil_free_owned(py, bars.len(), || ADR::compute_bars(&bars, length, m))?;
    Ok(arr(py, out))
}

/// Average True Range Normalized (ATRN): where the bias-corrected Wilder ATR sits between
/// its lowest and highest value of the last 10 * length bars, from 0 to 1.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     length (int): ATR length, 1..=10000.
///
/// Returns:
///     numpy.ndarray: One value per bar (0.5 where the window is flat); NaN where high, low
///     or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, length=14))]
pub fn py_atrn<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let bars = make_bars(None, &high, &low, Some(&close))?;
    let out = gil_free_owned(py, bars.len(), || ATRN::compute_bars(&bars, length))?;
    Ok(arr(py, out))
}

/// Bollinger Band Width, absolute (BBW): 2 * multiplier * population stdev of the last
/// period values (in price units, not divided by the middle band).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window length (>= 2).
///     multiplier (float): Standard-deviation multiplier (>= 0.001).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN on the first value and where the input is not
///     finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=20, multiplier=2.0))]
pub fn py_bbw<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, multiplier: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BBW::compute_slice(s[0], period, multiplier))?;
    Ok(arr(py, out))
}

/// Bollinger Band Width Normalized (BBWN): the absolute band width rescaled between its
/// lowest and highest value of the last lookback widths, from 0 to 1.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Band window length (>= 1).
///     multiplier (float): Standard-deviation multiplier (>= 0.001).
///     lookback (int): Normalisation window (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (0.5 where the window is flat); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=20, multiplier=2.0, lookback=252))]
pub fn py_bbwn<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, multiplier: f64, lookback: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BBWN::compute_slice(s[0], period, multiplier, lookback))?;
    Ok(arr(py, out))
}

/// Bollinger Band Width Percentile (BBWP): the share of the last lookback absolute band
/// widths that are below the current width, from 0 to 1.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Band window length (>= 1).
///     multiplier (float): Standard-deviation multiplier (>= 0.001).
///     lookback (int): Percentile window (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (0.5 on the first); NaN where the input is not
///     finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=20, multiplier=2.0, lookback=252))]
pub fn py_bbwp<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, multiplier: f64, lookback: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BBWP::compute_slice(s[0], period, multiplier, lookback))?;
    Ok(arr(py, out))
}

/// Close-to-Close Volatility (CCV): annualised root mean square of the log returns in the
/// last length slots, measured about zero.
///
/// Args:
///     close (array-like): Closes.
///     length (int): Window length, 1..=500.
///     method (str): "SMA" (raw value), "EMA" (bias-corrected Wilder average) or "WMA"
///         (equals "SMA" up to rounding, as in the source).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN on the first value and where the input is
///     not finite.
///
/// Raises:
///     ValueError: If length is out of range or method is unknown.
#[pyfunction]
#[pyo3(signature = (close, length=20, method="SMA"))]
pub fn py_ccv<'py>(py: Python<'py>, close: ArrayIn<'py>, length: usize, method: &str) -> PyResult<Arr<'py>> {
    let m = match method {
        "SMA" => CcvSmoothing::Sma,
        "EMA" => CcvSmoothing::Ema,
        "WMA" => CcvSmoothing::Wma,
        _ => return Err(bad("method", method, "SMA, EMA, WMA")),
    };
    let out = gil_free(py, &[&*as_f64(&close)], |s| CCV::compute_slice(s[0], length, m))?;
    Ok(arr(py, out))
}

/// Conditional Volatility (CV): GARCH(1,1) variance of the clamped log returns, as
/// 100 * sqrt(252 * variance).
///
/// Args:
///     close (array-like): Closes.
///     length (int): Bars used to estimate the long-run variance, 10..=500.
///     alpha (float): Weight of the last squared return, 0.01..=0.99.
///     beta (float): Weight of the last variance, 0.01..=0.99; alpha + beta must be < 1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range or alpha + beta >= 1.
#[pyfunction]
#[pyo3(signature = (close, length=20, alpha=0.2, beta=0.7))]
pub fn py_cv<'py>(py: Python<'py>, close: ArrayIn<'py>, length: usize, alpha: f64, beta: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&close)], |s| CV::compute_slice(s[0], length, alpha, beta))?;
    Ok(arr(py, out))
}

/// Elder's Thermometer (ETHERM): how far each bar reaches beyond the previous one (0 for an
/// inside bar), with a bias-corrected EMA signal line.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Signal EMA period (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (thermometer, signal), one value per bar; NaN
///     where high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, period=22))]
pub fn py_etherm<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = make_bars(None, &high, &low, None)?;
    let (t, s) = gil_free_owned(py, bars.len(), || ETHERM::compute_bars(&bars, period))?;
    Ok((arr(py, t), arr(py, s)))
}

/// EWMA volatility: square root of a bias-corrected Wilder average of the squared log
/// returns, optionally annualised.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Smoothing length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, length=20, annualize=true, annual_periods=252))]
pub fn py_ewma<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, annualize: bool, annual_periods: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EWMA::compute_slice(s[0], length, annualize, annual_periods))?;
    Ok(arr(py, out))
}

/// Garman-Klass Volatility (GKV): square root of a bias-corrected Wilder average of the
/// Garman-Klass estimator, optionally annualised.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     length (int): Smoothing length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where a price is not finite or the average is
///     negative.
///
/// Raises:
///     ValueError: If the arrays differ in length or a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, length=20, annualize=true, annual_periods=252))]
pub fn py_gkv<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    length: usize,
    annualize: bool,
    annual_periods: usize,
) -> PyResult<Arr<'py>> {
    let bars = make_bars(Some(&open), &high, &low, Some(&close))?;
    let out = gil_free_owned(py, bars.len(), || GKV::compute_bars(&bars, length, annualize, annual_periods))?;
    Ok(arr(py, out))
}

/// High-Low Volatility (HLV): square root of a bias-corrected Wilder average of the
/// Parkinson estimator (ln high - ln low)^2 / (4 ln 2), optionally annualised.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     length (int): Smoothing length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, length=20, annualize=true, annual_periods=252))]
pub fn py_hlv<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    length: usize,
    annualize: bool,
    annual_periods: usize,
) -> PyResult<Arr<'py>> {
    let bars = make_bars(None, &high, &low, None)?;
    let out = gil_free_owned(py, bars.len(), || HLV::compute_bars(&bars, length, annualize, annual_periods))?;
    Ok(arr(py, out))
}

/// Jurik Volatility (JVOLTY): the relative volatility of the Jurik adaptive envelope,
/// clamped to 1..=len1^(1/pow1).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_jvolty<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| JVOLTY::compute_slice(s[0], period))?;
    Ok(arr(py, out))
}

/// Normalized Jurik Volatility (JVOLTYN): the Jurik relative volatility mapped to 0..1 by
/// the logistic 1 / (1 + exp(-1.5 * (rvolty - 1))).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_jvoltyn<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| JVOLTYN::compute_slice(s[0], period))?;
    Ok(arr(py, out))
}

/// Rogers-Satchell Volatility (RSV): square root of the simple moving average of the
/// Rogers-Satchell variance, optionally annualised.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     length (int): Averaging length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN for the first length - 1 bars and where a price
///     is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, length=20, annualize=true, annual_periods=252))]
pub fn py_rsv<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    length: usize,
    annualize: bool,
    annual_periods: usize,
) -> PyResult<Arr<'py>> {
    let bars = make_bars(Some(&open), &high, &low, Some(&close))?;
    let out = gil_free_owned(py, bars.len(), || RSV::compute_bars(&bars, length, annualize, annual_periods))?;
    Ok(arr(py, out))
}

/// Realized Volatility (RV): simple moving average of the absolute close-to-close log
/// returns, optionally annualised.
///
/// Args:
///     close (array-like): Closes.
///     length (int): Averaging length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN until length returns exist and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (close, length=20, annualize=true, annual_periods=252))]
pub fn py_rv<'py>(py: Python<'py>, close: ArrayIn<'py>, length: usize, annualize: bool, annual_periods: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&close)], |s| RV::compute_slice(s[0], length, annualize, annual_periods))?;
    Ok(arr(py, out))
}

/// Volatility of Volatility (VOV): rolling population stdev of the rolling population
/// stdev of the input.
///
/// Args:
///     data (array-like): Prices.
///     volatility_period (int): Window of the first deviation (>= 1).
///     vov_period (int): Window of the second deviation (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a period is out of range.
#[pyfunction]
#[pyo3(signature = (data, volatility_period=20, vov_period=10))]
pub fn py_vov<'py>(py: Python<'py>, data: ArrayIn<'py>, volatility_period: usize, vov_period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| VOV::compute_slice(s[0], volatility_period, vov_period))?;
    Ok(arr(py, out))
}

/// Volatility Ratio (VR): the true range divided by a bias-corrected Wilder ATR.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): ATR period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high, low or close is not finite or the
///     ATR is 0.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_vr<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let bars = make_bars(None, &high, &low, Some(&close))?;
    let out = gil_free_owned(py, bars.len(), || VR::compute_bars(&bars, period))?;
    Ok(arr(py, out))
}

/// Yang-Zhang Volatility (YZV): square root of a bias-corrected Wilder average of the daily
/// Yang-Zhang variance (overnight, open-to-close and Rogers-Satchell terms).
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     length (int): Smoothing length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where a price is not finite or not positive.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is out of range.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, length=20))]
pub fn py_yzv<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    length: usize,
) -> PyResult<Arr<'py>> {
    let bars = make_bars(Some(&open), &high, &low, Some(&close))?;
    let out = gil_free_owned(py, bars.len(), || YZV::compute_bars(&bars, length))?;
    Ok(arr(py, out))
}

/// Historical volatility with the population standard deviation (divisor n) of the last
/// length log returns, optionally annualised. The `HV` class uses the sample deviation.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Number of returns (>= 2).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN on the first value, where there is no valid
///     return, and where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, length=20, annualize=true, annual_periods=252))]
pub fn py_hvpop<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, annualize: bool, annual_periods: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HVPOP::compute_slice(s[0], length, annualize, annual_periods))?;
    Ok(arr(py, out))
}

/// Ulcer Index with a rolling high: root mean square over period values of each value's
/// percentage drawdown from the highest of the period values ending at it. The `UI` class
/// measures the whole window from one high instead.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first period - 1 values and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_uirh<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| UIRH::compute_slice(s[0], period))?;
    Ok(arr(py, out))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_adr, m)?)?;
    m.add_function(wrap_pyfunction!(py_atrn, m)?)?;
    m.add_function(wrap_pyfunction!(py_bbw, m)?)?;
    m.add_function(wrap_pyfunction!(py_bbwn, m)?)?;
    m.add_function(wrap_pyfunction!(py_bbwp, m)?)?;
    m.add_function(wrap_pyfunction!(py_ccv, m)?)?;
    m.add_function(wrap_pyfunction!(py_cv, m)?)?;
    m.add_function(wrap_pyfunction!(py_etherm, m)?)?;
    m.add_function(wrap_pyfunction!(py_ewma, m)?)?;
    m.add_function(wrap_pyfunction!(py_gkv, m)?)?;
    m.add_function(wrap_pyfunction!(py_hlv, m)?)?;
    m.add_function(wrap_pyfunction!(py_jvolty, m)?)?;
    m.add_function(wrap_pyfunction!(py_jvoltyn, m)?)?;
    m.add_function(wrap_pyfunction!(py_rsv, m)?)?;
    m.add_function(wrap_pyfunction!(py_rv, m)?)?;
    m.add_function(wrap_pyfunction!(py_vov, m)?)?;
    m.add_function(wrap_pyfunction!(py_vr, m)?)?;
    m.add_function(wrap_pyfunction!(py_yzv, m)?)?;
    m.add_function(wrap_pyfunction!(py_hvpop, m)?)?;
    m.add_function(wrap_pyfunction!(py_uirh, m)?)?;
    Ok(())
}
