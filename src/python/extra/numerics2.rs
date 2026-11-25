#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::types::Bar;
use crate::helpers::extra::*;
use crate::numerics::extra::*;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};
use crate::reversals::extra::*;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(NormalDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(NormalDistributionCdf::DEFAULT_MU == 0.0);
    assert!(NormalDistributionCdf::DEFAULT_SIGMA == 1.0);
    assert!(PoissonDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(PoissonDistributionCdf::DEFAULT_THRESHOLD == 5);
    assert!(PoissonDistributionCdf::DEFAULT_LAMBDA_SCALE == 10.0);
    assert!(StudentTDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(StudentTDistributionCdf::DEFAULT_DF == 5.0);
    assert!(WeibullDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(WeibullDistributionCdf::DEFAULT_SHAPE == 2.0);
    assert!(WeibullDistributionCdf::DEFAULT_SCALE == 0.5);
    assert!(LogisticSigmoid::DEFAULT_STEEPNESS == 0.5);
    assert!(HyperbolicTangent::DEFAULT_STEEPNESS == 0.5);
    assert!(SwingHighLow::DEFAULT_LOOKBACK == 5);
    assert!(!ThreeBarPivotAlert::DEFAULT_USE_CLOSES);
    assert!(ParabolicStopAndReverse::DEFAULT_AF_START == 0.02);
    assert!(ParabolicStopAndReverse::DEFAULT_AF_INCREMENT == 0.02);
    assert!(ParabolicStopAndReverse::DEFAULT_AF_MAX == 0.2);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;
type IntArrayIn<'py> = numpy::PyArrayLike1<'py, i64, numpy::AllowTypeChange>;

fn arrays<'py, const K: usize>(py: Python<'py>, cols: [Vec<f64>; K]) -> [Arr<'py>; K] {
    cols.map(|c| c.into_pyarray(py))
}

/// Bars from open, high, low and close arrays (all the same length).
fn ohlc_bars(open: &ArrayIn<'_>, high: &ArrayIn<'_>, low: &ArrayIn<'_>, close: &ArrayIn<'_>) -> PyResult<Vec<Bar>> {
    let (o, h, l, c) = (as_f64(open), as_f64(high), as_f64(low), as_f64(close));
    check_same_len(&[o.len(), h.len(), l.len(), c.len()])?;
    Ok((0..c.len()).map(|i| Bar::new(o[i], h[i], l[i], c[i], 0.0)).collect())
}

/// Bars with UTC-second timestamps for the period pivots. Without an open array, the open
/// is set to the close (only the DeMark style reads it).
fn timed_bars(
    open: Option<&ArrayIn<'_>>,
    high: &ArrayIn<'_>,
    low: &ArrayIn<'_>,
    close: &ArrayIn<'_>,
    time: &IntArrayIn<'_>,
) -> PyResult<Vec<Bar>> {
    let (h, l, c) = (as_f64(high), as_f64(low), as_f64(close));
    let o = match open {
        Some(a) => as_f64(a),
        None => c.clone(),
    };
    let t = time.as_array();
    check_same_len(&[o.len(), h.len(), l.len(), c.len(), t.len()])?;
    (0..c.len())
        .map(|i| {
            let ts = u64::try_from(t[i]).map_err(|_| PyValueError::new_err("time must be >= 0 (UTC seconds)"))?;
            Ok(Bar::with_ts(o[i], h[i], l[i], c[i], 0.0, ts))
        })
        .collect()
}

fn parse_timeframe(s: &str) -> PyResult<PivotTimeframe> {
    match s {
        "D" => Ok(PivotTimeframe::Daily),
        "W" => Ok(PivotTimeframe::Weekly),
        "M" => Ok(PivotTimeframe::Monthly),
        _ => Err(PyValueError::new_err(format!("unknown timeframe {s:?}; use one of \"D\", \"W\", \"M\""))),
    }
}

/// Runs the period pivots; the columns are `pp, r1..r5, s1..s5` (NaN where the style has no
/// such level).
fn pivots(bars: &[Bar], style: PivotStyle, timeframe: &str) -> PyResult<[Vec<f64>; 11]> {
    Ok(PeriodPivotPoints::compute_bars(bars, style, parse_timeframe(timeframe)?)?)
}

/// Normal distribution CDF (NORMDIST) of the source's z-score over the last `period` values
/// (population standard deviation), shifted by mu and scaled by sigma.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Window, 2..=5000.
///     mu (float): Mean shift (finite).
///     sigma (float): Scale, >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..1 (0.5 on the first value); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is outside 2..=5000, mu is not finite, or sigma is below 0.01 or
///     not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, mu=0.0, sigma=1.0))]
pub fn py_normdist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, mu: f64, sigma: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| NormalDistributionCdf::compute_slice(s[0], period, mu, sigma))?;
    Ok(out.into_pyarray(py))
}

/// Poisson distribution CDF (POISSONDIST): P(X <= threshold) for the rate
/// lambda = lambda_scale * (position of the source in its min-max range over `period` values).
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=5000.
///     threshold (int): Event count k, 0..=1000.
///     lambda_scale (float): Rate scale, >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..=1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is outside 2..=5000, threshold is above 1000, or lambda_scale is
///     below 0.01 or not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, threshold=5, lambda_scale=10.0))]
pub fn py_poissondist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, threshold: usize, lambda_scale: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| PoissonDistributionCdf::compute_slice(s[0], period, threshold, lambda_scale))?;
    Ok(out.into_pyarray(py))
}

/// Student's t distribution CDF (TDIST) of t = 6 * (x - 0.5), where x is the source's
/// position in its min-max range over `period` values.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 1..=5000.
///     df (float): Degrees of freedom, >= 0.1.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..=1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is outside 1..=5000, or df is below 0.1 or not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, df=5.0))]
pub fn py_tdist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, df: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| StudentTDistributionCdf::compute_slice(s[0], period, df))?;
    Ok(out.into_pyarray(py))
}

/// Weibull distribution CDF (WEIBULLDIST): 1 - exp(-(x / scale)^shape), where x is the
/// source's position in its min-max range over `period` values.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 1..=1000.
///     shape (float): Shape k, >= 0.01.
///     scale (float): Scale lambda, >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is outside 1..=1000, or shape or scale is below 0.01 or not
///     finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, shape=2.0, scale=0.5))]
pub fn py_weibulldist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, shape: f64, scale: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| WeibullDistributionCdf::compute_slice(s[0], period, shape, scale))?;
    Ok(out.into_pyarray(py))
}

/// Open-close midpoint (OC2): (open + close) / 2 of each bar.
///
/// Args:
///     open (array-like): Bar opens.
///     close (array-like): Bar closes.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where the open or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (open, close))]
pub fn py_oc2<'py>(py: Python<'py>, open: ArrayIn<'py>, close: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let bars = ohlc_bars(&open, &close, &close, &close)?;
    let out = gil_free_owned(py, bars.len(), || OpenCloseMidpoint::compute_bars(&bars))?;
    Ok(out.into_pyarray(py))
}

/// Open-high-low average (OHL3): (open + high + low) * 0.333333 of each bar.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where the open, high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (open, high, low))]
pub fn py_ohl3<'py>(py: Python<'py>, open: ArrayIn<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let bars = ohlc_bars(&open, &high, &low, &low)?;
    let out = gil_free_owned(py, bars.len(), || OpenHighLowAverage::compute_bars(&bars))?;
    Ok(out.into_pyarray(py))
}

/// Square root transformation (SQRT): sqrt(x) of each value.
///
/// Args:
///     data (array-like): Source values.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is negative or not finite.
///
/// Raises:
///     ValueError: Never for valid array input.
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_sqrt<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SquareRootTransform::compute_slice(s[0]))?;
    Ok(out.into_pyarray(py))
}

/// Rectified linear unit (RELU) of the deviation from the 20-bar simple moving average,
/// split into up = max(0, x - sma) and down = -max(0, sma - x).
///
/// Args:
///     data (array-like): Source values.
///
/// Returns:
///     tuple of 2 numpy.ndarray: (up, down), one value per input; NaN for the first 19 values
///     and where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid array input.
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_relu<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (u, d) = gil_free(py, &[&*as_f64(&data)], |s| RectifiedLinearUnit::compute_slice(s[0]))?;
    let [u, d] = arrays(py, [u, d]);
    Ok((u, d))
}

/// Logistic function (SIGMOID): 1 / (1 + exp(-steepness * (x - sma200))).
///
/// Args:
///     data (array-like): Source values.
///     steepness (float): Steepness k, >= 0.000001.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..1; NaN for the first 199 values and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If steepness is below 0.000001 or not finite.
#[pyfunction]
#[pyo3(signature = (data, steepness=0.5))]
pub fn py_sigmoid<'py>(py: Python<'py>, data: ArrayIn<'py>, steepness: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| LogisticSigmoid::compute_slice(s[0], steepness))?;
    Ok(out.into_pyarray(py))
}

/// Hyperbolic tangent (TANH): tanh(steepness * (x - sma200)).
///
/// Args:
///     data (array-like): Source values.
///     steepness (float): Steepness k, >= 0.1.
///
/// Returns:
///     numpy.ndarray: One value per input, in -1..1; NaN for the first 199 values and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If steepness is below 0.1 or not finite.
#[pyfunction]
#[pyo3(signature = (data, steepness=0.5))]
pub fn py_tanh<'py>(py: Python<'py>, data: ArrayIn<'py>, steepness: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HyperbolicTangent::compute_slice(s[0], steepness))?;
    Ok(out.into_pyarray(py))
}

/// Camarilla pivot points (PIVOTCAM) from the previous completed day, week or month (UTC).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     time (array-like of int): Bar times in UTC seconds.
///     timeframe (str): "D" (day), "W" (week from Monday) or "M" (month).
///
/// Returns:
///     tuple of 9 numpy.ndarray: (pp, r1, r2, r3, r4, s1, s2, s3, s4), one value per bar; NaN
///     until one period has completed and where a price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, or timeframe is unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, time, timeframe="D"))]
pub fn py_pivotcam<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    timeframe: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = timed_bars(None, &high, &low, &close, &time)?;
    let [pp, r1, r2, r3, r4, _, s1, s2, s3, s4, _] = gil_free_owned(py, bars.len(), || pivots(&bars, PivotStyle::Camarilla, timeframe))?;
    let [pp, r1, r2, r3, r4, s1, s2, s3, s4] = arrays(py, [pp, r1, r2, r3, r4, s1, s2, s3, s4]);
    Ok((pp, r1, r2, r3, r4, s1, s2, s3, s4))
}

/// DeMark pivot points (PIVOTDEM) from the previous completed day, week or month (UTC).
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     time (array-like of int): Bar times in UTC seconds.
///     timeframe (str): "D" (day), "W" (week from Monday) or "M" (month).
///
/// Returns:
///     tuple of 3 numpy.ndarray: (pp, r1, s1), one value per bar; NaN until one period has
///     completed and where a price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, or timeframe is unknown.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, time, timeframe="D"))]
pub fn py_pivotdem<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    timeframe: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = timed_bars(Some(&open), &high, &low, &close, &time)?;
    let [pp, r1, _, _, _, _, s1, _, _, _, _] = gil_free_owned(py, bars.len(), || pivots(&bars, PivotStyle::DeMark, timeframe))?;
    let [pp, r1, s1] = arrays(py, [pp, r1, s1]);
    Ok((pp, r1, s1))
}

/// Extended classic pivot points (PIVOTEXT), with five supports and resistances, from the
/// previous completed day, week or month (UTC).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     time (array-like of int): Bar times in UTC seconds.
///     timeframe (str): "D" (day), "W" (week from Monday) or "M" (month).
///
/// Returns:
///     tuple of 11 numpy.ndarray: (pp, r1, r2, r3, r4, r5, s1, s2, s3, s4, s5), one value per
///     bar; NaN until one period has completed and where a price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, or timeframe is unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, time, timeframe="D"))]
pub fn py_pivotext<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    timeframe: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = timed_bars(None, &high, &low, &close, &time)?;
    let [pp, r1, r2, r3, r4, r5, s1, s2, s3, s4, s5] =
        arrays(py, gil_free_owned(py, bars.len(), || pivots(&bars, PivotStyle::Extended, timeframe))?);
    Ok((pp, r1, r2, r3, r4, r5, s1, s2, s3, s4, s5))
}

/// Woodie pivot points (PIVOTWOOD) from the previous completed day, week or month (UTC).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     time (array-like of int): Bar times in UTC seconds.
///     timeframe (str): "D" (day), "W" (week from Monday) or "M" (month).
///
/// Returns:
///     tuple of 7 numpy.ndarray: (pp, r1, r2, r3, s1, s2, s3), one value per bar; NaN until
///     one period has completed and where a price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a time is negative, or timeframe is unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, time, timeframe="D"))]
pub fn py_pivotwood<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    time: IntArrayIn<'py>,
    timeframe: &str,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = timed_bars(None, &high, &low, &close, &time)?;
    let [pp, r1, r2, r3, _, _, s1, s2, s3, _, _] = gil_free_owned(py, bars.len(), || pivots(&bars, PivotStyle::Woodie, timeframe))?;
    let [pp, r1, r2, r3, s1, s2, s3] = arrays(py, [pp, r1, r2, r3, s1, s2, s3]);
    Ok((pp, r1, r2, r3, s1, s2, s3))
}

/// Swing high and low levels (SWINGS): the last confirmed swing high and swing low, held
/// flat; a swing needs `lookback` bars on each side and is confirmed `lookback` bars later.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     lookback (int): Bars on each side, 1..=100.
///     strict (bool): A swing needs every other bar in its window strictly lower (higher);
///         an equal neighbour makes no swing. Default False (ties allowed).
///
/// Returns:
///     tuple of 2 numpy.ndarray: (swing_high, swing_low), one value per bar; NaN before the
///     first confirmed swing and where the high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or lookback is outside 1..=100.
#[pyfunction]
#[pyo3(signature = (high, low, lookback=5, strict=false))]
pub fn py_swings<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, lookback: usize, strict: bool) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = ohlc_bars(&high, &high, &low, &low)?;
    let (h, l) = gil_free_owned(py, bars.len(), || SwingHighLow::compute_bars_with_strict(&bars, lookback, strict))?;
    let [h, l] = arrays(py, [h, l]);
    Ok((h, l))
}

/// Swing points: 1.0 at the index of each swing bar itself, 0.0 elsewhere (the batch view
/// of SWINGS; a swing is only known `lookback` bars after it).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     lookback (int): Bars on each side, 1..=100.
///     strict (bool): Equal neighbours make no swing. Default False.
///
/// Returns:
///     tuple of 2 numpy.ndarray: (high_flags, low_flags).
///
/// Raises:
///     ValueError: If the arrays differ in length or lookback is outside 1..=100.
#[pyfunction]
#[pyo3(signature = (high, low, lookback=5, strict=false))]
pub fn py_swing_points<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, lookback: usize, strict: bool) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = ohlc_bars(&high, &high, &low, &low)?;
    let (h, l) = gil_free_owned(py, bars.len(), || SwingHighLow::swing_points(&bars, lookback, strict))?;
    let [h, l] = arrays(py, [h, l]);
    Ok((h, l))
}

/// Three-bar pivot alert (TTMSCALPER): the previous bar's high (low) when it is above
/// (below) both neighbours, reported on the bar that confirms it (one bar after the pivot).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     use_closes (bool): Test closes instead of highs and lows.
///
/// Returns:
///     tuple of 2 numpy.ndarray: (pivot_high, pivot_low), one value per bar; NaN on bars that
///     confirm no pivot and where a price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (high, low, close, use_closes=false))]
pub fn py_ttmscalper<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    use_closes: bool,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = ohlc_bars(&close, &high, &low, &close)?;
    let (h, l) = gil_free_owned(py, bars.len(), || ThreeBarPivotAlert::compute_bars(&bars, use_closes))?;
    let [h, l] = arrays(py, [h, l]);
    Ok((h, l))
}

/// Heikin-Ashi candles (HA): close = ohlc4, open = average of the previous HA open and close
/// (oc2 on the first bar), high and low widened to cover the HA open and close.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///
/// Returns:
///     tuple of 4 numpy.ndarray: (open, high, low, close), one value per bar; NaN where a
///     price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (open, high, low, close))]
pub fn py_ha<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = ohlc_bars(&open, &high, &low, &close)?;
    let (o, h, l, c) = gil_free_owned(py, bars.len(), || HeikinAshi::compute_bars(&bars))?;
    let [o, h, l, c] = arrays(py, [o, h, l, c]);
    Ok((o, h, l, c))
}

/// Parabolic stop and reverse with separate start and step (PSAR): the stop split into the
/// bars where it is above the close and where it is below.
///
/// Args:
///     open (array-like): Bar opens (the first bar's direction).
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     af_start (float): Starting acceleration factor, 0.001..=1.
///     af_increment (float): Acceleration step, 0.001..=1.
///     af_max (float): Maximum acceleration factor, 0.001..=1 and >= af_start.
///
/// Returns:
///     tuple of 2 numpy.ndarray: (above, below), one value per bar; NaN on the other side's
///     bars and where a price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a factor is outside 0.001..=1, or af_max is
///     below af_start.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, af_start=0.02, af_increment=0.02, af_max=0.2))]
pub fn py_psar_sr<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    af_start: f64,
    af_increment: f64,
    af_max: f64,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = ohlc_bars(&open, &high, &low, &close)?;
    let (a, b) = gil_free_owned(py, bars.len(), || ParabolicStopAndReverse::compute_bars(&bars, af_start, af_increment, af_max))?;
    let [a, b] = arrays(py, [a, b]);
    Ok((a, b))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_normdist, m)?)?;
    m.add_function(wrap_pyfunction!(py_poissondist, m)?)?;
    m.add_function(wrap_pyfunction!(py_tdist, m)?)?;
    m.add_function(wrap_pyfunction!(py_weibulldist, m)?)?;
    m.add_function(wrap_pyfunction!(py_oc2, m)?)?;
    m.add_function(wrap_pyfunction!(py_ohl3, m)?)?;
    m.add_function(wrap_pyfunction!(py_sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(py_relu, m)?)?;
    m.add_function(wrap_pyfunction!(py_sigmoid, m)?)?;
    m.add_function(wrap_pyfunction!(py_tanh, m)?)?;
    m.add_function(wrap_pyfunction!(py_pivotcam, m)?)?;
    m.add_function(wrap_pyfunction!(py_pivotdem, m)?)?;
    m.add_function(wrap_pyfunction!(py_pivotext, m)?)?;
    m.add_function(wrap_pyfunction!(py_pivotwood, m)?)?;
    m.add_function(wrap_pyfunction!(py_swings, m)?)?;
    m.add_function(wrap_pyfunction!(py_swing_points, m)?)?;
    m.add_function(wrap_pyfunction!(py_ttmscalper, m)?)?;
    m.add_function(wrap_pyfunction!(py_ha, m)?)?;
    m.add_function(wrap_pyfunction!(py_psar_sr, m)?)?;
    Ok(())
}
