#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::average::iir_extra::*;
use crate::core::types::Bar;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(MesaAdaptiveMovingAverage::DEFAULT_FAST_LIMIT == 0.5);
    assert!(MesaAdaptiveMovingAverage::DEFAULT_SLOW_LIMIT == 0.05);
    assert!(MovingAverageVariablePeriod::DEFAULT_MIN_PERIOD == 2);
    assert!(MovingAverageVariablePeriod::DEFAULT_MAX_PERIOD == 30);
    assert!(RegularizedExponentialMovingAverage::DEFAULT_PERIOD == 10);
    assert!(RegularizedExponentialMovingAverage::DEFAULT_LAMBDA == 0.5);
    assert!(RecursiveGaussianMovingAverage::DEFAULT_PERIOD == 10);
    assert!(RecursiveGaussianMovingAverage::DEFAULT_PASSES == 3);
    assert!(VolatilityAdjustedMovingAverage::DEFAULT_BASE_LENGTH == 20);
    assert!(VolatilityAdjustedMovingAverage::DEFAULT_SHORT_ATR == 10);
    assert!(VolatilityAdjustedMovingAverage::DEFAULT_LONG_ATR == 50);
    assert!(VolatilityAdjustedMovingAverage::DEFAULT_MIN_LENGTH == 5);
    assert!(VolatilityAdjustedMovingAverage::DEFAULT_MAX_LENGTH == 100);
    assert!(YangZhangVolatilityAdjustedMovingAverage::DEFAULT_YZV_SHORT == 3);
    assert!(YangZhangVolatilityAdjustedMovingAverage::DEFAULT_YZV_LONG == 50);
    assert!(YangZhangVolatilityAdjustedMovingAverage::DEFAULT_PERCENTILE_LOOKBACK == 100);
    assert!(YangZhangVolatilityAdjustedMovingAverage::DEFAULT_MIN_LENGTH == 5);
    assert!(YangZhangVolatilityAdjustedMovingAverage::DEFAULT_MAX_LENGTH == 100);
};

/// MESA Adaptive Moving Average (MAMA) and its following average (FAMA).
///
/// Args:
///     data (array-like): Prices.
///     fast_limit (float): Upper bound on the smoothing factor, in 0.01..=0.99.
///     slow_limit (float): Lower bound on the smoothing factor, in 0.001..=0.5 and at most
///         fast_limit.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (mama, fama), one value per input; NaN where the
///     input is not finite or the recursion is restarting.
///
/// Raises:
///     ValueError: If a limit is out of range or slow_limit > fast_limit.
#[pyfunction]
#[pyo3(signature = (data, fast_limit=0.5, slow_limit=0.05))]
pub fn py_mama<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast_limit: f64,
    slow_limit: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (mama, fama) = gil_free(py, &[&*as_f64(&data)], |s| MAMA::compute_slice(s[0], fast_limit, slow_limit))?;
    Ok((mama.into_pyarray(py), fama.into_pyarray(py)))
}

/// Moving Average with Variable Period (MAVP): an EMA whose period is given per bar.
///
/// Args:
///     data (array-like): Prices.
///     periods (array-like): Period for each bar (clamped to min_period..=max_period).
///     min_period (int): Smallest period (>= 1).
///     max_period (int): Largest period (>= min_period).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the price or the period is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a bound is 0, or max_period < min_period.
#[pyfunction]
#[pyo3(signature = (data, periods, min_period=2, max_period=30))]
pub fn py_mavp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    periods: ArrayIn<'py>,
    min_period: usize,
    max_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (d, p) = (as_f64(&data), as_f64(&periods));
    check_same_len(&[d.len(), p.len()])?;
    let out = gil_free(py, &[&*d, &*p], |s| MAVP::compute_pair(s[0], s[1], min_period, max_period))?;
    Ok(out.into_pyarray(py))
}

/// McNicholl Moving Average (MCNMA): 2 * TEMA - TEMA(TEMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Smoothing period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_mcnma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| MCNMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Natural Moving Average (NMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback of the volatility weighting (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=40))]
pub fn py_nma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| NMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Quadruple Exponential Moving Average (QEMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Smoothing period of the first stage (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_qema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| QEMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Regularized Exponential Moving Average (REMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): EMA period (>= 1).
///     lambda_ (float): Regularization weight in 0..=1 (1 = plain EMA step).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or lambda_ is outside 0..=1.
#[pyfunction]
#[pyo3(signature = (data, period=10, lambda_=0.5))]
pub fn py_rema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, lambda_: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| REMA::compute_slice(s[0], period, lambda_))?;
    Ok(out.into_pyarray(py))
}

/// Recursive Gaussian Moving Average (RGMA): a cascade of EMA passes.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Overall smoothing period (>= 1).
///     passes (int): Number of cascaded passes, 1..=10.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or passes is outside 1..=10.
#[pyfunction]
#[pyo3(signature = (data, period=10, passes=3))]
pub fn py_rgma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, passes: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| RGMA::compute_slice(s[0], period, passes))?;
    Ok(out.into_pyarray(py))
}

/// Trend Regularity Adaptive Moving Average (TRAMA).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Lookback for the rolling extremes and their average (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN during the warm-up gaps and where high, low or
///     close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_trama<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (h, l, c) = (as_f64(&high), as_f64(&low), as_f64(&close));
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let bars: Vec<Bar> = (0..c.len()).map(|i| Bar::new(c[i], h[i], l[i], c[i], 0.0)).collect();
    let out = gil_free_owned(py, bars.len(), || TRAMA::compute_bars(&bars, period))?;
    Ok(out.into_pyarray(py))
}

/// Volatility Adjusted Moving Average (VAMA): an SMA of the close whose window follows the
/// ratio of a long to a short ATR.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     base_length (int): Window at a ratio of 1 (>= 1).
///     short_atr (int): Short ATR period (>= 1).
///     long_atr (int): Long ATR period (>= 1).
///     min_length (int): Shortest window (>= 1).
///     max_length (int): Longest window (>= min_length).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a length or period is 0, or
///         min_length > max_length.
#[pyfunction]
#[pyo3(signature = (high, low, close, base_length=20, short_atr=10, long_atr=50, min_length=5, max_length=100))]
pub fn py_vama<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    base_length: usize,
    short_atr: usize,
    long_atr: usize,
    min_length: usize,
    max_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (h, l, c) = (as_f64(&high), as_f64(&low), as_f64(&close));
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let bars: Vec<Bar> = (0..c.len()).map(|i| Bar::new(c[i], h[i], l[i], c[i], 0.0)).collect();
    let out = gil_free_owned(py, bars.len(), || VAMA::compute_bars(&bars, base_length, short_atr, long_atr, min_length, max_length))?;
    Ok(out.into_pyarray(py))
}

/// Yang-Zhang Volatility Adjusted Moving Average (YZVAMA): an SMA of the close whose window
/// follows the rank of the short Yang-Zhang volatility.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     yzv_short (int): Short volatility smoothing period (>= 1).
///     yzv_long (int): Long volatility period (>= 1); validated but has no effect on the output.
///     percentile_lookback (int): Number of readings the rank is taken over (>= 1).
///     min_length (int): Shortest window (>= 1).
///     max_length (int): Longest window (>= min_length).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where open, high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a period or length is 0, or
///         min_length > max_length.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, yzv_short=3, yzv_long=50, percentile_lookback=100, min_length=5, max_length=100))]
pub fn py_yzvama<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    yzv_short: usize,
    yzv_long: usize,
    percentile_lookback: usize,
    min_length: usize,
    max_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (o, h, l, c) = (as_f64(&open), as_f64(&high), as_f64(&low), as_f64(&close));
    check_same_len(&[o.len(), h.len(), l.len(), c.len()])?;
    let bars: Vec<Bar> = (0..c.len()).map(|i| Bar::new(o[i], h[i], l[i], c[i], 0.0)).collect();
    let out = gil_free_owned(py, bars.len(), || YZVAMA::compute_bars(&bars, yzv_short, yzv_long, percentile_lookback, min_length, max_length))?;
    Ok(out.into_pyarray(py))
}

/// Zero-Lag Triple Exponential Moving Average (ZLTEMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Smoothing period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_zltema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ZLTEMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_mama, m)?)?;
    m.add_function(wrap_pyfunction!(py_mavp, m)?)?;
    m.add_function(wrap_pyfunction!(py_mcnma, m)?)?;
    m.add_function(wrap_pyfunction!(py_nma, m)?)?;
    m.add_function(wrap_pyfunction!(py_qema, m)?)?;
    m.add_function(wrap_pyfunction!(py_rema, m)?)?;
    m.add_function(wrap_pyfunction!(py_rgma, m)?)?;
    m.add_function(wrap_pyfunction!(py_trama, m)?)?;
    m.add_function(wrap_pyfunction!(py_vama, m)?)?;
    m.add_function(wrap_pyfunction!(py_yzvama, m)?)?;
    m.add_function(wrap_pyfunction!(py_zltema, m)?)?;
    Ok(())
}
