#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::average::iir_extra::*;
use crate::core::types::Bar;
use crate::python::{as_f64, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(CoralFilter::DEFAULT_PERIOD == 21);
    assert!(CoralFilter::DEFAULT_CD == 0.4);
    assert!(DeviationScaledMovingAverage::DEFAULT_PERIOD == 25);
    assert!(DeviationScaledMovingAverage::DEFAULT_SCALE == 0.9);
    assert!(GeneralizedDoubleExponentialMovingAverage::DEFAULT_PERIOD == 10);
    assert!(GeneralizedDoubleExponentialMovingAverage::DEFAULT_VFACTOR == 1.0);
    assert!(HoltExponentialMovingAverage::DEFAULT_PERIOD == 10);
    assert!(HoltExponentialMovingAverage::DEFAULT_GAMMA == 0.0);
    assert!(JurikMovingAverage::DEFAULT_PERIOD == 10);
    assert!(JurikMovingAverage::DEFAULT_PHASE == 0.0);
    assert!(JurikMovingAverage::DEFAULT_POWER == 0.45);
    assert!(StandardDeviationVidya::DEFAULT_PERIOD == 10);
    assert!(StandardDeviationVidya::DEFAULT_STD_PERIOD == 0);
};

/// Zero-Lag Double EMA (ZLDEMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_zldema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(ZLDEMA::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// ADX Variable Moving Average (ADXVMA): an average of the close smoothed by the ADX.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): ADX smoothing period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_adxvma<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (h, l, c) = (as_f64(&high), as_f64(&low), as_f64(&close));
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let bars: Vec<Bar> = (0..c.len()).map(|i| Bar::new(c[i], h[i], l[i], c[i], 0.0)).collect();
    Ok(ADXVMA::compute_bars(&bars, period)?.into_pyarray_bound(py))
}

/// Ahrens Moving Average (AHRENS).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=9))]
pub fn py_ahrens<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(AHRENS::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Coral Filter (CORAL): six cascaded EMAs recombined with weights from `cd`.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Smoothing period (>= 1).
///     cd (float): Weighting constant in 0..=1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or cd is outside 0..=1.
#[pyfunction]
#[pyo3(signature = (data, period=21, cd=0.4))]
pub fn py_coral<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, cd: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(CORAL::compute_slice(&as_f64(&data), period, cd)?.into_pyarray_bound(py))
}

/// Two-pole Decycler: the price minus a two-pole high-pass filter.
///
/// Args:
///     data (array-like): Prices.
///     period (int): High-pass cutoff in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=60))]
pub fn py_decycler2<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(DECYCLER2::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Deviation-Scaled Moving Average (DSMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 2).
///     scale (float): Scale factor in 0.01..=0.9.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is below 2 or scale is outside 0.01..=0.9.
#[pyfunction]
#[pyo3(signature = (data, period=25, scale=0.9))]
pub fn py_dsma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, scale: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(DSMA::compute_slice(&as_f64(&data), period, scale)?.into_pyarray_bound(py))
}

/// Generalized Double Exponential Moving Average (GDEMA): (1 + v) * ema1 - v * ema2.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///     vfactor (float): Lag compensation in 0..=3 (0 = EMA, 1 = DEMA).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or vfactor is outside 0..=3.
#[pyfunction]
#[pyo3(signature = (data, period=10, vfactor=1.0))]
pub fn py_gdema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, vfactor: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(GDEMA::compute_slice(&as_f64(&data), period, vfactor)?.into_pyarray_bound(py))
}

/// Hull Exponential Moving Average (HEMA).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is below 2.
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_hema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(HEMA::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Holt Exponential Moving Average (HOLT): level + trend forecast.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///     gamma (float): Trend factor in 0..=1; 0 means the same as alpha = 2 / (period + 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or gamma is outside 0..=1.
#[pyfunction]
#[pyo3(signature = (data, period=10, gamma=0.0))]
pub fn py_holt<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, gamma: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(HOLT::compute_slice(&as_f64(&data), period, gamma)?.into_pyarray_bound(py))
}

/// Hilbert Instantaneous Trendline (HTIT).
///
/// Args:
///     data (array-like): Prices.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN during warm-up (the first 18 inputs) and
///     where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
#[pyfunction]
#[pyo3(signature = (data))]
pub fn py_htit<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(HTIT::compute_slice(&as_f64(&data))?.into_pyarray_bound(py))
}

/// Holt-Winters Moving Average (HWMA): level, velocity and acceleration.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_hwma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(HWMA::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Jurik Moving Average (JMA), open variant.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///     phase (float): Phase in -100..=100 (negative: less lag, more overshoot).
///     power (float): Smoothing power in 0.1..=1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0, phase is outside -100..=100 or power outside 0.1..=1.
#[pyfunction]
#[pyo3(signature = (data, period=10, phase=0.0, power=0.45))]
pub fn py_jma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    phase: f64,
    power: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(JMA::compute_slice(&as_f64(&data), period, phase, power)?.into_pyarray_bound(py))
}

/// Leader Exponential Moving Average (LEMA): ema(x) + ema(x - ema(x)).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_lema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(LEMA::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Variable Index Dynamic Average driven by a standard-deviation ratio (VIDYA_SD).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback for alpha = 2 / (period + 1) (>= 1).
///     std_period (int): Long deviation window; 0 means the same as period.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or a window is above the maximum period.
#[pyfunction]
#[pyo3(signature = (data, period=10, std_period=0))]
pub fn py_vidya_sd<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, std_period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(VIDYA_SD::compute_slice(&as_f64(&data), period, std_period)?.into_pyarray_bound(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_zldema, m)?)?;
    m.add_function(wrap_pyfunction!(py_adxvma, m)?)?;
    m.add_function(wrap_pyfunction!(py_ahrens, m)?)?;
    m.add_function(wrap_pyfunction!(py_coral, m)?)?;
    m.add_function(wrap_pyfunction!(py_decycler2, m)?)?;
    m.add_function(wrap_pyfunction!(py_dsma, m)?)?;
    m.add_function(wrap_pyfunction!(py_gdema, m)?)?;
    m.add_function(wrap_pyfunction!(py_hema, m)?)?;
    m.add_function(wrap_pyfunction!(py_holt, m)?)?;
    m.add_function(wrap_pyfunction!(py_htit, m)?)?;
    m.add_function(wrap_pyfunction!(py_hwma, m)?)?;
    m.add_function(wrap_pyfunction!(py_jma, m)?)?;
    m.add_function(wrap_pyfunction!(py_lema, m)?)?;
    m.add_function(wrap_pyfunction!(py_vidya_sd, m)?)?;
    Ok(())
}
