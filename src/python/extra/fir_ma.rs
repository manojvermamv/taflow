#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::average::fir_extra::*;
use crate::core::types::Bar;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(NYQMA::DEFAULT_PERIOD == 89);
    assert!(NYQMA::DEFAULT_NYQUIST_PERIOD == 21);
    assert!(SGMA::DEFAULT_PERIOD == 9);
    assert!(SGMA::DEFAULT_DEGREE == 2);
    assert!(AFIRMA::DEFAULT_PERIOD == 20);
    assert!(AFIRMA::DEFAULT_WINDOW_TYPE == 4);
    assert!(!AFIRMA::DEFAULT_LEAST_SQUARES);
};

/// Builds bars from high, low and close (open = close, volume = 0; neither is used).
fn hlc_bars(high: &[f64], low: &[f64], close: &[f64]) -> PyResult<Vec<Bar>> {
    check_same_len(&[high.len(), low.len(), close.len()])?;
    Ok((0..close.len()).map(|i| Bar::new(close[i], high[i], low[i], close[i], 0.0)).collect())
}

/// Cubic Regression Moving Average (CRMA): least-squares cubic fit, value at the newest bar.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (>= 4).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 3).
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_crma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CRMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Double Weighted Moving Average (DWMA): WMA applied twice.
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
pub fn py_dwma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| DWMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Integral of Linear Regression Slope (ILRS): running total of the regression slope.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Slope window in bars (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_ilrs<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ILRS::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Non-Lag Moving Average (NLMA): damped-cosine kernel of 5 * period - 1 taps.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Period (2 to 200).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1 or 201).
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_nlma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| NLMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Nyquist Moving Average (NYQMA): lag-cancelling combination of WMA and WMA of WMA.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Main WMA period (>= 3).
///     nyquist_period (int): Secondary WMA period (1 to period // 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example nyquist_period > period // 2).
#[pyfunction]
#[pyo3(signature = (data, period=89, nyquist_period=21))]
pub fn py_nyqma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    nyquist_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| NYQMA::compute_slice(s[0], period, nyquist_period))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Predictive Moving Average (PMA) and its trigger line.
///
/// Args:
///     data (array-like): Prices.
///     period (int): WMA period (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (pma, trigger), one value per input each; NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyfunction]
#[pyo3(signature = (data, period=7))]
pub fn py_pma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (pma, trigger) = gil_free(py, &[&*as_f64(&data)], |s| PMA::compute_slice(s[0], period))?;
    Ok((pma.into_pyarray(py), trigger.into_pyarray(py)))
}

/// Quadratic Regression Moving Average (QRMA): least-squares parabola, value at the newest bar.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (>= 3).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 2).
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_qrma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| QRMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Rainbow Moving Average (RAIN): weighted mean of ten stacked SMAs.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Period of every layer (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyfunction]
#[pyo3(signature = (data, period=2))]
pub fn py_rain<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| RAIN::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Range Weighted Moving Average (RWMA): closes weighted by bar range (high - low).
///
/// Args:
///     high (array-like): Highs.
///     low (array-like): Lows.
///     close (array-like): Closes.
///     period (int): Lookback in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high, low or close is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0) or the arrays
///         differ in length.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_rwma<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let bars = hlc_bars(&as_f64(&high), &as_f64(&low), &as_f64(&close))?;
    let out = gil_free_owned(py, bars.len(), || RWMA::compute_bars(&bars, period))?;
    Ok(out.into_pyarray(py))
}

/// Savitzky-Golay style Moving Average (SGMA): symmetric polynomial-shaped kernel.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (odd, >= 3).
///     degree (int): Kernel shape 0 to 4, below period.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even period).
#[pyfunction]
#[pyo3(signature = (data, period=9, degree=2))]
pub fn py_sgma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    degree: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SGMA::compute_slice(s[0], period, degree))?;
    Ok(out.into_pyarray(py))
}

/// Autoregressive FIR Moving Average (AFIRMA): cosine-window average, optional line fit.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (>= 1).
///     window_type (int): 1 Hanning, 2 Hamming, 3 Blackman, 4 Blackman-Harris.
///     least_squares (bool): Replace the newest half-window with a fitted line.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example window_type 5).
#[pyfunction]
#[pyo3(signature = (data, period=20, window_type=4, least_squares=false))]
pub fn py_afirma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    window_type: usize,
    least_squares: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| AFIRMA::compute_slice(s[0], period, window_type, least_squares))?;
    Ok(out.into_pyarray(py))
}

/// Hull Moving Average with rounded sub-periods (HMAR).
///
/// Uses round(period / 2) and round(sqrt(period)); py_hma rounds both down.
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
pub fn py_hma_rounded<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HMAR::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Henderson Moving Average with the full four-factor weights (HENDX).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (odd, >= 5).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even period).
#[pyfunction]
#[pyo3(signature = (data, period=7))]
pub fn py_hend_exact<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HENDX::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Parzen Window Moving Average with zero end taps (PARZENW).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window in bars (>= 3).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 2).
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_parzen_window<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| PARZENW::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Multilayer Perceptron Predictor (MLP): 6-8-4-1 network trained bar by bar; forecast
/// of the price 5 bars ahead.
///
/// Args:
///     high (array-like): Highs.
///     low (array-like): Lows.
///     close (array-like): Closes.
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN during warm-up (about 122 bars) and where
///     high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length.
#[pyfunction]
#[pyo3(signature = (high, low, close))]
pub fn py_mlp<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let bars = hlc_bars(&as_f64(&high), &as_f64(&low), &as_f64(&close))?;
    let out = gil_free_owned(py, bars.len(), || MLP::compute_bars(&bars))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_crma, m)?)?;
    m.add_function(wrap_pyfunction!(py_dwma, m)?)?;
    m.add_function(wrap_pyfunction!(py_ilrs, m)?)?;
    m.add_function(wrap_pyfunction!(py_nlma, m)?)?;
    m.add_function(wrap_pyfunction!(py_nyqma, m)?)?;
    m.add_function(wrap_pyfunction!(py_pma, m)?)?;
    m.add_function(wrap_pyfunction!(py_qrma, m)?)?;
    m.add_function(wrap_pyfunction!(py_rain, m)?)?;
    m.add_function(wrap_pyfunction!(py_rwma, m)?)?;
    m.add_function(wrap_pyfunction!(py_sgma, m)?)?;
    m.add_function(wrap_pyfunction!(py_afirma, m)?)?;
    m.add_function(wrap_pyfunction!(py_hma_rounded, m)?)?;
    m.add_function(wrap_pyfunction!(py_hend_exact, m)?)?;
    m.add_function(wrap_pyfunction!(py_parzen_window, m)?)?;
    m.add_function(wrap_pyfunction!(py_mlp, m)?)?;
    Ok(())
}
