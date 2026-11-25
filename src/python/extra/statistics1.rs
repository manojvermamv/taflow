#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};
use crate::statistics::extra::*;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(Cointegration::DEFAULT_PERIOD == 20);
    assert!(RollingCovariance::DEFAULT_PERIOD == 20);
    assert!(NormalizedEntropy::DEFAULT_LENGTH == 14);
    assert!(GeometricMean::DEFAULT_LENGTH == 14);
    assert!(GrangerCausality::DEFAULT_PERIOD == 20);
    assert!(HarmonicMean::DEFAULT_LENGTH == 14);
    assert!(HurstExponent::DEFAULT_LENGTH == 100);
    assert!(InterquartileRange::DEFAULT_LENGTH == 20);
    assert!(JarqueBera::DEFAULT_LENGTH == 20);
    assert!(KendallTau::DEFAULT_PERIOD == 20);
    assert!(ExcessKurtosis::DEFAULT_PERIOD == 14);
    assert!(RollingExactMode::DEFAULT_LENGTH == 14);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

fn arr<'py>(py: Python<'py>, v: Vec<f64>) -> Arr<'py> {
    v.into_pyarray(py)
}

/// The two input arrays as `f64` vectors, checked for equal length.
fn pair(data1: &ArrayIn<'_>, data2: &ArrayIn<'_>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let (a, b) = (as_f64(data1).to_vec(), as_f64(data2).to_vec());
    check_same_len(&[a.len(), b.len()])?;
    Ok((a, b))
}

/// Cumulative Moving Average (CMA): the mean of every value so far (also the cumulative
/// mean).
///
/// Args:
///     data (array-like): Input values.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (kept for uniformity).
#[pyfunction]
#[pyo3(signature = (data))]
pub fn py_cma<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CMA::compute_slice(s[0]))?;
    Ok(arr(py, out))
}

/// Rolling population covariance of two series: mean(a * b) - mean(a) * mean(b).
///
/// Args:
///     data1 (array-like): First series.
///     data2 (array-like): Second series.
///     period (int): Window length, 2..=5000.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN on the first pair and where an input is not
///     finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (data1, data2, period=20))]
pub fn py_covariance<'py>(py: Python<'py>, data1: ArrayIn<'py>, data2: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (a, b) = pair(&data1, &data2)?;
    let out = gil_free_owned(py, a.len(), || COVARIANCE::compute_pair(&a, &b, period))?;
    Ok(arr(py, out))
}

/// Cointegration (Engle-Granger): the ADF statistic of the residuals of data1 regressed on
/// data2. More negative means stronger evidence of cointegration.
///
/// Args:
///     data1 (array-like): Series A (regressed).
///     data2 (array-like): Series B (regressor).
///     period (int): Regression window, at least 2 (the ADF step uses period - 1).
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN where the statistic is undefined or an input
///     is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is below 2.
#[pyfunction]
#[pyo3(signature = (data1, data2, period=20))]
pub fn py_cointegration<'py>(py: Python<'py>, data1: ArrayIn<'py>, data2: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (a, b) = pair(&data1, &data2)?;
    let out = gil_free_owned(py, a.len(), || COINTEGRATION::compute_pair(&a, &b, period))?;
    Ok(arr(py, out))
}

/// Normalised Shannon entropy of the window, from 0 to 1 (bins span the all-time range).
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, at least 1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN on the first value and where the input is
///     not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=14))]
pub fn py_entropy<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ENTROPY::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Rolling geometric mean of the positive values in the window.
///
/// Args:
///     data (array-like): Input values (zero or negative values are left out).
///     length (int): Window length, at least 1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the window has no positive value or
///     the input is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=14))]
pub fn py_geomean<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| GEOMEAN::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Rolling harmonic mean of the positive values in the window.
///
/// Args:
///     data (array-like): Input values (zero or negative values are left out).
///     length (int): Window length, at least 1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the window has no positive value or
///     the input is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=14))]
pub fn py_harmean<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HARMEAN::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Granger causality test (lag 1): F-statistic for "data2 helps predict data1".
///
/// Args:
///     data1 (array-like): The predicted series y.
///     data2 (array-like): The candidate cause x.
///     period (int): Regression window, at least 4.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN during warm-up, where a fit is undefined, or
///     where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is below 4.
#[pyfunction]
#[pyo3(signature = (data1, data2, period=20))]
pub fn py_granger<'py>(py: Python<'py>, data1: ArrayIn<'py>, data2: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (a, b) = pair(&data1, &data2)?;
    let out = gil_free_owned(py, a.len(), || GRANGER::compute_pair(&a, &b, period))?;
    Ok(arr(py, out))
}

/// Hurst exponent by rescaled-range analysis of log returns (about 0.5 = random walk).
///
/// Args:
///     data (array-like): Prices (positive).
///     length (int): Lookback, 20..=500. The cost per value grows with its square.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN during warm-up and where the input is not
///     finite.
///
/// Raises:
///     ValueError: If length is out of range.
#[pyfunction]
#[pyo3(signature = (data, length=100))]
pub fn py_hurst<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HURST::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Interquartile range: 75th minus 25th percentile (linear interpolation) of the window.
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, at least 2.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If length is below 2.
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_iqr<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| IQR::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Jarque-Bera normality statistic of the window: length / 6 * (S^2 + K^2 / 4).
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, 10..=200.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN until the window is full, for a flat window
///     and where the input is not finite.
///
/// Raises:
///     ValueError: If length is out of range.
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_jb<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| JB::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Kendall rank correlation (tau-a) of two series over the window, from -1 to 1.
///
/// Args:
///     data1 (array-like): First series.
///     data2 (array-like): Second series.
///     period (int): Window length, 2..=60.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN until the window is full and where an input
///     is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (data1, data2, period=20))]
pub fn py_kendall<'py>(py: Python<'py>, data1: ArrayIn<'py>, data2: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (a, b) = pair(&data1, &data2)?;
    let out = gil_free_owned(py, a.len(), || KENDALL::compute_pair(&a, &b, period))?;
    Ok(arr(py, out))
}

/// Rolling excess kurtosis (0 for a normal distribution, 0 for a flat window).
///
/// Args:
///     data (array-like): Input values.
///     period (int): Window length, at least 4.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first three values and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is below 4.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_kurtosis<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| KURTOSIS::compute_slice(s[0], period))?;
    Ok(arr(py, out))
}

/// Rolling mode by exact value: the most frequent value in the window (ties go to the most
/// recent value). Unlike py_mode, values are not binned.
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, at least 1.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where every value in the window is distinct
///     and where the input is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=14))]
pub fn py_mode_exact<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| MODE_EXACT::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_cma, m)?)?;
    m.add_function(wrap_pyfunction!(py_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(py_cointegration, m)?)?;
    m.add_function(wrap_pyfunction!(py_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_geomean, m)?)?;
    m.add_function(wrap_pyfunction!(py_harmean, m)?)?;
    m.add_function(wrap_pyfunction!(py_granger, m)?)?;
    m.add_function(wrap_pyfunction!(py_hurst, m)?)?;
    m.add_function(wrap_pyfunction!(py_iqr, m)?)?;
    m.add_function(wrap_pyfunction!(py_jb, m)?)?;
    m.add_function(wrap_pyfunction!(py_kendall, m)?)?;
    m.add_function(wrap_pyfunction!(py_kurtosis, m)?)?;
    m.add_function(wrap_pyfunction!(py_mode_exact, m)?)?;
    Ok(())
}
