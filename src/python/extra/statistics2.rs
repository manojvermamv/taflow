#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};
use crate::statistics::extra::*;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(RollingMeanDeviation::DEFAULT_PERIOD == 14);
    assert!(RollingPercentile::DEFAULT_LENGTH == 14);
    assert!(RollingPercentile::DEFAULT_PERCENTILE == 25.0);
    assert!(PolynomialFit::DEFAULT_PERIOD == 20);
    assert!(PolynomialFit::DEFAULT_DEGREE == 2);
    assert!(RollingSkewness::DEFAULT_LENGTH == 20);
    assert!(SpearmanRankCorrelation::DEFAULT_LENGTH == 20);
    assert!(RegressionStandardError::DEFAULT_PERIOD == 14);
    assert!(CompensatedRollingSum::DEFAULT_LENGTH == 14);
    assert!(TheilIndex::DEFAULT_LENGTH == 14);
    assert!(TrimmedMean::DEFAULT_PERIOD == 20);
    assert!(TrimmedMean::DEFAULT_TRIM_PCT == 10);
    assert!(WinsorizedMean::DEFAULT_PERIOD == 20);
    assert!(WinsorizedMean::DEFAULT_WIN_PCT == 10);
    assert!(OneSampleTTest::DEFAULT_PERIOD == 30);
    assert!(OneSampleTTest::DEFAULT_MU0 == 0.0);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

fn arr<'py>(py: Python<'py>, v: Vec<f64>) -> Arr<'py> {
    v.into_pyarray(py)
}

/// Rolling mean absolute deviation: the average distance of the window values from their
/// mean.
///
/// Args:
///     data (array-like): Input values.
///     period (int): Window length, at least 1.
///
/// Returns:
///     numpy.ndarray: One value per input (the window grows from the first value); NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_meandev<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| MEANDEV::compute_slice(s[0], period))?;
    Ok(arr(py, out))
}

/// Rolling percentile of the window with linear interpolation (50 = median). For a
/// quantile level q (0 to 1), pass percentile=100*q.
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, at least 1.
///     percentile (float): Percentile, 0 to 100.
///
/// Returns:
///     numpy.ndarray: One value per input (the window grows from the first value); NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If length is 0 or percentile is outside 0..=100.
#[pyfunction]
#[pyo3(signature = (data, length=14, percentile=25.0))]
pub fn py_percentile<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, percentile: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| PERCENTILE::compute_slice(s[0], length, percentile))?;
    Ok(arr(py, out))
}

/// Rolling polynomial fit: a least-squares polynomial through the window, evaluated at the
/// newest value.
///
/// Args:
///     data (array-like): Input values.
///     period (int): Window length, 2..=1000.
///     degree (int): Polynomial degree, 1..=6 and at most period - 2.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN until degree + 2 values exist and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period or degree is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=20, degree=2))]
pub fn py_polyfit<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, degree: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| POLYFIT::compute_slice(s[0], period, degree))?;
    Ok(arr(py, out))
}

/// Rolling skewness (O(1) approximation: deviations are taken against the mean at the time
/// each value arrived). 0 for a flat window.
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, at least 3.
///
/// Returns:
///     numpy.ndarray: One value per input (the window grows from the first value); NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If length is below 3.
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_skew<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SKEW::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Spearman rank correlation of two series over the window, from -1 to 1 (0 when either
/// window is flat).
///
/// Args:
///     data1 (array-like): First series.
///     data2 (array-like): Second series.
///     length (int): Window length, 2..=60.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN until the window is full and where an input
///     is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is out of range.
#[pyfunction]
#[pyo3(signature = (data1, data2, length=20))]
pub fn py_spearman<'py>(py: Python<'py>, data1: ArrayIn<'py>, data2: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, b) = (as_f64(&data1).to_vec(), as_f64(&data2).to_vec());
    check_same_len(&[a.len(), b.len()])?;
    let out = gil_free_owned(py, a.len(), || SPEARMAN::compute_pair(&a, &b, length))?;
    Ok(arr(py, out))
}

/// Standard error of a rolling linear regression: sqrt(SSR / (n - 2)).
///
/// Args:
///     data (array-like): Input values.
///     period (int): Window length, 3..=1000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first two values and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_stderr<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| STDERR::compute_slice(s[0], period))?;
    Ok(arr(py, out))
}

/// Rolling sum of the window, with compensated (Kahan-Babuska) summation.
///
/// Args:
///     data (array-like): Input values.
///     length (int): Window length, at least 1.
///
/// Returns:
///     numpy.ndarray: One value per input (the sum so far until the window is full); NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=14))]
pub fn py_sum<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SUM::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Theil T index of the positive values in the window (0 = all equal).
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
pub fn py_theil<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| THEIL::compute_slice(s[0], length))?;
    Ok(arr(py, out))
}

/// Trimmed mean moving average: the window is sorted, trim_pct percent is dropped from
/// each tail, and the rest is averaged. Until the window is full it is padded with zeros.
///
/// Args:
///     data (array-like): Input values (usually the close).
///     period (int): Window length, at least 3.
///     trim_pct (int): Percentage dropped from each tail, 0..=49.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is below 3 or trim_pct above 49.
#[pyfunction]
#[pyo3(signature = (data, period=20, trim_pct=10))]
pub fn py_trim<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, trim_pct: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| TRIM::compute_slice(s[0], period, trim_pct))?;
    Ok(arr(py, out))
}

/// Winsorized mean moving average: win_pct percent at each tail of the sorted window is
/// replaced by the nearest kept value, then the window is averaged.
///
/// Args:
///     data (array-like): Input values (usually the close).
///     period (int): Window length, at least 3.
///     win_pct (int): Percentage pulled in at each tail, 0..=49.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN until the window is full and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is below 3 or win_pct above 49.
#[pyfunction]
#[pyo3(signature = (data, period=20, win_pct=10))]
pub fn py_wins<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, win_pct: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| WINS::compute_slice(s[0], period, win_pct))?;
    Ok(arr(py, out))
}

/// One-sample t-statistic of the window mean against mu0 (Bessel-corrected).
///
/// Args:
///     data (array-like): Input values (usually returns).
///     period (int): Window length, 2..=5000.
///     mu0 (float): Hypothesised mean.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first value, for a flat window and
///     where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range or mu0 is not finite.
#[pyfunction]
#[pyo3(signature = (data, period=30, mu0=0.0))]
pub fn py_ztest<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, mu0: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ZTEST::compute_slice(s[0], period, mu0))?;
    Ok(arr(py, out))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_meandev, m)?)?;
    m.add_function(wrap_pyfunction!(py_percentile, m)?)?;
    m.add_function(wrap_pyfunction!(py_polyfit, m)?)?;
    m.add_function(wrap_pyfunction!(py_skew, m)?)?;
    m.add_function(wrap_pyfunction!(py_spearman, m)?)?;
    m.add_function(wrap_pyfunction!(py_stderr, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_theil, m)?)?;
    m.add_function(wrap_pyfunction!(py_trim, m)?)?;
    m.add_function(wrap_pyfunction!(py_wins, m)?)?;
    m.add_function(wrap_pyfunction!(py_ztest, m)?)?;
    Ok(())
}
