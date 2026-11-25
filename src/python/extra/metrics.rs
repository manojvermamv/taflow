#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::metrics::extra::*;
use crate::python::{as_f64, gil_free, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(EmaMeanAbsoluteError::DEFAULT_PERIOD == 100);
    assert!(EmaRootMeanSquaredError::DEFAULT_PERIOD == 100);
    assert!(EmaMeanAbsolutePercentageDeviation::DEFAULT_PERIOD == 100);
    assert!(EmaMeanAbsolutePercentageError::DEFAULT_PERIOD == 100);
    assert!(EmaMeanError::DEFAULT_PERIOD == 100);
    assert!(EmaMeanPercentageError::DEFAULT_PERIOD == 100);
    assert!(EmaMeanSquaredError::DEFAULT_PERIOD == 100);
    assert!(EmaMeanSquaredLogError::DEFAULT_PERIOD == 100);
    assert!(EmaRootMeanSquaredLogError::DEFAULT_PERIOD == 100);
    assert!(EmaSymmetricMeanAbsolutePercentageError::DEFAULT_PERIOD == 100);
    assert!(EmaRelativeAbsoluteError::DEFAULT_PERIOD == 100);
    assert!(EmaRelativeSquaredError::DEFAULT_PERIOD == 100);
    assert!(EmaCoefficientOfDetermination::DEFAULT_PERIOD == 100);
    assert!(EmaHuberLoss::DEFAULT_PERIOD == 100);
    assert!(EmaHuberLoss::DEFAULT_DELTA == 1.345);
    assert!(LogCoshLoss::DEFAULT_LENGTH == 14);
    assert!(MeanArctangentAbsolutePercentageError::DEFAULT_LENGTH == 14);
    assert!(MedianAbsoluteError::DEFAULT_LENGTH == 14);
    assert!(MedianAbsolutePercentageError::DEFAULT_LENGTH == 14);
    assert!(MeanRelativeAbsoluteError::DEFAULT_LENGTH == 14);
    assert!(PseudoHuberLoss::DEFAULT_LENGTH == 14);
    assert!(PseudoHuberLoss::DEFAULT_DELTA == 1.0);
    assert!(QuantileLoss::DEFAULT_LENGTH == 14);
    assert!(QuantileLoss::DEFAULT_QUANTILE == 0.5);
    assert!(TheilUStatistic::DEFAULT_LENGTH == 14);
    assert!(TukeyBiweightLoss::DEFAULT_LENGTH == 14);
    assert!(TukeyBiweightLoss::DEFAULT_C == 4.685);
    assert!(WeightedMeanAbsolutePercentageError::DEFAULT_LENGTH == 14);
    assert!(WeightedRootMeanSquaredError::DEFAULT_LENGTH == 14);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

fn pair_of<'py>(py: Python<'py>, (a, b): (Vec<f64>, Vec<f64>)) -> (Arr<'py>, Arr<'py>) {
    (a.into_pyarray(py), b.into_pyarray(py))
}

/// Both input arrays as f64, after checking they have the same length.
fn two<'a>(a: &'a ArrayIn<'_>, b: &'a ArrayIn<'_>) -> PyResult<(std::borrow::Cow<'a, [f64]>, std::borrow::Cow<'a, [f64]>)> {
    let (a, b) = (as_f64(a), as_f64(b));
    check_same_len(&[a.len(), b.len()])?;
    Ok((a, b))
}

/// Mean Absolute Error of the source against its own SMA-seeded EMA: the mean of
/// |x - ema| over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_emamae<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanAbsoluteError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Root Mean Squared Error of the source against its own SMA-seeded EMA: the root of
/// the mean of (x - ema)^2 over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_emarmse<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaRootMeanSquaredError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Mean Absolute Percentage Deviation from the SMA-seeded EMA: the mean of
/// 100 * |(x - ema) / ema| over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_mapd<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanAbsolutePercentageDeviation::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Mean Absolute Percentage Error of the source against its own SMA-seeded EMA: the
/// mean of 100 * |(x - ema) / x| over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_mape<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanAbsolutePercentageError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Mean Error (bias) of the source against its own SMA-seeded EMA: the mean of
/// x - ema over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=5000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 5000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_me<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Mean Percentage Error of the source against its own SMA-seeded EMA: the mean of
/// 100 * (x - ema) / x over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_mpe<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanPercentageError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Mean Squared Error of the source against its own SMA-seeded EMA: the mean of
/// (x - ema)^2 over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_mse<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanSquaredError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Mean Squared Logarithmic Error of the source against its own SMA-seeded EMA: the
/// mean of (ln(1 + x) - ln(1 + ema))^2 over the last period bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=4000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 4000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_msle<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaMeanSquaredLogError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Root Mean Squared Logarithmic Error of the source against its own SMA-seeded EMA:
/// the root of the mean of (ln(1 + x) - ln(1 + ema))^2 over the last min(period, 4000) bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_rmsle<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaRootMeanSquaredLogError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Symmetric Mean Absolute Percentage Error of the source against its own SMA-seeded
/// EMA: the mean of 200 * |x - ema| / (|x| + |ema|) over the last min(period, 4000) bars
/// (0 while the EMA is not ready).
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_smape<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaSymmetricMeanAbsolutePercentageError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Relative Absolute Error of the SMA-seeded EMA: over the last min(period, 4000) bars,
/// sum |x - ema| / sum |x - rolling mean| (1 when the baseline is 0).
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_rae<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaRelativeAbsoluteError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Relative Squared Error of the SMA-seeded EMA: over the last min(period, 4000) bars,
/// sum (x - ema)^2 / sum (x - rolling mean)^2 (1 when the baseline is 0).
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_rse<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaRelativeSquaredError::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Coefficient of determination (R squared) of the SMA-seeded EMA: over the last
/// min(period, 4000) bars, 1 - sum (x - ema)^2 / sum (x - rolling mean)^2.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=100))]
pub fn py_rsquared<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaCoefficientOfDetermination::compute_slice(s[0], period))?;
    Ok(pair_of(py, out))
}

/// Huber loss of the source against its own SMA-seeded EMA, averaged over the last
/// min(period, 4000) bars: 0.5 * d^2 for |d| <= delta, else delta * |d| - 0.5 * delta^2.
///
/// Args:
///     data (array-like): Source values.
///     period (int): EMA length and averaging window, 1..=100000.
///     delta (float): Threshold between the squared and the linear part, >= 0.1.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (metric, ema), one value each per input; NaN
///     during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000 or delta is below 0.1 or not finite.
#[pyfunction]
#[pyo3(signature = (data, period=100, delta=1.345))]
pub fn py_huber<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, delta: f64) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EmaHuberLoss::compute_slice(s[0], period, delta))?;
    Ok(pair_of(py, out))
}

/// Log-Cosh loss: the mean of ln(cosh(actual - predicted)) over the last length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_logcosh<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| LogCoshLoss::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Mean Arctangent Absolute Percentage Error: the mean of
/// atan(|actual - predicted| / |actual|) over the last length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_maape<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| MeanArctangentAbsolutePercentageError::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Median Absolute Error: the nearest-rank median of |actual - predicted| over the last
/// length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_mdae<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| MedianAbsoluteError::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Median Absolute Percentage Error: the nearest-rank median of
/// 100 * |actual - predicted| / |actual| over the last length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_mdape<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| MedianAbsolutePercentageError::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Mean Relative Absolute Error: the mean of |actual - predicted| / |actual| over the
/// last length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_mrae<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| MeanRelativeAbsoluteError::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Pseudo-Huber loss: the mean of delta^2 * (sqrt(1 + ((actual - predicted) / delta)^2) - 1)
/// over the last length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///     delta (float): Transition scale, >= 0.001.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0 or delta is out of range.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14, delta=1.0))]
pub fn py_pseudohuber<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize, delta: f64) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| PseudoHuberLoss::compute_pair(s[0], s[1], length, delta))?;
    Ok(out.into_pyarray(py))
}

/// Quantile (pinball) loss: the mean of q * d (d >= 0) or (q - 1) * d (d < 0), with
/// d = actual - predicted, over the last length pairs.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///     quantile (float): Quantile q, 0.01..=0.99.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0 or quantile is out of range.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14, quantile=0.5))]
pub fn py_quantileloss<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize, quantile: f64) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| QuantileLoss::compute_pair(s[0], s[1], length, quantile))?;
    Ok(out.into_pyarray(py))
}

/// Theil's U statistic: over the last length pairs,
/// sqrt(sum (predicted - actual)^2) / sqrt(sum actual^2 + sum predicted^2).
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_theilu<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| TheilUStatistic::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Tukey's biweight loss: the mean over the last length pairs of
/// c^2 / 6 * (1 - (1 - (d / c)^2)^3) for |d| <= c, else c^2 / 6, with d = actual - predicted.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///     c (float): Threshold c, >= 0.1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0 or c is out of range.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14, c=4.685))]
pub fn py_tukeybiweight<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize, c: f64) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| TukeyBiweightLoss::compute_pair(s[0], s[1], length, c))?;
    Ok(out.into_pyarray(py))
}

/// Weighted Mean Absolute Percentage Error: over the last length pairs,
/// 100 * sum |actual - predicted| / sum |actual|.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14))]
pub fn py_wmape<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = gil_free(py, &[&*a, &*p], |s| WeightedMeanAbsolutePercentageError::compute_pair(s[0], s[1], length))?;
    Ok(out.into_pyarray(py))
}

/// Weighted Root Mean Squared Error: over the last length pairs,
/// sqrt(sum w * (actual - predicted)^2 / sum w). Without weights every pair counts 1;
/// pass the bar volume to weight by volume. Negative weights count as 0.
///
/// Args:
///     actual (array-like): Actual values.
///     predicted (array-like): Predicted values.
///     length (int): Window length, >= 1.
///     weights (array-like or None): Weight per pair, or None for equal weights.
///
/// Returns:
///     numpy.ndarray: One value per pair; NaN for the first length - 1 pairs and where a
///     value is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or length is 0.
#[pyfunction]
#[pyo3(signature = (actual, predicted, length=14, weights=None))]
pub fn py_wrmse<'py>(py: Python<'py>, actual: ArrayIn<'py>, predicted: ArrayIn<'py>, length: usize, weights: Option<ArrayIn<'py>>) -> PyResult<Arr<'py>> {
    let (a, p) = two(&actual, &predicted)?;
    let out = match &weights {
        Some(w) => {
            let w = as_f64(w);
            check_same_len(&[a.len(), w.len()])?;
            gil_free(py, &[&*a, &*p, &*w], |s| WeightedRootMeanSquaredError::compute_weighted(s[0], s[1], s[2], length))?
        }
        None => gil_free(py, &[&*a, &*p], |s| WeightedRootMeanSquaredError::compute_pair(s[0], s[1], length))?,
    };
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_emamae, m)?)?;
    m.add_function(wrap_pyfunction!(py_emarmse, m)?)?;
    m.add_function(wrap_pyfunction!(py_mapd, m)?)?;
    m.add_function(wrap_pyfunction!(py_mape, m)?)?;
    m.add_function(wrap_pyfunction!(py_me, m)?)?;
    m.add_function(wrap_pyfunction!(py_mpe, m)?)?;
    m.add_function(wrap_pyfunction!(py_mse, m)?)?;
    m.add_function(wrap_pyfunction!(py_msle, m)?)?;
    m.add_function(wrap_pyfunction!(py_rmsle, m)?)?;
    m.add_function(wrap_pyfunction!(py_smape, m)?)?;
    m.add_function(wrap_pyfunction!(py_rae, m)?)?;
    m.add_function(wrap_pyfunction!(py_rse, m)?)?;
    m.add_function(wrap_pyfunction!(py_rsquared, m)?)?;
    m.add_function(wrap_pyfunction!(py_huber, m)?)?;
    m.add_function(wrap_pyfunction!(py_logcosh, m)?)?;
    m.add_function(wrap_pyfunction!(py_maape, m)?)?;
    m.add_function(wrap_pyfunction!(py_mdae, m)?)?;
    m.add_function(wrap_pyfunction!(py_mdape, m)?)?;
    m.add_function(wrap_pyfunction!(py_mrae, m)?)?;
    m.add_function(wrap_pyfunction!(py_pseudohuber, m)?)?;
    m.add_function(wrap_pyfunction!(py_quantileloss, m)?)?;
    m.add_function(wrap_pyfunction!(py_theilu, m)?)?;
    m.add_function(wrap_pyfunction!(py_tukeybiweight, m)?)?;
    m.add_function(wrap_pyfunction!(py_wmape, m)?)?;
    m.add_function(wrap_pyfunction!(py_wrmse, m)?)?;
    Ok(())
}
