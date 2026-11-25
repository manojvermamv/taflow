#![allow(clippy::useless_conversion)] // pyo3 macro false positive
//! Python bindings for the robust z-score, the expanding range and the slope sign helper.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::python::{as_f64, gil_free, ArrayIn};
use crate::statistics::{ExpandingRange, QuartileMethod, RobustZScore};

// The literal defaults below must match the Rust constants.
const _: () = {
    assert!(RobustZScore::DEFAULT_MAXLEN == 30);
};

fn parse_quartiles(quartiles: &str) -> PyResult<QuartileMethod> {
    match quartiles {
        "index" => Ok(QuartileMethod::Index),
        "interpolate" => Ok(QuartileMethod::Interpolate),
        other => Err(PyValueError::new_err(format!("quartiles must be \"index\" or \"interpolate\", not {other:?}"))),
    }
}

/// Rolling robust z-score: (x - midhinge) / (IQR / 1.349) against the last `maxlen` values.
///
/// `update(x)` scores x against the values before it, then adds it (score before add).
/// `score(x)` and `add(x)` do the two steps separately.
/// When the IQR is under 1e-12 the scale is the sample standard deviation about the midhinge;
/// when the scale is not above 1e-12 the score is 0. The score is NaN until `min_samples`
/// values are in the window.
///
/// Args:
///     maxlen (int): Window length (>= 1). Default 30.
///     min_samples (int or None): Values needed before scoring; None means max(5, maxlen // 3).
///     quartiles (str): "index" (default; q1 = s[n // 4], q3 = s[3 * n // 4] of the sorted
///         window) or "interpolate" (linear interpolation).
///
/// Raises:
///     ValueError: If maxlen is 0, min_samples is outside 1..=maxlen, or quartiles is unknown.
#[pyclass(module = "taflow", name = "RobustZScore")]
pub struct PyRobustZScore {
    inner: RobustZScore,
}

#[pymethods]
impl PyRobustZScore {
    #[new]
    #[pyo3(signature = (maxlen=30, min_samples=None, quartiles="index"))]
    pub fn new(maxlen: usize, min_samples: Option<usize>, quartiles: &str) -> PyResult<Self> {
        Ok(Self { inner: RobustZScore::new_checked(maxlen, min_samples, parse_quartiles(quartiles)?)? })
    }

    /// Scores x against the window, then adds it; returns the score (NaN while warming up).
    pub fn update(&mut self, x: f64) -> f64 {
        self.inner.update_raw(x)
    }

    /// Scores x against the window without adding it.
    pub fn score(&mut self, x: f64) -> f64 {
        self.inner.score(x)
    }

    /// Adds x to the window.
    pub fn add(&mut self, x: f64) {
        self.inner.add(x);
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    /// True once the window holds `min_samples` values.
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    #[getter]
    pub fn min_samples(&self) -> usize {
        self.inner.min_samples()
    }

    pub fn __len__(&self) -> usize {
        self.inner.len()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Expanding range: the high and low since the start or the last reset (for example a
/// session high and low).
///
/// Args:
///     include_current (bool): True (default): high and low include the latest value.
///         False: they are the extremes of the values before it (NaN after the first value),
///         which is what a breakout test compares against.
#[pyclass(module = "taflow", name = "ExpandingRange")]
pub struct PyExpandingRange {
    inner: ExpandingRange,
}

#[pymethods]
impl PyExpandingRange {
    #[new]
    #[pyo3(signature = (include_current=true))]
    pub fn new(include_current: bool) -> Self {
        Self { inner: ExpandingRange::new(include_current) }
    }

    /// Feeds one value; returns (high, low).
    pub fn update(&mut self, x: f64) -> (f64, f64) {
        self.inner.update(x);
        (self.inner.high(), self.inner.low())
    }

    #[getter]
    pub fn high(&self) -> f64 {
        self.inner.high()
    }

    #[getter]
    pub fn low(&self) -> f64 {
        self.inner.low()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

/// Robust z-score of each value against the values before it (score, then add).
///
/// Args:
///     data (array-like): Values.
///     maxlen (int): Window length (>= 1). Default 30.
///     min_samples (int or None): Values needed before scoring; None means max(5, maxlen // 3).
///     quartiles (str): "index" (default) or "interpolate".
///
/// Returns:
///     numpy.ndarray: One score per value; NaN while warming up and where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, maxlen=30, min_samples=None, quartiles="index"))]
pub fn py_robust_zscore<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    maxlen: usize,
    min_samples: Option<usize>,
    quartiles: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let quartiles = parse_quartiles(quartiles)?;
    let out = gil_free(py, &[&*as_f64(&data)], |s| RobustZScore::compute_slice(s[0], maxlen, min_samples, quartiles))?;
    Ok(out.into_pyarray(py))
}

/// Expanding high and low of `data`.
///
/// Args:
///     data (array-like): Values (for example one session's closes).
///     include_current (bool): Include each value in its own high and low. Default True.
///
/// Returns:
///     tuple of 2 numpy.ndarray: (high, low).
#[pyfunction]
#[pyo3(signature = (data, include_current=true))]
pub fn py_expanding_range<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    include_current: bool,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
    let (h, l) = gil_free(py, &[&*as_f64(&data)], |s| ExpandingRange::compute_slice(s[0], include_current));
    (h.into_pyarray(py), l.into_pyarray(py))
}

/// Sign of the least-squares slope over the last `window` values at each position.
///
/// 1.0 rising, -1.0 falling, 0.0 flat. Fewer than 2 values give 0; exactly 2 use the sign of
/// their difference; otherwise the slope numerator must exceed `eps` in size.
///
/// Args:
///     data (array-like): Values.
///     window (int): Values per test (partial at the start). Default 5.
///     eps (float): Dead band on the slope numerator. Default 1e-9.
///
/// Returns:
///     numpy.ndarray: One sign per position; NaN where a non-finite value is in the window.
#[pyfunction]
#[pyo3(signature = (data, window=5, eps=1e-9))]
pub fn py_slope_sign<'py>(py: Python<'py>, data: ArrayIn<'py>, window: usize, eps: f64) -> Bound<'py, PyArray1<f64>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| crate::helpers::slope_sign_slice(s[0], window, eps));
    out.into_pyarray(py)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRobustZScore>()?;
    m.add_class::<PyExpandingRange>()?;
    m.add_function(wrap_pyfunction!(py_robust_zscore, m)?)?;
    m.add_function(wrap_pyfunction!(py_expanding_range, m)?)?;
    m.add_function(wrap_pyfunction!(py_slope_sign, m)?)?;
    Ok(())
}
