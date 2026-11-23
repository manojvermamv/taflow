#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::numerics::extra::*;
use crate::python::{as_f64, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(RegressionAcceleration::DEFAULT_PERIOD == 14);
    assert!(RegressionJerk::DEFAULT_PERIOD == 14);
    assert!(BetaDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(BetaDistributionCdf::DEFAULT_ALPHA == 2.0);
    assert!(BetaDistributionCdf::DEFAULT_BETA == 2.0);
    assert!(BinomialDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(BinomialDistributionCdf::DEFAULT_TRIALS == 20);
    assert!(BinomialDistributionCdf::DEFAULT_THRESHOLD == 10);
    assert!(ExponentialDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(ExponentialDistributionCdf::DEFAULT_LAMBDA == 3.0);
    assert!(FDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(FDistributionCdf::DEFAULT_D1 == 5.0);
    assert!(FDistributionCdf::DEFAULT_D2 == 5.0);
    assert!(GammaDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(GammaDistributionCdf::DEFAULT_SHAPE == 2.0);
    assert!(GammaDistributionCdf::DEFAULT_RATE == 3.0);
    assert!(LogNormalDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(LogNormalDistributionCdf::DEFAULT_MU == 0.0);
    assert!(LogNormalDistributionCdf::DEFAULT_SIGMA == 1.0);
    assert!(LinearTransform::DEFAULT_PERIOD == 200);
    assert!(LinearTransform::DEFAULT_SCALE == 2.0);
    assert!(LinearTransform::DEFAULT_OFFSET == 20.0);
    assert!(FftDominantCycle::DEFAULT_WINDOW == 64);
    assert!(FftDominantCycle::DEFAULT_MIN_PERIOD == 4);
    assert!(FftDominantCycle::DEFAULT_MAX_PERIOD == 32);
    assert!(InverseFftFilter::DEFAULT_WINDOW == 64);
    assert!(InverseFftFilter::DEFAULT_HARMONICS == 5);
    assert!(ContinuousWaveletTransform::DEFAULT_SCALE == 10.0);
    assert!(ContinuousWaveletTransform::DEFAULT_OMEGA == 6.0);
    assert!(DiscreteWaveletTransform::DEFAULT_LEVELS == 4);
    assert!(DiscreteWaveletTransform::DEFAULT_OUTPUT == 0);
    assert!(SampleStandardScore::DEFAULT_PERIOD == 20);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

/// Acceleration (ACCEL): the rolling least-squares slope of the rolling least-squares slope
/// of the source, both over the last `period` bars (all bars so far while fewer exist).
///
/// Args:
///     data (array-like): Source values.
///     period (int): Regression window, 2..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first 2 values and where the input is
///     not finite.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_accel<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    Ok(RegressionAcceleration::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Jerk (JERK, also called jolt): three chained rolling least-squares slopes (slope of the
/// slope of the slope) over the last `period` bars.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Regression window, 2..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first 3 values and where the input is
///     not finite.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_jerk<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    Ok(RegressionJerk::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

/// Two-argument arctangent (ATAN2): the angle in radians of each point (x, y), from -pi to
/// pi. A common choice is y = high - low and x = (high + low) / 2.
///
/// Args:
///     y (array-like): Vertical operand.
///     x (array-like): Horizontal operand.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where both values are 0 or either is not
///     finite.
///
/// Raises:
///     ValueError: If y and x differ in length.
#[pyfunction]
#[pyo3(signature = (y, x))]
pub fn py_atan2<'py>(py: Python<'py>, y: ArrayIn<'py>, x: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let (y, x) = (as_f64(&y), as_f64(&x));
    check_same_len(&[y.len(), x.len()])?;
    Ok(TwoArgumentArctangent::compute_pair(&y, &x)?.into_pyarray_bound(py))
}

/// Beta distribution CDF (BETADIST) of the source's position in its min-max range over the
/// last `period` values: I_x(alpha, beta), in 0..=1.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=100000.
///     alpha (float): Left shape, >= 0.01.
///     beta (float): Right shape, >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000, or alpha or beta is below 0.01 or
///     not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, alpha=2.0, beta=2.0))]
pub fn py_betadist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, alpha: f64, beta: f64) -> PyResult<Arr<'py>> {
    Ok(BetaDistributionCdf::compute_slice(&as_f64(&data), period, alpha, beta)?.into_pyarray_bound(py))
}

/// Binomial distribution CDF (BINOMDIST): the source's position p in its min-max range over
/// the last `period` values, read as a success rate; P(X <= threshold) for `trials` trials.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=100000.
///     trials (int): Number of trials n, 1..=100000.
///     threshold (int): k in P(X <= k), 0..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..=1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=50, trials=20, threshold=10))]
pub fn py_binomdist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, trials: usize, threshold: usize) -> PyResult<Arr<'py>> {
    Ok(BinomialDistributionCdf::compute_slice(&as_f64(&data), period, trials, threshold)?.into_pyarray_bound(py))
}

/// Exponential distribution CDF (EXPDIST) of the source's position x in its min-max range
/// over the last `period` values: 1 - exp(-lambda * x).
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=5000.
///     lambda_ (float): Rate, >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is outside 2..=5000 or lambda_ is below 0.01 or not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, lambda_=3.0))]
pub fn py_expdist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, lambda_: f64) -> PyResult<Arr<'py>> {
    Ok(ExponentialDistributionCdf::compute_slice(&as_f64(&data), period, lambda_)?.into_pyarray_bound(py))
}

/// F distribution CDF (FDIST) of the source's position x in its min-max range over the last
/// `period` values, read as an F statistic with d1 and d2 degrees of freedom.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=100000.
///     d1 (float): Numerator degrees of freedom, >= 0.1.
///     d2 (float): Denominator degrees of freedom, >= 0.1.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..=1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000, or d1 or d2 is below 0.1 or not
///     finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, d1=5.0, d2=5.0))]
pub fn py_fdist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, d1: f64, d2: f64) -> PyResult<Arr<'py>> {
    Ok(FDistributionCdf::compute_slice(&as_f64(&data), period, d1, d2)?.into_pyarray_bound(py))
}

/// Gamma distribution CDF (GAMMADIST) of the source's position x in its min-max range over
/// the last `period` values: P(shape, rate * x).
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=100000.
///     shape (float): Shape alpha, >= 0.01.
///     rate (float): Rate beta, >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..=1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000, or shape or rate is below 0.01 or
///     not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, shape=2.0, rate=3.0))]
pub fn py_gammadist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, shape: f64, rate: f64) -> PyResult<Arr<'py>> {
    Ok(GammaDistributionCdf::compute_slice(&as_f64(&data), period, shape, rate)?.into_pyarray_bound(py))
}

/// Log-normal distribution CDF (LOGNORMDIST) of the source's position x in its min-max
/// range over the last `period` values: Phi((ln(x) - mu) / sigma).
///
/// Args:
///     data (array-like): Source values.
///     period (int): Normalization window, 2..=5000.
///     mu (float): Location (mean of ln x).
///     sigma (float): Scale (standard deviation of ln x), >= 0.01.
///
/// Returns:
///     numpy.ndarray: One value per input, in 0..1; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is outside 2..=5000, mu is not finite, or sigma is below 0.01
///     or not finite.
#[pyfunction]
#[pyo3(signature = (data, period=50, mu=0.0, sigma=1.0))]
pub fn py_lognormdist<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, mu: f64, sigma: f64) -> PyResult<Arr<'py>> {
    Ok(LogNormalDistributionCdf::compute_slice(&as_f64(&data), period, mu, sigma)?.into_pyarray_bound(py))
}

/// Exponential transformation (EXP): e^x of each value.
///
/// Args:
///     data (array-like): Source values.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where e^x overflows or the input is not
///     finite.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_exp<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    Ok(ExponentialTransform::compute_slice(&as_f64(&data))?.into_pyarray_bound(py))
}

/// Logarithmic transformation (LOG): the natural logarithm of each value.
///
/// Args:
///     data (array-like): Source values.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the value is <= 0 or not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_log<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    Ok(LogarithmicTransform::compute_slice(&as_f64(&data))?.into_pyarray_bound(py))
}

/// Linear transformation (LINEAR) about the moving average:
/// scale * (x - sma) + sma + offset, with sma the mean of the last `period` values.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Averaging window, 1..=100000.
///     scale (float): Scale a (any finite value).
///     offset (float): Offset b (any finite value).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0 or above 100000, or scale or offset is not finite.
#[pyfunction]
#[pyo3(signature = (data, period=200, scale=2.0, offset=20.0))]
pub fn py_linear<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, scale: f64, offset: f64) -> PyResult<Arr<'py>> {
    Ok(LinearTransform::compute_slice(&as_f64(&data), period, scale, offset)?.into_pyarray_bound(py))
}

/// FFT dominant cycle (FFT): the strongest cycle length in bars in the last `window` values
/// (Hann window, radix-2 FFT, parabolic peak refinement), clamped to
/// min_period..=max_period.
///
/// Args:
///     data (array-like): Source values.
///     window (int): 32, 64 or 128.
///     min_period (int): Shortest cycle, 2..=64 and <= max_period.
///     max_period (int): Longest cycle, 4..=64 and <= window / 2.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first `window` values and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, window=64, min_period=4, max_period=32))]
pub fn py_fft<'py>(py: Python<'py>, data: ArrayIn<'py>, window: usize, min_period: usize, max_period: usize) -> PyResult<Arr<'py>> {
    Ok(FftDominantCycle::compute_slice(&as_f64(&data), window, min_period, max_period)?.into_pyarray_bound(py))
}

/// Inverse-FFT low-pass (IFFT): the series rebuilt from the DC term and the lowest
/// `harmonics` frequencies of a Hann-windowed transform of the last `window` values.
///
/// Args:
///     data (array-like): Source values.
///     window (int): 32, 64 or 128.
///     harmonics (int): Frequencies kept, 1..=min(32, window / 2).
///
/// Returns:
///     numpy.ndarray: One value per input (missing history counts as 0); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, window=64, harmonics=5))]
pub fn py_ifft<'py>(py: Python<'py>, data: ArrayIn<'py>, window: usize, harmonics: usize) -> PyResult<Arr<'py>> {
    Ok(InverseFftFilter::compute_slice(&as_f64(&data), window, harmonics)?.into_pyarray_bound(py))
}

/// Continuous wavelet transform (CWT): the magnitude of the source convolved with a trailing
/// Morlet wavelet at one scale, divided by sqrt(scale).
///
/// Args:
///     data (array-like): Source values.
///     scale (float): Wavelet scale, 0.5..=200.
///     omega (float): Morlet central frequency, 1..=20.
///
/// Returns:
///     numpy.ndarray: One value per input (missing history counts as 0); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If scale or omega is out of range or NaN.
#[pyfunction]
#[pyo3(signature = (data, scale=10.0, omega=6.0))]
pub fn py_cwt<'py>(py: Python<'py>, data: ArrayIn<'py>, scale: f64, omega: f64) -> PyResult<Arr<'py>> {
    Ok(ContinuousWaveletTransform::compute_slice(&as_f64(&data), scale, omega)?.into_pyarray_bound(py))
}

/// Discrete wavelet transform (DWT): a trailing Haar decomposition; the smooth trend at
/// the deepest level (output 0) or the detail at one level (output 1..=levels).
///
/// Args:
///     data (array-like): Source values.
///     levels (int): Decomposition levels, 1..=8.
///     output (int): 0 for the trend, else the detail level, <= levels.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If levels is outside 1..=8 or output is above levels.
#[pyfunction]
#[pyo3(signature = (data, levels=4, output=0))]
pub fn py_dwt<'py>(py: Python<'py>, data: ArrayIn<'py>, levels: usize, output: usize) -> PyResult<Arr<'py>> {
    Ok(DiscreteWaveletTransform::compute_slice(&as_f64(&data), levels, output)?.into_pyarray_bound(py))
}

/// Standardization (STANDARDIZE): the z-score of each value against the last `period`
/// values, using the sample standard deviation.
///
/// Args:
///     data (array-like): Source values.
///     period (int): Window, 2..=100000.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first value and where the input is
///     not finite.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000.
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_standardize<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    Ok(SampleStandardScore::compute_slice(&as_f64(&data), period)?.into_pyarray_bound(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_accel, m)?)?;
    m.add_function(wrap_pyfunction!(py_jerk, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan2, m)?)?;
    m.add_function(wrap_pyfunction!(py_betadist, m)?)?;
    m.add_function(wrap_pyfunction!(py_binomdist, m)?)?;
    m.add_function(wrap_pyfunction!(py_expdist, m)?)?;
    m.add_function(wrap_pyfunction!(py_fdist, m)?)?;
    m.add_function(wrap_pyfunction!(py_gammadist, m)?)?;
    m.add_function(wrap_pyfunction!(py_lognormdist, m)?)?;
    m.add_function(wrap_pyfunction!(py_exp, m)?)?;
    m.add_function(wrap_pyfunction!(py_log, m)?)?;
    m.add_function(wrap_pyfunction!(py_linear, m)?)?;
    m.add_function(wrap_pyfunction!(py_fft, m)?)?;
    m.add_function(wrap_pyfunction!(py_ifft, m)?)?;
    m.add_function(wrap_pyfunction!(py_cwt, m)?)?;
    m.add_function(wrap_pyfunction!(py_dwt, m)?)?;
    m.add_function(wrap_pyfunction!(py_standardize, m)?)?;
    Ok(())
}
