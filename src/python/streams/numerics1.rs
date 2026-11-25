//! Streaming classes: numerics1.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::numerics::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(RegressionAcceleration::DEFAULT_PERIOD == 14);
    assert!(BetaDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(BetaDistributionCdf::DEFAULT_ALPHA == 2.0);
    assert!(BetaDistributionCdf::DEFAULT_BETA == 2.0);
    assert!(BinomialDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(BinomialDistributionCdf::DEFAULT_TRIALS == 20);
    assert!(BinomialDistributionCdf::DEFAULT_THRESHOLD == 10);
    assert!(ContinuousWaveletTransform::DEFAULT_SCALE == 10.0);
    assert!(ContinuousWaveletTransform::DEFAULT_OMEGA == 6.0);
    assert!(DiscreteWaveletTransform::DEFAULT_LEVELS == 4);
    assert!(DiscreteWaveletTransform::DEFAULT_OUTPUT == 0);
    assert!(ExponentialDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(ExponentialDistributionCdf::DEFAULT_LAMBDA == 3.0);
    assert!(FDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(FDistributionCdf::DEFAULT_D1 == 5.0);
    assert!(FDistributionCdf::DEFAULT_D2 == 5.0);
    assert!(FftDominantCycle::DEFAULT_WINDOW == 64);
    assert!(FftDominantCycle::DEFAULT_MIN_PERIOD == 4);
    assert!(FftDominantCycle::DEFAULT_MAX_PERIOD == 32);
    assert!(GammaDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(GammaDistributionCdf::DEFAULT_SHAPE == 2.0);
    assert!(GammaDistributionCdf::DEFAULT_RATE == 3.0);
    assert!(InverseFftFilter::DEFAULT_WINDOW == 64);
    assert!(InverseFftFilter::DEFAULT_HARMONICS == 5);
    assert!(RegressionJerk::DEFAULT_PERIOD == 14);
    assert!(LinearTransform::DEFAULT_PERIOD == 200);
    assert!(LinearTransform::DEFAULT_SCALE == 2.0);
    assert!(LinearTransform::DEFAULT_OFFSET == 20.0);
    assert!(LogNormalDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(LogNormalDistributionCdf::DEFAULT_MU == 0.0);
    assert!(LogNormalDistributionCdf::DEFAULT_SIGMA == 1.0);
    assert!(SampleStandardScore::DEFAULT_PERIOD == 20);
};

stream_class! {
/// Acceleration (ACCEL): the rolling least-squares slope of the rolling least-squares slope of the source, both over the last `period` bars (all bars so far while fewer exist).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Regression window, 2..=100000.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000.
    PyAccel, "ACCEL", RegressionAcceleration;
    (period: usize = 14) => RegressionAcceleration::new_checked(period);
    single;
}

stream_class! {
/// Beta distribution CDF (BETADIST) of the source's position in its min-max range over the last `period` values: I_x(alpha, beta), in 0..=1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=100000.
///     alpha (float): Left shape, >= 0.01.
///     beta (float): Right shape, >= 0.01.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000, or alpha or beta is below 0.01 or not finite.
    PyBetadist, "BETADIST", BetaDistributionCdf;
    (period: usize = 50, alpha: f64 = 2.0, beta: f64 = 2.0) => BetaDistributionCdf::new_checked(period, alpha, beta);
    single;
}

stream_class! {
/// Binomial distribution CDF (BINOMDIST): the source's position p in its min-max range over the last `period` values, read as a success rate; P(X <= threshold) for `trials` trials.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=100000.
///     trials (int): Number of trials n, 1..=100000.
///     threshold (int): k in P(X <= k), 0..=100000.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyBinomdist, "BINOMDIST", BinomialDistributionCdf;
    (period: usize = 50, trials: usize = 20, threshold: usize = 10) => BinomialDistributionCdf::new_checked(period, trials, threshold);
    single;
}

stream_class! {
/// Continuous wavelet transform (CWT): the magnitude of the source convolved with a trailing Morlet wavelet at one scale, divided by sqrt(scale).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     scale (float): Wavelet scale, 0.5..=200.
///     omega (float): Morlet central frequency, 1..=20.
///
/// Raises:
///     ValueError: If scale or omega is out of range or NaN.
    PyCwt, "CWT", ContinuousWaveletTransform;
    (scale: f64 = 10.0, omega: f64 = 6.0) => ContinuousWaveletTransform::new_checked(scale, omega);
    single;
}

stream_class! {
/// Discrete wavelet transform (DWT): a trailing Haar decomposition; the smooth trend at the deepest level (output 0) or the detail at one level (output 1..=levels).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     levels (int): Decomposition levels, 1..=8.
///     output (int): 0 for the trend, else the detail level, <= levels.
///
/// Raises:
///     ValueError: If levels is outside 1..=8 or output is above levels.
    PyDwt, "DWT", DiscreteWaveletTransform;
    (levels: usize = 4, output: usize = 0) => DiscreteWaveletTransform::new_checked(levels, output);
    single;
}

stream_class! {
/// Exponential transformation (EXP): e^x of each value.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
    PyExp, "EXP", ExponentialTransform;
    () => ExponentialTransform::new_checked();
    single;
}

stream_class! {
/// Exponential distribution CDF (EXPDIST) of the source's position x in its min-max range over the last `period` values: 1 - exp(-lambda * x).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=5000.
///     lambda_ (float): Rate, >= 0.01.
///
/// Raises:
///     ValueError: If period is outside 2..=5000 or lambda_ is below 0.01 or not finite.
    PyExpdist, "EXPDIST", ExponentialDistributionCdf;
    (period: usize = 50, lambda_: f64 = 3.0) => ExponentialDistributionCdf::new_checked(period, lambda_);
    single;
}

stream_class! {
/// F distribution CDF (FDIST) of the source's position x in its min-max range over the last `period` values, read as an F statistic with d1 and d2 degrees of freedom.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=100000.
///     d1 (float): Numerator degrees of freedom, >= 0.1.
///     d2 (float): Denominator degrees of freedom, >= 0.1.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000, or d1 or d2 is below 0.1 or not finite.
    PyFdist, "FDIST", FDistributionCdf;
    (period: usize = 50, d1: f64 = 5.0, d2: f64 = 5.0) => FDistributionCdf::new_checked(period, d1, d2);
    single;
}

stream_class! {
/// FFT dominant cycle (FFT): the strongest cycle length in bars in the last `window` values (Hann window, radix-2 FFT, parabolic peak refinement), clamped to min_period..=max_period.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     window (int): 32, 64 or 128.
///     min_period (int): Shortest cycle, 2..=64 and <= max_period.
///     max_period (int): Longest cycle, 4..=64 and <= window / 2.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyFft, "FFT", FftDominantCycle;
    (window: usize = 64, min_period: usize = 4, max_period: usize = 32) => FftDominantCycle::new_checked(window, min_period, max_period);
    single;
}

stream_class! {
/// Gamma distribution CDF (GAMMADIST) of the source's position x in its min-max range over the last `period` values: P(shape, rate * x).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=100000.
///     shape (float): Shape alpha, >= 0.01.
///     rate (float): Rate beta, >= 0.01.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000, or shape or rate is below 0.01 or not finite.
    PyGammadist, "GAMMADIST", GammaDistributionCdf;
    (period: usize = 50, shape: f64 = 2.0, rate: f64 = 3.0) => GammaDistributionCdf::new_checked(period, shape, rate);
    single;
}

stream_class! {
/// Inverse-FFT low-pass (IFFT): the series rebuilt from the DC term and the lowest `harmonics` frequencies of a Hann-windowed transform of the last `window` values.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     window (int): 32, 64 or 128.
///     harmonics (int): Frequencies kept, 1..=min(32, window / 2).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyIfft, "IFFT", InverseFftFilter;
    (window: usize = 64, harmonics: usize = 5) => InverseFftFilter::new_checked(window, harmonics);
    single;
}

stream_class! {
/// Jerk (JERK, also called jolt): three chained rolling least-squares slopes (slope of the slope of the slope) over the last `period` bars.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Regression window, 2..=100000.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000.
    PyJerk, "JERK", RegressionJerk;
    (period: usize = 14) => RegressionJerk::new_checked(period);
    single;
}

stream_class! {
/// Linear transformation (LINEAR) about the moving average: scale * (x - sma) + sma + offset, with sma the mean of the last `period` values.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Averaging window, 1..=100000.
///     scale (float): Scale a (any finite value).
///     offset (float): Offset b (any finite value).
///
/// Raises:
///     ValueError: If period is 0 or above 100000, or scale or offset is not finite.
    PyLinear, "LINEAR", LinearTransform;
    (period: usize = 200, scale: f64 = 2.0, offset: f64 = 20.0) => LinearTransform::new_checked(period, scale, offset);
    single;
}

stream_class! {
/// Logarithmic transformation (LOG): the natural logarithm of each value.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
    PyLog, "LOG", LogarithmicTransform;
    () => LogarithmicTransform::new_checked();
    single;
}

stream_class! {
/// Log-normal distribution CDF (LOGNORMDIST) of the source's position x in its min-max range over the last `period` values: Phi((ln(x) - mu) / sigma).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=5000.
///     mu (float): Location (mean of ln x).
///     sigma (float): Scale (standard deviation of ln x), >= 0.01.
///
/// Raises:
///     ValueError: If period is outside 2..=5000, mu is not finite, or sigma is below 0.01 or not finite.
    PyLognormdist, "LOGNORMDIST", LogNormalDistributionCdf;
    (period: usize = 50, mu: f64 = 0.0, sigma: f64 = 1.0) => LogNormalDistributionCdf::new_checked(period, mu, sigma);
    single;
}

stream_class! {
/// Standardization (STANDARDIZE): the z-score of each value against the last `period` values, using the sample standard deviation.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window, 2..=100000.
///
/// Raises:
///     ValueError: If period is below 2 or above 100000.
    PyStandardize, "STANDARDIZE", SampleStandardScore;
    (period: usize = 20) => SampleStandardScore::new_checked(period);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAccel>()?;
    m.add_class::<PyBetadist>()?;
    m.add_class::<PyBinomdist>()?;
    m.add_class::<PyCwt>()?;
    m.add_class::<PyDwt>()?;
    m.add_class::<PyExp>()?;
    m.add_class::<PyExpdist>()?;
    m.add_class::<PyFdist>()?;
    m.add_class::<PyFft>()?;
    m.add_class::<PyGammadist>()?;
    m.add_class::<PyIfft>()?;
    m.add_class::<PyJerk>()?;
    m.add_class::<PyLinear>()?;
    m.add_class::<PyLog>()?;
    m.add_class::<PyLognormdist>()?;
    m.add_class::<PyStandardize>()?;
    Ok(())
}
