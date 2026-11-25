//! Streaming classes: numerics2.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::numerics::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(NormalDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(NormalDistributionCdf::DEFAULT_MU == 0.0);
    assert!(NormalDistributionCdf::DEFAULT_SIGMA == 1.0);
    assert!(PoissonDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(PoissonDistributionCdf::DEFAULT_THRESHOLD == 5);
    assert!(PoissonDistributionCdf::DEFAULT_LAMBDA_SCALE == 10.0);
    assert!(LogisticSigmoid::DEFAULT_STEEPNESS == 0.5);
    assert!(HyperbolicTangent::DEFAULT_STEEPNESS == 0.5);
    assert!(StudentTDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(StudentTDistributionCdf::DEFAULT_DF == 5.0);
    assert!(WeibullDistributionCdf::DEFAULT_PERIOD == 50);
    assert!(WeibullDistributionCdf::DEFAULT_SHAPE == 2.0);
    assert!(WeibullDistributionCdf::DEFAULT_SCALE == 0.5);
};

stream_class! {
/// Normal distribution CDF (NORMDIST) of the source's z-score over the last `period` values (population standard deviation), shifted by mu and scaled by sigma.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window, 2..=5000.
///     mu (float): Mean shift (finite).
///     sigma (float): Scale, >= 0.01.
///
/// Raises:
///     ValueError: If period is outside 2..=5000, mu is not finite, or sigma is below 0.01 or not finite.
    PyNormdist, "NORMDIST", NormalDistributionCdf;
    (period: usize = 50, mu: f64 = 0.0, sigma: f64 = 1.0) => NormalDistributionCdf::new_checked(period, mu, sigma);
    single;
}

stream_class! {
/// Poisson distribution CDF (POISSONDIST): P(X <= threshold) for the rate lambda = lambda_scale * (position of the source in its min-max range over `period` values).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 2..=5000.
///     threshold (int): Event count k, 0..=1000.
///     lambda_scale (float): Rate scale, >= 0.01.
///
/// Raises:
///     ValueError: If period is outside 2..=5000, threshold is above 1000, or lambda_scale is below 0.01 or not finite.
    PyPoissondist, "POISSONDIST", PoissonDistributionCdf;
    (period: usize = 50, threshold: usize = 5, lambda_scale: f64 = 10.0) => PoissonDistributionCdf::new_checked(period, threshold, lambda_scale);
    single;
}

stream_class! {
/// Rectified linear unit (RELU) of the deviation from the 20-bar simple moving average, split into up = max(0, x - sma) and down = -max(0, sma - x).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(up, down)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid array input.
    PyRelu, "RELU", RectifiedLinearUnit;
    () => RectifiedLinearUnit::new_checked();
    multi [up, down] get [up, down];
}

stream_class! {
/// Logistic function (SIGMOID): 1 / (1 + exp(-steepness * (x - sma200))).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     steepness (float): Steepness k, >= 0.000001.
///
/// Raises:
///     ValueError: If steepness is below 0.000001 or not finite.
    PySigmoid, "SIGMOID", LogisticSigmoid;
    (steepness: f64 = 0.5) => LogisticSigmoid::new_checked(steepness);
    single;
}

stream_class! {
/// Square root transformation (SQRT): sqrt(x) of each value.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid array input.
    PySqrt, "SQRT", SquareRootTransform;
    () => SquareRootTransform::new_checked();
    single;
}

stream_class! {
/// Hyperbolic tangent (TANH): tanh(steepness * (x - sma200)).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     steepness (float): Steepness k, >= 0.1.
///
/// Raises:
///     ValueError: If steepness is below 0.1 or not finite.
    PyTanh, "TANH", HyperbolicTangent;
    (steepness: f64 = 0.5) => HyperbolicTangent::new_checked(steepness);
    single;
}

stream_class! {
/// Student's t distribution CDF (TDIST) of t = 6 * (x - 0.5), where x is the source's position in its min-max range over `period` values.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 1..=5000.
///     df (float): Degrees of freedom, >= 0.1.
///
/// Raises:
///     ValueError: If period is outside 1..=5000, or df is below 0.1 or not finite.
    PyTdist, "TDIST", StudentTDistributionCdf;
    (period: usize = 50, df: f64 = 5.0) => StudentTDistributionCdf::new_checked(period, df);
    single;
}

stream_class! {
/// Weibull distribution CDF (WEIBULLDIST): 1 - exp(-(x / scale)^shape), where x is the source's position in its min-max range over `period` values.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Normalization window, 1..=1000.
///     shape (float): Shape k, >= 0.01.
///     scale (float): Scale lambda, >= 0.01.
///
/// Raises:
///     ValueError: If period is outside 1..=1000, or shape or scale is below 0.01 or not finite.
    PyWeibulldist, "WEIBULLDIST", WeibullDistributionCdf;
    (period: usize = 50, shape: f64 = 2.0, scale: f64 = 0.5) => WeibullDistributionCdf::new_checked(period, shape, scale);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNormdist>()?;
    m.add_class::<PyPoissondist>()?;
    m.add_class::<PyRelu>()?;
    m.add_class::<PySigmoid>()?;
    m.add_class::<PySqrt>()?;
    m.add_class::<PyTanh>()?;
    m.add_class::<PyTdist>()?;
    m.add_class::<PyWeibulldist>()?;
    Ok(())
}
