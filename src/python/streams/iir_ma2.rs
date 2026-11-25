//! Streaming classes: iir_ma2.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::average::iir_extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(MAMA::DEFAULT_FAST_LIMIT == 0.5);
    assert!(MAMA::DEFAULT_SLOW_LIMIT == 0.05);
    assert!(REMA::DEFAULT_PERIOD == 10);
    assert!(REMA::DEFAULT_LAMBDA == 0.5);
    assert!(RGMA::DEFAULT_PERIOD == 10);
    assert!(RGMA::DEFAULT_PASSES == 3);
};

stream_class! {
/// MESA Adaptive Moving Average (MAMA) and its following average (FAMA).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, fama)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     fast_limit (float): Upper bound on the smoothing factor, in 0.01..=0.99.
///     slow_limit (float): Lower bound on the smoothing factor, in 0.001..=0.5 and at most fast_limit.
///
/// Raises:
///     ValueError: If a limit is out of range or slow_limit > fast_limit.
    PyMama, "MAMA", MAMA;
    (fast_limit: f64 = 0.5, slow_limit: f64 = 0.05) => MAMA::new_checked(fast_limit, slow_limit);
    multi [value, fama] get [fama];
}

stream_class! {
/// McNicholl Moving Average (MCNMA): 2 * TEMA - TEMA(TEMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Smoothing period (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyMcnma, "MCNMA", MCNMA;
    (period: usize = 14) => MCNMA::new_checked(period);
    single;
}

stream_class! {
/// Natural Moving Average (NMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback of the volatility weighting (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyNma, "NMA", NMA;
    (period: usize = 40) => NMA::new_checked(period);
    single;
}

stream_class! {
/// Quadruple Exponential Moving Average (QEMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Smoothing period of the first stage (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyQema, "QEMA", QEMA;
    (period: usize = 20) => QEMA::new_checked(period);
    single;
}

stream_class! {
/// Regularized Exponential Moving Average (REMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): EMA period (>= 1).
///     lambda_ (float): Regularization weight in 0..=1 (1 = plain EMA step).
///
/// Raises:
///     ValueError: If period is 0 or lambda_ is outside 0..=1.
    PyRema, "REMA", REMA;
    (period: usize = 10, lambda_: f64 = 0.5) => REMA::new_checked(period, lambda_);
    single;
}

stream_class! {
/// Recursive Gaussian Moving Average (RGMA): a cascade of EMA passes.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Overall smoothing period (>= 1).
///     passes (int): Number of cascaded passes, 1..=10.
///
/// Raises:
///     ValueError: If period is 0 or passes is outside 1..=10.
    PyRgma, "RGMA", RGMA;
    (period: usize = 10, passes: usize = 3) => RGMA::new_checked(period, passes);
    single;
}

stream_class! {
/// Zero-Lag Triple Exponential Moving Average (ZLTEMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Smoothing period (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyZltema, "ZLTEMA", ZLTEMA;
    (period: usize = 10) => ZLTEMA::new_checked(period);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMama>()?;
    m.add_class::<PyMcnma>()?;
    m.add_class::<PyNma>()?;
    m.add_class::<PyQema>()?;
    m.add_class::<PyRema>()?;
    m.add_class::<PyRgma>()?;
    m.add_class::<PyZltema>()?;
    Ok(())
}
