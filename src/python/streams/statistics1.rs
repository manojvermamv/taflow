//! Streaming classes: statistics1.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::statistics::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(ENTROPY::DEFAULT_LENGTH == 14);
    assert!(GEOMEAN::DEFAULT_LENGTH == 14);
    assert!(HARMEAN::DEFAULT_LENGTH == 14);
    assert!(HURST::DEFAULT_LENGTH == 100);
    assert!(IQR::DEFAULT_LENGTH == 20);
    assert!(JB::DEFAULT_LENGTH == 20);
    assert!(KURTOSIS::DEFAULT_PERIOD == 14);
    assert!(MODE_EXACT::DEFAULT_LENGTH == 14);
};

stream_class! {
/// Cumulative Moving Average (CMA): the mean of every value so far (also the cumulative mean).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (kept for uniformity).
    PyCma, "CMA", CMA;
    () => CMA::new_checked();
    single;
}

stream_class! {
/// Normalised Shannon entropy of the window, from 0 to 1 (bins span the all-time range).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If length is 0.
    PyEntropy, "ENTROPY", ENTROPY;
    (length: usize = 14) => ENTROPY::new_checked(length);
    single;
}

stream_class! {
/// Rolling geometric mean of the positive values in the window.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If length is 0.
    PyGeomean, "GEOMEAN", GEOMEAN;
    (length: usize = 14) => GEOMEAN::new_checked(length);
    single;
}

stream_class! {
/// Rolling harmonic mean of the positive values in the window.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If length is 0.
    PyHarmean, "HARMEAN", HARMEAN;
    (length: usize = 14) => HARMEAN::new_checked(length);
    single;
}

stream_class! {
/// Hurst exponent by rescaled-range analysis of log returns (about 0.5 = random walk).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Lookback, 20..=500. The cost per value grows with its square.
///
/// Raises:
///     ValueError: If length is out of range.
    PyHurst, "HURST", HURST;
    (length: usize = 100) => HURST::new_checked(length);
    single;
}

stream_class! {
/// Interquartile range: 75th minus 25th percentile (linear interpolation) of the window.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 2.
///
/// Raises:
///     ValueError: If length is below 2.
    PyIqr, "IQR", IQR;
    (length: usize = 20) => IQR::new_checked(length);
    single;
}

stream_class! {
/// Jarque-Bera normality statistic of the window: length / 6 * (S^2 + K^2 / 4).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, 10..=200.
///
/// Raises:
///     ValueError: If length is out of range.
    PyJb, "JB", JB;
    (length: usize = 20) => JB::new_checked(length);
    single;
}

stream_class! {
/// Rolling excess kurtosis (0 for a normal distribution, 0 for a flat window).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, at least 4.
///
/// Raises:
///     ValueError: If period is below 4.
    PyKurtosis, "KURTOSIS", KURTOSIS;
    (period: usize = 14) => KURTOSIS::new_checked(period);
    single;
}

stream_class! {
/// Rolling mode by exact value: the most frequent value in the window (ties go to the most recent value). Unlike py_mode, values are not binned.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If length is 0.
    PyModeExact, "MODE_EXACT", MODE_EXACT;
    (length: usize = 14) => MODE_EXACT::new_checked(length);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCma>()?;
    m.add_class::<PyEntropy>()?;
    m.add_class::<PyGeomean>()?;
    m.add_class::<PyHarmean>()?;
    m.add_class::<PyHurst>()?;
    m.add_class::<PyIqr>()?;
    m.add_class::<PyJb>()?;
    m.add_class::<PyKurtosis>()?;
    m.add_class::<PyModeExact>()?;
    Ok(())
}
