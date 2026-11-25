//! Streaming classes: statistics2.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::statistics::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(MEANDEV::DEFAULT_PERIOD == 14);
    assert!(PERCENTILE::DEFAULT_LENGTH == 14);
    assert!(PERCENTILE::DEFAULT_PERCENTILE == 25.0);
    assert!(POLYFIT::DEFAULT_PERIOD == 20);
    assert!(POLYFIT::DEFAULT_DEGREE == 2);
    assert!(SKEW::DEFAULT_LENGTH == 20);
    assert!(STDERR::DEFAULT_PERIOD == 14);
    assert!(SUM::DEFAULT_LENGTH == 14);
    assert!(THEIL::DEFAULT_LENGTH == 14);
    assert!(TRIM::DEFAULT_PERIOD == 20);
    assert!(TRIM::DEFAULT_TRIM_PCT == 10);
    assert!(WINS::DEFAULT_PERIOD == 20);
    assert!(WINS::DEFAULT_WIN_PCT == 10);
    assert!(ZTEST::DEFAULT_PERIOD == 30);
    assert!(ZTEST::DEFAULT_MU0 == 0.0);
};

stream_class! {
/// Rolling mean absolute deviation: the average distance of the window values from their mean.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If period is 0.
    PyMeandev, "MEANDEV", MEANDEV;
    (period: usize = 14) => MEANDEV::new_checked(period);
    single;
}

stream_class! {
/// Rolling percentile of the window with linear interpolation (50 = median). For a quantile level q (0 to 1), pass percentile=100*q.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///     percentile (float): Percentile, 0 to 100.
///
/// Raises:
///     ValueError: If length is 0 or percentile is outside 0..=100.
    PyPercentile, "PERCENTILE", PERCENTILE;
    (length: usize = 14, percentile: f64 = 25.0) => PERCENTILE::new_checked(length, percentile);
    single;
}

stream_class! {
/// Rolling polynomial fit: a least-squares polynomial through the window, evaluated at the newest value.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, 2..=1000.
///     degree (int): Polynomial degree, 1..=6 and at most period - 2.
///
/// Raises:
///     ValueError: If period or degree is out of range.
    PyPolyfit, "POLYFIT", POLYFIT;
    (period: usize = 20, degree: usize = 2) => POLYFIT::new_checked(period, degree);
    single;
}

stream_class! {
/// Rolling skewness (O(1) approximation: deviations are taken against the mean at the time each value arrived). 0 for a flat window.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 3.
///
/// Raises:
///     ValueError: If length is below 3.
    PySkew, "SKEW", SKEW;
    (length: usize = 20) => SKEW::new_checked(length);
    single;
}

stream_class! {
/// Standard error of a rolling linear regression: sqrt(SSR / (n - 2)).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, 3..=1000.
///
/// Raises:
///     ValueError: If period is out of range.
    PyStderr, "STDERR", STDERR;
    (period: usize = 14) => STDERR::new_checked(period);
    single;
}

stream_class! {
/// Rolling sum of the window, with compensated (Kahan-Babuska) summation.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If length is 0.
    PySum, "SUM", SUM;
    (length: usize = 14) => SUM::new_checked(length);
    single;
}

stream_class! {
/// Theil T index of the positive values in the window (0 = all equal).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, at least 1.
///
/// Raises:
///     ValueError: If length is 0.
    PyTheil, "THEIL", THEIL;
    (length: usize = 14) => THEIL::new_checked(length);
    single;
}

stream_class! {
/// Trimmed mean moving average: the window is sorted, trim_pct percent is dropped from each tail, and the rest is averaged. Until the window is full it is padded with zeros.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, at least 3.
///     trim_pct (int): Percentage dropped from each tail, 0..=49.
///
/// Raises:
///     ValueError: If period is below 3 or trim_pct above 49.
    PyTrim, "TRIM", TRIM;
    (period: usize = 20, trim_pct: usize = 10) => TRIM::new_checked(period, trim_pct);
    single;
}

stream_class! {
/// Winsorized mean moving average: win_pct percent at each tail of the sorted window is replaced by the nearest kept value, then the window is averaged.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, at least 3.
///     win_pct (int): Percentage pulled in at each tail, 0..=49.
///
/// Raises:
///     ValueError: If period is below 3 or win_pct above 49.
    PyWins, "WINS", WINS;
    (period: usize = 20, win_pct: usize = 10) => WINS::new_checked(period, win_pct);
    single;
}

stream_class! {
/// One-sample t-statistic of the window mean against mu0 (Bessel-corrected).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length, 2..=5000.
///     mu0 (float): Hypothesised mean.
///
/// Raises:
///     ValueError: If period is out of range or mu0 is not finite.
    PyZtest, "ZTEST", ZTEST;
    (period: usize = 30, mu0: f64 = 0.0) => ZTEST::new_checked(period, mu0);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMeandev>()?;
    m.add_class::<PyPercentile>()?;
    m.add_class::<PyPolyfit>()?;
    m.add_class::<PySkew>()?;
    m.add_class::<PyStderr>()?;
    m.add_class::<PySum>()?;
    m.add_class::<PyTheil>()?;
    m.add_class::<PyTrim>()?;
    m.add_class::<PyWins>()?;
    m.add_class::<PyZtest>()?;
    Ok(())
}
