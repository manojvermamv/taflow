//! Streaming classes: trend.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::trend::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(AMAT::DEFAULT_FAST == 10);
    assert!(AMAT::DEFAULT_SLOW == 50);
    assert!(PFE::DEFAULT_PERIOD == 10);
    assert!(PFE::DEFAULT_SMOOTH == 5);
    assert!(RAVI::DEFAULT_SHORT_PERIOD == 7);
    assert!(RAVI::DEFAULT_LONG_PERIOD == 65);
    assert!(TTM::DEFAULT_PERIOD == 6);
    assert!(VHF::DEFAULT_PERIOD == 28);
};

stream_class! {
/// Archer Moving Averages Trends (AMAT): trend state and spread of a fast and a slow EMA.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(trend, strength)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     fast (int): Fast EMA period (>= 1).
///     slow (int): Slow EMA period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example slow 1).
    PyAmat, "AMAT", AMAT;
    (fast: usize = 10, slow: usize = 50) => AMAT::new_checked(fast, slow);
    multi [trend, strength] get [trend, strength];
}

stream_class! {
/// Hilbert Transform Trend Mode (HT_TRENDMODE): 1.0 in trend mode, 0.0 in cycle mode.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
    PyHtTrendmode, "HT_TRENDMODE", HT_TRENDMODE;
    () => HT_TRENDMODE::new_checked();
    single;
}

stream_class! {
/// Polarized Fractal Efficiency (PFE).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback (2 to 200).
///     smooth (int): EMA smoothing period (1 to 100).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
    PyPfe, "PFE", PFE;
    (period: usize = 10, smooth: usize = 5) => PFE::new_checked(period, smooth);
    single;
}

stream_class! {
/// Chande Range Action Verification Index (RAVI): |SMA(short) - SMA(long)| / |SMA(long)| * 100.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     short_period (int): Fast SMA period (>= 1, below long_period).
///     long_period (int): Slow SMA period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example short_period >= long_period).
    PyRavi, "RAVI", RAVI;
    (short_period: usize = 7, long_period: usize = 65) => RAVI::new_checked(short_period, long_period);
    single;
}

stream_class! {
/// TTM Trend: an EMA with its slope sign and a band sized by the slope.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, upper, lower, trend)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA period (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyTtm, "TTM", TTM;
    (period: usize = 6) => TTM::new_checked(period);
    multi [value, upper, lower, trend] get [upper, lower, trend];
}

stream_class! {
/// Vertical Horizontal Filter (VHF): (highest - lowest) / sum of absolute changes.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Number of changes in the window (>= 2).
///
/// Raises:
///     ValueError: If period is below 2.
    PyVhf, "VHF", VHF;
    (period: usize = 28) => VHF::new_checked(period);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAmat>()?;
    m.add_class::<PyHtTrendmode>()?;
    m.add_class::<PyPfe>()?;
    m.add_class::<PyRavi>()?;
    m.add_class::<PyTtm>()?;
    m.add_class::<PyVhf>()?;
    Ok(())
}
