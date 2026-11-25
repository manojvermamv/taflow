//! Streaming classes: basic.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(AbsolutePriceOscillator::DEFAULT_FAST == 12);
    assert!(AbsolutePriceOscillator::DEFAULT_SLOW == 26);
    assert!(ChandeMomentumOscillator::DEFAULT_PERIOD == 14);
    assert!(PercentagePriceOscillator::DEFAULT_FAST == 12);
    assert!(PercentagePriceOscillator::DEFAULT_SLOW == 26);
    assert!(PercentagePriceOscillator::DEFAULT_SIGNAL == 9);
    assert!(VariableIndexDynamicAverage::DEFAULT_PERIOD == 14);
    assert!(VariableIndexDynamicAverage::DEFAULT_ALPHA == 0.2);
    assert!(VolumeOscillator::DEFAULT_SHORT == 5);
    assert!(VolumeOscillator::DEFAULT_LONG == 10);
    assert!(VolumeRateOfChange::DEFAULT_PERIOD == 25);
    assert!(RelativeVolume::DEFAULT_PERIOD == 20);
};

stream_class! {
/// Absolute Price Oscillator.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     fast_period (int): Parameter of the indicator.
///     slow_period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyApo, "APO", AbsolutePriceOscillator;
    (fast_period: usize = 12, slow_period: usize = 26) => AbsolutePriceOscillator::new_checked(fast_period, slow_period);
    single;
}

stream_class! {
/// Chande Momentum Oscillator.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyCmo, "CMO", ChandeMomentumOscillator;
    (period: usize = 14) => ChandeMomentumOscillator::new_checked(period);
    single;
}

stream_class! {
/// Percentage Price Oscillator.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(ppo, signal, histogram)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// The `ppo` output is available before `initialized` is true (the signal and the histogram need more bars).
///
/// Args:
///     fast_period (int): Parameter of the indicator.
///     slow_period (int): Parameter of the indicator.
///     signal_period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyPpo, "PPO", PercentagePriceOscillator;
    (fast_period: usize = 12, slow_period: usize = 26, signal_period: usize = 9) => PercentagePriceOscillator::new_checked(fast_period, slow_period, signal_period);
    multi [ppo, signal, histogram] get [ppo, signal, histogram];
}

stream_class! {
/// Variable Index Dynamic Average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///     alpha (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyVidya, "VIDYA", VariableIndexDynamicAverage;
    (period: usize = 14, alpha: f64 = 0.2) => VariableIndexDynamicAverage::new_checked(period, alpha);
    single;
}

stream_class! {
/// Volume Oscillator.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     short_length (int): Parameter of the indicator.
///     long_length (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyVolosc, "VOLOSC", VolumeOscillator;
    (short_length: usize = 5, long_length: usize = 10) => VolumeOscillator::new_checked(short_length, long_length);
    single;
}

stream_class! {
/// Volume Rate Of Change.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyVroc, "VROC", VolumeRateOfChange;
    (period: usize = 25) => VolumeRateOfChange::new_checked(period);
    single;
}

stream_class! {
/// Relative volume: volume / mean volume over `period` bars.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Bars in the average (>= 1). Default 20.
///     include_current (bool): True (default) averages the last `period` volumes including the current one; False averages the `period` volumes before it (NaN until `period` earlier volumes exist, or when that mean is not above 0).
///
/// Raises:
///     ValueError: If period is 0.
    PyRvol, "RVOL", RelativeVolume;
    (period: usize = 20, include_current: bool = true) => RVOL::with_include_current(period, include_current);
    single;
}

stream_class! {
/// Linear Regression.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, slope, intercept, angle, r_squared, tsf)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyLinReg, "LinReg", LinearRegression;
    (period: usize = 14) => LinearRegression::new_checked(period);
    multi [value, slope, intercept, angle, r_squared, tsf] get [slope, intercept, angle, r_squared, tsf];
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyApo>()?;
    m.add_class::<PyCmo>()?;
    m.add_class::<PyPpo>()?;
    m.add_class::<PyVidya>()?;
    m.add_class::<PyVolosc>()?;
    m.add_class::<PyVroc>()?;
    m.add_class::<PyRvol>()?;
    m.add_class::<PyLinReg>()?;
    Ok(())
}
