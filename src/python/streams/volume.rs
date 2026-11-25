//! Streaming classes: volume.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::volume::extra::*;

use super::bad_choice;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(PVO::DEFAULT_FAST_PERIOD == 12);
    assert!(PVO::DEFAULT_SLOW_PERIOD == 26);
    assert!(PVO::DEFAULT_SIGNAL_PERIOD == 9);
    assert!(VO::DEFAULT_SHORT_PERIOD == 5);
    assert!(VO::DEFAULT_LONG_PERIOD == 10);
    assert!(VO::DEFAULT_SIGNAL_PERIOD == 10);
    assert!(VROC_MODE::DEFAULT_PERIOD == 12);
};

stream_class! {
/// Percentage Volume Oscillator (PVO): the gap between a fast and a slow exponential average of volume in percent of the slow one, with a signal line and histogram.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(pvo, signal, histogram)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     fast_period (int): Fast length (>= 1).
///     slow_period (int): Slow length (> fast_period).
///     signal_period (int): Signal length (>= 1).
///
/// Raises:
///     ValueError: If a period is 0 or slow_period is not above fast_period.
    PyPvo, "PVO", PVO;
    (fast_period: usize = 12, slow_period: usize = 26, signal_period: usize = 9) => PVO::new_checked(fast_period, slow_period, signal_period);
    multi [pvo, signal, histogram] get [pvo, signal, histogram];
}

stream_class! {
/// Volume Oscillator with simple averages (VO): the gap between a short and a long simple average of volume in percent of the long one, with a simple-average signal line.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(vo, signal)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     short_period (int): Short length (>= 1).
///     long_period (int): Long length (>= 2).
///     signal_period (int): Signal length (>= 1).
///
/// Raises:
///     ValueError: If a period is out of range.
    PyVo, "VO", VO;
    (short_period: usize = 5, long_period: usize = 10, signal_period: usize = 10) => VO::new_checked(short_period, long_period, signal_period);
    multi [vo, signal] get [vo, signal];
}

stream_class! {
/// Volume Rate of Change as a point difference or a percent change (VROC_MODE).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback (>= 1).
///     mode (str): "Point" (difference) or "Percent" (percent change).
///
/// Raises:
///     ValueError: If period is 0 or mode is unknown.
    PyVrocMode, "VROC_MODE", VROC_MODE;
    (period: usize = 12, mode: &str = "Point") => VROC_MODE::new_checked(period, match mode {
            "Point" => VolumeChangeMode::Point,
            "Percent" => VolumeChangeMode::Percent,
            _ => return Err(bad_choice("mode", mode, "Point, Percent")),
        });
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPvo>()?;
    m.add_class::<PyVo>()?;
    m.add_class::<PyVrocMode>()?;
    Ok(())
}
