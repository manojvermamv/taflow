//! Streaming classes: iir_ma.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::average::iir_extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(CORAL::DEFAULT_PERIOD == 21);
    assert!(CORAL::DEFAULT_CD == 0.4);
    assert!(DSMA::DEFAULT_PERIOD == 25);
    assert!(DSMA::DEFAULT_SCALE == 0.9);
    assert!(GDEMA::DEFAULT_PERIOD == 10);
    assert!(GDEMA::DEFAULT_VFACTOR == 1.0);
    assert!(HOLT::DEFAULT_PERIOD == 10);
    assert!(HOLT::DEFAULT_GAMMA == 0.0);
    assert!(JMA::DEFAULT_PERIOD == 10);
    assert!(JMA::DEFAULT_PHASE == 0.0);
    assert!(JMA::DEFAULT_POWER == 0.45);
    assert!(VIDYA_SD::DEFAULT_PERIOD == 10);
    assert!(VIDYA_SD::DEFAULT_STD_PERIOD == 0);
};

stream_class! {
/// Ahrens Moving Average (AHRENS).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyAhrens, "AHRENS", AHRENS;
    (period: usize = 9) => AHRENS::new_checked(period);
    single;
}

stream_class! {
/// Coral Filter (CORAL): six cascaded EMAs recombined with weights from `cd`.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Smoothing period (>= 1).
///     cd (float): Weighting constant in 0..=1.
///
/// Raises:
///     ValueError: If period is 0 or cd is outside 0..=1.
    PyCoral, "CORAL", CORAL;
    (period: usize = 21, cd: f64 = 0.4) => CORAL::new_checked(period, cd);
    single;
}

stream_class! {
/// Two-pole Decycler: the price minus a two-pole high-pass filter.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): High-pass cutoff in bars (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyDecycler2, "DECYCLER2", DECYCLER2;
    (period: usize = 60) => DECYCLER2::new_checked(period);
    single;
}

stream_class! {
/// Deviation-Scaled Moving Average (DSMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 2).
///     scale (float): Scale factor in 0.01..=0.9.
///
/// Raises:
///     ValueError: If period is below 2 or scale is outside 0.01..=0.9.
    PyDsma, "DSMA", DSMA;
    (period: usize = 25, scale: f64 = 0.9) => DSMA::new_checked(period, scale);
    single;
}

stream_class! {
/// Generalized Double Exponential Moving Average (GDEMA): (1 + v) * ema1 - v * ema2.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///     vfactor (float): Lag compensation in 0..=3 (0 = EMA, 1 = DEMA).
///
/// Raises:
///     ValueError: If period is 0 or vfactor is outside 0..=3.
    PyGdema, "GDEMA", GDEMA;
    (period: usize = 10, vfactor: f64 = 1.0) => GDEMA::new_checked(period, vfactor);
    single;
}

stream_class! {
/// Hull Exponential Moving Average (HEMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 2).
///
/// Raises:
///     ValueError: If period is below 2.
    PyHema, "HEMA", HEMA;
    (period: usize = 10) => HEMA::new_checked(period);
    single;
}

stream_class! {
/// Holt Exponential Moving Average (HOLT): level + trend forecast.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///     gamma (float): Trend factor in 0..=1; 0 means the same as alpha = 2 / (period + 1).
///
/// Raises:
///     ValueError: If period is 0 or gamma is outside 0..=1.
    PyHolt, "HOLT", HOLT;
    (period: usize = 10, gamma: f64 = 0.0) => HOLT::new_checked(period, gamma);
    single;
}

stream_class! {
/// Hilbert Instantaneous Trendline (HTIT).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
    PyHtit, "HTIT", HTIT;
    () => HTIT::new_checked();
    single;
}

stream_class! {
/// Holt-Winters Moving Average (HWMA): level, velocity and acceleration.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyHwma, "HWMA", HWMA;
    (period: usize = 10) => HWMA::new_checked(period);
    single;
}

stream_class! {
/// Jurik Moving Average (JMA), open variant.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///     phase (float): Phase in -100..=100 (negative: less lag, more overshoot).
///     power (float): Smoothing power in 0.1..=1.
///
/// Raises:
///     ValueError: If period is 0, phase is outside -100..=100 or power outside 0.1..=1.
    PyJma, "JMA", JMA;
    (period: usize = 10, phase: f64 = 0.0, power: f64 = 0.45) => JMA::new_checked(period, phase, power);
    single;
}

stream_class! {
/// Leader Exponential Moving Average (LEMA): ema(x) + ema(x - ema(x)).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyLema, "LEMA", LEMA;
    (period: usize = 14) => LEMA::new_checked(period);
    single;
}

stream_class! {
/// Variable Index Dynamic Average driven by a standard-deviation ratio (VIDYA_SD).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback for alpha = 2 / (period + 1) (>= 1).
///     std_period (int): Long deviation window; 0 means the same as period.
///
/// Raises:
///     ValueError: If period is 0 or a window is above the maximum period.
    PyVidyaSd, "VIDYA_SD", VIDYA_SD;
    (period: usize = 10, std_period: usize = 0) => VIDYA_SD::new_checked(period, std_period);
    single;
}

stream_class! {
/// Zero-Lag Double EMA (ZLDEMA).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyZldema, "ZLDEMA", ZLDEMA;
    (period: usize = 10) => ZLDEMA::new_checked(period);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAhrens>()?;
    m.add_class::<PyCoral>()?;
    m.add_class::<PyDecycler2>()?;
    m.add_class::<PyDsma>()?;
    m.add_class::<PyGdema>()?;
    m.add_class::<PyHema>()?;
    m.add_class::<PyHolt>()?;
    m.add_class::<PyHtit>()?;
    m.add_class::<PyHwma>()?;
    m.add_class::<PyJma>()?;
    m.add_class::<PyLema>()?;
    m.add_class::<PyVidyaSd>()?;
    m.add_class::<PyZldema>()?;
    Ok(())
}
