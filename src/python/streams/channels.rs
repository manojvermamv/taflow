//! Streaming classes: channels.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::channels::extra::*;

use super::bad_choice;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(ABERR::DEFAULT_PERIOD == 20);
    assert!(ABERR::DEFAULT_MULTIPLIER == 2.0);
    assert!(MAENV::DEFAULT_PERIOD == 20);
    assert!(MAENV::DEFAULT_PERCENTAGE == 1.0);
    assert!(REGCHANNEL::DEFAULT_PERIOD == 20);
    assert!(REGCHANNEL::DEFAULT_MULTIPLIER == 2.0);
    assert!(UBANDS::DEFAULT_LENGTH == 20);
    assert!(UBANDS::DEFAULT_MULTIPLIER == 1.0);
};

stream_class! {
/// Aberration bands (ABERR): a moving average with bands at a multiple of the average absolute deviation from it.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(upper, lower, middle)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Lookback of the average and of the deviation average (>= 1).
///     ma_type (str): "SMA", "EMA", "WMA", "RMA" or "HMA".
///     multiplier (float): Band distance in average deviations (>= 0.1).
///
/// Raises:
///     ValueError: If a parameter is out of range or ma_type is unknown.
    PyAberr, "ABERR", ABERR;
    (period: usize = 20, ma_type: &str = "SMA", multiplier: f64 = 2.0) => ABERR::new_checked(period, match ma_type {
            "SMA" => AberrationMaType::Sma,
            "EMA" => AberrationMaType::Ema,
            "WMA" => AberrationMaType::Wma,
            "RMA" => AberrationMaType::Rma,
            "HMA" => AberrationMaType::Hma,
            _ => return Err(bad_choice("ma_type", ma_type, "SMA, EMA, WMA, RMA, HMA")),
        }, multiplier);
    multi [upper, lower, middle] get [upper, lower, middle];
}

stream_class! {
/// Moving average envelope with a selectable average (MAENV): bands a percentage above and below the average.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(middle, upper, lower)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Average length (>= 1).
///     percentage (float): Band distance in percent of the average (>= 0.001; 1.0 = 1 %).
///     ma_type (str): "EMA", "SMA" or "WMA".
///
/// Raises:
///     ValueError: If a parameter is out of range or ma_type is unknown.
    PyMaenv, "MAENV", MAENV;
    (period: usize = 20, percentage: f64 = 1.0, ma_type: &str = "EMA") => MAENV::new_checked(period, percentage, match ma_type {
            "SMA" => EnvelopeMaType::Sma,
            "EMA" => EnvelopeMaType::Ema,
            "WMA" => EnvelopeMaType::Wma,
            _ => return Err(bad_choice("ma_type", ma_type, "SMA, EMA, WMA")),
        });
    multi [middle, upper, lower] get [middle, upper, lower];
}

stream_class! {
/// Linear regression channel (REGCHANNEL): least-squares line over a window with bands at a multiple of the RMS residual.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(upper, middle, lower)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Window in bars (>= 2).
///     multiplier (float): Band distance in RMS residuals (>= 0.1).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyRegchannel, "REGCHANNEL", REGCHANNEL;
    (period: usize = 20, multiplier: f64 = 2.0) => REGCHANNEL::new_checked(period, multiplier);
    multi [upper, middle, lower] get [upper, middle, lower];
}

stream_class! {
/// Ehlers' Ultimate Bands (UBANDS): ultrasmooth filter with bands at a multiple of the RMS residual.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(middle, upper, lower)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     length (int): Filter length and RMS window (>= 1).
///     multiplier (float): Band distance in RMS residuals (>= 0.01).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyUbands, "UBANDS", UBANDS;
    (length: usize = 20, multiplier: f64 = 1.0) => UBANDS::new_checked(length, multiplier);
    multi [middle, upper, lower] get [middle, upper, lower];
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAberr>()?;
    m.add_class::<PyMaenv>()?;
    m.add_class::<PyRegchannel>()?;
    m.add_class::<PyUbands>()?;
    Ok(())
}
