//! Streaming classes: metrics.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::metrics::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(EmaHuberLoss::DEFAULT_PERIOD == 100);
    assert!(EmaHuberLoss::DEFAULT_DELTA == 1.345);
};

stream_class! {
/// Mean Absolute Error of the source against its own SMA-seeded EMA: the mean of |x - ema| over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyEmamae, "EMAMAE", EmaMeanAbsoluteError;
    (period: usize = 100) => EmaMeanAbsoluteError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Root Mean Squared Error of the source against its own SMA-seeded EMA: the root of the mean of (x - ema)^2 over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyEmarmse, "EMARMSE", EmaRootMeanSquaredError;
    (period: usize = 100) => EmaRootMeanSquaredError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Huber loss of the source against its own SMA-seeded EMA, averaged over the last min(period, 4000) bars: 0.5 * d^2 for |d| <= delta, else delta * |d| - 0.5 * delta^2.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///     delta (float): Threshold between the squared and the linear part, >= 0.1.
///
/// Raises:
///     ValueError: If period is 0 or above 100000 or delta is below 0.1 or not finite.
    PyHuber, "HUBER", EmaHuberLoss;
    (period: usize = 100, delta: f64 = 1.345) => EmaHuberLoss::new_checked(period, delta);
    multi [value, ema] get [ema];
}

stream_class! {
/// Mean Absolute Percentage Deviation from the SMA-seeded EMA: the mean of 100 * |(x - ema) / ema| over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyMapd, "MAPD", EmaMeanAbsolutePercentageDeviation;
    (period: usize = 100) => EmaMeanAbsolutePercentageDeviation::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Mean Absolute Percentage Error of the source against its own SMA-seeded EMA: the mean of 100 * |(x - ema) / x| over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyMape, "MAPE", EmaMeanAbsolutePercentageError;
    (period: usize = 100) => EmaMeanAbsolutePercentageError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Mean Error (bias) of the source against its own SMA-seeded EMA: the mean of x - ema over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=5000.
///
/// Raises:
///     ValueError: If period is 0 or above 5000.
    PyMe, "ME", EmaMeanError;
    (period: usize = 100) => EmaMeanError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Mean Percentage Error of the source against its own SMA-seeded EMA: the mean of 100 * (x - ema) / x over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyMpe, "MPE", EmaMeanPercentageError;
    (period: usize = 100) => EmaMeanPercentageError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Mean Squared Error of the source against its own SMA-seeded EMA: the mean of (x - ema)^2 over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyMse, "MSE", EmaMeanSquaredError;
    (period: usize = 100) => EmaMeanSquaredError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Mean Squared Logarithmic Error of the source against its own SMA-seeded EMA: the mean of (ln(1 + x) - ln(1 + ema))^2 over the last period bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=4000.
///
/// Raises:
///     ValueError: If period is 0 or above 4000.
    PyMsle, "MSLE", EmaMeanSquaredLogError;
    (period: usize = 100) => EmaMeanSquaredLogError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Relative Absolute Error of the SMA-seeded EMA: over the last min(period, 4000) bars, sum |x - ema| / sum |x - rolling mean| (1 when the baseline is 0).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyRae, "RAE", EmaRelativeAbsoluteError;
    (period: usize = 100) => EmaRelativeAbsoluteError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Root Mean Squared Logarithmic Error of the source against its own SMA-seeded EMA: the root of the mean of (ln(1 + x) - ln(1 + ema))^2 over the last min(period, 4000) bars.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyRmsle, "RMSLE", EmaRootMeanSquaredLogError;
    (period: usize = 100) => EmaRootMeanSquaredLogError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Relative Squared Error of the SMA-seeded EMA: over the last min(period, 4000) bars, sum (x - ema)^2 / sum (x - rolling mean)^2 (1 when the baseline is 0).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyRse, "RSE", EmaRelativeSquaredError;
    (period: usize = 100) => EmaRelativeSquaredError::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Coefficient of determination (R squared) of the SMA-seeded EMA: over the last min(period, 4000) bars, 1 - sum (x - ema)^2 / sum (x - rolling mean)^2.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PyRsquared, "RSQUARED", EmaCoefficientOfDetermination;
    (period: usize = 100) => EmaCoefficientOfDetermination::new_checked(period);
    multi [value, ema] get [ema];
}

stream_class! {
/// Symmetric Mean Absolute Percentage Error of the source against its own SMA-seeded EMA: the mean of 200 * |x - ema| / (|x| + |ema|) over the last min(period, 4000) bars (0 while the EMA is not ready).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, ema)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): EMA length and averaging window, 1..=100000.
///
/// Raises:
///     ValueError: If period is 0 or above 100000.
    PySmape, "SMAPE", EmaSymmetricMeanAbsolutePercentageError;
    (period: usize = 100) => EmaSymmetricMeanAbsolutePercentageError::new_checked(period);
    multi [value, ema] get [ema];
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEmamae>()?;
    m.add_class::<PyEmarmse>()?;
    m.add_class::<PyHuber>()?;
    m.add_class::<PyMapd>()?;
    m.add_class::<PyMape>()?;
    m.add_class::<PyMe>()?;
    m.add_class::<PyMpe>()?;
    m.add_class::<PyMse>()?;
    m.add_class::<PyMsle>()?;
    m.add_class::<PyRae>()?;
    m.add_class::<PyRmsle>()?;
    m.add_class::<PyRse>()?;
    m.add_class::<PyRsquared>()?;
    m.add_class::<PySmape>()?;
    Ok(())
}
