//! Streaming classes: fir_ma.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::average::fir_extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(AFIRMA::DEFAULT_PERIOD == 20);
    assert!(AFIRMA::DEFAULT_WINDOW_TYPE == 4);
    assert!(!AFIRMA::DEFAULT_LEAST_SQUARES);
    assert!(NYQMA::DEFAULT_PERIOD == 89);
    assert!(NYQMA::DEFAULT_NYQUIST_PERIOD == 21);
    assert!(SGMA::DEFAULT_PERIOD == 9);
    assert!(SGMA::DEFAULT_DEGREE == 2);
};

stream_class! {
/// Autoregressive FIR Moving Average (AFIRMA): cosine-window average, optional line fit.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window in bars (>= 1).
///     window_type (int): 1 Hanning, 2 Hamming, 3 Blackman, 4 Blackman-Harris.
///     least_squares (bool): Replace the newest half-window with a fitted line.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example window_type 5).
    PyAfirma, "AFIRMA", AFIRMA;
    (period: usize = 20, window_type: usize = 4, least_squares: bool = false) => AFIRMA::new_checked(period, window_type, least_squares);
    single;
}

stream_class! {
/// Cubic Regression Moving Average (CRMA): least-squares cubic fit, value at the newest bar.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window in bars (>= 4).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 3).
    PyCrma, "CRMA", CRMA;
    (period: usize = 14) => CRMA::new_checked(period);
    single;
}

stream_class! {
/// Double Weighted Moving Average (DWMA): WMA applied twice.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyDwma, "DWMA", DWMA;
    (period: usize = 10) => DWMA::new_checked(period);
    single;
}

stream_class! {
/// Henderson Moving Average with the full four-factor weights (HENDX).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window in bars (odd, >= 5).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even period).
    PyHendx, "HENDX", HENDX;
    (period: usize = 7) => HENDX::new_checked(period);
    single;
}

stream_class! {
/// Hull Moving Average with rounded sub-periods (HMAR).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyHmar, "HMAR", HMAR;
    (period: usize = 10) => HMAR::new_checked(period);
    single;
}

stream_class! {
/// Integral of Linear Regression Slope (ILRS): running total of the regression slope.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Slope window in bars (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
    PyIlrs, "ILRS", ILRS;
    (period: usize = 14) => ILRS::new_checked(period);
    single;
}

stream_class! {
/// Non-Lag Moving Average (NLMA): damped-cosine kernel of 5 * period - 1 taps.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Period (2 to 200).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1 or 201).
    PyNlma, "NLMA", NLMA;
    (period: usize = 14) => NLMA::new_checked(period);
    single;
}

stream_class! {
/// Nyquist Moving Average (NYQMA): lag-cancelling combination of WMA and WMA of WMA.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Main WMA period (>= 3).
///     nyquist_period (int): Secondary WMA period (1 to period // 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example nyquist_period > period // 2).
    PyNyqma, "NYQMA", NYQMA;
    (period: usize = 89, nyquist_period: usize = 21) => NYQMA::new_checked(period, nyquist_period);
    single;
}

stream_class! {
/// Parzen Window Moving Average with zero end taps (PARZENW).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window in bars (>= 3).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 2).
    PyParzenw, "PARZENW", PARZENW;
    (period: usize = 14) => PARZENW::new_checked(period);
    single;
}

stream_class! {
/// Ehlers Predictive Moving Average (PMA) and its trigger line.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, trigger)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): WMA period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyPma, "PMA", PMA;
    (period: usize = 7) => PMA::new_checked(period);
    multi [value, trigger] get [trigger];
}

stream_class! {
/// Quadratic Regression Moving Average (QRMA): least-squares parabola, value at the newest bar.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window in bars (>= 3).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 2).
    PyQrma, "QRMA", QRMA;
    (period: usize = 14) => QRMA::new_checked(period);
    single;
}

stream_class! {
/// Rainbow Moving Average (RAIN): weighted mean of ten stacked SMAs.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Period of every layer (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyRain, "RAIN", RAIN;
    (period: usize = 2) => RAIN::new_checked(period);
    single;
}

stream_class! {
/// Savitzky-Golay style Moving Average (SGMA): symmetric polynomial-shaped kernel.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window in bars (odd, >= 3).
///     degree (int): Kernel shape 0 to 4, below period.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even period).
    PySgma, "SGMA", SGMA;
    (period: usize = 9, degree: usize = 2) => SGMA::new_checked(period, degree);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAfirma>()?;
    m.add_class::<PyCrma>()?;
    m.add_class::<PyDwma>()?;
    m.add_class::<PyHendx>()?;
    m.add_class::<PyHmar>()?;
    m.add_class::<PyIlrs>()?;
    m.add_class::<PyNlma>()?;
    m.add_class::<PyNyqma>()?;
    m.add_class::<PyParzenw>()?;
    m.add_class::<PyPma>()?;
    m.add_class::<PyQrma>()?;
    m.add_class::<PyRain>()?;
    m.add_class::<PySgma>()?;
    Ok(())
}
