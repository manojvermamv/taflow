//! Streaming classes: volatility.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::volatility::extra::*;

use super::bad_choice;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(BBW::DEFAULT_PERIOD == 20);
    assert!(BBW::DEFAULT_MULTIPLIER == 2.0);
    assert!(BBWN::DEFAULT_PERIOD == 20);
    assert!(BBWN::DEFAULT_MULTIPLIER == 2.0);
    assert!(BBWN::DEFAULT_LOOKBACK == 252);
    assert!(BBWP::DEFAULT_PERIOD == 20);
    assert!(BBWP::DEFAULT_MULTIPLIER == 2.0);
    assert!(BBWP::DEFAULT_LOOKBACK == 252);
    assert!(EWMA::DEFAULT_LENGTH == 20);
    assert!(EWMA::DEFAULT_ANNUALIZE);
    assert!(EWMA::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(HVPOP::DEFAULT_LENGTH == 20);
    assert!(HVPOP::DEFAULT_ANNUALIZE);
    assert!(HVPOP::DEFAULT_ANNUAL_PERIODS == 252);
    assert!(JVOLTY::DEFAULT_PERIOD == 10);
    assert!(JVOLTYN::DEFAULT_PERIOD == 10);
    assert!(UIRH::DEFAULT_PERIOD == 14);
    assert!(VOV::DEFAULT_VOLATILITY_PERIOD == 20);
    assert!(VOV::DEFAULT_VOV_PERIOD == 10);
    assert!(CCV::DEFAULT_LENGTH == 20);
    assert!(CV::DEFAULT_LENGTH == 20);
    assert!(CV::DEFAULT_ALPHA == 0.2);
    assert!(CV::DEFAULT_BETA == 0.7);
    assert!(RV::DEFAULT_LENGTH == 20);
    assert!(RV::DEFAULT_ANNUALIZE);
    assert!(RV::DEFAULT_ANNUAL_PERIODS == 252);
};

stream_class! {
/// Bollinger Band Width, absolute (BBW): 2 * multiplier * population stdev of the last period values (in price units, not divided by the middle band).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length (>= 2).
///     multiplier (float): Standard-deviation multiplier (>= 0.001).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyBbw, "BBW", BBW;
    (period: usize = 20, multiplier: f64 = 2.0) => BBW::new_checked(period, multiplier);
    single;
}

stream_class! {
/// Bollinger Band Width Normalized (BBWN): the absolute band width rescaled between its lowest and highest value of the last lookback widths, from 0 to 1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Band window length (>= 1).
///     multiplier (float): Standard-deviation multiplier (>= 0.001).
///     lookback (int): Normalisation window (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyBbwn, "BBWN", BBWN;
    (period: usize = 20, multiplier: f64 = 2.0, lookback: usize = 252) => BBWN::new_checked(period, multiplier, lookback);
    single;
}

stream_class! {
/// Bollinger Band Width Percentile (BBWP): the share of the last lookback absolute band widths that are below the current width, from 0 to 1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Band window length (>= 1).
///     multiplier (float): Standard-deviation multiplier (>= 0.001).
///     lookback (int): Percentile window (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyBbwp, "BBWP", BBWP;
    (period: usize = 20, multiplier: f64 = 2.0, lookback: usize = 252) => BBWP::new_checked(period, multiplier, lookback);
    single;
}

stream_class! {
/// EWMA volatility: square root of a bias-corrected Wilder average of the squared log returns, optionally annualised.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Smoothing length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyEwma, "EWMA", EWMA;
    (length: usize = 20, annualize: bool = true, annual_periods: usize = 252) => EWMA::new_checked(length, annualize, annual_periods);
    single;
}

stream_class! {
/// Historical volatility with the population standard deviation (divisor n) of the last length log returns, optionally annualised. The `HV` class uses the sample deviation.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Number of returns (>= 2).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyHvpop, "HVPOP", HVPOP;
    (length: usize = 20, annualize: bool = true, annual_periods: usize = 252) => HVPOP::new_checked(length, annualize, annual_periods);
    single;
}

stream_class! {
/// Jurik Volatility (JVOLTY): the relative volatility of the Jurik adaptive envelope, clamped to 1..=len1^(1/pow1).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Period (>= 1).
///
/// Raises:
///     ValueError: If period is out of range.
    PyJvolty, "JVOLTY", JVOLTY;
    (period: usize = 10) => JVOLTY::new_checked(period);
    single;
}

stream_class! {
/// Normalized Jurik Volatility (JVOLTYN): the Jurik relative volatility mapped to 0..1 by the logistic 1 / (1 + exp(-1.5 * (rvolty - 1))).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Period (>= 1).
///
/// Raises:
///     ValueError: If period is out of range.
    PyJvoltyn, "JVOLTYN", JVOLTYN;
    (period: usize = 10) => JVOLTYN::new_checked(period);
    single;
}

stream_class! {
/// Ulcer Index with a rolling high: root mean square over period values of each value's percentage drawdown from the highest of the period values ending at it. The `UI` class measures the whole window from one high instead.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length (>= 1).
///
/// Raises:
///     ValueError: If period is out of range.
    PyUirh, "UIRH", UIRH;
    (period: usize = 14) => UIRH::new_checked(period);
    single;
}

stream_class! {
/// Volatility of Volatility (VOV): rolling population stdev of the rolling population stdev of the input.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     volatility_period (int): Window of the first deviation (>= 1).
///     vov_period (int): Window of the second deviation (>= 1).
///
/// Raises:
///     ValueError: If a period is out of range.
    PyVov, "VOV", VOV;
    (volatility_period: usize = 20, vov_period: usize = 10) => VOV::new_checked(volatility_period, vov_period);
    single;
}

stream_class! {
/// Close-to-Close Volatility (CCV): annualised root mean square of the log returns in the last length slots, measured about zero.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, 1..=500.
///     method (str): "SMA" (raw value), "EMA" (bias-corrected Wilder average) or "WMA" (equals "SMA" up to rounding, as in the source).
///
/// Raises:
///     ValueError: If length is out of range or method is unknown.
    PyCcv, "CCV", CCV;
    (length: usize = 20, method: &str = "SMA") => CCV::new_checked(length, match method {
            "SMA" => CcvSmoothing::Sma,
            "EMA" => CcvSmoothing::Ema,
            "WMA" => CcvSmoothing::Wma,
            _ => return Err(bad_choice("method", method, "SMA, EMA, WMA")),
        });
    single;
}

stream_class! {
/// Conditional Volatility (CV): GARCH(1,1) variance of the clamped log returns, as 100 * sqrt(252 * variance).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Bars used to estimate the long-run variance, 10..=500.
///     alpha (float): Weight of the last squared return, 0.01..=0.99.
///     beta (float): Weight of the last variance, 0.01..=0.99; alpha + beta must be < 1.
///
/// Raises:
///     ValueError: If a parameter is out of range or alpha + beta >= 1.
    PyCv, "CV", CV;
    (length: usize = 20, alpha: f64 = 0.2, beta: f64 = 0.7) => CV::new_checked(length, alpha, beta);
    single;
}

stream_class! {
/// Realized Volatility (RV): simple moving average of the absolute close-to-close log returns, optionally annualised.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Averaging length (>= 1).
///     annualize (bool): Multiply by sqrt(annual_periods).
///     annual_periods (int): Periods per year, 1..=100000.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyRv, "RV", RV;
    (length: usize = 20, annualize: bool = true, annual_periods: usize = 252) => RV::new_checked(length, annualize, annual_periods);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBbw>()?;
    m.add_class::<PyBbwn>()?;
    m.add_class::<PyBbwp>()?;
    m.add_class::<PyEwma>()?;
    m.add_class::<PyHvpop>()?;
    m.add_class::<PyJvolty>()?;
    m.add_class::<PyJvoltyn>()?;
    m.add_class::<PyUirh>()?;
    m.add_class::<PyVov>()?;
    m.add_class::<PyCcv>()?;
    m.add_class::<PyCv>()?;
    m.add_class::<PyRv>()?;
    Ok(())
}
