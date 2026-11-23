use std::fmt::Display;

use super::common::{check_period_max, FiniteWindow, SeededEma, MAX_WINDOW};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// The error at one bar, or NaN while the EMA is still warming up.
fn when_ready(e: f64, f: impl FnOnce() -> f64) -> f64 {
    if e.is_finite() { f() } else { f64::NAN }
}

/// Square root of a mean, or NaN when the mean is not a finite value `>= 0`.
fn root(mean: f64) -> f64 {
    if mean.is_finite() && mean >= 0.0 { mean.sqrt() } else { f64::NAN }
}

/// `ln(1 + x) - ln(1 + e)`, squared; NaN where a logarithm is undefined (`1 + x <= 0`).
fn log_sq_error(x: f64, e: f64) -> f64 {
    if e.is_finite() && 1.0 + x > 0.0 && 1.0 + e > 0.0 {
        let d = (1.0 + x).ln() - (1.0 + e).ln();
        d * d
    } else {
        f64::NAN
    }
}

macro_rules! simple_ema_error {
    (
        $(#[$doc:meta])*
        $ty:ident, $alias:ident, $max:expr
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $ty {
            period: usize,
            count: usize,
            value: f64,
            ema: SeededEma,
            errs: FiniteWindow,
        }

        #[doc = concat!("Short name for [`", stringify!($ty), "`].")]
        pub type $alias = $ty;

        impl $ty {
            /// Default period (EMA length and averaging window).
            pub const DEFAULT_PERIOD: usize = 100;

            /// Creates the indicator, validating every parameter.
            ///
            /// # Errors
            /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
            /// `period` is 0 or above the limit given in the type's documentation.
            pub fn new_checked(period: usize) -> IndicatorResult<Self> {
                check_period_max(period, $max)?;
                Ok(Self {
                    period,
                    count: 0,
                    value: f64::NAN,
                    ema: SeededEma::new(period),
                    errs: FiniteWindow::new(period.min(MAX_WINDOW)),
                })
            }
        }
    };
}

simple_ema_error! {
    /// Mean Absolute Error of a source against its own EMA: the mean of `|x - ema|` over the
    /// last `min(period, 4000)` bars, where `ema` is the SMA-seeded EMA of the source with
    /// length `period`.
    ///
    /// Unlike [`MeanAbsoluteError`](crate::metrics::MeanAbsoluteError), which compares two
    /// given series, the prediction here is built inside the indicator.
    ///
    /// Warm-up: NaN for the first `period - 1` values (while the EMA is not ready); from then
    /// on the mean of the errors available in the window, so the window grows until it is
    /// full. Periods above 4000 keep the full EMA length but average over 4000 bars.
    /// `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `mae`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaMeanAbsoluteError, EMAMAE, crate::core::validate::MAX_PERIOD
}

impl EmaMeanAbsoluteError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(when_ready(e, || (x - e).abs()));
        self.errs.mean()
    }
}
ema_metric!(EmaMeanAbsoluteError, "EMAMAE");

simple_ema_error! {
    /// Root Mean Squared Error of a source against its own EMA: the square root of the mean
    /// of `(x - ema)^2` over the last `min(period, 4000)` bars, where `ema` is the SMA-seeded
    /// EMA of the source with length `period`.
    ///
    /// Unlike [`RootMeanSquaredError`](crate::metrics::RootMeanSquaredError), which compares
    /// two given series, the prediction here is built inside the indicator.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `rmse`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaRootMeanSquaredError, EMARMSE, crate::core::validate::MAX_PERIOD
}

impl EmaRootMeanSquaredError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(when_ready(e, || (x - e) * (x - e)));
        root(self.errs.mean())
    }
}
ema_metric!(EmaRootMeanSquaredError, "EMARMSE");

simple_ema_error! {
    /// Mean Absolute Percentage Deviation from the EMA: the mean of
    /// `100 * |(x - ema) / ema|` over the last `min(period, 4000)` bars, where `ema` is the
    /// SMA-seeded EMA of the source with length `period`. A bar where the EMA is 0 adds
    /// nothing to the mean.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `mapd`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaMeanAbsolutePercentageDeviation, MAPD, crate::core::validate::MAX_PERIOD
}

impl EmaMeanAbsolutePercentageDeviation {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(if e.is_finite() && e != 0.0 { 100.0 * ((x - e) / e).abs() } else { f64::NAN });
        self.errs.mean()
    }
}
ema_metric!(EmaMeanAbsolutePercentageDeviation, "MAPD");

simple_ema_error! {
    /// Mean Absolute Percentage Error of a source against its own EMA: the mean of
    /// `100 * |(x - ema) / x|` over the last `min(period, 4000)` bars, where `ema` is the
    /// SMA-seeded EMA of the source with length `period`. A bar where the source is 0 adds
    /// nothing to the mean.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `mape`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaMeanAbsolutePercentageError, MAPE, crate::core::validate::MAX_PERIOD
}

impl EmaMeanAbsolutePercentageError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(if e.is_finite() && x != 0.0 { 100.0 * ((x - e) / x).abs() } else { f64::NAN });
        self.errs.mean()
    }
}
ema_metric!(EmaMeanAbsolutePercentageError, "MAPE");

simple_ema_error! {
    /// Mean Error (bias) of a source against its own EMA: the mean of the signed error
    /// `x - ema` over the last `min(period, 4000)` bars, where `ema` is the SMA-seeded EMA of
    /// the source with length `period`. Positive when the source has been above its EMA.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=5000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `me`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaMeanError, ME, 5000
}

impl EmaMeanError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(when_ready(e, || x - e));
        self.errs.mean()
    }
}
ema_metric!(EmaMeanError, "ME");

simple_ema_error! {
    /// Mean Percentage Error of a source against its own EMA: the mean of the signed
    /// `100 * (x - ema) / x` over the last `min(period, 4000)` bars, where `ema` is the
    /// SMA-seeded EMA of the source with length `period`. A bar where the source is 0 adds
    /// nothing to the mean.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `mpe`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaMeanPercentageError, MPE, crate::core::validate::MAX_PERIOD
}

impl EmaMeanPercentageError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        let err = if e.is_finite() && x != 0.0 { 100.0 * ((x - e) / x) } else { f64::NAN };
        self.errs.push(if err.is_finite() { err } else { f64::NAN });
        self.errs.mean()
    }
}
ema_metric!(EmaMeanPercentageError, "MPE");

simple_ema_error! {
    /// Mean Squared Error of a source against its own EMA: the mean of `(x - ema)^2` over the
    /// last `min(period, 4000)` bars, where `ema` is the SMA-seeded EMA of the source with
    /// length `period`.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `mse`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaMeanSquaredError, MSE, crate::core::validate::MAX_PERIOD
}

impl EmaMeanSquaredError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(when_ready(e, || (x - e) * (x - e)));
        self.errs.mean()
    }
}
ema_metric!(EmaMeanSquaredError, "MSE");

simple_ema_error! {
    /// Mean Squared Logarithmic Error of a source against its own EMA: the mean of
    /// `(ln(1 + x) - ln(1 + ema))^2` over the last `period` bars, where `ema` is the
    /// SMA-seeded EMA of the source with length `period`. A bar where `1 + x <= 0` or
    /// `1 + ema <= 0` adds nothing to the mean.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=4000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `msle`.
    ///
    /// Streaming: O(1) per update; memory O(period).
    EmaMeanSquaredLogError, MSLE, MAX_WINDOW
}

impl EmaMeanSquaredLogError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(log_sq_error(x, e));
        self.errs.mean()
    }
}
ema_metric!(EmaMeanSquaredLogError, "MSLE");

simple_ema_error! {
    /// Root Mean Squared Logarithmic Error of a source against its own EMA: the square root
    /// of the mean of `(ln(1 + x) - ln(1 + ema))^2` over the last `min(period, 4000)` bars,
    /// where `ema` is the SMA-seeded EMA of the source with length `period`. A bar where
    /// `1 + x <= 0` or `1 + ema <= 0` adds nothing to the mean.
    ///
    /// Warm-up: NaN for the first `period - 1` values; then the window grows until it is
    /// full. `period` must be in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `rmsle`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaRootMeanSquaredLogError, RMSLE, crate::core::validate::MAX_PERIOD
}

impl EmaRootMeanSquaredLogError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        self.errs.push(log_sq_error(x, e));
        root(self.errs.mean())
    }
}
ema_metric!(EmaRootMeanSquaredLogError, "RMSLE");

simple_ema_error! {
    /// Symmetric Mean Absolute Percentage Error of a source against its own EMA: the mean of
    /// `200 * |x - ema| / (|x| + |ema|)` (0 when both are 0) over the last
    /// `min(period, 4000)` bars, where `ema` is the SMA-seeded EMA of the source with length
    /// `period`. The result is between 0 and 200.
    ///
    /// Warm-up: while the EMA is not ready the error counts as 0, so there is a value from the
    /// first input on (0 until the EMA is ready, then pulled up gradually). `period` must be
    /// in `1..=100000`.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `smape`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaSymmetricMeanAbsolutePercentageError, SMAPE, crate::core::validate::MAX_PERIOD
}

impl EmaSymmetricMeanAbsolutePercentageError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        let err = if e.is_finite() {
            let sum_abs = x.abs() + e.abs();
            if sum_abs != 0.0 { 200.0 * (x - e).abs() / sum_abs } else { 0.0 }
        } else {
            0.0
        };
        self.errs.push(err);
        self.errs.mean()
    }
}
ema_metric!(EmaSymmetricMeanAbsolutePercentageError, "SMAPE");

/// Huber loss of a source against its own EMA, averaged: with `d = x - ema`, the loss is
/// `0.5 * d^2` while `|d| <= delta` and `delta * |d| - 0.5 * delta^2` beyond it; the output
/// is its mean over the last `min(period, 4000)` bars. `ema` is the SMA-seeded EMA of the
/// source with length `period`.
///
/// Warm-up: NaN for the first `period - 1` values; then the window grows until it is full.
///
/// Ported from mihakralj/pinescript (MIT), indicator `huber`.
///
/// Streaming: O(1) per update; memory O(min(period, 4000)).
#[derive(Debug, Clone)]
pub struct EmaHuberLoss {
    period: usize,
    delta: f64,
    count: usize,
    value: f64,
    ema: SeededEma,
    errs: FiniteWindow,
}

/// Short name for [`EmaHuberLoss`].
pub type HUBER = EmaHuberLoss;

impl EmaHuberLoss {
    /// Default period (EMA length and averaging window).
    pub const DEFAULT_PERIOD: usize = 100;
    /// Default threshold between the squared and the linear part.
    pub const DEFAULT_DELTA: f64 = 1.345;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `delta` is not finite or below 0.1.
    pub fn new_checked(period: usize, delta: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("delta", delta, 0.1, f64::MAX, "must be finite and >= 0.1")?;
        Ok(Self {
            period,
            delta,
            count: 0,
            value: f64::NAN,
            ema: SeededEma::new(period),
            errs: FiniteWindow::new(period.min(MAX_WINDOW)),
        })
    }

    fn step(&mut self, x: f64, e: f64) -> f64 {
        let delta = self.delta;
        self.errs.push(when_ready(e, || {
            let error = x - e;
            let abs = error.abs();
            if abs <= delta { 0.5 * error * error } else { delta * abs - 0.5 * delta * delta }
        }));
        self.errs.mean()
    }
}
ema_metric!(EmaHuberLoss, "HUBER", delta: f64 = DEFAULT_DELTA);
