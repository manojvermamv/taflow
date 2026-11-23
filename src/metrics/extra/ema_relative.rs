use std::fmt::Display;

use super::common::{FiniteWindow, SeededEma, MAX_WINDOW};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Rolling totals of the EMA's errors and of a rolling mean's errors (the baseline), both
/// absolute or both squared.
#[derive(Debug, Clone)]
pub(super) struct BaselineTotals {
    squared: bool,
    src: FiniteWindow,
    err: FiniteWindow,
    base: FiniteWindow,
}

impl BaselineTotals {
    fn new(len: usize, squared: bool) -> Self {
        Self { squared, src: FiniteWindow::new(len), err: FiniteWindow::new(len), base: FiniteWindow::new(len) }
    }

    /// Adds a source value and its EMA (NaN while not ready); returns
    /// `(total EMA error, total baseline error)`, each NaN while its window holds nothing.
    fn push(&mut self, x: f64, e: f64) -> (f64, f64) {
        self.src.push(x);
        let mean = self.src.mean();
        let (err, base) = if self.squared {
            let err = if e.is_finite() { (x - e) * (x - e) } else { f64::NAN };
            (err, (x - mean) * (x - mean))
        } else {
            ((x - e).abs(), (x - mean).abs())
        };
        self.err.push(err);
        self.base.push(base);
        (self.err.total(), self.base.total())
    }

    pub(super) fn clear(&mut self) {
        self.src.clear();
        self.err.clear();
        self.base.clear();
    }
}

macro_rules! relative_ema_error {
    (
        $(#[$doc:meta])*
        $ty:ident, $alias:ident, $squared:expr
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $ty {
            period: usize,
            count: usize,
            value: f64,
            ema: SeededEma,
            errs: BaselineTotals,
        }

        #[doc = concat!("Short name for [`", stringify!($ty), "`].")]
        pub type $alias = $ty;

        impl $ty {
            /// Default period (EMA length and window).
            pub const DEFAULT_PERIOD: usize = 100;

            /// Creates the indicator, validating every parameter.
            ///
            /// # Errors
            /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
            /// `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
            pub fn new_checked(period: usize) -> IndicatorResult<Self> {
                check_period("period", period, 1)?;
                Ok(Self {
                    period,
                    count: 0,
                    value: f64::NAN,
                    ema: SeededEma::new(period),
                    errs: BaselineTotals::new(period.min(MAX_WINDOW), $squared),
                })
            }
        }
    };
}

relative_ema_error! {
    /// Relative Absolute Error (RAE) of a source's EMA: over the last `p = min(period, 4000)`
    /// bars, the sum of `|x - ema|` divided by the sum of `|x - mean|`, where `ema` is the
    /// SMA-seeded EMA of the source with length `period` and `mean` is the mean of the last
    /// `p` source values (of those seen so far at first). Below 1 the EMA beats the rolling
    /// mean as a forecast. When the baseline sum is 0 the output is 1.
    ///
    /// Warm-up: 1 on the first input (the baseline is 0), then NaN until the EMA is ready
    /// (bar `period - 1`), then a value on every bar.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `rae`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaRelativeAbsoluteError, RAE, false
}

impl EmaRelativeAbsoluteError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        let (err, base) = self.errs.push(x, e);
        if base.is_finite() && base != 0.0 { err / base } else { 1.0 }
    }
}
ema_metric!(EmaRelativeAbsoluteError, "RAE");

relative_ema_error! {
    /// Relative Squared Error (RSE) of a source's EMA: over the last `p = min(period, 4000)`
    /// bars, the sum of `(x - ema)^2` divided by the sum of `(x - mean)^2`, where `ema` is the
    /// SMA-seeded EMA of the source with length `period` and `mean` is the mean of the last
    /// `p` source values (of those seen so far at first). 1 means the EMA is no better than
    /// the rolling mean. When the baseline sum is 0 the output is 1.
    ///
    /// Warm-up: 1 on the first input (the baseline is 0), then NaN until the EMA is ready
    /// (bar `period - 1`), then a value on every bar.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `rse`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaRelativeSquaredError, RSE, true
}

impl EmaRelativeSquaredError {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        let (err, base) = self.errs.push(x, e);
        if !base.is_finite() || base == 0.0 {
            1.0
        } else if err.is_finite() {
            err / base
        } else {
            f64::NAN
        }
    }
}
ema_metric!(EmaRelativeSquaredError, "RSE");

relative_ema_error! {
    /// Coefficient of determination (R squared) of a source's EMA: over the last
    /// `p = min(period, 4000)` bars, `1 - RSS / TSS`, where RSS is the sum of `(x - ema)^2`
    /// and TSS the sum of `(x - mean)^2`; `ema` is the SMA-seeded EMA of the source with
    /// length `period` and `mean` the mean of the last `p` source values (of those seen so
    /// far at first). 1 is a perfect fit, 0 is no better than the rolling mean, below 0 is
    /// worse. When TSS is 0 the output is 1.
    ///
    /// Warm-up: NaN for the first `period - 1` values (while the EMA is not ready).
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `rsquared`.
    ///
    /// Streaming: O(1) per update; memory O(min(period, 4000)).
    EmaCoefficientOfDetermination, RSQUARED, true
}

impl EmaCoefficientOfDetermination {
    fn step(&mut self, x: f64, e: f64) -> f64 {
        let (rss, tss) = self.errs.push(x, e);
        if !rss.is_finite() || !tss.is_finite() {
            f64::NAN
        } else if tss != 0.0 {
            1.0 - rss / tss
        } else {
            1.0
        }
    }
}
ema_metric!(EmaCoefficientOfDetermination, "RSQUARED");
