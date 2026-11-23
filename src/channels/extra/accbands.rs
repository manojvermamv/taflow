use std::fmt::Display;

use super::common::{check_min, columns, WindowSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Acceleration bands from the average bar range (ACCBANDS_RANGE).
///
/// With `sma_h`, `sma_l` and `sma_c` the simple means of the high, low and close over the
/// last `period` bars (fewer during warm-up), the middle line is `sma_c` and
/// `upper = sma_h + factor * (sma_h - sma_l)`, `lower = sma_l - factor * (sma_h - sma_l)`.
///
/// This differs from taflow's [`AccelerationBands`](crate::channels::AccelerationBands),
/// which widens each bar's high and low by its own relative range before averaging.
/// There is no warm-up: the means cover the bars seen so far until the window is full.
///
/// Ported from mihakralj/pinescript (MIT), indicator `accbands`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct RangeAccelerationBands {
    period: usize,
    factor: f64,
    highs: WindowSum,
    lows: WindowSum,
    closes: WindowSum,
    count: usize,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`RangeAccelerationBands`].
#[allow(non_camel_case_types)]
pub type ACCBANDS_RANGE = RangeAccelerationBands;

impl RangeAccelerationBands {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default width factor.
    pub const DEFAULT_FACTOR: f64 = 2.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `factor` is not finite or below 0.001.
    pub fn new_checked(period: usize, factor: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_min("factor", factor, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            period,
            factor,
            highs: WindowSum::new(period),
            lows: WindowSum::new(period),
            closes: WindowSum::new(period),
            count: 0,
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Middle line (the main output).
    pub fn value(&self) -> f64 {
        self.middle
    }

    /// Middle line: the mean close.
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(middle, upper, lower)`, one value per bar. A bar with a non-finite high, low
    /// or close gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        factor: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, factor)?;
        let [m, u, l] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.middle, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((m, u, l))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for RangeAccelerationBands {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_FACTOR).expect("default parameters are valid")
    }
}

impl Indicator for RangeAccelerationBands {
    fn name(&self) -> &str {
        "ACCBANDS_RANGE"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.highs.reset();
        self.lows.reset();
        self.closes.reset();
        self.count = 0;
        self.middle = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for RangeAccelerationBands {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        self.closes.push(bar.close);
        self.count += 1;
        let (h, l) = (self.highs.mean(), self.lows.mean());
        let width = (h - l) * self.factor;
        self.middle = self.closes.mean();
        self.upper = h + width;
        self.lower = l - width;
    }
}

impl Display for RangeAccelerationBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ACCBANDS_RANGE({}, {})", self.period, self.factor)
    }
}
