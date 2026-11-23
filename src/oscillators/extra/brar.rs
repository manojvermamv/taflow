use std::fmt::Display;

use super::shared1::{check_max, columns, RunSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Bull-Bear Power Ratio (BRAR).
///
/// Two ratios of rolling sums over `period` bars, scaled to 100:
/// - BR = `100 * sum(max(0, high - prev_close)) / sum(max(0, prev_close - low))`;
/// - AR = `100 * sum(max(0, high - open)) / sum(max(0, open - low))`.
///
/// Each is 100 when its denominator sum is 0. On the first bar (or after a bar whose close
/// was not finite) the bar's open stands in for the previous close.
///
/// No warm-up: while fewer than `period` bars exist, the sums cover the bars so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `brar`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct BullBearPowerRatio {
    period: usize,
    sums: [RunSum; 4],
    prev_close: f64,
    br: f64,
    ar: f64,
}

/// Short name for [`BullBearPowerRatio`].
pub type BRAR = BullBearPowerRatio;

impl BullBearPowerRatio {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 26;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_max(period, Self::MAX_PERIOD)?;
        Ok(Self {
            period,
            sums: std::array::from_fn(|_| RunSum::new(period, true)),
            prev_close: f64::NAN,
            br: f64::NAN,
            ar: f64::NAN,
        })
    }

    /// BR (the main output).
    pub fn value(&self) -> f64 {
        self.br
    }

    /// BR: buying against selling pressure measured from the previous close.
    pub fn br(&self) -> f64 {
        self.br
    }

    /// AR: buying against selling pressure measured from the open.
    pub fn ar(&self) -> f64 {
        self.ar
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(br, ar)`, one value per bar. A bar with a non-finite open, high or low gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let [br, ar] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.br, ind.ar]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((br, ar))
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for BullBearPowerRatio {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for BullBearPowerRatio {
    fn name(&self) -> &str {
        "BRAR"
    }

    fn initialized(&self) -> bool {
        self.sums[0].len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.sums[0].len() > 0
    }

    fn reset(&mut self) {
        self.sums.iter_mut().for_each(RunSum::reset);
        self.prev_close = f64::NAN;
        self.br = f64::NAN;
        self.ar = f64::NAN;
    }
}

impl BarIndicator for BullBearPowerRatio {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (open, high, low) = (bar.open, bar.high, bar.low);
        let prev = if self.prev_close.is_finite() { self.prev_close } else { open };
        self.prev_close = bar.close;
        let parts = [(high - prev).max(0.0), (prev - low).max(0.0), (high - open).max(0.0), (open - low).max(0.0)];
        for (s, p) in self.sums.iter_mut().zip(parts) {
            s.push(p);
        }
        let [bn, bd, an, ad] = &self.sums;
        self.br = if bd.sum() != 0.0 { (bn.sum() / bd.sum()) * 100.0 } else { 100.0 };
        self.ar = if ad.sum() != 0.0 { (an.sum() / ad.sum()) * 100.0 } else { 100.0 };
    }
}

impl Display for BullBearPowerRatio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BRAR({})", self.period)
    }
}
