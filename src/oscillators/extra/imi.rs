use std::fmt::Display;

use super::shared1::RunSum;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Intraday Momentum Index (IMI).
///
/// An RSI built from bar bodies: the sum of up bodies `close - open` (bars that closed above
/// their open) as a percentage of the sum of all bodies over `period` bars:
/// `100 * gains / (gains + losses)`, or 50 when both sums are 0.
///
/// No warm-up: while fewer than `period` bars exist, the sums cover the bars so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `imi`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct IntradayMomentumIndex {
    period: usize,
    gains: RunSum,
    losses: RunSum,
    value: f64,
}

/// Short name for [`IntradayMomentumIndex`].
pub type IMI = IntradayMomentumIndex;

impl IntradayMomentumIndex {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, gains: RunSum::new(period, true), losses: RunSum::new(period, true), value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite open or close gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    ind.value
                } else {
                    f64::NAN
                }
            })
            .collect())
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.close.is_finite()
    }
}

impl Default for IntradayMomentumIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for IntradayMomentumIndex {
    fn name(&self) -> &str {
        "IMI"
    }

    fn initialized(&self) -> bool {
        self.gains.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.gains.len() > 0
    }

    fn reset(&mut self) {
        self.gains.reset();
        self.losses.reset();
        self.value = f64::NAN;
    }
}

impl BarIndicator for IntradayMomentumIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (open, close) = (bar.open, bar.close);
        let (gain, loss) = if close > open {
            (close - open, 0.0)
        } else if close < open {
            (0.0, open - close)
        } else {
            (0.0, 0.0)
        };
        self.gains.push(gain);
        self.losses.push(loss);
        let total = self.gains.sum() + self.losses.sum();
        self.value = if total != 0.0 { (100.0 * self.gains.sum()) / total } else { 50.0 };
    }
}

impl Display for IntradayMomentumIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IMI({})", self.period)
    }
}
