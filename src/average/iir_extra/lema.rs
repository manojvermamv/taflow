use std::fmt::Display;

use super::run_slice;
use crate::core::compensated::CompensatedEma;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Leader Exponential Moving Average (LEMA).
///
/// Siligardos' leading EMA: `ema(price) + ema(price - ema(price))`, both with
/// `alpha = 2 / (period + 1)`. The second term smooths the tracking error of the first and
/// adds it back, so the line leans ahead of a plain EMA.
///
/// Both EMAs use a bias-corrected warm-up (the raw EMA divided by `1 - (1 - alpha)^n`), so
/// there is a value from the first bar on and it starts on price.
///
/// A non-finite input is skipped and leaves the state unchanged. (The original reads it as 0.)
///
/// Ported from mihakralj/pinescript (MIT), indicator `lema`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct LeaderExponentialMovingAverage {
    period: usize,
    ema1: CompensatedEma,
    ema2: CompensatedEma,
    value: f64,
}

/// Short name for [`LeaderExponentialMovingAverage`].
pub type LEMA = LeaderExponentialMovingAverage;

impl LeaderExponentialMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            ema1: CompensatedEma::with_period(period),
            ema2: CompensatedEma::with_period(period),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for LeaderExponentialMovingAverage {
    fn name(&self) -> &str {
        "LEMA"
    }

    fn initialized(&self) -> bool {
        self.ema1.count() > 0
    }

    fn has_inputs(&self) -> bool {
        self.ema1.count() > 0
    }

    fn reset(&mut self) {
        self.ema1.reset();
        self.ema2.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for LeaderExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let e1 = self.ema1.update(x);
        let e2 = self.ema2.update(x - e1);
        self.value = e1 + e2;
        self.value
    }
}

impl MovingAverage for LeaderExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.ema1.count()
    }
}

impl Display for LeaderExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LEMA({})", self.period)
    }
}
