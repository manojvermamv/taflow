use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Ahrens Moving Average (AHRENS).
///
/// A recursive filter that steps towards the price by the distance from the midpoint of
/// its previous value and its value `period` bars ago:
/// `ahrens = prev + (price - (prev + ahrens[period]) / 2) / period`. Until `period` values
/// exist, the price stands in for the missing ones (so the first value equals the first
/// price). There is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ahrens`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct AhrensMovingAverage {
    period: usize,
    buffer: Vec<f64>,
    head: usize,
    value: f64,
    count: usize,
}

/// Short name for [`AhrensMovingAverage`].
pub type AHRENS = AhrensMovingAverage;

impl AhrensMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, buffer: vec![f64::NAN; period], head: 0, value: f64::NAN, count: 0 })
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

impl Indicator for AhrensMovingAverage {
    fn name(&self) -> &str {
        "AHRENS"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.fill(f64::NAN);
        self.head = 0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for AhrensMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let prev = if self.value.is_finite() { self.value } else { x };
        let lagged_raw = self.buffer[self.head];
        let lagged = if lagged_raw.is_finite() { lagged_raw } else { x };
        let midpoint = (prev + lagged) * 0.5;
        self.value = prev + (x - midpoint) / self.period as f64;
        self.buffer[self.head] = self.value;
        self.head = (self.head + 1) % self.period;
        self.count += 1;
        self.value
    }
}

impl MovingAverage for AhrensMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for AhrensMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AHRENS({})", self.period)
    }
}
