use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Regularized Exponential Moving Average (REMA).
///
/// An EMA step blended with a regularization term:
/// `ema = rema + alpha * (price - rema)` with `alpha = 2 / (period + 1)`,
/// `reg = rema + (rema - prev_rema)`, and `rema = reg + lambda * (ema - reg)`.
/// As in the source, `prev_rema` is set to the current value just before it is read, so the
/// momentum term is always 0 and the result is an EMA stepped by `alpha * lambda`
/// (`lambda = 1` is the plain EMA step; `lambda = 0` holds the line still). The first bar sets
/// the average to the price, so there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `rema`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct RegularizedExponentialMovingAverage {
    period: usize,
    lambda: f64,
    alpha: f64,
    value: f64,
    count: usize,
}

/// Short name for [`RegularizedExponentialMovingAverage`].
pub type REMA = RegularizedExponentialMovingAverage;

impl RegularizedExponentialMovingAverage {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default regularization weight.
    pub const DEFAULT_LAMBDA: f64 = 0.5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `lambda` is not in `0..=1` (NaN included).
    pub fn new_checked(period: usize, lambda: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("lambda", lambda, 0.0, 1.0, "must be in 0..=1")?;
        Ok(Self { period, lambda, alpha: 2.0 / (period as f64 + 1.0), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, lambda: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, lambda)?, data))
    }
}

impl Default for RegularizedExponentialMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_LAMBDA).expect("default parameters are valid")
    }
}

impl Indicator for RegularizedExponentialMovingAverage {
    fn name(&self) -> &str {
        "REMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for RegularizedExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        if self.count == 0 {
            self.value = x;
        } else {
            let rema = self.value;
            let prev_rema = rema;
            let ema = self.alpha * (x - rema) + rema;
            let reg = rema + (rema - prev_rema);
            self.value = self.lambda * (ema - reg) + reg;
        }
        self.count += 1;
        self.value
    }
}

impl MovingAverage for RegularizedExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for RegularizedExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "REMA({}, {})", self.period, self.lambda)
    }
}
