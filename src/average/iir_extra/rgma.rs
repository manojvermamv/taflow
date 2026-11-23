use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Largest number of cascaded passes.
const MAX_PASSES: usize = 10;

/// Recursive Gaussian Moving Average (RGMA).
///
/// A cascade of `passes` single-pole EMA filters, each fed by the one before it (already
/// updated this bar), with `alpha = 2 / (period / sqrt(passes) + 1)`. More passes bring the
/// impulse response closer to a Gaussian; dividing the period by `sqrt(passes)` keeps the
/// overall smoothing length about the same. The first bar sets every stage to the price, so
/// there is a value from the first bar on. Output: the last stage.
///
/// Ported from mihakralj/pinescript (MIT), indicator `rgma`.
///
/// Streaming: O(passes) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct RecursiveGaussianMovingAverage {
    period: usize,
    passes: usize,
    alpha: f64,
    filters: [f64; MAX_PASSES],
    value: f64,
    count: usize,
}

/// Short name for [`RecursiveGaussianMovingAverage`].
pub type RGMA = RecursiveGaussianMovingAverage;

impl RecursiveGaussianMovingAverage {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default number of passes.
    pub const DEFAULT_PASSES: usize = 3;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `passes` is not in `1..=10`.
    pub fn new_checked(period: usize, passes: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        if !(1..=MAX_PASSES).contains(&passes) {
            return Err(crate::core::types::IndicatorError::InvalidParameter {
                name: "passes",
                value: passes as f64,
                reason: "must be in 1..=10",
            });
        }
        let alpha = 2.0 / (period as f64 / (passes as f64).sqrt() + 1.0);
        Ok(Self { period, passes, alpha, filters: [f64::NAN; MAX_PASSES], value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, passes: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, passes)?, data))
    }
}

impl Default for RecursiveGaussianMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_PASSES).expect("default parameters are valid")
    }
}

impl Indicator for RecursiveGaussianMovingAverage {
    fn name(&self) -> &str {
        "RGMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.filters = [f64::NAN; MAX_PASSES];
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for RecursiveGaussianMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let f = &mut self.filters[..self.passes];
        if self.count == 0 {
            f.fill(x);
        } else {
            let a = self.alpha;
            f[0] += a * (x - f[0]);
            for k in 1..f.len() {
                f[k] += a * (f[k - 1] - f[k]);
            }
        }
        self.count += 1;
        self.value = f[f.len() - 1];
        self.value
    }
}

impl MovingAverage for RecursiveGaussianMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for RecursiveGaussianMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RGMA({}, {})", self.period, self.passes)
    }
}
