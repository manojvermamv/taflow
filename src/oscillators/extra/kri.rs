use std::fmt::Display;

use super::shared1::{check_max, run_values, RunSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Kairi Relative Index (KRI).
///
/// The percentage distance of the price from its simple moving average:
/// `100 * (price - sma) / sma`, or 0 when the average is 0.
///
/// No warm-up: while fewer than `period` prices exist, the average covers the prices so far,
/// so the first value is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `kri`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct KairiRelativeIndex {
    period: usize,
    mean: RunSum,
    value: f64,
}

/// Short name for [`KairiRelativeIndex`].
pub type KRI = KairiRelativeIndex;

impl KairiRelativeIndex {
    /// Default average length.
    pub const DEFAULT_PERIOD: usize = 14;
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
        Ok(Self { period, mean: RunSum::new(period, false), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for KairiRelativeIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for KairiRelativeIndex {
    fn name(&self) -> &str {
        "KRI"
    }

    fn initialized(&self) -> bool {
        self.mean.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.mean.len() > 0
    }

    fn reset(&mut self) {
        self.mean.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for KairiRelativeIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.mean.push(x);
        let mean = self.mean.mean();
        self.value = if mean != 0.0 { 100.0 * (x - mean) / mean } else { 0.0 };
        self.value
    }
}

impl Display for KairiRelativeIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KRI({})", self.period)
    }
}
