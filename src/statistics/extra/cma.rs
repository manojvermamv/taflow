use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;

/// Cumulative Moving Average (CMA): the mean of every value seen so far.
///
/// Updated in the running (Welford) form `mean += (x - mean) / n`, where `n` counts the
/// values so far. There is no lookback: early values move it quickly, later ones less and
/// less. The cumulative mean (`cummean`) of the same sources is the same quantity.
///
/// No warm-up: the first value is its own mean.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cma`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct CumulativeMovingAverage {
    mean: f64,
    count: usize,
    value: f64,
}

/// Short name for [`CumulativeMovingAverage`].
pub type CMA = CumulativeMovingAverage;

impl CumulativeMovingAverage {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { mean: 0.0, count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }
}

impl Default for CumulativeMovingAverage {
    fn default() -> Self {
        Self { mean: 0.0, count: 0, value: f64::NAN }
    }
}

impl Indicator for CumulativeMovingAverage {
    fn name(&self) -> &str {
        "CMA"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl ValueIndicator for CumulativeMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.mean += (x - self.mean) / self.count as f64;
        self.value = if self.mean.is_finite() { self.mean } else { f64::NAN };
        self.value
    }
}

impl Display for CumulativeMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CMA")
    }
}
