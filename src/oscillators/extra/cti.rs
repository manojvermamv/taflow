use std::fmt::Display;

use super::shared1::{run_values, RegWindow};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Correlation Trend Indicator (CTI).
///
/// The Pearson correlation between the last `period` prices and a straight time index, so
/// +1 is a perfectly straight rise, -1 a perfectly straight fall and 0 no linear trend. A
/// flat window gives 0. The result is clamped to `[-1, 1]`.
///
/// Warm-up: NaN for the first price; while fewer than `period` prices exist the correlation
/// covers the prices so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cti`.
///
/// Streaming: O(1) per update (running sums); memory O(period).
#[derive(Debug, Clone)]
pub struct CorrelationTrendIndicator {
    period: usize,
    window: RegWindow,
    value: f64,
}

/// Short name for [`CorrelationTrendIndicator`].
pub type CTI = CorrelationTrendIndicator;

impl CorrelationTrendIndicator {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        Ok(Self { period, window: RegWindow::new(period), value: f64::NAN })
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

impl Default for CorrelationTrendIndicator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for CorrelationTrendIndicator {
    fn name(&self) -> &str {
        "CTI"
    }

    fn initialized(&self) -> bool {
        self.window.len() >= 2
    }

    fn has_inputs(&self) -> bool {
        self.window.len() > 0
    }

    fn reset(&mut self) {
        self.window.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for CorrelationTrendIndicator {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.window.push(x);
        if self.window.len() < 2 {
            return self.value;
        }
        let n = self.window.len() as f64;
        let sum_x = (n * (n - 1.0)) / 2.0;
        let sum_x2 = (n * (n - 1.0) * (2.0 * n - 1.0)) / 6.0;
        let (sum_y, sum_y2, sum_xy) = self.window.sums();
        let denom_x = n * sum_x2 - sum_x * sum_x;
        let denom_y = n * sum_y2 - sum_y * sum_y;
        let denom = denom_x * denom_y;
        self.value = if denom <= 0.0 {
            0.0
        } else {
            let r = (n * sum_xy - sum_x * sum_y) / denom.sqrt();
            r.clamp(-1.0, 1.0)
        };
        self.value
    }
}

impl Display for CorrelationTrendIndicator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CTI({})", self.period)
    }
}
