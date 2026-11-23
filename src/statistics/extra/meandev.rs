use std::fmt::Display;

use super::shared1::run_slice;
use super::shared2::SumWindow;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Rolling mean absolute deviation: the average of `|x - mean|` over the last `period`
/// values, where `mean` is the window mean.
///
/// A dispersion measure that, unlike the standard deviation, does not square outliers.
///
/// No warm-up: the window grows from the first value (a single value gives 0).
///
/// Ported from mihakralj/pinescript (MIT), indicator `meandev`.
///
/// Streaming: O(period) per update (the window is rescanned; the mean comes from a running
/// sum); memory O(period).
#[derive(Debug, Clone)]
pub struct RollingMeanDeviation {
    period: usize,
    win: SumWindow,
    value: f64,
}

/// Short name for [`RollingMeanDeviation`].
pub type MEANDEV = RollingMeanDeviation;

impl RollingMeanDeviation {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, win: SumWindow::new(period), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Default for RollingMeanDeviation {
    /// Settings: period 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RollingMeanDeviation {
    fn name(&self) -> &str {
        "MEANDEV"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.win.is_empty()
    }

    fn reset(&mut self) {
        self.win.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RollingMeanDeviation {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.win.push(x);
        let count = self.win.len();
        let mean = self.win.sum() / count as f64;
        let dev: f64 = (0..count).map(|k| (self.win.back(k) - mean).abs()).sum();
        self.value = dev / count as f64;
        self.value
    }
}

impl Display for RollingMeanDeviation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MEANDEV({})", self.period)
    }
}
