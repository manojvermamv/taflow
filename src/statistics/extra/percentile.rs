use std::fmt::Display;

use super::shared1::run_slice;
use super::shared2::{quantile_sorted, SortedWindow};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Rolling percentile: the value at percentile `percentile` (0 to 100) of the last `length`
/// values.
///
/// The window is sorted and the value at rank `percentile / 100 * (n - 1)` is taken,
/// interpolating linearly between the two neighbouring values. 0 gives the window low, 50
/// the median and 100 the window high. The same indicator serves as a rolling quantile:
/// quantile level `q` is percentile `100 * q`.
///
/// No warm-up: the window grows from the first value (a single value is returned as is).
///
/// Ported from mihakralj/pinescript (MIT), indicator `percentile` (its `quantile`
/// indicator computes the same thing with the level given from 0 to 1).
///
/// Streaming: O(length) per update (a sorted copy of the window is kept); memory O(length).
#[derive(Debug, Clone)]
pub struct RollingPercentile {
    length: usize,
    percentile: f64,
    frac: f64,
    win: SortedWindow,
    value: f64,
}

/// Short name for [`RollingPercentile`].
pub type PERCENTILE = RollingPercentile;

impl RollingPercentile {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Default percentile.
    pub const DEFAULT_PERCENTILE: f64 = 25.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `percentile` is not in 0..=100 (or is NaN).
    pub fn new_checked(length: usize, percentile: f64) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_range("percentile", percentile, 0.0, 100.0, "must be in 0..=100")?;
        Ok(Self { length, percentile, frac: percentile / 100.0, win: SortedWindow::new(length), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize, percentile: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, percentile)?, data))
    }
}

impl Default for RollingPercentile {
    /// Settings: length 14, percentile 25.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_PERCENTILE).expect("default parameters are valid")
    }
}

impl Indicator for RollingPercentile {
    fn name(&self) -> &str {
        "PERCENTILE"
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

impl ValueIndicator for RollingPercentile {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.win.push(x);
        self.value = quantile_sorted(self.win.sorted(), self.frac);
        self.value
    }
}

impl Display for RollingPercentile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PERCENTILE({}, {})", self.length, self.percentile)
    }
}
