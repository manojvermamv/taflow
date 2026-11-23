use std::fmt::Display;

use super::common::{run_slice, MonotonicExtreme, WindowSums};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Ulcer Index with a rolling high (`ui` of the ported library): the root mean square of
/// the percentage drawdowns over the last `period` values, where each value's drawdown is
/// measured from the highest value of the `period` values ending at it:
/// `dd = 100 * (x - highest) / highest` (0 when the highest is 0), and
/// `UI = sqrt(sum(dd^2, period) / period)`.
///
/// taflow's [`UlcerIndex`](crate::volatility::UlcerIndex) measures every value in the window
/// from the one highest value of the current window instead, and is unchanged.
///
/// Warm-up: NaN for the first `period - 1` values.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ui`.
///
/// Streaming: O(1) amortised per update (monotonic queue, running sum); memory O(period).
#[derive(Debug, Clone)]
pub struct RollingHighUlcerIndex {
    period: usize,
    highest: MonotonicExtreme,
    squares: WindowSums,
    value: f64,
}

/// Short name for [`RollingHighUlcerIndex`] (`UI` is taken).
pub type UIRH = RollingHighUlcerIndex;

impl RollingHighUlcerIndex {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            highest: MonotonicExtreme::new(period, true),
            squares: WindowSums::new(period),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Default for RollingHighUlcerIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RollingHighUlcerIndex {
    fn name(&self) -> &str {
        "UIRH"
    }

    fn initialized(&self) -> bool {
        self.squares.is_full()
    }

    fn has_inputs(&self) -> bool {
        self.squares.len() > 0
    }

    fn reset(&mut self) {
        self.highest.reset();
        self.squares.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RollingHighUlcerIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let highest = self.highest.push(x);
        let dd = if highest != 0.0 { (x - highest) / highest * 100.0 } else { 0.0 };
        self.squares.push(dd * dd);
        if self.squares.is_full() {
            let mean = self.squares.sum() / self.period as f64;
            self.value = (if mean > 0.0 { mean } else { 0.0 }).sqrt();
        }
        self.value
    }
}

impl Display for RollingHighUlcerIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UIRH({})", self.period)
    }
}
