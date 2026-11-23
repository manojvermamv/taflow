use std::fmt::Display;

use crate::core::rolling::RollingSum;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Chande Range Action Verification Index (RAVI).
///
/// `|SMA(short) - SMA(long)| / |SMA(long)| * 100`: the percentage gap between a fast and
/// a slow simple average of the price. High readings (Chande uses 3%) suggest a trend, low
/// readings a range. The value is NaN when `|SMA(long)| <= 1e-10`.
///
/// Warm-up: NaN for the first `long_period - 1` inputs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ravi`.
///
/// Streaming: O(1) per update; memory O(long_period).
#[derive(Debug, Clone)]
pub struct RangeActionVerificationIndex {
    short_period: usize,
    long_period: usize,
    short: RollingSum,
    long: RollingSum,
    value: f64,
    count: usize,
}

/// Short name for [`RangeActionVerificationIndex`].
pub type RAVI = RangeActionVerificationIndex;

impl RangeActionVerificationIndex {
    /// Default fast SMA period.
    pub const DEFAULT_SHORT_PERIOD: usize = 7;
    /// Default slow SMA period.
    pub const DEFAULT_LONG_PERIOD: usize = 65;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `short_period` is 0, `long_period` is below 2, either is above
    /// [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or `short_period >= long_period`.
    pub fn new_checked(short_period: usize, long_period: usize) -> IndicatorResult<Self> {
        check_period("short_period", short_period, 1)?;
        check_period("long_period", long_period, 2)?;
        if short_period >= long_period {
            return Err(IndicatorError::InvalidParameter {
                name: "short_period",
                value: short_period as f64,
                reason: "must be below long_period",
            });
        }
        Ok(Self {
            short_period,
            long_period,
            short: RollingSum::new(short_period),
            long: RollingSum::new(long_period),
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], short_period: usize, long_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(super::run_slice(Self::new_checked(short_period, long_period)?, data))
    }
}

impl Default for RangeActionVerificationIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SHORT_PERIOD, Self::DEFAULT_LONG_PERIOD).expect("valid defaults")
    }
}

impl Indicator for RangeActionVerificationIndex {
    fn name(&self) -> &str {
        "RAVI"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.short.reset();
        self.long.reset();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for RangeActionVerificationIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let short = self.short.push(x).map(|s| s / self.short_period as f64);
        let long = self.long.push(x).map(|s| s / self.long_period as f64);
        self.value = match (short, long) {
            (Some(s), Some(l)) if l.abs() > 1e-10 => ((s - l).abs() / l.abs()) * 100.0,
            _ => f64::NAN,
        };
        self.value
    }
}

impl Display for RangeActionVerificationIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RAVI({}, {})", self.short_period, self.long_period)
    }
}
