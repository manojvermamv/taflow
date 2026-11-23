use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::rolling::{min_max, RollingSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Vertical Horizontal Filter (VHF).
///
/// `(highest - lowest) / sum |price - price[1]|` over the last `period + 1` prices
/// (`period` changes). High readings mean a trend, low readings a range. The value is NaN
/// when the sum of changes is at most 1e-10 (a flat window).
///
/// Warm-up: NaN for the first `period` inputs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vhf`.
///
/// Streaming: the change sum is O(1) per update; the highest and lowest price scan the
/// window, O(period). Memory O(period).
#[derive(Debug, Clone)]
pub struct VerticalHorizontalFilter {
    period: usize,
    prices: RingBuffer<f64>,
    changes: RollingSum,
    value: f64,
    count: usize,
}

/// Short name for [`VerticalHorizontalFilter`].
pub type VHF = VerticalHorizontalFilter;

impl VerticalHorizontalFilter {
    /// Default lookback.
    pub const DEFAULT_PERIOD: usize = 28;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        Ok(Self {
            period,
            prices: RingBuffer::new(period + 1),
            changes: RollingSum::new(period),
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
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(super::run_slice(Self::new_checked(period)?, data))
    }
}

impl Default for VerticalHorizontalFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

impl Indicator for VerticalHorizontalFilter {
    fn name(&self) -> &str {
        "VHF"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.changes.reset();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for VerticalHorizontalFilter {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let sum = self.prices.latest().and_then(|prev| self.changes.push((x - prev).abs()));
        self.prices.push(x);
        self.count += 1;
        self.value = match sum {
            Some(s) if s > 1e-10 => {
                let (lo, hi) = min_max(&self.prices);
                (hi - lo) / s
            }
            _ => f64::NAN,
        };
        self.value
    }
}

impl Display for VerticalHorizontalFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VHF({})", self.period)
    }
}
