use std::fmt::Display;

use crate::core::compensated::WARMUP_EPSILON;
use crate::core::traits::Indicator;
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Moving Average with Variable Period (MAVP).
///
/// An EMA whose period is given per bar as a second input series. Each bar the period is
/// clamped to `min_period..=max_period`, `alpha = 2 / (p + 1)`, and
/// `raw += alpha * (price - raw)` (starting from 0). During warm-up the raw value is divided
/// by `1 - prod(1 - alpha_k)` over the bars so far, so the first output equals the first
/// price; the correction stops once that product falls to `1e-10` or below. There is a value
/// from the first bar on. The period does not have to be a whole number.
///
/// A bar where the price or the period is not finite is skipped (state unchanged).
///
/// Ported from mihakralj/pinescript (MIT), indicator `mavp`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct MovingAverageVariablePeriod {
    min_period: usize,
    max_period: usize,
    raw: f64,
    decay: f64,
    warmup: bool,
    value: f64,
    count: usize,
}

/// Short name for [`MovingAverageVariablePeriod`].
pub type MAVP = MovingAverageVariablePeriod;

impl MovingAverageVariablePeriod {
    /// Default lower bound on the per-bar period.
    pub const DEFAULT_MIN_PERIOD: usize = 2;
    /// Default upper bound on the per-bar period.
    pub const DEFAULT_MAX_PERIOD: usize = 30;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `min_period`
    ///   or `max_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `max_period < min_period`.
    pub fn new_checked(min_period: usize, max_period: usize) -> IndicatorResult<Self> {
        check_period("min_period", min_period, 1)?;
        check_period("max_period", max_period, 1)?;
        if max_period < min_period {
            return Err(IndicatorError::InvalidParameter {
                name: "max_period",
                value: max_period as f64,
                reason: "must be >= min_period",
            });
        }
        Ok(Self { min_period, max_period, raw: 0.0, decay: 1.0, warmup: true, value: f64::NAN, count: 0 })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one price and its period for this bar; returns the current value.
    /// A non-finite price or period leaves the state unchanged.
    pub fn update(&mut self, price: f64, period: f64) -> f64 {
        if !(price.is_finite() && period.is_finite()) {
            return self.value;
        }
        let p = (self.min_period as f64).max((self.max_period as f64).min(period));
        let a = 2.0 / (p + 1.0);
        self.raw += a * (price - self.raw);
        self.count += 1;
        self.value = if self.warmup {
            self.decay *= 1.0 - a;
            let denom = 1.0 - self.decay;
            let c = if denom > 0.0 { 1.0 / denom } else { 1.0 };
            self.warmup = self.decay > WARMUP_EPSILON;
            c * self.raw
        } else {
            self.raw
        };
        self.value
    }

    /// Batch version: runs the streaming indicator over `prices` with the per-bar `periods`.
    ///
    /// The output has one value per input. A bar where the price or the period is not finite
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// slices differ in length; otherwise the same as [`Self::new_checked`].
    pub fn compute_pair(prices: &[f64], periods: &[f64], min_period: usize, max_period: usize) -> IndicatorResult<Vec<f64>> {
        if prices.len() != periods.len() {
            return Err(IndicatorError::MismatchedLength { expected: prices.len(), actual: periods.len() });
        }
        let mut ind = Self::new_checked(min_period, max_period)?;
        Ok(prices
            .iter()
            .zip(periods)
            .map(|(&x, &p)| if x.is_finite() && p.is_finite() { ind.update(x, p) } else { f64::NAN })
            .collect())
    }
}

impl Default for MovingAverageVariablePeriod {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MIN_PERIOD, Self::DEFAULT_MAX_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for MovingAverageVariablePeriod {
    fn name(&self) -> &str {
        "MAVP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self { raw: 0.0, decay: 1.0, warmup: true, value: f64::NAN, count: 0, ..*self };
    }
}

impl Display for MovingAverageVariablePeriod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MAVP({}, {})", self.min_period, self.max_period)
    }
}
