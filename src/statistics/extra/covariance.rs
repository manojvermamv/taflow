use std::fmt::Display;

use super::shared1::{check_period_max, run_pair, NanWindow};
use crate::core::traits::Indicator;
use crate::core::types::IndicatorResult;

/// Rolling population covariance of two series.
///
/// Over the last `period` pairs: `mean(a * b) - mean(a) * mean(b)`, computed from running
/// sums. Positive when the series move together, negative when they move against each
/// other.
///
/// Warm-up: the window grows from the first pair, and there is a value from the second pair
/// on (NaN for the first).
///
/// Ported from mihakralj/pinescript (MIT), indicator `covariance`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct RollingCovariance {
    period: usize,
    a: NanWindow,
    b: NanWindow,
    ab: NanWindow,
    value: f64,
}

/// Short name for [`RollingCovariance`].
pub type COVARIANCE = RollingCovariance;

impl RollingCovariance {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Largest window length accepted.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it
    /// is below 2 or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period_max("period", period, 2, Self::MAX_PERIOD, "must be in 2..=5000")?;
        Ok(Self { period, a: NanWindow::new(period), b: NanWindow::new(period), ab: NanWindow::new(period), value: f64::NAN })
    }

    /// Current covariance (NaN before the second pair).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one value of each series; returns the covariance. A pair with a non-finite
    /// value is skipped (the state is unchanged and the current value is returned).
    pub fn update(&mut self, a: f64, b: f64) -> f64 {
        if !a.is_finite() || !b.is_finite() {
            return self.value;
        }
        self.a.push(a);
        self.b.push(b);
        self.ab.push(a * b);
        let n = self.a.count();
        self.value = if n > 1 {
            let c = n as f64;
            self.ab.sum() / c - (self.a.sum() / c) * (self.b.sum() / c)
        } else {
            f64::NAN
        };
        self.value
    }

    /// Batch version: runs the streaming indicator over the two series.
    ///
    /// One value per pair. A pair with a non-finite value gives NaN and does not change the
    /// state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], or
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(a: &[f64], b: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        run_pair(&mut ind, a, b, |x, p, q| x.update(p, q))
    }
}

impl Default for RollingCovariance {
    /// Settings: period 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RollingCovariance {
    fn name(&self) -> &str {
        "COVARIANCE"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.a.count() > 0
    }

    fn reset(&mut self) {
        self.a.reset();
        self.b.reset();
        self.ab.reset();
        self.value = f64::NAN;
    }
}

impl Display for RollingCovariance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "COVARIANCE({})", self.period)
    }
}
