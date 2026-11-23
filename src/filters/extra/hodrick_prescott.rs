//! One-sided (recursive) Hodrick-Prescott trend filter.

use std::fmt::Display;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_range;

/// One-sided Hodrick-Prescott filter (HP): a recursive trend and the cycle around it.
///
/// The classic Hodrick-Prescott filter fits the whole series at once. This version is a
/// causal recursive approximation: with `root = sqrt(lambda) / 2` and
/// `alpha = (root - 1) / (root + 1)` clamped to `0.0001..=0.9999`,
/// `trend = (1 - alpha) x + alpha trend[1] + alpha / 2 * (trend[1] - trend[2])`.
/// The main output is the trend; [`cycle`](Self::cycle) is `x - trend`. A larger `lambda`
/// gives a stiffer trend.
///
/// Warm-up: the first trend value is the first input; on the second input the missing
/// `trend[2]` is taken as `trend[1]`. Both outputs exist from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hp`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HodrickPrescottFilter {
    lambda: f64,
    alpha: f64,
    trend1: f64,
    trend2: f64,
    cycle: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HodrickPrescottFilter`].
pub type HP = HodrickPrescottFilter;

impl HodrickPrescottFilter {
    /// Default smoothing parameter.
    pub const DEFAULT_LAMBDA: f64 = 677.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `lambda`
    /// is not finite or below 0.1.
    pub fn new_checked(lambda: f64) -> IndicatorResult<Self> {
        check_range("lambda", lambda, 0.1, f64::MAX, "must be finite and >= 0.1")?;
        let root = lambda.sqrt() * 0.5;
        let alpha = ((root - 1.0) / (root + 1.0)).clamp(0.0001, 0.9999);
        Ok(Self { lambda, alpha, trend1: f64::NAN, trend2: f64::NAN, cycle: f64::NAN, value: f64::NAN, count: 0 })
    }

    /// The cycle: input minus trend (NaN before the first input).
    pub fn cycle(&self) -> f64 {
        self.cycle
    }

    /// Batch version: runs the streaming filter over `data`. Returns `(trend, cycle)`.
    ///
    /// Each output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], lambda: f64) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(lambda)?;
        let mut trend = Vec::with_capacity(data.len());
        let mut cycle = Vec::with_capacity(data.len());
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
                trend.push(if ind.value.is_finite() { ind.value } else { f64::NAN });
                cycle.push(if ind.cycle.is_finite() { ind.cycle } else { f64::NAN });
            } else {
                trend.push(f64::NAN);
                cycle.push(f64::NAN);
            }
        }
        Ok((trend, cycle))
    }
}

impl Default for HodrickPrescottFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LAMBDA).expect("default parameters are valid")
    }
}

impl Indicator for HodrickPrescottFilter {
    fn name(&self) -> &str {
        "HP"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.trend1 = f64::NAN;
        self.trend2 = f64::NAN;
        self.cycle = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for HodrickPrescottFilter {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let trend = if self.count == 0 {
            x
        } else {
            let p1 = self.trend1;
            let p2 = if self.count >= 2 { self.trend2 } else { p1 };
            let a = self.alpha;
            (1.0 - a) * x + a * p1 + 0.5 * a * (p1 - p2)
        };
        self.trend2 = self.trend1;
        self.trend1 = trend;
        self.cycle = x - trend;
        self.value = trend;
        self.count += 1;
        self.value
    }
}

impl Display for HodrickPrescottFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HP({})", self.lambda)
    }
}
