use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Holt Exponential Moving Average (HOLT).
///
/// Holt's double exponential smoothing: a level and a trend,
/// `level = alpha * price + (1 - alpha) * (level + trend)`,
/// `trend = gamma * (level - previous level) + (1 - gamma) * trend`, plotted as the
/// one-step forecast `level + trend`. `alpha = 2 / (period + 1)`; `gamma = 0` means "use
/// `alpha`". The first bar sets the level to the price (trend 0) and outputs the price, so
/// there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `holt`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct HoltExponentialMovingAverage {
    period: usize,
    gamma_input: f64,
    alpha: f64,
    gamma: f64,
    level: f64,
    trend: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HoltExponentialMovingAverage`].
pub type HOLT = HoltExponentialMovingAverage;

impl HoltExponentialMovingAverage {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default trend factor: 0 means "the same as `alpha`".
    pub const DEFAULT_GAMMA: f64 = 0.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `gamma`
    ///   is not in `0..=1` (NaN included).
    pub fn new_checked(period: usize, gamma: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("gamma", gamma, 0.0, 1.0, "must be in 0..=1 (0 = same as alpha)")?;
        let alpha = 2.0 / (period as f64 + 1.0);
        Ok(Self {
            period,
            gamma_input: gamma,
            alpha,
            gamma: if gamma > 0.0 { gamma } else { alpha },
            level: f64::NAN,
            trend: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Current level (NaN before the first input).
    pub fn level(&self) -> f64 {
        self.level
    }

    /// Current trend (0 before the second input).
    pub fn trend(&self) -> f64 {
        self.trend
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, gamma: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, gamma)?, data))
    }
}

impl Default for HoltExponentialMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_GAMMA).expect("valid defaults")
    }
}

impl Indicator for HoltExponentialMovingAverage {
    fn name(&self) -> &str {
        "HOLT"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.level = f64::NAN;
        self.trend = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for HoltExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        if !self.level.is_finite() {
            self.level = x;
            self.trend = 0.0;
            self.value = x;
            return self.value;
        }
        let prev_level = self.level;
        self.level = self.alpha * x + (1.0 - self.alpha) * (prev_level + self.trend);
        self.trend = self.gamma * (self.level - prev_level) + (1.0 - self.gamma) * self.trend;
        self.value = self.level + self.trend;
        self.value
    }
}

impl MovingAverage for HoltExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for HoltExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HOLT({}, {})", self.period, self.gamma_input)
    }
}

/// Holt-Winters Moving Average (HWMA).
///
/// Triple exponential smoothing of a level `F`, a velocity `V` and an acceleration `A`:
/// `F = a * price + (1 - a) * (F + V + A / 2)`, `V = b * (F - previous F) + (1 - b) * (V + A)`,
/// `A = g * (V - previous V) + (1 - g) * A`, plotted as `F + V + A / 2`, with
/// `a = 2 / (period + 1)` and `b = g = 1 / period`. The first bar sets `F` to the price
/// (with `V = A = 0`) and outputs it, so there is a value from the first bar on.
///
/// A non-finite input is skipped and leaves the state unchanged. (The original instead
/// coasts the state forward over such a gap.)
///
/// Ported from mihakralj/pinescript (MIT), indicator `hwma`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct HoltWintersMovingAverage {
    period: usize,
    a: f64,
    b: f64,
    g: f64,
    level: f64,
    velocity: f64,
    acceleration: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HoltWintersMovingAverage`].
pub type HWMA = HoltWintersMovingAverage;

impl HoltWintersMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let p = period as f64;
        Ok(Self {
            period,
            a: 2.0 / (p + 1.0),
            b: 1.0 / p,
            g: 1.0 / p,
            level: f64::NAN,
            velocity: 0.0,
            acceleration: 0.0,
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
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for HoltWintersMovingAverage {
    fn name(&self) -> &str {
        "HWMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.level = f64::NAN;
        self.velocity = 0.0;
        self.acceleration = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for HoltWintersMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        if !self.level.is_finite() {
            self.level = x;
            self.value = x;
            return self.value;
        }
        let (prev_f, prev_v, prev_a) = (self.level, self.velocity, self.acceleration);
        self.level = self.a * x + (1.0 - self.a) * (prev_f + prev_v + 0.5 * prev_a);
        self.velocity = self.b * (self.level - prev_f) + (1.0 - self.b) * (prev_v + prev_a);
        self.acceleration = self.g * (self.velocity - prev_v) + (1.0 - self.g) * prev_a;
        self.value = self.level + self.velocity + 0.5 * self.acceleration;
        self.value
    }
}

impl MovingAverage for HoltWintersMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for HoltWintersMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HWMA({})", self.period)
    }
}
