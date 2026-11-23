use std::fmt::Display;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Archer Moving Averages Trends (AMAT).
///
/// Two EMAs of the price (`fast` and `slow`, `alpha = 2 / (period + 1)`), both seeded with
/// the first price. The trend output is `1.0` when the fast EMA is above the slow one and
/// both rose on this bar, `-1.0` when the fast EMA is below the slow one and both fell,
/// else `0.0`. The strength output is `|fast - slow| / slow * 100` (NaN when the slow EMA
/// is exactly 0).
///
/// Warm-up: values from the first input; the first bar reads trend 0 and strength 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `amat`.
///
/// Streaming: O(1) per update and O(1) memory.
#[derive(Debug, Clone)]
pub struct ArcherMovingAveragesTrends {
    fast: usize,
    slow: usize,
    alpha_fast: f64,
    alpha_slow: f64,
    ema_fast: f64,
    ema_slow: f64,
    trend: f64,
    strength: f64,
    count: usize,
}

/// Short name for [`ArcherMovingAveragesTrends`].
pub type AMAT = ArcherMovingAveragesTrends;

impl ArcherMovingAveragesTrends {
    /// Default fast EMA period.
    pub const DEFAULT_FAST: usize = 10;
    /// Default slow EMA period.
    pub const DEFAULT_SLOW: usize = 50;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `fast`
    /// is 0, `slow` is below 2, or either is above
    /// [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(fast: usize, slow: usize) -> IndicatorResult<Self> {
        check_period("fast", fast, 1)?;
        check_period("slow", slow, 2)?;
        Ok(Self {
            fast,
            slow,
            alpha_fast: 2.0 / (fast as f64 + 1.0),
            alpha_slow: 2.0 / (slow as f64 + 1.0),
            ema_fast: f64::NAN,
            ema_slow: f64::NAN,
            trend: f64::NAN,
            strength: f64::NAN,
            count: 0,
        })
    }

    /// Trend state: `1.0` up, `-1.0` down, `0.0` none (NaN before the first input).
    pub fn trend(&self) -> f64 {
        self.trend
    }

    /// Spread of the two EMAs as a percentage of the slow EMA (NaN before the first
    /// input or when the slow EMA is 0).
    pub fn strength(&self) -> f64 {
        self.strength
    }

    /// Fast EMA (NaN before the first input).
    pub fn fast_ema(&self) -> f64 {
        self.ema_fast
    }

    /// Slow EMA (NaN before the first input).
    pub fn slow_ema(&self) -> f64 {
        self.ema_slow
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(trend, strength)`, one value per input. A non-finite input gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], fast: usize, slow: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(fast, slow)?;
        let mut trend = Vec::with_capacity(data.len());
        let mut strength = Vec::with_capacity(data.len());
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
                trend.push(ind.trend);
                strength.push(ind.strength);
            } else {
                trend.push(f64::NAN);
                strength.push(f64::NAN);
            }
        }
        Ok((trend, strength))
    }
}

impl Default for ArcherMovingAveragesTrends {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_FAST, Self::DEFAULT_SLOW).expect("valid defaults")
    }
}

impl Indicator for ArcherMovingAveragesTrends {
    fn name(&self) -> &str {
        "AMAT"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ema_fast = f64::NAN;
        self.ema_slow = f64::NAN;
        self.trend = f64::NAN;
        self.strength = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for ArcherMovingAveragesTrends {
    /// The trend state (see [`ArcherMovingAveragesTrends::trend`]).
    fn value(&self) -> f64 {
        self.trend
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.trend;
        }
        if self.count == 0 {
            self.ema_fast = x;
            self.ema_slow = x;
        }
        let (prev_fast, prev_slow) = (self.ema_fast, self.ema_slow);
        self.ema_fast += self.alpha_fast * (x - self.ema_fast);
        self.ema_slow += self.alpha_slow * (x - self.ema_slow);
        let (f, s) = (self.ema_fast, self.ema_slow);
        let long = if f > s && f > prev_fast && s > prev_slow { 1.0 } else { 0.0 };
        let short = if f < s && f < prev_fast && s < prev_slow { -1.0 } else { 0.0 };
        self.trend = long + short;
        self.strength = if s == 0.0 { f64::NAN } else { ((f - s).abs() / s) * 100.0 };
        self.count += 1;
        self.trend
    }
}

impl Display for ArcherMovingAveragesTrends {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AMAT({}, {})", self.fast, self.slow)
    }
}
