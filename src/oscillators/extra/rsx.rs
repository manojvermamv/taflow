use std::fmt::Display;

use super::shared1::run_values;
use crate::average::JurikMovingAverage;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Relative Strength Xtra (RSX), Jurik.
///
/// An RSI whose up moves `max(price - prev, 0)` and down moves `max(prev - price, 0)` are
/// each smoothed by a Jurik moving average ([`JurikMovingAverage`] with period `length`,
/// power 0.5 and the lowest phase, -100) instead of Wilder's average:
/// `100 - 100 / (1 + up / down)`, where `up / down` counts as 0 when the smoothed down move
/// is 0 (so the output is 0 there, as in the source).
///
/// The first price only sets the previous price, so the first output is NaN.
///
/// Ported from mihakralj/pinescript (MIT), indicator `rsx`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct RelativeStrengthXtra {
    length: usize,
    up: JurikMovingAverage,
    down: JurikMovingAverage,
    prev: f64,
    value: f64,
}

/// Short name for [`RelativeStrengthXtra`].
pub type RSX = RelativeStrengthXtra;

impl RelativeStrengthXtra {
    /// Default smoothing period.
    pub const DEFAULT_LENGTH: usize = 14;
    const POWER: f64 = 0.5;
    const PHASE: f64 = -100.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        let jma = JurikMovingAverage::new_checked(length, Self::PHASE, Self::POWER)?;
        Ok(Self { length, up: jma.clone(), down: jma, prev: f64::NAN, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(length)?, data))
    }
}

impl Default for RelativeStrengthXtra {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for RelativeStrengthXtra {
    fn name(&self) -> &str {
        "RSX"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.prev.is_nan()
    }

    fn reset(&mut self) {
        self.up.reset();
        self.down.reset();
        self.prev = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RelativeStrengthXtra {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        if self.prev.is_nan() {
            self.prev = x;
            return self.value;
        }
        let su = self.up.update_raw((x - self.prev).max(0.0));
        let sd = self.down.update_raw((self.prev - x).max(0.0));
        self.prev = x;
        let rs = if sd == 0.0 { 0.0 } else { su / sd };
        let denom = 1.0 + rs;
        let v = 100.0 - 100.0 / denom;
        self.value = if rs.is_finite() && denom != 0.0 && v.is_finite() { v } else { f64::NAN };
        self.value
    }
}

impl Display for RelativeStrengthXtra {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RSX({})", self.length)
    }
}
