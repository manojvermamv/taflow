use std::fmt::Display;

use super::shared1::run_values;
use crate::average::JurikMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Jurik Velocity (VEL): the price change over `length` bars, `price - price[length]`,
/// smoothed by a Jurik moving average ([`JurikMovingAverage`] with period `length`, power 0.2
/// and the highest phase, 100).
///
/// Warm-up: the first `length` prices have no earlier price to compare with; the smoother is
/// fed 0 for them (as in the source) and the output is NaN until price `length + 1`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vel`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct JurikVelocity {
    length: usize,
    prices: RingBuffer<f64>,
    jma: JurikMovingAverage,
    value: f64,
}

/// Short name for [`JurikVelocity`].
pub type VEL = JurikVelocity;

impl JurikVelocity {
    /// Default lookback and smoothing period.
    pub const DEFAULT_LENGTH: usize = 10;
    const POWER: f64 = 0.2;
    const PHASE: f64 = 100.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self {
            length,
            prices: RingBuffer::new(length + 1),
            jma: JurikMovingAverage::new_checked(length, Self::PHASE, Self::POWER)?,
            value: f64::NAN,
        })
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

impl Default for JurikVelocity {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for JurikVelocity {
    fn name(&self) -> &str {
        "VEL"
    }

    fn initialized(&self) -> bool {
        self.prices.is_full()
    }

    fn has_inputs(&self) -> bool {
        !self.prices.is_empty()
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.jma.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for JurikVelocity {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.prices.push(x);
        let diff = self.prices.get_back(self.length).map_or(0.0, |back| x - back);
        let smoothed = self.jma.update_raw(diff);
        if self.prices.is_full() && smoothed.is_finite() {
            self.value = smoothed;
        }
        self.value
    }
}

impl Display for JurikVelocity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VEL({})", self.length)
    }
}
