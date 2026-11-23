use std::fmt::Display;

use super::shared1::run_values;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Psychological Line (PSL).
///
/// The share of the last `period` bars that closed above the previous bar, in percent:
/// `100 * ups / bars`, where a bar counts as up when its price is above the previous price.
/// Range 0..100.
///
/// No NaN warm-up: until `period` prices exist the share is taken over the prices seen so far.
/// The first price has no previous price, so it counts as not up and gives 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `psl`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct PsychologicalLine {
    period: usize,
    flags: RingBuffer<f64>,
    ups: u64,
    prev: f64,
    value: f64,
}

/// Short name for [`PsychologicalLine`].
pub type PSL = PsychologicalLine;

impl PsychologicalLine {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 12;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, flags: RingBuffer::new(period), ups: 0, prev: f64::NAN, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for PsychologicalLine {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for PsychologicalLine {
    fn name(&self) -> &str {
        "PSL"
    }

    fn initialized(&self) -> bool {
        !self.flags.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.flags.is_empty()
    }

    fn reset(&mut self) {
        self.flags.clear();
        self.ups = 0;
        self.prev = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for PsychologicalLine {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let up = !self.prev.is_nan() && x > self.prev;
        self.prev = x;
        if let Some(old) = self.flags.push(if up { 1.0 } else { 0.0 }) {
            if old > 0.0 {
                self.ups -= 1;
            }
        }
        if up {
            self.ups += 1;
        }
        self.value = (100.0 * self.ups as f64) / self.flags.len() as f64;
        self.value
    }
}

impl Display for PsychologicalLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PSL({})", self.period)
    }
}
