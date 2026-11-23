use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Rolling sum of the last `length` values, kept with second-order Kahan-Babuska
/// compensation so the running total does not drift over many additions and removals.
///
/// No warm-up: before the window is full the output is the sum of the values so far.
/// The total is also rebuilt from the window every 10,000 updates.
///
/// Ported from mihakralj/pinescript (MIT), indicator `sum`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct CompensatedRollingSum {
    length: usize,
    buf: RingBuffer<f64>,
    sum: f64,
    c: f64,
    cc: f64,
    since_reseed: usize,
    value: f64,
}

/// Short name for [`CompensatedRollingSum`].
pub type SUM = CompensatedRollingSum;

impl CompensatedRollingSum {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;
    const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, buf: RingBuffer::new(length), sum: 0.0, c: 0.0, cc: 0.0, since_reseed: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    /// Adds `v` to the compensated total.
    fn add(&mut self, v: f64) {
        let y = v - self.c;
        let t = self.sum + y;
        self.c = t - self.sum - y;
        self.sum = t;
        let z = self.c - self.cc;
        let tt = self.sum + z;
        self.cc = tt - self.sum - z;
        self.sum = tt;
    }
}

impl Default for CompensatedRollingSum {
    /// Settings: length 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for CompensatedRollingSum {
    fn name(&self) -> &str {
        "SUM"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.length).expect("length was validated");
    }
}

impl ValueIndicator for CompensatedRollingSum {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        if let Some(old) = self.buf.push(x) {
            self.add(-old);
        }
        self.add(x);
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            (self.sum, self.c, self.cc) = (0.0, 0.0, 0.0);
            for i in 0..self.buf.len() {
                let v = self.buf.get_back(self.buf.len() - 1 - i).unwrap_or(0.0);
                self.add(v);
            }
            self.since_reseed = 0;
        }
        self.value = self.sum;
        self.value
    }
}

impl Display for CompensatedRollingSum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SUM({})", self.length)
    }
}
