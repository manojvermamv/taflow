use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Standardization (STANDARDIZE): the z-score of the current value against the last
/// `period` values, using the **sample** standard deviation.
///
/// `z = (x - mean) / s`, where `mean` is the window mean and
/// `s^2 = (S2 / n - mean^2) * n / (n - 1)` (the population variance is set to 0 below 1e-10).
/// When `s <= 1e-10`, the output is 0 if `|x - mean| < 1e-10`, else NaN. While fewer than
/// `period` values exist, the window is all values so far. Warm-up: NaN for the first
/// value (two values are needed).
///
/// This differs from taflow's [`ZScore`](crate::average::ZScore), which divides by the
/// population standard deviation and starts once the window is full.
///
/// Ported from mihakralj/pinescript (MIT), indicator `standardize`.
///
/// Streaming: O(1) per update; memory O(period). The running sums are recomputed exactly
/// every 10,000 updates so they cannot drift.
#[derive(Debug, Clone)]
pub struct SampleStandardScore {
    period: usize,
    buf: RingBuffer<f64>,
    s1: f64,
    s2: f64,
    since_reseed: usize,
    count: usize,
    value: f64,
}

/// Short name for [`SampleStandardScore`].
pub type STANDARDIZE = SampleStandardScore;

impl SampleStandardScore {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        Ok(Self { period, buf: RingBuffer::new(period), s1: 0.0, s2: 0.0, since_reseed: 0, count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if let Some(old) = self.buf.push(x) {
            self.s1 -= old;
            self.s2 -= old * old;
        }
        self.s1 += x;
        self.s2 += x * x;
        self.since_reseed += 1;
        if self.since_reseed >= 10_000 {
            self.s1 = self.buf.sum();
            self.s2 = self.buf.iter().map(|v| v * v).sum();
            self.since_reseed = 0;
        }
        let n = self.buf.len() as f64;
        if n < 2.0 {
            return f64::NAN;
        }
        let mean = self.s1 / n;
        let mut var_pop = self.s2 / n - mean * mean;
        if var_pop.is_nan() || var_pop < 1e-10 {
            var_pop = 0.0;
        }
        let sd = (var_pop * n / (n - 1.0)).sqrt();
        if sd > 1e-10 {
            let z = (x - mean) / sd;
            if z.is_finite() { z } else { f64::NAN }
        } else if (x - mean).abs() < 1e-10 {
            0.0
        } else {
            f64::NAN
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.s1 = 0.0;
        self.s2 = 0.0;
        self.since_reseed = 0;
    }
}

impl Default for SampleStandardScore {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

value_common!(SampleStandardScore, "STANDARDIZE");

impl Display for SampleStandardScore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "STANDARDIZE({})", self.period)
    }
}
