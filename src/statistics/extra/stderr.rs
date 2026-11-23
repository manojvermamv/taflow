use std::fmt::Display;

use super::shared1::{check_period_max, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;

/// Standard error of a rolling linear regression: `sqrt(SSR / (n - 2))`, where `SSR` is the
/// sum of squared residuals of the least-squares line through the last `n` values.
///
/// A low reading means the values track their own trend line closely, a high one that they
/// scatter around it. taflow's [`LinearRegression`](crate::statistics::LinearRegression)
/// fits the same line but does not report this.
///
/// Warm-up: NaN for the first two values; from the third value the window grows until it
/// holds `period` values.
///
/// Ported from mihakralj/pinescript (MIT), indicator `stderr`.
///
/// Streaming: O(period) per update (the window is rescanned); memory O(period).
#[derive(Debug, Clone)]
pub struct RegressionStandardError {
    period: usize,
    buf: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`RegressionStandardError`].
pub type STDERR = RegressionStandardError;

impl RegressionStandardError {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Largest window length accepted.
    pub const MAX_PERIOD: usize = 1000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 3 or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period_max("period", period, 3, Self::MAX_PERIOD, "must be in 3..=1000")?;
        Ok(Self { period, buf: RingBuffer::new(period), value: f64::NAN })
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
}

impl Default for RegressionStandardError {
    /// Settings: period 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RegressionStandardError {
    fn name(&self) -> &str {
        "STDERR"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RegressionStandardError {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        let n = self.buf.len();
        if n < 3 {
            return self.value;
        }
        let (mut sx, mut sy, mut sxy, mut sx2) = (0.0, 0.0, 0.0, 0.0);
        for (j, y) in self.buf.iter().enumerate() {
            let j = j as f64;
            sx += j;
            sy += y;
            sxy += j * y;
            sx2 += j * j;
        }
        let nf = n as f64;
        let denom = nf * sx2 - sx * sx;
        if denom == 0.0 {
            self.value = 0.0;
            return self.value;
        }
        let slope = (nf * sxy - sx * sy) / denom;
        let intercept = (sy - slope * sx) / nf;
        let ssr: f64 = self
            .buf
            .iter()
            .enumerate()
            .map(|(j, y)| {
                let r = y - (intercept + slope * j as f64);
                r * r
            })
            .sum();
        let variance = ssr / (nf - 2.0);
        self.value = if variance > 0.0 { variance.sqrt() } else { 0.0 };
        self.value
    }
}

impl Display for RegressionStandardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "STDERR({})", self.period)
    }
}
