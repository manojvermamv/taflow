use std::fmt::Display;

use super::shared1::run_values;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Inertia oscillator (distance from the regression line).
///
/// Fits a least-squares line through the last `length` prices and outputs
/// `price - line value at the current bar`: positive while the price runs ahead of its own
/// trend line, negative while it lags behind it.
///
/// No warm-up: while fewer than `length` prices exist the fit covers the prices so far; a
/// single price has no slope and gives 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `inertia`.
///
/// Streaming: refits over the window on each update (O(length)); memory O(length).
#[derive(Debug, Clone)]
pub struct InertiaOscillator {
    length: usize,
    buf: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`InertiaOscillator`].
pub type INERTIA = InertiaOscillator;

impl InertiaOscillator {
    /// Default regression length.
    pub const DEFAULT_LENGTH: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, buf: RingBuffer::new(length), value: f64::NAN })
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

impl Default for InertiaOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for InertiaOscillator {
    fn name(&self) -> &str {
        "INERTIA"
    }

    fn initialized(&self) -> bool {
        !self.buf.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for InertiaOscillator {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, cur: f64) -> f64 {
        if !cur.is_finite() {
            return self.value;
        }
        self.buf.push(cur);
        let n = self.buf.len();
        let (mut sx, mut sy, mut sxy, mut sx2) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..n {
            let x = (n - 1 - k) as f64;
            let y = self.buf.get_back(k).unwrap_or(0.0);
            sx += x;
            sy += y;
            sxy += x * y;
            sx2 += x * x;
        }
        let nf = n as f64;
        let denominator = nf * sx2 - sx * sx;
        self.value = if denominator == 0.0 {
            0.0
        } else {
            let slope = (nf * sxy - sx * sy) / denominator;
            let intercept = (sy - slope * sx) / nf;
            let reg = slope * (nf - 1.0) + intercept;
            if reg.is_finite() { cur - reg } else { f64::NAN }
        };
        self.value
    }
}

impl Display for InertiaOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "INERTIA({})", self.length)
    }
}
