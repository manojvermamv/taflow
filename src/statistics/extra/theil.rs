use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Theil T index of the positive values among the last `length` inputs: how unevenly they
/// are spread.
///
/// With `mean` the mean of the positive values and `r = x / mean`, the output is
/// `mean(r * ln r)`: 0 when every value equals the mean, rising as a few large values
/// dominate the window. A finite input that is zero or negative takes its slot in the
/// window but is left out.
///
/// No warm-up: the window grows from the first value. NaN while the window holds no
/// positive value.
///
/// Ported from mihakralj/pinescript (MIT), indicator `theil`.
///
/// Streaming: O(length) per update (the window is rescanned); memory O(length).
#[derive(Debug, Clone)]
pub struct TheilIndex {
    length: usize,
    buf: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`TheilIndex`].
pub type THEIL = TheilIndex;

impl TheilIndex {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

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
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    /// The positive values held, newest first.
    fn positives(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.buf.len()).filter_map(|k| self.buf.get_back(k)).filter(|v| *v > 0.0)
    }
}

impl Default for TheilIndex {
    /// Settings: length 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for TheilIndex {
    fn name(&self) -> &str {
        "THEIL"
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

impl ValueIndicator for TheilIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        self.value = f64::NAN;
        let (mut sum, mut count) = (0.0, 0usize);
        for v in self.positives() {
            sum += v;
            count += 1;
        }
        if count == 0 {
            return self.value;
        }
        let mean = sum / count as f64;
        if mean.is_nan() || mean <= 0.0 {
            return self.value;
        }
        let mut t = 0.0;
        for v in self.positives() {
            let r = v / mean;
            if r > 0.0 {
                t += r * r.ln();
            }
        }
        self.value = t / count as f64;
        self.value
    }
}

impl Display for TheilIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "THEIL({})", self.length)
    }
}
