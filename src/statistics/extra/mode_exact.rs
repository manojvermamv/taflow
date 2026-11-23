use std::collections::HashMap;
use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Rolling mode by exact value: the value that occurs most often among the last `length`
/// inputs.
///
/// Values are compared exactly (no binning; `-0.0` equals `0.0`). On a tie the most recent
/// of the tied values wins. NaN when every value in the window is distinct (and there is
/// more than one), since there is then no mode. This differs from
/// [`RollingMode`](crate::statistics::RollingMode), which returns the centre of the most
/// populated of equal-width bins.
///
/// No warm-up: the window grows from the first value (one value is its own mode).
///
/// Ported from mihakralj/pinescript (MIT), indicator `mode`.
///
/// Streaming: O(length) per update (the window is recounted); memory O(length).
#[derive(Debug, Clone)]
pub struct RollingExactMode {
    length: usize,
    buf: RingBuffer<f64>,
    index: HashMap<u64, usize>,
    counts: Vec<(f64, usize)>,
    value: f64,
}

/// Short name for [`RollingExactMode`].
#[allow(non_camel_case_types)]
pub type MODE_EXACT = RollingExactMode;

impl RollingExactMode {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, buf: RingBuffer::new(length), index: HashMap::new(), counts: Vec::new(), value: f64::NAN })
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
}

impl Default for RollingExactMode {
    /// Settings: length 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for RollingExactMode {
    fn name(&self) -> &str {
        "MODE_EXACT"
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

impl ValueIndicator for RollingExactMode {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        self.index.clear();
        self.counts.clear();
        // Newest first: the first value seen of a tied group is the most recent one.
        for k in 0..self.buf.len() {
            let v = self.buf.get_back(k).unwrap_or(f64::NAN) + 0.0; // -0.0 becomes 0.0
            match self.index.get(&v.to_bits()) {
                Some(&i) => self.counts[i].1 += 1,
                None => {
                    self.index.insert(v.to_bits(), self.counts.len());
                    self.counts.push((v, 1));
                }
            }
        }
        let (mut mode, mut best) = (f64::NAN, 0);
        for &(v, c) in &self.counts {
            if c > best {
                (mode, best) = (v, c);
            }
        }
        self.value = if best <= 1 && self.counts.len() > 1 { f64::NAN } else { mode };
        self.value
    }
}

impl Display for RollingExactMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MODE_EXACT({})", self.length)
    }
}
