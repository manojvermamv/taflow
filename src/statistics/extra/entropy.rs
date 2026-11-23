use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Normalised Shannon entropy of the last `length` values, from 0 to 1.
///
/// The window's values are placed in `bins` equal-width bins spanning the all-time range
/// (lowest to highest value seen so far, not the window's range), and the output is
/// `-sum(p * ln p) / ln(bins)` over the bin shares `p`. `bins` is `min(max(k, 2), 100)`,
/// where `k` is a running count that adds the number of values in the window on every bar
/// (the source keeps it for the whole history), so it reaches 100 after a few dozen bars.
/// A window in one bin reads 0; one spread evenly reads 1. 0 while the all-time range is at
/// most `1e-10`.
///
/// Warm-up: NaN for the first value only (`k` is 1 there), whatever `length` is.
///
/// Ported from mihakralj/pinescript (MIT), indicator `entropy`.
///
/// Streaming: O(length + 100) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct NormalizedEntropy {
    length: usize,
    buf: RingBuffer<f64>,
    lo: f64,
    hi: f64,
    valid_count: usize,
    freq: Vec<usize>,
    value: f64,
}

/// Short name for [`NormalizedEntropy`].
pub type ENTROPY = NormalizedEntropy;

impl NormalizedEntropy {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Most bins used.
    const MAX_BINS: usize = 100;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self {
            length,
            buf: RingBuffer::new(length),
            lo: f64::NAN,
            hi: f64::NAN,
            valid_count: 0,
            freq: vec![0; Self::MAX_BINS],
            value: f64::NAN,
        })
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

impl Default for NormalizedEntropy {
    /// Settings: length 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for NormalizedEntropy {
    fn name(&self) -> &str {
        "ENTROPY"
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

impl ValueIndicator for NormalizedEntropy {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        // Every value in the window was the newest once, so only `x` can move the range.
        if self.lo.is_nan() {
            (self.lo, self.hi) = (x, x);
        } else {
            self.lo = self.lo.min(x);
            self.hi = self.hi.max(x);
        }
        // Only `min(k, 100)` and `k < 2` are used, so the count can stop at 100.
        self.valid_count = (self.valid_count + self.buf.len()).min(Self::MAX_BINS);
        if self.valid_count < 2 {
            self.value = f64::NAN;
            return self.value;
        }
        let range = self.hi - self.lo;
        if range <= 1e-10 {
            self.value = 0.0;
            return self.value;
        }
        let bins = self.valid_count.clamp(2, Self::MAX_BINS);
        let freq = &mut self.freq[..bins];
        freq.fill(0);
        for v in self.buf.iter() {
            let norm = (v - self.lo) / range;
            let bucket = (norm.clamp(0.0, 1.0 - 1e-10) * bins as f64).floor();
            let b = (bucket.max(0.0) as usize).min(bins - 1);
            freq[b] += 1;
        }
        let points = self.buf.len() as f64;
        let mut h = 0.0;
        for &c in freq.iter() {
            if c > 0 {
                let p = c as f64 / points;
                h += -p * p.ln();
            }
        }
        let max_h = (bins as f64).ln();
        self.value = if max_h > 1e-10 { h / max_h } else { 0.0 };
        self.value
    }
}

impl Display for NormalizedEntropy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ENTROPY({})", self.length)
    }
}
