use std::fmt::Display;

use super::shared1::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Interquartile range: the 75th minus the 25th percentile of the last `length` values.
///
/// Percentiles use linear interpolation between the sorted values at rank
/// `p / 100 * (n - 1)`.
///
/// No warm-up: the window grows from the first value (a single value gives 0).
///
/// Ported from mihakralj/pinescript (MIT), indicator `iqr`.
///
/// Streaming: O(length log length) per update (the window is sorted); memory O(length).
#[derive(Debug, Clone)]
pub struct InterquartileRange {
    length: usize,
    buf: RingBuffer<f64>,
    sorted: Vec<f64>,
    value: f64,
}

/// Short name for [`InterquartileRange`].
pub type IQR = InterquartileRange;

impl InterquartileRange {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is 1.
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        Ok(Self { length, buf: RingBuffer::new(length), sorted: Vec::with_capacity(length), value: f64::NAN })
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

/// Linearly interpolated percentile `p` (0 to 100) of an ascending, non-empty slice.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 || p == 0.0 {
        return sorted[0];
    }
    if p == 100.0 {
        return sorted[n - 1];
    }
    let rank = p / 100.0 * (n - 1) as f64;
    let (kf, kc) = (rank.floor(), rank.ceil());
    let lo = (kf as usize).min(n - 1);
    let hi = (kc as usize).min(n - 1);
    if lo == hi {
        return sorted[lo];
    }
    let (vf, vc) = (sorted[lo], sorted[hi]);
    if vf == vc { vf } else { vf + (rank - kf) * (vc - vf) }
}

impl Default for InterquartileRange {
    /// Settings: length 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for InterquartileRange {
    fn name(&self) -> &str {
        "IQR"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.sorted.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for InterquartileRange {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        self.sorted.clear();
        self.sorted.extend(self.buf.iter());
        self.sorted.sort_by(f64::total_cmp);
        self.value = percentile(&self.sorted, 75.0) - percentile(&self.sorted, 25.0);
        self.value
    }
}

impl Display for InterquartileRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IQR({})", self.length)
    }
}
