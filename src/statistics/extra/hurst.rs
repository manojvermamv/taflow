use std::fmt::Display;

use super::shared1::{check_period_max, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;

/// Hurst exponent by rescaled-range (R/S) analysis of log returns.
///
/// For each sub-period size `n` from 10 to `length / 2`, the last `length` log returns
/// `ln(x / x[1])` are cut into `length / n` blocks (newest first). For each complete block:
/// the range of the cumulative deviation from the block mean (walking back in time),
/// divided by the block's population standard deviation. The average of these over all
/// `length / n` blocks (blocks that are incomplete or flat add 0 but still count) gives
/// `R/S(n)`. The output is the least-squares slope of `ln R/S(n)` on `ln n` over the sizes
/// where `R/S(n) > 0`. About 0.5 is a random walk, above trends, below mean-reverts.
///
/// A return exists only where both prices are positive. Warm-up: NaN until two sizes have
/// at least one complete block (from the 12th value on a positive series), so early readings use a
/// partly filled window.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hurst`.
///
/// Streaming: O(length^2 / 2) per update (every block is rescanned); memory O(length).
#[derive(Debug, Clone)]
pub struct HurstExponent {
    length: usize,
    prev: f64,
    returns: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`HurstExponent`].
pub type HURST = HurstExponent;

impl HurstExponent {
    /// Default lookback.
    pub const DEFAULT_LENGTH: usize = 100;
    /// Smallest lookback accepted (sub-periods start at 10).
    pub const MIN_LENGTH: usize = 20;
    /// Largest lookback accepted.
    pub const MAX_LENGTH: usize = 500;
    /// Smallest sub-period size.
    const MIN_N: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `length` is outside [`Self::MIN_LENGTH`]`..=`[`Self::MAX_LENGTH`] (or
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if it is 0).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period_max("length", length, Self::MIN_LENGTH, Self::MAX_LENGTH, "must be in 20..=500")?;
        Ok(Self { length, prev: f64::NAN, returns: RingBuffer::new(length), value: f64::NAN })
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

    fn compute(&self) -> f64 {
        let held = self.returns.len();
        let (mut m, mut sx, mut sy, mut sxy, mut sxx) = (0usize, 0.0, 0.0, 0.0, 0.0);
        for n in Self::MIN_N..=self.length / 2 {
            let blocks = self.length / n;
            let mut rs_sum = 0.0;
            for s in 0..blocks {
                let start = s * n;
                if start + n > held {
                    continue;
                }
                let mut sum = 0.0;
                let mut complete = true;
                for j in 0..n {
                    let v = self.returns.get_back(start + j).unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        complete = false;
                        break;
                    }
                    sum += v;
                }
                if !complete {
                    continue;
                }
                let mean = sum / n as f64;
                let (mut run, mut hi, mut lo, mut var_sum) = (0.0, f64::NEG_INFINITY, f64::INFINITY, 0.0);
                for j in 0..n {
                    let d = self.returns.get_back(start + j).unwrap_or(f64::NAN) - mean;
                    run += d;
                    if run > hi {
                        hi = run;
                    }
                    if run < lo {
                        lo = run;
                    }
                    var_sum += d * d;
                }
                let sd = (var_sum / n as f64).sqrt();
                if sd > 0.0 {
                    rs_sum += (hi - lo) / sd;
                }
            }
            let avg = rs_sum / blocks as f64;
            if avg > 0.0 {
                let (x, y) = ((n as f64).ln(), avg.ln());
                m += 1;
                sx += x;
                sy += y;
                sxy += x * y;
                sxx += x * x;
            }
        }
        if m < 2 {
            return f64::NAN;
        }
        let mf = m as f64;
        let den = mf * sxx - sx * sx;
        if den == 0.0 { f64::NAN } else { (mf * sxy - sx * sy) / den }
    }
}

impl Default for HurstExponent {
    /// Settings: length 100.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for HurstExponent {
    fn name(&self) -> &str {
        "HURST"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.returns.is_empty()
    }

    fn reset(&mut self) {
        self.prev = f64::NAN;
        self.returns.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for HurstExponent {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let r = if self.prev.is_finite() && self.prev > 0.0 && x > 0.0 { (x / self.prev).ln() } else { f64::NAN };
        self.prev = x;
        self.returns.push(r);
        self.value = self.compute();
        self.value
    }
}

impl Display for HurstExponent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HURST({})", self.length)
    }
}
