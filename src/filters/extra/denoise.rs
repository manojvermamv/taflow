//! Denoising filters: causal Haar-wavelet soft thresholding and an adaptive Wiener filter.

use std::fmt::Display;

use super::{check_int_range, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_range;

/// Soft threshold: `sign(d) * (|d| - t)` if `|d| > t`, else 0.
fn soft(d: f64, t: f64) -> f64 {
    let a = d.abs();
    if a > t {
        d.signum() * (a - t)
    } else {
        0.0
    }
}

// =========================================================================
// Wavelet
// =========================================================================

/// Wavelet denoising filter (WAVELET): a causal Haar decomposition with soft thresholding.
///
/// Level 1 averages the input with the previous input: `c1 = (x + x[1]) / 2`, detail
/// `d1 = x - c1`. Level `j` (2 to `levels`) averages `c(j-1)` with its value `2^(j-1)` bars
/// back: `cj = (c(j-1) + c(j-1)[2^(j-1)]) / 2`, `dj = c(j-1) - cj`. The noise threshold is
/// `T = mean(|d1| over 2^levels bars) / 0.6745 * sqrt(2 ln 2^levels) * threshold` and the
/// output is `c(levels) + sum_j soft(dj, T)`. `threshold = 0` passes the input through
/// unchanged; larger values smooth more.
///
/// Warm-up: a missing value back in time is taken as the current one, and the mean of `|d1|`
/// treats bars before the first as 0 (it always divides by `2^levels`). There is a value from
/// the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `wavelet`.
///
/// Streaming: O(levels) per update (running sum of `|d1|`, recomputed exactly every 10,000
/// updates); memory O(2^levels).
#[derive(Debug, Clone)]
pub struct WaveletDenoisingFilter {
    levels: usize,
    threshold: f64,
    /// `hist[m - 1]` holds the last `2^m` values of approximation `c_m` (m = 1..levels-1).
    hist: Vec<RingBuffer<f64>>,
    abs_d1: RingBuffer<f64>,
    sum_abs_d1: f64,
    since_reseed: usize,
    scale: f64,
    x1: f64,
    value: f64,
    count: usize,
}

/// Short name for [`WaveletDenoisingFilter`].
pub type WAVELET = WaveletDenoisingFilter;

impl WaveletDenoisingFilter {
    /// Default number of decomposition levels.
    pub const DEFAULT_LEVELS: usize = 4;
    /// Default threshold multiplier.
    pub const DEFAULT_THRESHOLD: f64 = 1.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `levels`
    /// is outside `1..=8` or `threshold` is not finite or outside `0..=5`.
    pub fn new_checked(levels: usize, threshold: f64) -> IndicatorResult<Self> {
        check_int_range("levels", levels, 1, 8, "must be in 1..=8")?;
        check_range("threshold", threshold, 0.0, 5.0, "must be finite and in 0..=5")?;
        let hist = (1..levels).map(|m| RingBuffer::new(1 << m)).collect();
        let mad_len = 2f64.powi(levels as i32);
        let scale = (2.0 * mad_len.ln()).sqrt();
        Ok(Self {
            levels,
            threshold,
            hist,
            abs_d1: RingBuffer::new(1 << levels),
            sum_abs_d1: 0.0,
            since_reseed: 0,
            scale,
            x1: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], levels: usize, threshold: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(levels, threshold)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let prev_src = if self.count >= 1 { self.x1 } else { x };
        self.x1 = x;
        let mut c = (x + prev_src) * 0.5;
        let d1 = x - c;
        // Details of levels 2..=levels (at most 7).
        let mut details = [0.0; 8];
        details[0] = d1;
        for j in 2..=self.levels {
            let buf = &mut self.hist[j - 2];
            let back = if buf.is_full() { buf.oldest().unwrap_or(c) } else { c };
            buf.push(c);
            let back = if back.is_finite() { back } else { c };
            let cj = (c + back) * 0.5;
            details[j - 1] = c - cj;
            c = cj;
        }
        let a = d1.abs();
        let a = if a.is_finite() { a } else { 0.0 };
        self.sum_abs_d1 += a;
        if let Some(old) = self.abs_d1.push(a) {
            self.sum_abs_d1 -= old;
        }
        self.since_reseed += 1;
        if self.since_reseed >= 10_000 {
            self.sum_abs_d1 = self.abs_d1.sum();
            self.since_reseed = 0;
        }
        let mad = self.sum_abs_d1 / self.abs_d1.capacity() as f64;
        let sigma = mad / 0.6745;
        let t = sigma * self.scale * self.threshold;
        let mut sum = c;
        for &d in &details[..self.levels] {
            sum += soft(d, t);
        }
        if sum.is_finite() {
            sum
        } else {
            f64::NAN
        }
    }

    fn clear(&mut self) {
        self.hist.iter_mut().for_each(RingBuffer::clear);
        self.abs_d1.clear();
        self.sum_abs_d1 = 0.0;
        self.since_reseed = 0;
        self.x1 = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for WaveletDenoisingFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LEVELS, Self::DEFAULT_THRESHOLD).expect("default parameters are valid")
    }
}

single_output_filter!(WaveletDenoisingFilter, "WAVELET");

impl Display for WaveletDenoisingFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WAVELET({}, {})", self.levels, self.threshold)
    }
}

// =========================================================================
// Wiener
// =========================================================================

/// Adaptive Wiener filter (WIENER).
///
/// The noise variance is half the mean squared successive difference over the last
/// `length - 1` differences: `noise = sum((x[j] - x[j+1])^2, j < length - 1) /
/// (2 (length - 1))`. With `mean = SMA(x, smooth)` and `total = SMA((x - mean)^2, smooth)`,
/// the signal variance is `max(total - noise, 0)` and the gain is
/// `k = signal / (signal + noise)` (0 if both are 0). The output is
/// `mean + k (x - mean)`: close to the input where the signal dominates, close to the mean
/// where noise dominates.
///
/// Warm-up: NaN for the first `2 smooth - 2` inputs. While fewer than `length` inputs exist,
/// the missing differences are left out of the sum but still counted in the divisor.
///
/// Ported from mihakralj/pinescript (MIT), indicator `wiener`.
///
/// Streaming: O(length + smooth) per update (window scans); memory O(length + smooth).
#[derive(Debug, Clone)]
pub struct WienerFilter {
    length: usize,
    smooth: usize,
    inputs: RingBuffer<f64>,
    sq_err: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`WienerFilter`].
pub type WIENER = WienerFilter;

impl WienerFilter {
    /// Default noise window.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default smoothing window.
    pub const DEFAULT_SMOOTH: usize = 10;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is outside `5..=500` or `smooth` outside `2..=100`.
    pub fn new_checked(length: usize, smooth: usize) -> IndicatorResult<Self> {
        check_int_range("length", length, 5, 500, "must be in 5..=500")?;
        check_int_range("smooth", smooth, 2, 100, "must be in 2..=100")?;
        Ok(Self {
            length,
            smooth,
            inputs: RingBuffer::new(length.max(smooth)),
            sq_err: RingBuffer::new(smooth),
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize, smooth: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, smooth)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.inputs.push(x);
        let num_diffs = self.length - 1;
        let have = self.inputs.len();
        let mut sum_diffs = 0.0;
        for j in 0..num_diffs {
            if j + 1 >= have {
                break;
            }
            let newer = self.inputs.get_back(j).unwrap_or(f64::NAN);
            let older = self.inputs.get_back(j + 1).unwrap_or(f64::NAN);
            let d = newer - older;
            sum_diffs += d * d;
        }
        let noise = sum_diffs / (2 * num_diffs) as f64;
        if have < self.smooth {
            return f64::NAN;
        }
        // Window sum from the oldest to the newest input, as the reference does.
        let mut s = 0.0;
        for k in (0..self.smooth).rev() {
            s += self.inputs.get_back(k).unwrap_or(f64::NAN);
        }
        let mean = s / self.smooth as f64;
        let d = x - mean;
        self.sq_err.push(d * d);
        if !self.sq_err.is_full() {
            return f64::NAN;
        }
        let spn = self.sq_err.iter().fold(0.0, |a, v| a + v) / self.smooth as f64;
        let signal = (spn - noise).max(0.0);
        let total = signal + noise;
        let k = if total > 0.0 { signal / total } else { 0.0 };
        mean + k * (x - mean)
    }

    fn clear(&mut self) {
        self.inputs.clear();
        self.sq_err.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for WienerFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_SMOOTH).expect("default parameters are valid")
    }
}

single_output_filter!(WienerFilter, "WIENER");

impl Display for WienerFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WIENER({}, {})", self.length, self.smooth)
    }
}
