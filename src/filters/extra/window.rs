//! Window filters: Gaussian kernel, bilateral and Ehlers distance coefficient filter.

use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

// =========================================================================
// Gaussian
// =========================================================================

/// Gaussian kernel filter (GAUSS).
///
/// The kernel has `2 * ceil(3 sigma) + 1` taps with weights `exp(-(k - c)^2 / (2 sigma^2))`
/// (`c` the middle tap), normalised to sum 1. Tap `k` is applied to the input `k` bars
/// back, so the kernel peak sits `c` bars in the past: the output is a causal, lagged
/// Gaussian smoothing.
///
/// Warm-up: before the window is full only the first `n` taps are used (`n` = inputs so
/// far) and the sum is divided by their total weight; there is a value from the first
/// input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `gauss`.
///
/// Streaming: O(kernel size) per update (window scan); memory O(kernel size).
#[derive(Debug, Clone)]
pub struct GaussianFilter {
    sigma: f64,
    kernel: Vec<f64>,
    window: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`GaussianFilter`].
pub type GAUSS = GaussianFilter;

impl GaussianFilter {
    /// Default kernel standard deviation in bars.
    pub const DEFAULT_SIGMA: f64 = 1.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `sigma`
    /// is not finite or outside `0.1..=10`.
    pub fn new_checked(sigma: f64) -> IndicatorResult<Self> {
        check_range("sigma", sigma, 0.1, 10.0, "must be within 0.1..=10")?;
        let size = 2 * (3.0 * sigma).ceil() as usize + 1;
        let center = (size / 2) as f64;
        let mut kernel: Vec<f64> =
            (0..size).map(|i| (-((i as f64 - center) * (i as f64 - center)) / (2.0 * sigma * sigma)).exp()).collect();
        let total: f64 = kernel.iter().fold(0.0, |a, &w| a + w);
        if total != 0.0 {
            let inv = 1.0 / total;
            for w in &mut kernel {
                *w *= inv;
            }
        }
        Ok(Self { sigma, window: RingBuffer::new(size), kernel, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], sigma: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(sigma)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.window.push(x);
        let (mut sum, mut weight) = (0.0, 0.0);
        for i in 0..self.window.len() {
            sum += self.window[i] * self.kernel[i];
            weight += self.kernel[i];
        }
        let v = if weight != 0.0 { sum / weight } else { f64::NAN };
        if v.is_finite() { v } else { x }
    }

    fn clear(&mut self) {
        self.window.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for GaussianFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SIGMA).expect("default parameters are valid")
    }
}

single_output_filter!(GaussianFilter, "GAUSS");

impl Display for GaussianFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GAUSS({})", self.sigma)
    }
}

// =========================================================================
// Bilateral
// =========================================================================

/// Bilateral filter (BILATERAL): an edge-preserving weighted average.
///
/// Over the last `length` inputs (`i` = 0 for the newest), each weight is
/// `exp(-i^2 / (2 sS^2)) * exp(-(x - x[i])^2 / (2 sR^2))`, where
/// `sS = max(length * sigma_s_ratio, 1e-10)` and
/// `sR = max(stdev * sigma_r_mult, 1e-10)` with `stdev` the population standard deviation
/// of the same `length` inputs. Bars far back in time or far from the current price get
/// little weight, so the filter smooths noise but follows jumps.
///
/// Warm-up: NaN until `length` inputs have been seen.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bilateral`.
///
/// Streaming: O(`length`) per update (window scan); memory O(`length`).
#[derive(Debug, Clone)]
pub struct BilateralFilter {
    length: usize,
    sigma_s_ratio: f64,
    sigma_r_mult: f64,
    two_sigma_s_sq: f64,
    window: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`BilateralFilter`].
pub type BILATERAL = BilateralFilter;

impl BilateralFilter {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default spatial sigma as a fraction of `length`.
    pub const DEFAULT_SIGMA_S_RATIO: f64 = 0.5;
    /// Default range sigma as a multiple of the window standard deviation.
    pub const DEFAULT_SIGMA_R_MULT: f64 = 1.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    ///   is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `sigma_s_ratio` or `sigma_r_mult` is not finite or below 0.01.
    pub fn new_checked(length: usize, sigma_s_ratio: f64, sigma_r_mult: f64) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        check_range("sigma_s_ratio", sigma_s_ratio, 0.01, f64::MAX, "must be finite and >= 0.01")?;
        check_range("sigma_r_mult", sigma_r_mult, 0.01, f64::MAX, "must be finite and >= 0.01")?;
        let sigma_s = (length as f64 * sigma_s_ratio).max(1e-10);
        Ok(Self {
            length,
            sigma_s_ratio,
            sigma_r_mult,
            two_sigma_s_sq: 2.0 * sigma_s * sigma_s,
            window: RingBuffer::new(length),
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
    pub fn compute_slice(
        data: &[f64],
        length: usize,
        sigma_s_ratio: f64,
        sigma_r_mult: f64,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, sigma_s_ratio, sigma_r_mult)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.window.push(x);
        if !self.window.is_full() {
            return f64::NAN;
        }
        let n = self.length as f64;
        let mean = self.window.iter().fold(0.0, |a, v| a + v) / n;
        let var = self.window.iter().fold(0.0, |a, v| a + (v - mean) * (v - mean)) / n;
        let sigma_r = (var.sqrt() * self.sigma_r_mult).max(1e-10);
        let two_sigma_r_sq = 2.0 * sigma_r * sigma_r;
        let (mut sum_w, mut sum_wx) = (0.0, 0.0);
        for i in 0..self.length {
            let val = self.window[i];
            let d = x - val;
            let w = (-((i * i) as f64) / self.two_sigma_s_sq).exp() * (-(d * d) / two_sigma_r_sq).exp();
            sum_w += w;
            sum_wx += w * val;
        }
        if sum_w == 0.0 { x } else { sum_wx / sum_w }
    }

    fn clear(&mut self) {
        self.window.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for BilateralFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_SIGMA_S_RATIO, Self::DEFAULT_SIGMA_R_MULT)
            .expect("default parameters are valid")
    }
}

single_output_filter!(BilateralFilter, "BILATERAL");

impl Display for BilateralFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BILATERAL({}, {}, {})", self.length, self.sigma_s_ratio, self.sigma_r_mult)
    }
}

// =========================================================================
// Ehlers distance coefficient filter
// =========================================================================

/// Ehlers distance coefficient filter (EDCF).
///
/// For each of the last `length` bars, its coefficient is the sum of squared distances
/// from that bar's price to the `length - 1` prices before it. The output is the
/// coefficient-weighted average of those `length` prices, so bars that moved away from
/// their recent past get the most weight. A flat window (all coefficients 0) returns the
/// price. The reference setup feeds the median price `(high + low) / 2`.
///
/// Warm-up: the first `2 * (length - 1)` outputs are the inputs themselves (the full
/// window needs that much history).
///
/// Ported from mihakralj/pinescript (MIT), indicator `edcf`.
///
/// Streaming: O(`length`) per update (each bar's coefficient is computed once and kept);
/// memory O(`length`).
#[derive(Debug, Clone)]
pub struct EhlersDistanceCoefficientFilter {
    length: usize,
    prices: RingBuffer<f64>,
    coefs: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersDistanceCoefficientFilter`].
pub type EDCF = EhlersDistanceCoefficientFilter;

impl EhlersDistanceCoefficientFilter {
    /// Largest accepted `length`.
    pub const MAX_LENGTH: usize = 50;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is below 2 or above [`Self::MAX_LENGTH`].
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        if length > Self::MAX_LENGTH {
            return Err(IndicatorError::InvalidParameter { name: "length", value: length as f64, reason: "must be <= 50" });
        }
        Ok(Self {
            length,
            prices: RingBuffer::new(length),
            coefs: RingBuffer::new(length),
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
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        // Squared distances from x to the `length - 1` earlier prices (in `prices` before the push).
        let mut dist2 = 0.0;
        for k in 0..self.prices.len().min(self.length - 1) {
            let d = x - self.prices[k];
            dist2 += d * d;
        }
        self.prices.push(x);
        self.coefs.push(dist2);
        if self.count < 2 * (self.length - 1) {
            return x;
        }
        let (mut sum_coef, mut num) = (0.0, 0.0);
        for c in 0..self.length {
            let w = self.coefs[c];
            sum_coef += w;
            num += w * self.prices[c];
        }
        if sum_coef != 0.0 { num / sum_coef } else { x }
    }

    fn clear(&mut self) {
        self.prices.clear();
        self.coefs.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(EhlersDistanceCoefficientFilter, "EDCF");

impl Display for EhlersDistanceCoefficientFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EDCF({})", self.length)
    }
}
