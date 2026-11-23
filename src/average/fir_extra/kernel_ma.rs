use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Runs `update` over `data`, giving NaN where the input is not finite.
fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter()
        .map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                if ind.initialized() { ind.value() } else { f64::NAN }
            } else {
                f64::NAN
            }
        })
        .collect()
}

fn odd_period(name: &'static str, period: usize, min: usize) -> IndicatorResult<()> {
    check_period(name, period, min)?;
    if period.is_multiple_of(2) {
        return Err(IndicatorError::InvalidParameter { name, value: period as f64, reason: "must be odd" });
    }
    Ok(())
}

macro_rules! fir_extra_kernel_impls {
    ($t:ty, $short:literal) => {
        impl Indicator for $t {
            fn name(&self) -> &str {
                $short
            }

            fn initialized(&self) -> bool {
                self.count > 0
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.buf.clear();
                self.count = 0;
                self.value = f64::NAN;
            }
        }

        impl MovingAverage for $t {
            fn period(&self) -> usize {
                self.period
            }

            fn count(&self) -> usize {
                self.count
            }
        }
    };
}

// -------------------------------------------------------------------------------------------
// NLMA
// -------------------------------------------------------------------------------------------

/// Non-Lag Moving Average (NLMA).
///
/// A fixed kernel of `5 * period - 1` taps. With `phase = period - 1`, tap `i` (0 = newest
/// bar) has a position `t` that ramps from 0 to 1 over the first `phase` taps and then keeps
/// rising (`1 + (i - phase + 1) * 7 / (4 * period - 1)`). Its weight is `cos(pi * t)`,
/// damped by `1 / (3 * pi * t + 1)` once `t > 0.5`. The last tap has weight 0. Output: the
/// weighted sum divided by the weight sum (the price itself if that sum is about 0).
///
/// Warm-up: until `5 * period - 1` prices exist the output is the price itself.
///
/// Ported from mihakralj/pinescript (MIT), indicator `nlma`.
///
/// Streaming: O(period) per update (kernel scan); memory O(period).
#[derive(Debug, Clone)]
pub struct NonLagMovingAverage {
    period: usize,
    weights: Vec<f64>,
    weight_sum: f64,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`NonLagMovingAverage`].
pub type NLMA = NonLagMovingAverage;

impl NonLagMovingAverage {
    /// Largest accepted `period`.
    pub const MAX_PERIOD: usize = 200;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 2 or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        if period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidParameter { name: "period", value: period as f64, reason: "must be <= 200" });
        }
        let phase = period - 1;
        let cycle = 4.0;
        let flen = period * 4 + phase;
        let coeff = 3.0 * PI;
        let mut weights = vec![0.0; flen];
        let mut weight_sum = 0.0;
        for (i, w) in weights.iter_mut().enumerate().take(flen - 1) {
            let t = if i < phase {
                if phase > 1 { i as f64 / (phase - 1) as f64 } else { 0.0 }
            } else {
                let numer = (i - phase + 1) as f64 * (2.0 * cycle - 1.0);
                let denom = cycle * period as f64 - 1.0;
                1.0 + if denom > 0.0 { numer / denom } else { 0.0 }
            };
            let beta = (PI * t).cos();
            let g = if t <= 0.5 { 1.0 } else { 1.0 / (coeff * t + 1.0) };
            *w = g * beta;
            weight_sum += *w;
        }
        Ok(Self { period, weights, weight_sum, buf: RingBuffer::new(flen), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

fir_extra_kernel_impls!(NonLagMovingAverage, "NLMA");

impl ValueIndicator for NonLagMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        if !self.buf.is_full() || self.weight_sum.abs() <= 1e-15 {
            self.value = x;
            return x;
        }
        let mut sum = 0.0;
        for (k, w) in self.weights.iter().enumerate() {
            sum += self.buf[k] * w;
        }
        self.value = sum / self.weight_sum;
        self.value
    }
}

impl Display for NonLagMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NLMA({})", self.period)
    }
}

// -------------------------------------------------------------------------------------------
// SGMA
// -------------------------------------------------------------------------------------------

/// Builds the SGMA weights for a window of `p` taps (index 0 = newest bar).
fn sgma_weights(p: usize, degree: usize) -> Vec<f64> {
    if degree == 2 {
        match p {
            5 => return vec![-0.0857, 0.3429, 0.4857, 0.3429, -0.0857],
            7 => return vec![-0.0476, 0.0952, 0.2857, 0.3333, 0.2857, 0.0952, -0.0476],
            9 => return vec![-0.0281, 0.0337, 0.1236, 0.2247, 0.2921, 0.2247, 0.1236, 0.0337, -0.0281],
            _ => {}
        }
    }
    let half = (p as f64 - 1.0) / 2.0;
    let mut weights: Vec<f64> = (0..p)
        .map(|i| {
            let norm_x = (i as f64 - half) / half;
            match degree {
                0 => 1.0,
                1 => 1.0 - norm_x.abs(),
                3 => 1.0 - norm_x.powf(3.0).abs(),
                4 => 1.0 - norm_x.powf(4.0),
                _ => 1.0 - norm_x * norm_x,
            }
        })
        .collect();
    let total: f64 = weights.iter().fold(0.0, |a, w| a + w);
    // Degree 2 divides unguarded (a zero or NaN total poisons the weights and the caller
    // falls back to the price); the other degrees only normalise a positive total.
    if degree == 2 || total > 0.0 {
        let inv = 1.0 / total;
        weights.iter_mut().for_each(|w| *w *= inv);
    }
    weights
}

/// Savitzky-Golay style Moving Average (SGMA).
///
/// A symmetric smoothing kernel over the last `period` prices (`period` odd). For degree 2
/// and windows of 5, 7 or 9 taps it uses fixed tabulated weights; otherwise the weight of
/// tap `i` with `u = (i - h) / h`, `h = (p - 1) / 2`, is `1` (degree 0), `1 - |u|` (1),
/// `1 - u^2` (2), `1 - |u^3|` (3) or `1 - u^4` (4), normalised to sum 1. Output: the
/// weighted sum divided by the weight sum, or the price itself if that is not finite.
///
/// Warm-up: the window grows from the first bar (weights are rebuilt for each window length).
///
/// Ported from mihakralj/pinescript (MIT), indicator `sgma`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct SavitzkyGolayMovingAverage {
    period: usize,
    degree: usize,
    weights: Vec<f64>,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`SavitzkyGolayMovingAverage`].
pub type SGMA = SavitzkyGolayMovingAverage;

impl SavitzkyGolayMovingAverage {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 9;
    /// Default polynomial degree.
    pub const DEFAULT_DEGREE: usize = 2;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 3 or even, or `degree` is above 4 or not below `period`.
    pub fn new_checked(period: usize, degree: usize) -> IndicatorResult<Self> {
        odd_period("period", period, 3)?;
        if degree > 4 || degree >= period {
            return Err(IndicatorError::InvalidParameter {
                name: "degree",
                value: degree as f64,
                reason: "must be <= 4 and below period",
            });
        }
        Ok(Self { period, degree, weights: Vec::new(), buf: RingBuffer::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, degree: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, degree)?, data))
    }
}

impl Default for SavitzkyGolayMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_DEGREE).expect("default parameters are valid")
    }
}

fir_extra_kernel_impls!(SavitzkyGolayMovingAverage, "SGMA");

impl ValueIndicator for SavitzkyGolayMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        let p = self.buf.len();
        if self.weights.len() != p {
            self.weights = sgma_weights(p, self.degree);
        }
        let (mut sum, mut weight_sum) = (0.0, 0.0);
        for (k, w) in self.weights.iter().enumerate() {
            sum += self.buf[k] * w;
            weight_sum += w;
        }
        let v = sum / weight_sum;
        self.value = if v.is_finite() { v } else { x };
        self.value
    }
}

impl Display for SavitzkyGolayMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SGMA({}, {})", self.period, self.degree)
    }
}

// -------------------------------------------------------------------------------------------
// AFIRMA
// -------------------------------------------------------------------------------------------

/// The 2*pi value the original uses (rounded to 11 decimals).
#[allow(clippy::approx_constant)] // the original rounds 2*pi to 11 decimals; kept for identical values
const AFIRMA_TWO_PI: f64 = 6.28318530718;

fn afirma_coefficients(p: usize, window_type: usize) -> Vec<f64> {
    let (mut a0, mut a1, mut a2, a3) = (0.35875, -0.48829, 0.14128, -0.01168);
    match window_type {
        1 => {
            a0 = 0.5;
            a1 = -0.5;
        }
        2 => {
            a0 = 0.54;
            a1 = -0.46;
        }
        3 => {
            a0 = 0.42;
            a1 = -0.5;
            a2 = 0.08;
        }
        _ => {}
    }
    let step = AFIRMA_TWO_PI / p as f64;
    (0..p)
        .map(|k| {
            let x = k as f64 * step;
            a0 + a1 * x.cos() + a2 * (2.0 * x).cos() + a3 * (3.0 * x).cos()
        })
        .collect()
}

/// Autoregressive FIR Moving Average (AFIRMA).
///
/// A windowed average of the last `period` prices. Tap `k` (0 = newest bar) has weight
/// `a0 + a1*cos(x) + a2*cos(2x) + a3*cos(3x)` with `x = 2*pi*k/period`. The base terms are
/// Blackman-Harris (`0.35875, -0.48829, 0.14128, -0.01168`); window type 1 (Hanning) sets
/// `a0, a1 = 0.5, -0.5`, type 2 (Hamming) `0.54, -0.46` and type 3 (Blackman)
/// `0.42, -0.5, 0.08`, keeping the remaining Blackman-Harris terms, as the original does.
/// The output is the weighted sum divided by the weight sum (the price itself if that sum
/// is not positive).
///
/// With `least_squares`, a straight line is fitted to the newest `n = min((p - 1) / 2, 50)`
/// prices (`n >= 2`); the output is then the plain mean of the window with those `n`
/// prices replaced by their fitted values.
///
/// Warm-up: the window grows from the first bar (the first output is the price).
///
/// Ported from mihakralj/pinescript (MIT), indicator `afirma`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct AutoregressiveFirMovingAverage {
    period: usize,
    window_type: usize,
    least_squares: bool,
    coefs: Vec<f64>,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`AutoregressiveFirMovingAverage`].
pub type AFIRMA = AutoregressiveFirMovingAverage;

impl AutoregressiveFirMovingAverage {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default window type (4 = Blackman-Harris).
    pub const DEFAULT_WINDOW_TYPE: usize = 4;
    /// Default for the least-squares option (off).
    pub const DEFAULT_LEAST_SQUARES: bool = false;

    /// Creates the indicator, validating every parameter.
    ///
    /// `window_type`: 1 Hanning, 2 Hamming, 3 Blackman, 4 Blackman-Harris.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `window_type` is not 1 to 4.
    pub fn new_checked(period: usize, window_type: usize, least_squares: bool) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        if !(1..=4).contains(&window_type) {
            return Err(IndicatorError::InvalidParameter {
                name: "window_type",
                value: window_type as f64,
                reason: "must be 1, 2, 3 or 4",
            });
        }
        Ok(Self {
            period,
            window_type,
            least_squares,
            coefs: Vec::new(),
            buf: RingBuffer::new(period),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        period: usize,
        window_type: usize,
        least_squares: bool,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, window_type, least_squares)?, data))
    }
}

impl Default for AutoregressiveFirMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_WINDOW_TYPE, Self::DEFAULT_LEAST_SQUARES)
            .expect("default parameters are valid")
    }
}

fir_extra_kernel_impls!(AutoregressiveFirMovingAverage, "AFIRMA");

impl ValueIndicator for AutoregressiveFirMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        let p = self.buf.len();
        let mut result = x;
        if p > 1 {
            if self.coefs.len() != p {
                self.coefs = afirma_coefficients(p, self.window_type);
            }
            let (mut sum, mut weight_sum) = (0.0, 0.0);
            for (k, c) in self.coefs.iter().enumerate() {
                sum += self.buf[k] * c;
                weight_sum += c;
            }
            if weight_sum > 0.0 {
                result = sum / weight_sum;
            }
            if self.least_squares && p > 2 {
                let n = ((p - 1) / 2).min(50);
                if n >= 2 {
                    let (mut sx, mut sx2) = (0.0, 0.0);
                    for k in 0..n {
                        sx += k as f64;
                        sx2 += (k * k) as f64;
                    }
                    let (mut sy, mut sxy) = (0.0, 0.0);
                    for k in 0..n {
                        let yk = self.buf[k];
                        sy += yk;
                        sxy += k as f64 * yk;
                    }
                    let nf = n as f64;
                    let denom = nf * sx2 - sx * sx;
                    if denom.abs() > 1e-10 {
                        let slope = (nf * sxy - sx * sy) / denom;
                        let intercept = (sy - slope * sx) / nf;
                        let mut ls_sum = 0.0;
                        for k in 0..p {
                            ls_sum += if k < n { intercept + slope * k as f64 } else { self.buf[k] };
                        }
                        result = ls_sum / p as f64;
                    }
                }
            }
        }
        self.value = result;
        self.value
    }
}

impl Display for AutoregressiveFirMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AFIRMA({}, {}, {})", self.period, self.window_type, self.least_squares)
    }
}

// -------------------------------------------------------------------------------------------
// Henderson (full formula)
// -------------------------------------------------------------------------------------------

/// Henderson Moving Average with the full four-factor weight formula (HENDX).
///
/// With `n = (period + 3) / 2` and `k` from `-(period - 1) / 2` to `(period - 1) / 2`:
/// `w(k) ~ [(n-1)^2 - k^2] [n^2 - k^2] [(n+1)^2 - k^2] [3n^2 - 16 - 11k^2]`, normalised to
/// sum 1. The last factor gives the end taps negative weights. taflow's
/// [`HEND`](crate::average::HEND) uses only the first three factors, so its weights (and
/// values) differ.
///
/// Warm-up: for the first `period - 1` bars the output is the price itself.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hend`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct HendersonExactMovingAverage {
    period: usize,
    /// Index 0 = oldest bar of the window.
    weights: Vec<f64>,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`HendersonExactMovingAverage`].
pub type HENDX = HendersonExactMovingAverage;

impl HendersonExactMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 5 or even.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        odd_period("period", period, 5)?;
        let half = (period as f64 - 1.0) / 2.0;
        let n = (period as f64 + 3.0) / 2.0;
        let n2 = n * n;
        let nm1sq = (n - 1.0) * (n - 1.0);
        let np1sq = (n + 1.0) * (n + 1.0);
        let denom = 8.0 * n * (n2 - 1.0) * (4.0 * n2 - 1.0) * (4.0 * n2 - 9.0) * (4.0 * n2 - 25.0);
        let mut weights = vec![0.0; period];
        let mut wsum = 0.0;
        if denom.is_finite() && denom != 0.0 {
            for (j, w) in weights.iter_mut().enumerate() {
                let k = j as f64 - half;
                let k2 = k * k;
                *w = (315.0 * (nm1sq - k2) * (n2 - k2) * (np1sq - k2) * (3.0 * n2 - 16.0 - 11.0 * k2)) / denom;
                wsum += *w;
            }
        }
        if wsum != 0.0 {
            weights.iter_mut().for_each(|w| *w /= wsum);
        }
        Ok(Self { period, weights, buf: RingBuffer::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

fir_extra_kernel_impls!(HendersonExactMovingAverage, "HENDX");

impl ValueIndicator for HendersonExactMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        if !self.buf.is_full() {
            self.value = x;
            return x;
        }
        let p = self.period;
        let mut result = 0.0;
        for (j, w) in self.weights.iter().enumerate() {
            result += self.buf[p - 1 - j] * w;
        }
        self.value = result;
        self.value
    }
}

impl Display for HendersonExactMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HENDX({})", self.period)
    }
}

// -------------------------------------------------------------------------------------------
// Parzen (window ending on zero taps)
// -------------------------------------------------------------------------------------------

/// Parzen Window Moving Average with zero end taps (PARZENW).
///
/// Tap `k` (0 = oldest bar) of a `period`-tap window has `u = (k - h) / h`,
/// `h = (period - 1) / 2`, and the Parzen (cubic B-spline) weight
/// `1 - 6u^2 + 6|u|^3` for `|u| <= 0.5` and `2 (1 - |u|)^3` up to `|u| = 1`, normalised to
/// sum 1. So the end taps weigh 0. taflow's [`PARZEN`](crate::average::PARZEN) scales by
/// `period / 2` instead of `h`, so its end taps keep a small weight and its values differ.
///
/// Warm-up: for the first `period - 1` bars the output is the price itself.
///
/// Ported from mihakralj/pinescript (MIT), indicator `parzen`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct ParzenWindowMovingAverage {
    period: usize,
    /// Index 0 = oldest bar of the window.
    weights: Vec<f64>,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`ParzenWindowMovingAverage`].
pub type PARZENW = ParzenWindowMovingAverage;

impl ParzenWindowMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 3 (with 2 taps both weights are 0 and the output would be 0).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 3)?;
        let half = (period as f64 - 1.0) / 2.0;
        let mut weights = vec![0.0; period];
        let mut wsum = 0.0;
        for (k, w) in weights.iter_mut().enumerate() {
            let u = (k as f64 - half) / half;
            let a = u.abs();
            *w = if a <= 0.5 {
                1.0 - 6.0 * a * a + 6.0 * a * a * a
            } else if a <= 1.0 {
                let t = 1.0 - a;
                2.0 * t * t * t
            } else {
                0.0
            };
            wsum += *w;
        }
        if wsum > 0.0 {
            weights.iter_mut().for_each(|w| *w /= wsum);
        }
        Ok(Self { period, weights, buf: RingBuffer::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

fir_extra_kernel_impls!(ParzenWindowMovingAverage, "PARZENW");

impl ValueIndicator for ParzenWindowMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        if !self.buf.is_full() {
            self.value = x;
            return x;
        }
        let p = self.period;
        let mut result = 0.0;
        for (j, w) in self.weights.iter().enumerate() {
            result += self.buf[p - 1 - j] * w;
        }
        self.value = result;
        self.value
    }
}

impl Display for ParzenWindowMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PARZENW({})", self.period)
    }
}
