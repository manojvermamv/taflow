//! Trailing-window kernel smoothers: LOESS (tricube local line), Nadaraya-Watson (Gaussian
//! kernel average) and Savitzky-Golay (polynomial smoothing weights). Each output uses only
//! the current and earlier inputs.

use std::fmt::Display;

use super::{check_int_range, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

/// Rejects an even window length.
fn check_odd(name: &'static str, value: usize) -> IndicatorResult<()> {
    if value % 2 == 1 {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value: value as f64, reason: "must be odd" })
    }
}

// =========================================================================
// LOESS
// =========================================================================

/// LOESS filter (LOESS): a tricube-weighted straight-line fit over a trailing window.
///
/// Tap `i` (`i = 0` is the current input) sits at `x = i - h` with `h = (length - 1) / 2` and
/// has the tricube weight `(1 - |x / h|^3)^3`, so the two end taps weigh 0. The output is the
/// weighted least-squares line evaluated at `x = 0`, the centre of the window:
/// `(mean_y * sum(w x^2) - mean_x * sum(w x y)) / (sum(w x^2) - mean_x * sum(w x))`. The fit
/// uses only the current and earlier inputs, so the line describes the bar `h` inputs back;
/// the value is plotted on the current bar (a lag of `h` bars).
///
/// Warm-up: while the window is not full the fit uses the taps that exist. If their weights
/// sum to 0 (the first input) the output is the input; if the fit is singular (the second
/// input) the output is NaN. From the third input on there is a value.
///
/// Ported from mihakralj/pinescript (MIT), indicator `loess`.
///
/// Streaming: O(length) per update (window scan); memory O(length).
#[derive(Debug, Clone)]
pub struct LoessFilter {
    length: usize,
    half: usize,
    weights: Vec<f64>,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`LoessFilter`].
pub type LOESS = LoessFilter;

impl LoessFilter {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 7;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is outside `3..=1000` or even.
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_int_range("length", length, 3, 1000, "must be in 3..=1000")?;
        check_odd("length", length)?;
        let half = length / 2;
        let weights = (0..length)
            .map(|i| {
                let x = (i as f64 - half as f64).abs() / half as f64;
                (1.0 - x.powf(3.0)).powf(3.0)
            })
            .collect();
        Ok(Self { length, half, weights, buf: RingBuffer::new(length), value: f64::NAN, count: 0 })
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

    fn step(&mut self, price: f64) -> f64 {
        self.buf.push(price);
        let (mut x_sum, mut xy_sum, mut x2_sum, mut sum, mut weight_sum) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..self.buf.len() {
            let p = self.buf.get_back(i).unwrap_or(f64::NAN);
            let w = self.weights[i];
            let x = i as f64 - self.half as f64;
            x_sum += x * w;
            xy_sum += x * p * w;
            x2_sum += x * x * w;
            sum += p * w;
            weight_sum += w;
        }
        if weight_sum == 0.0 {
            return price;
        }
        let x_mean = x_sum / weight_sum;
        let y_mean = sum / weight_sum;
        let denom = x2_sum - x_mean * x_sum;
        if denom == 0.0 {
            return f64::NAN;
        }
        (y_mean * x2_sum - x_mean * xy_sum) / denom
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for LoessFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

single_output_filter!(LoessFilter, "LOESS");

impl Display for LoessFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LOESS({})", self.length)
    }
}

// =========================================================================
// Nadaraya-Watson
// =========================================================================

/// Nadaraya-Watson kernel regression (NW), trailing form.
///
/// A weighted average of the last `period` inputs with Gaussian weights
/// `exp(-i^2 / (2 h^2))`, where `i` is the age of the input in bars (0 = current) and `h` is
/// the `bandwidth`. A small `h` tracks price closely; a large `h` smooths heavily.
///
/// Warm-up: while fewer than `period` inputs exist the average uses those that do, so there
/// is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `nw`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct NadarayaWatsonFilter {
    period: usize,
    bandwidth: f64,
    weights: Vec<f64>,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`NadarayaWatsonFilter`].
pub type NW = NadarayaWatsonFilter;

impl NadarayaWatsonFilter {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 64;
    /// Default kernel bandwidth in bars.
    pub const DEFAULT_BANDWIDTH: f64 = 8.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `bandwidth` is not finite or below 0.1.
    pub fn new_checked(period: usize, bandwidth: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("bandwidth", bandwidth, 0.1, f64::MAX, "must be finite and >= 0.1")?;
        let h2x2 = 2.0 * bandwidth * bandwidth;
        let weights = (0..period).map(|i| (-((i * i) as f64) / h2x2).exp()).collect();
        Ok(Self { period, bandwidth, weights, buf: RingBuffer::new(period), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, bandwidth: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, bandwidth)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let (mut num, mut den) = (0.0, 0.0);
        for i in 0..self.buf.len() {
            let w = self.weights[i];
            num += w * self.buf.get_back(i).unwrap_or(0.0);
            den += w;
        }
        if den > 0.0 {
            num / den
        } else {
            x
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for NadarayaWatsonFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_BANDWIDTH).expect("default parameters are valid")
    }
}

single_output_filter!(NadarayaWatsonFilter, "NW");

impl Display for NadarayaWatsonFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NW({}, {})", self.period, self.bandwidth)
    }
}

// =========================================================================
// Savitzky-Golay
// =========================================================================

/// Savitzky-Golay filter (SGF), trailing form.
///
/// A weighted average of the last `window` inputs with symmetric polynomial smoothing
/// weights, normalised to sum to 1. With `h = (window - 1) / 2` and `i = -h..=h`:
///
/// - `order = 2`: `w = 3 (3 window^2 - 7 - 20 i^2)`;
/// - `order = 3`: `w = 1 - |i| / h` (triangular);
/// - `order = 4`: `w = 15 + i^2 (6 i^2 - 20)`.
///
/// Weight `i + h` applies to the input `i + h` bars back. The smoothing weights belong to the
/// window centre, so the result describes the bar `h` inputs back and is plotted on the
/// current bar.
///
/// Warm-up: while the window is not full the weights of the taps that exist are
/// renormalised; if they sum to 0 (or the result is not finite) the output is the input.
/// There is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `sgf`.
///
/// Streaming: O(window) per update (window scan); memory O(window).
#[derive(Debug, Clone)]
pub struct SavitzkyGolayFilter {
    window: usize,
    order: usize,
    coeffs: Vec<f64>,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`SavitzkyGolayFilter`].
pub type SGF = SavitzkyGolayFilter;

impl SavitzkyGolayFilter {
    /// Default window length.
    pub const DEFAULT_WINDOW: usize = 21;
    /// Default polynomial order.
    pub const DEFAULT_ORDER: usize = 2;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `window`
    /// is outside `3..=1000` or even, if `order` is outside `2..=4`, or if `order >= window`.
    pub fn new_checked(window: usize, order: usize) -> IndicatorResult<Self> {
        check_int_range("window", window, 3, 1000, "must be in 3..=1000")?;
        check_odd("window", window)?;
        check_int_range("order", order, 2, 4, "must be in 2..=4")?;
        if order >= window {
            return Err(IndicatorError::InvalidParameter {
                name: "order",
                value: order as f64,
                reason: "must be below the window length",
            });
        }
        let half = (window / 2) as i64;
        let n = window as f64;
        let mut coeffs: Vec<f64> = (-half..=half)
            .map(|i| {
                let i = i as f64;
                match order {
                    2 => 3.0 * (3.0 * n * n - 7.0 - 20.0 * i * i),
                    4 => {
                        let i2 = i * i;
                        15.0 + i2 * (-20.0 + i2 * 6.0)
                    }
                    _ => 1.0 - i.abs() / half as f64,
                }
            })
            .collect();
        let sum: f64 = coeffs.iter().fold(0.0, |a, &c| a + c);
        if sum != 0.0 {
            coeffs.iter_mut().for_each(|c| *c /= sum);
        }
        Ok(Self { window, order, coeffs, buf: RingBuffer::new(window), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], window: usize, order: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(window, order)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let (mut sum, mut weight_sum) = (0.0, 0.0);
        for i in 0..self.buf.len() {
            let w = self.coeffs[i];
            sum += self.buf.get_back(i).unwrap_or(0.0) * w;
            weight_sum += w;
        }
        let v = if weight_sum != 0.0 { sum / weight_sum } else { f64::NAN };
        if v.is_finite() {
            v
        } else {
            x
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for SavitzkyGolayFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_WINDOW, Self::DEFAULT_ORDER).expect("default parameters are valid")
    }
}

single_output_filter!(SavitzkyGolayFilter, "SGF");

impl Display for SavitzkyGolayFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SGF({}, {})", self.window, self.order)
    }
}
