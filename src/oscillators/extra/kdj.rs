use std::fmt::Display;

use super::shared1::{check_max, columns};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// KDJ oscillator, an extended stochastic.
///
/// RSV is the raw stochastic `100 * (close - lowest low) / (highest high - lowest low)` over
/// the last `length` bars (50 when the range is 0). K smooths RSV and D smooths K, each with
/// `alpha = 1 / signal`, started at zero and divided by `1 - (1 - alpha)^n` until that weight
/// is within `1e-10` of 1; both are clamped to `[0, 100]`. J = `3 * K - 2 * D` leads both
/// lines and can leave the 0..100 range.
///
/// No warm-up: while fewer than `length` bars exist the range covers the bars so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `kdj`.
///
/// Streaming: scans the window for its extremes (O(length) per update); memory O(length).
#[derive(Debug, Clone)]
pub struct KdjOscillator {
    length: usize,
    signal: usize,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    k_raw: f64,
    d_raw: f64,
    e_k: f64,
    e_d: f64,
    warmup_k: bool,
    warmup_d: bool,
    k: f64,
    d: f64,
}

/// Short name for [`KdjOscillator`].
pub type KDJ = KdjOscillator;

impl KdjOscillator {
    /// Default stochastic window.
    pub const DEFAULT_LENGTH: usize = 9;
    /// Default smoothing period.
    pub const DEFAULT_SIGNAL: usize = 3;
    /// Largest accepted `length`.
    pub const MAX_LENGTH: usize = 500;
    /// Largest accepted `signal`.
    pub const MAX_SIGNAL: usize = 50;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` or
    /// `signal` is 0, `length` is above [`Self::MAX_LENGTH`] or `signal` above
    /// [`Self::MAX_SIGNAL`].
    pub fn new_checked(length: usize, signal: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_max(length, Self::MAX_LENGTH)?;
        check_period("signal", signal, 1)?;
        check_max(signal, Self::MAX_SIGNAL)?;
        Ok(Self {
            length,
            signal,
            highs: RingBuffer::new(length),
            lows: RingBuffer::new(length),
            k_raw: 0.0,
            d_raw: 0.0,
            e_k: 1.0,
            e_d: 1.0,
            warmup_k: true,
            warmup_d: true,
            k: f64::NAN,
            d: f64::NAN,
        })
    }

    /// K line (the main output).
    pub fn value(&self) -> f64 {
        self.k
    }

    /// K line: smoothed raw stochastic.
    pub fn k(&self) -> f64 {
        self.k
    }

    /// D line: smoothed K.
    pub fn d(&self) -> f64 {
        self.d
    }

    /// J line: `3 * K - 2 * D`.
    pub fn j(&self) -> f64 {
        3.0 * self.k - 2.0 * self.d
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(k, d, j)`, one value per bar. A bar with a non-finite high, low or close
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize, signal: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(length, signal)?;
        let [k, d, j] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.k, ind.d, ind.j()]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((k, d, j))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for KdjOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_SIGNAL).expect("default parameters are valid")
    }
}

impl Indicator for KdjOscillator {
    fn name(&self) -> &str {
        "KDJ"
    }

    fn initialized(&self) -> bool {
        !self.highs.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.highs.is_empty()
    }

    fn reset(&mut self) {
        self.highs.clear();
        self.lows.clear();
        self.k_raw = 0.0;
        self.d_raw = 0.0;
        self.e_k = 1.0;
        self.e_d = 1.0;
        self.warmup_k = true;
        self.warmup_d = true;
        self.k = f64::NAN;
        self.d = f64::NAN;
    }
}

impl BarIndicator for KdjOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        let (highest, lowest) = (self.highs.max(), self.lows.min());
        let range = highest - lowest;
        let rsv = if range > 0.0 { (100.0 * (bar.close - lowest)) / range } else { 50.0 };
        let alpha = 1.0 / self.signal as f64;
        let beta = 1.0 - alpha;
        self.k_raw = alpha * rsv + beta * self.k_raw;
        self.d_raw = alpha * self.k_raw + beta * self.d_raw;
        self.k = if self.warmup_k {
            self.e_k *= beta;
            let c = 1.0 / (1.0 - self.e_k);
            self.warmup_k = self.e_k > 1e-10;
            (c * self.k_raw).clamp(0.0, 100.0)
        } else {
            self.k_raw.clamp(0.0, 100.0)
        };
        self.d = if self.warmup_d {
            self.e_d *= beta;
            let c = 1.0 / (1.0 - self.e_d);
            self.warmup_d = self.e_d > 1e-10;
            (c * self.d_raw).clamp(0.0, 100.0)
        } else {
            self.d_raw.clamp(0.0, 100.0)
        };
    }
}

impl Display for KdjOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KDJ({}, {})", self.length, self.signal)
    }
}
