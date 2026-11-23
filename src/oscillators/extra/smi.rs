use std::fmt::Display;

use super::shared1::check_max;
use super::shared2::run_bar_cols;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Stochastic Momentum Index (SMI), Blau.
///
/// The distance of the price from the midpoint of the highest high and lowest low of the last
/// `k_period` bars, relative to half that range, in percent. %K smooths it with two EMAs of
/// length `k_smooth`; %D is an EMA of %K with length `d_smooth`.
///
/// With `blau = true` the ratio `100 * (price - mid) / half_range` (0 when the range is 0) is
/// smoothed. With `blau = false` (Chande and Kroll) the numerator and the half range are each
/// smoothed twice and divided afterwards (0 when the smoothed half range is not positive).
///
/// Every EMA starts at 0 and is divided by `1 - (1 - alpha)^n` while the largest of those
/// weights is above `1e-10`, so there is a value from the first bar. Until `k_period` bars
/// exist the range covers the bars seen so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `smi`.
///
/// Streaming: scans the window for its extremes (O(k_period) per update); memory O(k_period).
#[derive(Debug, Clone)]
pub struct StochasticMomentumIndex {
    k_period: usize,
    k_smooth: usize,
    d_smooth: usize,
    source: PriceType,
    blau: bool,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    e: [f64; 3],
    warmup: bool,
    ema1_raw: f64,
    ema2_raw: f64,
    ema3_raw: f64,
    num_ema1: f64,
    num_ema2: f64,
    den_ema2: f64,
    k: f64,
    d: f64,
}

/// Short name for [`StochasticMomentumIndex`].
pub type SMI = StochasticMomentumIndex;

fn corr(e: f64) -> f64 {
    if 1.0 - e > 0.0 { 1.0 / (1.0 - e) } else { 1.0 }
}

impl StochasticMomentumIndex {
    /// Default high/low window.
    pub const DEFAULT_K_PERIOD: usize = 10;
    /// Default %K smoothing length.
    pub const DEFAULT_K_SMOOTH: usize = 3;
    /// Default %D smoothing length.
    pub const DEFAULT_D_SMOOTH: usize = 3;
    /// Default method (Blau).
    pub const DEFAULT_BLAU: bool = true;
    /// Largest accepted `k_period`.
    pub const MAX_K_PERIOD: usize = 100;
    /// Largest accepted `k_smooth` and `d_smooth`.
    pub const MAX_SMOOTH: usize = 20;

    /// Creates the indicator, validating every parameter. `source` picks the price compared
    /// with the range midpoint.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is 0,
    /// `k_period` is above [`Self::MAX_K_PERIOD`] or a smoothing length above
    /// [`Self::MAX_SMOOTH`].
    pub fn new_checked(k_period: usize, k_smooth: usize, d_smooth: usize, source: PriceType, blau: bool) -> IndicatorResult<Self> {
        check_period("k_period", k_period, 1)?;
        check_max(k_period, Self::MAX_K_PERIOD)?;
        check_period("k_smooth", k_smooth, 1)?;
        check_max(k_smooth, Self::MAX_SMOOTH)?;
        check_period("d_smooth", d_smooth, 1)?;
        check_max(d_smooth, Self::MAX_SMOOTH)?;
        Ok(Self {
            k_period,
            k_smooth,
            d_smooth,
            source,
            blau,
            highs: RingBuffer::new(k_period),
            lows: RingBuffer::new(k_period),
            e: [1.0; 3],
            warmup: true,
            ema1_raw: 0.0,
            ema2_raw: 0.0,
            ema3_raw: 0.0,
            num_ema1: 0.0,
            num_ema2: 0.0,
            den_ema2: 0.0,
            k: f64::NAN,
            d: f64::NAN,
        })
    }

    /// %K (the main output).
    pub fn value(&self) -> f64 {
        self.k
    }

    /// %K line.
    pub fn k(&self) -> f64 {
        self.k
    }

    /// %D line: EMA of %K.
    pub fn d(&self) -> f64 {
        self.d
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(k, d)`, one value per bar. A bar with a non-finite high, low or source price
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        k_period: usize,
        k_smooth: usize,
        d_smooth: usize,
        source: PriceType,
        blau: bool,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let ind = Self::new_checked(k_period, k_smooth, d_smooth, source, blau)?;
        let [k, d] = run_bar_cols(ind, bars, Self::usable, |x| [x.k, x.d]);
        Ok((k, d))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for StochasticMomentumIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_K_PERIOD, Self::DEFAULT_K_SMOOTH, Self::DEFAULT_D_SMOOTH, PriceType::Close, Self::DEFAULT_BLAU)
            .expect("default parameters are valid")
    }
}

impl Indicator for StochasticMomentumIndex {
    fn name(&self) -> &str {
        "SMI"
    }

    fn initialized(&self) -> bool {
        !self.highs.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.highs.is_empty()
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.k_period, self.k_smooth, self.d_smooth, self.source, self.blau)
            .expect("parameters were validated");
    }
}

impl BarIndicator for StochasticMomentumIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let value = self.source.extract(bar);
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        let (hh, ll) = (self.highs.max(), self.lows.min());
        let midpoint = (hh + ll) / 2.0;
        let range_half = (hh - ll) / 2.0;
        let a1 = 2.0 / (self.k_smooth as f64 + 1.0);
        let a2 = a1;
        let a3 = 2.0 / (self.d_smooth as f64 + 1.0);
        let (c1, c2, c3) = if self.warmup {
            self.e[0] *= 1.0 - a1;
            self.e[1] *= 1.0 - a2;
            self.e[2] *= 1.0 - a3;
            (corr(self.e[0]), corr(self.e[1]), corr(self.e[2]))
        } else {
            (1.0, 1.0, 1.0)
        };
        let warm = self.warmup;
        if self.blau {
            let raw = if range_half > 0.0 { (100.0 * (value - midpoint)) / range_half } else { 0.0 };
            self.ema1_raw = a1 * (raw - self.ema1_raw) + self.ema1_raw;
            let first = if warm { self.ema1_raw * c1 } else { self.ema1_raw };
            self.ema2_raw = a2 * (first - self.ema2_raw) + self.ema2_raw;
            self.k = if warm { self.ema2_raw * c2 } else { self.ema2_raw };
        } else {
            self.ema1_raw = a1 * ((value - midpoint) - self.ema1_raw) + self.ema1_raw;
            self.num_ema1 = a1 * (range_half - self.num_ema1) + self.num_ema1;
            let (num_first, den_first) =
                if warm { (self.ema1_raw * c1, self.num_ema1 * c1) } else { (self.ema1_raw, self.num_ema1) };
            self.num_ema2 = a2 * (num_first - self.num_ema2) + self.num_ema2;
            self.den_ema2 = a2 * (den_first - self.den_ema2) + self.den_ema2;
            self.k = if self.den_ema2 > 0.0 {
                if warm {
                    (100.0 * (self.num_ema2 * c2)) / (self.den_ema2 * c2)
                } else {
                    (100.0 * self.num_ema2) / self.den_ema2
                }
            } else {
                0.0
            };
        }
        self.ema3_raw = a3 * (self.k - self.ema3_raw) + self.ema3_raw;
        self.d = if warm { self.ema3_raw * c3 } else { self.ema3_raw };
        if warm {
            self.warmup = self.e[0].max(self.e[1]).max(self.e[2]) > 1e-10;
        }
    }
}

impl Display for StochasticMomentumIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SMI({}, {}, {}, {:?}, {})", self.k_period, self.k_smooth, self.d_smooth, self.source, self.blau)
    }
}
