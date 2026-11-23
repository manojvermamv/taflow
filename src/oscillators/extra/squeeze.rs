use std::fmt::Display;

use super::shared1::{RegWindow, RunSum};
use super::shared2::{check_min_f64, run_bar_cols};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Squeeze Momentum (SQUEEZE).
///
/// Bollinger Bands (SMA ± `bb_mult` population standard deviations over `period`) are
/// compared with Keltner Channels (EMA ± `kc_mult` ATR, ATR a Wilder average of the true
/// range); the squeeze is on (1.0) while the Bollinger Bands lie strictly inside the Keltner
/// Channels, else 0.0. The momentum is the end point of a least-squares line through the last
/// `period` values of `price - (donchian_mid + SMA) / 2`, where `donchian_mid` is the midpoint
/// of the highest high and lowest low over `period` bars.
///
/// No warm-up gap: until `period` bars exist every window covers the bars seen so far. The EMA
/// and ATR start at 0 and are divided by `1 - beta^n` (their collected weight) while `beta^n`
/// is above `1e-10`; the first bar's true range is its high minus low.
///
/// The regression is computed with `x` counted from the oldest bar of the window, which gives
/// the same line as the source's bar-index form but stays exact on long series.
///
/// Ported from mihakralj/pinescript (MIT), indicator `squeeze`. The source's coloured
/// histogram and dot markers are visual and not ported; the squeeze state is the `squeeze`
/// output.
///
/// Streaming: scans the window for the high and low extremes (O(period) per update); running
/// sums are recomputed exactly every 10,000 updates; memory O(period).
#[derive(Debug, Clone)]
pub struct SqueezeMomentum {
    period: usize,
    bb_mult: f64,
    kc_mult: f64,
    source: PriceType,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    sum: RunSum,
    sum_sq: RunSum,
    raw_ema: f64,
    e_ema: f64,
    raw_rma: f64,
    e_rma: f64,
    prev_close: f64,
    reg: RegWindow,
    momentum: f64,
    squeeze: f64,
}

/// Short name for [`SqueezeMomentum`].
pub type SQUEEZE = SqueezeMomentum;

const EPSILON: f64 = 1e-10;

impl SqueezeMomentum {
    /// Default window for every part.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default Bollinger width in standard deviations.
    pub const DEFAULT_BB_MULT: f64 = 2.0;
    /// Default Keltner width in ATRs.
    pub const DEFAULT_KC_MULT: f64 = 1.5;

    /// Creates the indicator, validating every parameter. `source` picks the price for the
    /// averages and the momentum.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `bb_mult` or `kc_mult` is NaN, infinite or below 0.001.
    pub fn new_checked(period: usize, bb_mult: f64, kc_mult: f64, source: PriceType) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_min_f64("bb_mult", bb_mult, 0.001, "must be finite and >= 0.001")?;
        check_min_f64("kc_mult", kc_mult, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            period,
            bb_mult,
            kc_mult,
            source,
            highs: RingBuffer::new(period),
            lows: RingBuffer::new(period),
            sum: RunSum::new(period, false),
            sum_sq: RunSum::new(period, false),
            raw_ema: 0.0,
            e_ema: 1.0,
            raw_rma: 0.0,
            e_rma: 1.0,
            prev_close: f64::NAN,
            reg: RegWindow::new(period),
            momentum: f64::NAN,
            squeeze: f64::NAN,
        })
    }

    /// Momentum (the main output).
    pub fn value(&self) -> f64 {
        self.momentum
    }

    /// Momentum: end point of the regression line.
    pub fn momentum(&self) -> f64 {
        self.momentum
    }

    /// 1.0 while the Bollinger Bands lie inside the Keltner Channels, else 0.0.
    pub fn squeeze(&self) -> f64 {
        self.squeeze
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(momentum, squeeze)`, one value per bar. A bar with a non-finite high, low,
    /// close or source price gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        bb_mult: f64,
        kc_mult: f64,
        source: PriceType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let ind = Self::new_checked(period, bb_mult, kc_mult, source)?;
        let [m, s] = run_bar_cols(ind, bars, Self::usable, |x| [x.momentum, x.squeeze]);
        Ok((m, s))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for SqueezeMomentum {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_BB_MULT, Self::DEFAULT_KC_MULT, PriceType::Close)
            .expect("default parameters are valid")
    }
}

impl Indicator for SqueezeMomentum {
    fn name(&self) -> &str {
        "SQUEEZE"
    }

    fn initialized(&self) -> bool {
        !self.highs.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.highs.is_empty()
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period, self.bb_mult, self.kc_mult, self.source).expect("parameters were validated");
    }
}

impl BarIndicator for SqueezeMomentum {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let (high, low, close) = (bar.high, bar.low, bar.close);
        let src = self.source.extract(bar);
        self.highs.push(high);
        self.lows.push(low);

        self.sum.push(src);
        self.sum_sq.push(src * src);
        let count = self.sum.len() as f64;
        let sma = self.sum.sum() / count;
        let variance = (self.sum_sq.sum() / count - sma * sma).max(0.0);
        let stddev = variance.sqrt();
        let bb_upper = sma + self.bb_mult * stddev;
        let bb_lower = sma - self.bb_mult * stddev;

        let p = self.period as f64;
        let ema_alpha = 2.0 / (p + 1.0);
        let ema_beta = 1.0 - ema_alpha;
        self.raw_ema = self.raw_ema * ema_beta + src * ema_alpha;
        self.e_ema *= ema_beta;
        let c_ema = if self.e_ema > EPSILON && self.e_ema < 1.0 { 1.0 / (1.0 - self.e_ema) } else { 1.0 };
        let ema = self.raw_ema * c_ema;

        let mut tr = high - low;
        if !self.prev_close.is_nan() {
            tr = tr.max((high - self.prev_close).abs().max((low - self.prev_close).abs()));
        }
        self.prev_close = close;
        let rma_alpha = 1.0 / p;
        let rma_beta = 1.0 - rma_alpha;
        self.raw_rma = self.raw_rma * rma_beta + tr * rma_alpha;
        self.e_rma *= rma_beta;
        let c_rma = if self.e_rma > EPSILON && self.e_rma < 1.0 { 1.0 / (1.0 - self.e_rma) } else { 1.0 };
        let atr = self.raw_rma * c_rma;
        let kc_upper = ema + self.kc_mult * atr;
        let kc_lower = ema - self.kc_mult * atr;
        self.squeeze = if bb_upper < kc_upper && bb_lower > kc_lower { 1.0 } else { 0.0 };

        let don_mid = (self.highs.max() + self.lows.min()) / 2.0;
        let delta = src - (don_mid + sma) / 2.0;
        self.reg.push(delta);
        let n = self.reg.len() as f64;
        let (sum_y, _, sum_xy) = self.reg.sums();
        let sum_x = n * (n - 1.0) / 2.0;
        let sum_x2 = (n - 1.0) * n * (2.0 * n - 1.0) / 6.0;
        let denom = n * sum_x2 - sum_x * sum_x;
        let slope = if denom == 0.0 { 0.0 } else { (n * sum_xy - sum_x * sum_y) / denom };
        let intercept = (sum_y - slope * sum_x) / n;
        let mom = slope * (n - 1.0) + intercept;
        self.momentum = if mom.is_finite() { mom } else { f64::NAN };
    }
}

impl Display for SqueezeMomentum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SQUEEZE({}, {}, {}, {:?})", self.period, self.bb_mult, self.kc_mult, self.source)
    }
}
