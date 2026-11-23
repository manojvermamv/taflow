use std::fmt::Display;

use crate::core::compensated::WARMUP_EPSILON;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// ADX Variable Moving Average (ADXVMA).
///
/// An adaptive average whose smoothing factor is the ADX: `adxvma += sc * (close - adxvma)`
/// with `sc = clamp(adx / 100, 0, 1)`, so it follows price while the trend is strong and
/// flattens while the market has no direction. The first bar sets the average to the close.
///
/// The ADX here uses Wilder smoothing (`alpha = 1 / period`) of true range, +DM, -DM and DX,
/// each started from zero and divided by `1 - (1 - alpha)^n` during warm-up (the correction
/// stops once `(1 - alpha)^n <= 1e-10`). The first bar compares against itself (no previous
/// bar), so its true range is `high - low` and its directional moves are zero. This differs
/// from taflow's `ADX`, which needs a full period before its first value.
///
/// Input: high, low and close of each bar (open and volume are not used). A bar with a
/// non-finite high, low or close is skipped. There is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `adxvma`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct AdxVariableMovingAverage {
    period: usize,
    alpha: f64,
    beta: f64,
    prev: Option<(f64, f64, f64)>,
    raw_tr: f64,
    raw_pdm: f64,
    raw_ndm: f64,
    raw_dx: f64,
    decay: f64,
    adx: f64,
    value: f64,
    count: usize,
}

/// Short name for [`AdxVariableMovingAverage`].
pub type ADXVMA = AdxVariableMovingAverage;

impl AdxVariableMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let alpha = 1.0 / period as f64;
        Ok(Self {
            period,
            alpha,
            beta: 1.0 - alpha,
            prev: None,
            raw_tr: 0.0,
            raw_pdm: 0.0,
            raw_ndm: 0.0,
            raw_dx: 0.0,
            decay: 1.0,
            adx: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// The warm-up-corrected ADX that drives the smoothing (NaN before the first valid bar).
    pub fn adx(&self) -> f64 {
        self.adx
    }

    /// Feeds one bar given as high, low and close; returns the current value.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hlc(&mut self, high: f64, low: f64, close: f64) -> f64 {
        if !(high.is_finite() && low.is_finite() && close.is_finite()) {
            return self.value;
        }
        let (prev_high, prev_low, prev_close) = self.prev.unwrap_or((high, low, close));
        self.prev = Some((high, low, close));
        self.count += 1;

        let tr = (high - low).max((high - prev_close).abs().max((low - prev_close).abs()));
        let up_move = high - prev_high;
        let down_move = prev_low - low;
        let plus_dm = if up_move > down_move && up_move > 0.0 { up_move } else { 0.0 };
        let minus_dm = if down_move > up_move && down_move > 0.0 { down_move } else { 0.0 };

        let (alpha, beta) = (self.alpha, self.beta);
        self.raw_tr = self.raw_tr * beta + tr * alpha;
        self.raw_pdm = self.raw_pdm * beta + plus_dm * alpha;
        self.raw_ndm = self.raw_ndm * beta + minus_dm * alpha;
        self.decay *= beta;
        let decay = self.decay;
        let comp = |raw: f64| if decay > WARMUP_EPSILON && 1.0 - decay != 0.0 { raw / (1.0 - decay) } else { raw };

        let comp_tr = comp(self.raw_tr);
        let comp_pdm = comp(self.raw_pdm);
        let comp_ndm = comp(self.raw_ndm);
        let plus_di = if comp_tr != 0.0 { (100.0 * comp_pdm) / comp_tr } else { 0.0 };
        let minus_di = if comp_tr != 0.0 { (100.0 * comp_ndm) / comp_tr } else { 0.0 };
        let di_sum = plus_di + minus_di;
        let dx = if di_sum != 0.0 { (100.0 * (plus_di - minus_di).abs()) / di_sum } else { 0.0 };

        self.raw_dx = self.raw_dx * beta + dx * alpha;
        self.adx = comp(self.raw_dx);

        let ratio = if self.adx.is_finite() { self.adx / 100.0 } else { 0.0 };
        let sc = 0.0_f64.max(ratio.min(1.0));
        self.value = if self.value.is_finite() { self.value + sc * (close - self.value) } else { close };
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite high, low or close gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(bars
            .iter()
            .map(|b| {
                if b.high.is_finite() && b.low.is_finite() && b.close.is_finite() {
                    ind.update_hlc(b.high, b.low, b.close)
                } else {
                    f64::NAN
                }
            })
            .collect())
    }
}

impl Indicator for AdxVariableMovingAverage {
    fn name(&self) -> &str {
        "ADXVMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self {
            prev: None,
            raw_tr: 0.0,
            raw_pdm: 0.0,
            raw_ndm: 0.0,
            raw_dx: 0.0,
            decay: 1.0,
            adx: f64::NAN,
            value: f64::NAN,
            count: 0,
            ..*self
        };
    }
}

impl BarIndicator for AdxVariableMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hlc(bar.high, bar.low, bar.close);
    }
}

impl Display for AdxVariableMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ADXVMA({})", self.period)
    }
}
