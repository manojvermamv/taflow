use std::fmt::Display;

use super::shared1::{columns, RunSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Bollinger Band Squeeze (BBS).
///
/// Bollinger Bands (mean of the price over `bb_period` bars plus or minus `bb_mult`
/// population standard deviations) and Keltner Channels (mean of the price over `kc_period`
/// bars plus or minus `kc_mult` times an ATR). The squeeze output is `1.0` on bars where the
/// Bollinger Bands lie strictly inside the Keltner Channels, else `0.0`.
///
/// The ATR is an exponential average of the true range with `alpha = 2 / (kc_period + 1)`,
/// started at zero and divided by `1 - (1 - alpha)^n` until that weight is within `1e-10` of
/// 1. On the first bar the previous close counts as 0, so that bar's true range is the high.
///
/// No warm-up: while fewer than `period` prices exist, the means and the deviation cover the
/// prices so far (the deviation is 0 for a single price).
///
/// Ported from mihakralj/pinescript (MIT), indicator `bbs`. The source's dot markers and
/// background colour are not ported; the squeeze flag they show is.
///
/// Streaming: O(1) per update; memory O(bb_period + kc_period).
#[derive(Debug, Clone)]
pub struct BollingerBandSqueeze {
    bb_period: usize,
    bb_mult: f64,
    kc_period: usize,
    kc_mult: f64,
    source: PriceType,
    alpha: f64,
    decay: f64,
    atr_raw: f64,
    warmup: bool,
    prev_close: f64,
    bb_sum: RunSum,
    bb_sum_sq: RunSum,
    kc_sum: RunSum,
    out: [f64; 7],
}

/// Short name for [`BollingerBandSqueeze`].
pub type BBS = BollingerBandSqueeze;

/// Batch output of [`BollingerBandSqueeze::compute_bars`]:
/// `(bb_upper, bb_middle, bb_lower, kc_upper, kc_middle, kc_lower, squeeze)`.
pub type BbsColumns = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

impl BollingerBandSqueeze {
    /// Default Bollinger period.
    pub const DEFAULT_BB_PERIOD: usize = 20;
    /// Default Bollinger multiplier (standard deviations).
    pub const DEFAULT_BB_MULT: f64 = 2.0;
    /// Default Keltner period.
    pub const DEFAULT_KC_PERIOD: usize = 20;
    /// Default Keltner multiplier (ATRs).
    pub const DEFAULT_KC_MULT: f64 = 1.5;
    /// Smallest accepted multiplier.
    pub const MIN_MULT: f64 = 0.1;

    /// Creates the indicator, validating every parameter. `source` picks the price taken
    /// from each bar for the means and the deviation.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if a
    ///   multiplier is NaN, infinite or below [`Self::MIN_MULT`].
    pub fn new_checked(
        bb_period: usize,
        bb_mult: f64,
        kc_period: usize,
        kc_mult: f64,
        source: PriceType,
    ) -> IndicatorResult<Self> {
        check_period("bb_period", bb_period, 1)?;
        check_period("kc_period", kc_period, 1)?;
        for (name, m) in [("bb_mult", bb_mult), ("kc_mult", kc_mult)] {
            if !(m.is_finite() && m >= Self::MIN_MULT) {
                return Err(IndicatorError::InvalidParameter { name, value: m, reason: "must be finite and >= 0.1" });
            }
        }
        Ok(Self {
            bb_period,
            bb_mult,
            kc_period,
            kc_mult,
            source,
            alpha: 2.0 / (kc_period as f64 + 1.0),
            decay: 1.0,
            atr_raw: 0.0,
            warmup: true,
            prev_close: f64::NAN,
            bb_sum: RunSum::new(bb_period, true),
            bb_sum_sq: RunSum::new(bb_period, true),
            kc_sum: RunSum::new(kc_period, true),
            out: [f64::NAN; 7],
        })
    }

    /// Squeeze flag (the main output): `1.0` while the Bollinger Bands are inside the
    /// Keltner Channels, else `0.0`; NaN before the first bar.
    pub fn value(&self) -> f64 {
        self.out[6]
    }

    /// Upper Bollinger Band.
    pub fn bb_upper(&self) -> f64 {
        self.out[0]
    }

    /// Bollinger middle line (the mean).
    pub fn bb_middle(&self) -> f64 {
        self.out[1]
    }

    /// Lower Bollinger Band.
    pub fn bb_lower(&self) -> f64 {
        self.out[2]
    }

    /// Upper Keltner Channel.
    pub fn kc_upper(&self) -> f64 {
        self.out[3]
    }

    /// Keltner middle line (the mean).
    pub fn kc_middle(&self) -> f64 {
        self.out[4]
    }

    /// Lower Keltner Channel.
    pub fn kc_lower(&self) -> f64 {
        self.out[5]
    }

    /// Squeeze flag, the same as [`Self::value`].
    pub fn squeeze(&self) -> f64 {
        self.out[6]
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(bb_upper, bb_middle, bb_lower, kc_upper, kc_middle, kc_lower, squeeze)`, one
    /// value per bar. A bar with a non-finite high, low, close or source price gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        bb_period: usize,
        bb_mult: f64,
        kc_period: usize,
        kc_mult: f64,
        source: PriceType,
    ) -> IndicatorResult<BbsColumns> {
        let mut ind = Self::new_checked(bb_period, bb_mult, kc_period, kc_mult, source)?;
        let [a, b, c, d, e, f, g] = columns(bars.iter().map(|bar| {
            if ind.usable(bar) {
                ind.update_bar(bar);
                ind.out
            } else {
                [f64::NAN; 7]
            }
        }));
        Ok((a, b, c, d, e, f, g))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for BollingerBandSqueeze {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_BB_PERIOD,
            Self::DEFAULT_BB_MULT,
            Self::DEFAULT_KC_PERIOD,
            Self::DEFAULT_KC_MULT,
            PriceType::Close,
        )
        .expect("default parameters are valid")
    }
}

impl Indicator for BollingerBandSqueeze {
    fn name(&self) -> &str {
        "BBS"
    }

    fn initialized(&self) -> bool {
        self.bb_sum.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.bb_sum.len() > 0
    }

    fn reset(&mut self) {
        self.decay = 1.0;
        self.atr_raw = 0.0;
        self.warmup = true;
        self.prev_close = f64::NAN;
        self.bb_sum.reset();
        self.bb_sum_sq.reset();
        self.kc_sum.reset();
        self.out = [f64::NAN; 7];
    }
}

impl BarIndicator for BollingerBandSqueeze {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let x = self.source.extract(bar);
        let (high, low) = (bar.high, bar.low);
        let prev_close = if self.prev_close.is_finite() { self.prev_close } else { 0.0 };
        self.prev_close = bar.close;

        let tr = (high - low).max((high - prev_close).abs().max((low - prev_close).abs()));
        let beta = 1.0 - self.alpha;
        self.atr_raw = self.alpha * tr + beta * self.atr_raw;
        let atr = if self.warmup {
            self.decay *= beta;
            let denom = 1.0 - self.decay;
            self.warmup = self.decay > 1e-10;
            if denom > 0.0 { self.atr_raw / denom } else { self.atr_raw }
        } else {
            self.atr_raw
        };

        self.bb_sum.push(x);
        self.bb_sum_sq.push(x * x);
        let n = self.bb_sum.len() as f64;
        let basis = self.bb_sum.sum() / n;
        let variance = if n > 1.0 { (self.bb_sum_sq.sum() / n - basis * basis).max(0.0) } else { 0.0 };
        let dev = variance.sqrt();
        let upper = basis + self.bb_mult * dev;
        let lower = basis - self.bb_mult * dev;

        self.kc_sum.push(x);
        let middle = self.kc_sum.sum() / self.kc_sum.len() as f64;
        let offset = self.kc_mult * atr;
        let (kc_up, kc_dn) = (middle + offset, middle - offset);

        let squeeze = if upper < kc_up && lower > kc_dn { 1.0 } else { 0.0 };
        self.out = [upper, basis, lower, kc_up, middle, kc_dn, squeeze];
    }
}

impl Display for BollingerBandSqueeze {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BBS({}, {}, {}, {})", self.bb_period, self.bb_mult, self.kc_period, self.kc_mult)
    }
}
