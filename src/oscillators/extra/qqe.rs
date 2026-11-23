use std::fmt::Display;

use super::shared2::{check_min_f64, run_value_cols};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Quantitative Qualitative Estimation (QQE).
///
/// A Wilder RSI over `rsi_period` is smoothed by an EMA of length `smooth_factor` (the QQE
/// line). The absolute bar-to-bar change of that line goes through two EMAs of length
/// `2 * smooth_factor - 1`; `qqe_factor` times the result is a band around the QQE line. The
/// trailing line ratchets toward the QQE line inside the band while the QQE line stays on one
/// side of it, and flips to the opposite band edge when it crosses.
///
/// Every average starts at 0 and is divided by `1 - beta^n` (its collected weight) while
/// `beta^n` is above `1e-10`, so there is a value from the first input. On the first input
/// the price change is 0, which the RSI reads as 100 / 101 of the way up (about 99.0).
///
/// Ported from mihakralj/pinescript (MIT), indicator `qqe`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct QuantitativeQualitativeEstimation {
    rsi_period: usize,
    smooth_factor: usize,
    qqe_factor: f64,
    prev_src: f64,
    rma_gain: f64,
    rma_loss: f64,
    e_rma: f64,
    raw_rsi_ma: f64,
    e_rsi_ma: f64,
    prev_rsi_ma: f64,
    raw_dar1: f64,
    e_dar1: f64,
    raw_dar2: f64,
    e_dar2: f64,
    trail_level: f64,
    prev_rsi_ma2: f64,
    qqe: f64,
    trail: f64,
}

/// Short name for [`QuantitativeQualitativeEstimation`].
pub type QQE = QuantitativeQualitativeEstimation;

const EPSILON: f64 = 1e-10;

fn correction(e: f64) -> f64 {
    if e > EPSILON { 1.0 / (1.0 - e) } else { 1.0 }
}

impl QuantitativeQualitativeEstimation {
    /// Default RSI period.
    pub const DEFAULT_RSI_PERIOD: usize = 14;
    /// Default smoothing length of the RSI.
    pub const DEFAULT_SMOOTH_FACTOR: usize = 5;
    /// Default band width multiplier.
    pub const DEFAULT_QQE_FACTOR: f64 = 4.236;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
    ///   `rsi_period` or `smooth_factor` is 0 or above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `qqe_factor` is NaN, infinite or below 0.001.
    pub fn new_checked(rsi_period: usize, smooth_factor: usize, qqe_factor: f64) -> IndicatorResult<Self> {
        check_period("rsi_period", rsi_period, 1)?;
        check_period("smooth_factor", smooth_factor, 1)?;
        check_min_f64("qqe_factor", qqe_factor, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            rsi_period,
            smooth_factor,
            qqe_factor,
            prev_src: f64::NAN,
            rma_gain: 0.0,
            rma_loss: 0.0,
            e_rma: 1.0,
            raw_rsi_ma: 0.0,
            e_rsi_ma: 1.0,
            prev_rsi_ma: f64::NAN,
            raw_dar1: 0.0,
            e_dar1: 1.0,
            raw_dar2: 0.0,
            e_dar2: 1.0,
            trail_level: 0.0,
            prev_rsi_ma2: 50.0,
            qqe: f64::NAN,
            trail: f64::NAN,
        })
    }

    /// QQE line: the smoothed RSI (the main output).
    pub fn qqe(&self) -> f64 {
        self.qqe
    }

    /// Trailing line.
    pub fn trail(&self) -> f64 {
        self.trail
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(qqe, trail)`, one value per input. A non-finite input gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], rsi_period: usize, smooth_factor: usize, qqe_factor: f64) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let [q, t] = run_value_cols(Self::new_checked(rsi_period, smooth_factor, qqe_factor)?, data, |x| [x.qqe, x.trail]);
        Ok((q, t))
    }
}

impl Default for QuantitativeQualitativeEstimation {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_RSI_PERIOD, Self::DEFAULT_SMOOTH_FACTOR, Self::DEFAULT_QQE_FACTOR)
            .expect("default parameters are valid")
    }
}

impl Indicator for QuantitativeQualitativeEstimation {
    fn name(&self) -> &str {
        "QQE"
    }

    fn initialized(&self) -> bool {
        !self.prev_src.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.prev_src.is_nan()
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.rsi_period, self.smooth_factor, self.qqe_factor).expect("parameters were validated");
    }
}

impl ValueIndicator for QuantitativeQualitativeEstimation {
    fn value(&self) -> f64 {
        self.qqe
    }

    fn update_raw(&mut self, s: f64) -> f64 {
        if !s.is_finite() {
            return self.qqe;
        }
        let rma_alpha = 1.0 / self.rsi_period as f64;
        let rma_beta = 1.0 - rma_alpha;
        let sf_alpha = 2.0 / (self.smooth_factor as f64 + 1.0);
        let sf_beta = 1.0 - sf_alpha;
        let dar_alpha = 2.0 / (2 * self.smooth_factor) as f64;
        let dar_beta = 1.0 - dar_alpha;

        let chg = if self.prev_src.is_nan() { 0.0 } else { s - self.prev_src };
        self.prev_src = s;
        let gain = if chg > 0.0 { chg } else { 0.0 };
        let loss = if chg < 0.0 { -chg } else { 0.0 };
        self.rma_gain = self.rma_gain * rma_beta + gain * rma_alpha;
        self.rma_loss = self.rma_loss * rma_beta + loss * rma_alpha;
        self.e_rma *= rma_beta;
        let c_rma = correction(self.e_rma);
        let avg_gain = self.rma_gain * c_rma;
        let avg_loss = self.rma_loss * c_rma;
        let rs = if avg_loss == 0.0 { 100.0 } else { avg_gain / avg_loss };
        let rsi = 100.0 - 100.0 / (1.0 + rs);

        self.raw_rsi_ma = self.raw_rsi_ma * sf_beta + rsi * sf_alpha;
        self.e_rsi_ma *= sf_beta;
        let rsi_ma = self.raw_rsi_ma * correction(self.e_rsi_ma);

        let abs_delta = if self.prev_rsi_ma.is_nan() { 0.0 } else { (rsi_ma - self.prev_rsi_ma).abs() };
        self.prev_rsi_ma = rsi_ma;
        self.raw_dar1 = self.raw_dar1 * dar_beta + abs_delta * dar_alpha;
        self.e_dar1 *= dar_beta;
        let dar1 = self.raw_dar1 * correction(self.e_dar1);
        self.raw_dar2 = self.raw_dar2 * dar_beta + dar1 * dar_alpha;
        self.e_dar2 *= dar_beta;
        let dar = self.raw_dar2 * correction(self.e_dar2);

        let band = self.qqe_factor * dar;
        let upper = rsi_ma + band;
        let lower = rsi_ma - band;
        let trail = self.trail_level;
        let new_trail = if rsi_ma > trail && self.prev_rsi_ma2 > trail {
            trail.max(lower)
        } else if rsi_ma < trail && self.prev_rsi_ma2 < trail {
            trail.min(upper)
        } else if rsi_ma > trail {
            lower
        } else {
            upper
        };
        self.prev_rsi_ma2 = rsi_ma;
        self.trail_level = new_trail;
        self.qqe = if rsi_ma.is_finite() { rsi_ma } else { f64::NAN };
        self.trail = if new_trail.is_finite() { new_trail } else { f64::NAN };
        self.qqe
    }
}

impl Display for QuantitativeQualitativeEstimation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QQE({}, {}, {})", self.rsi_period, self.smooth_factor, self.qqe_factor)
    }
}
