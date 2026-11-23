use std::fmt::Display;

use super::shared1::run_values;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Ehlers Reverse EMA (REVERSEEMA).
///
/// An EMA (`alpha = 2 / (period + 1)`) is run backwards through eight cascaded stages: stage
/// `k` is `cc^(2^(k-1)) * stage(k-1) + stage(k-1)[1]` with `cc = 1 - alpha`, where stage 0 is
/// the EMA. The output `EMA - alpha * stage8` is a zero-centred oscillator.
///
/// The EMA starts at 0 and is divided by `1 - cc^n` (its collected weight) until `cc^n` falls
/// to `1e-10`; the reverse stages start at 0. There is a value from the first input.
///
/// Ported from mihakralj/pinescript (MIT), indicator `reverseema`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct EhlersReverseEma {
    period: usize,
    alpha: f64,
    cc: [f64; 8],
    warmup: bool,
    decay: f64,
    ema_raw: f64,
    prev_ema: f64,
    re: [f64; 8],
    count: usize,
    value: f64,
}

/// Short name for [`EhlersReverseEma`].
pub type REVERSEEMA = EhlersReverseEma;

impl EhlersReverseEma {
    /// Default EMA period.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let alpha = 2.0 / (period as f64 + 1.0);
        let mut cc = [1.0 - alpha; 8];
        for k in 1..8 {
            cc[k] = cc[k - 1] * cc[k - 1];
        }
        Ok(Self {
            period,
            alpha,
            cc,
            warmup: true,
            decay: 1.0,
            ema_raw: 0.0,
            prev_ema: 0.0,
            re: [0.0; 8],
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
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for EhlersReverseEma {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for EhlersReverseEma {
    fn name(&self) -> &str {
        "REVERSEEMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.warmup = true;
        self.decay = 1.0;
        self.ema_raw = 0.0;
        self.prev_ema = 0.0;
        self.re = [0.0; 8];
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for EhlersReverseEma {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, s: f64) -> f64 {
        if !s.is_finite() {
            return self.value;
        }
        let a = self.alpha;
        self.ema_raw = a * (s - self.ema_raw) + self.ema_raw;
        let ema = if self.warmup {
            self.decay *= self.cc[0];
            let denom = 1.0 - self.decay;
            let comp = if denom != 0.0 { 1.0 / denom } else { 1.0 };
            self.warmup = self.decay > 1e-10;
            comp * self.ema_raw
        } else {
            self.ema_raw
        };
        let prev = self.re;
        let mut below = ema;
        let mut below_prev = self.prev_ema;
        for k in 0..8 {
            self.re[k] = self.cc[k] * below + below_prev;
            below = self.re[k];
            below_prev = prev[k];
        }
        self.prev_ema = ema;
        self.count += 1;
        self.value = ema - a * self.re[7];
        self.value
    }
}

impl Display for EhlersReverseEma {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "REVERSEEMA({})", self.period)
    }
}
