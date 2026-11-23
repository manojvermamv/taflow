//! Bias-corrected exponential smoothing, used by the indicators ported from
//! mihakralj/pinescript.
//!
//! A plain EMA that starts from zero is pulled towards zero during warm-up. This one divides
//! the raw value by `1 - (1 - alpha)^n` (the weight collected after `n` updates), so the
//! first output equals the first input. The correction is switched off once
//! `(1 - alpha)^n` falls to `1e-10` or below, after which the value is the raw EMA.
//!
//! taflow's own [`EMA`](crate::average::EMA) starts from an SMA seed instead; that type is
//! unchanged. This helper is internal.

/// Threshold below which the warm-up correction is switched off.
pub(crate) const WARMUP_EPSILON: f64 = 1e-10;

/// Exponential smoothing with the bias-corrected warm-up described in the module docs.
#[derive(Debug, Clone)]
pub(crate) struct CompensatedEma {
    alpha: f64,
    raw: f64,
    decay: f64,
    warmup: bool,
    value: f64,
    count: usize,
}

impl CompensatedEma {
    /// `alpha` must be in `(0, 1]`; callers validate their own parameters.
    pub(crate) fn new(alpha: f64) -> Self {
        Self { alpha, raw: 0.0, decay: 1.0, warmup: true, value: f64::NAN, count: 0 }
    }

    /// Smoothing for a period: `alpha = 2 / (period + 1)`.
    pub(crate) fn with_period(period: usize) -> Self {
        Self::new(2.0 / (period as f64 + 1.0))
    }

    /// Feeds one finite value and returns the corrected average.
    pub(crate) fn update(&mut self, x: f64) -> f64 {
        self.raw += self.alpha * (x - self.raw);
        self.count += 1;
        self.value = if self.warmup {
            self.decay *= 1.0 - self.alpha;
            let denom = 1.0 - self.decay;
            self.warmup = self.decay > WARMUP_EPSILON;
            if denom != 0.0 { self.raw / denom } else { self.raw }
        } else {
            self.raw
        };
        self.value
    }

    /// Number of updates so far.
    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new(self.alpha);
    }
}
