//! Internal building blocks shared by the second group of oscillator ports.

use crate::core::traits::{BarIndicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

use super::shared1::columns;

/// Exponential average with `alpha = 2 / length` whose first input passes through unchanged
/// and only starts the accumulator at zero; later raw values are divided by
/// `1 - (1 - alpha)^n` until `(1 - alpha)^n` falls to `1e-10`.
///
/// `update_div` divides by that weight when it is above `1e-12` in size (otherwise returns the
/// raw value); `update_mul` multiplies by its reciprocal when it is not zero. The ported
/// sources use one form each, and the two can differ in the last bit.
#[derive(Debug, Clone)]
pub(super) struct FirstPassEma {
    alpha: f64,
    acc: f64,
    decay: f64,
    warmup: bool,
    started: bool,
}

impl FirstPassEma {
    /// `length` must be >= 1; callers validate it.
    pub(super) fn new(length: usize) -> Self {
        Self { alpha: 2.0 / length as f64, acc: 0.0, decay: 1.0, warmup: true, started: false }
    }

    /// Advances the accumulator; `None` on the first input (which passes through).
    fn step(&mut self, x: f64) -> Option<(f64, Option<f64>)> {
        if !self.started {
            self.started = true;
            self.acc = 0.0;
            return None;
        }
        self.acc = self.alpha * (x - self.acc) + self.acc;
        if self.warmup {
            self.decay *= 1.0 - self.alpha;
            let denom = 1.0 - self.decay;
            if self.decay <= 1e-10 {
                self.warmup = false;
            }
            Some((self.acc, Some(denom)))
        } else {
            Some((self.acc, None))
        }
    }

    pub(super) fn update_div(&mut self, x: f64) -> f64 {
        match self.step(x) {
            None => x,
            Some((acc, Some(denom))) => {
                if denom.abs() > 1e-12 { acc / denom } else { acc }
            }
            Some((acc, None)) => acc,
        }
    }

    pub(super) fn update_mul(&mut self, x: f64) -> f64 {
        match self.step(x) {
            None => x,
            Some((acc, Some(denom))) => {
                if denom != 0.0 { (1.0 / denom) * acc } else { acc }
            }
            Some((acc, None)) => acc,
        }
    }

    pub(super) fn reset(&mut self) {
        *self = Self { alpha: self.alpha, acc: 0.0, decay: 1.0, warmup: true, started: false };
    }
}

/// Rejects a non-finite factor or one below `min`.
pub(super) fn check_min_f64(name: &'static str, value: f64, min: f64, reason: &'static str) -> IndicatorResult<()> {
    if value.is_finite() && value >= min {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value, reason })
    }
}

/// Runs a streaming indicator over `data` and collects `K` outputs per input: NaN for a
/// non-finite input (which is skipped), else `outs` read after the update.
pub(super) fn run_value_cols<T: ValueIndicator, const K: usize>(
    mut ind: T,
    data: &[f64],
    outs: impl Fn(&T) -> [f64; K],
) -> [Vec<f64>; K] {
    columns(data.iter().map(|&x| {
        if x.is_finite() {
            ind.update_raw(x);
            outs(&ind)
        } else {
            [f64::NAN; K]
        }
    }))
}

/// Runs a streaming bar indicator over `bars` and collects `K` outputs per bar: NaN for a
/// bar that `usable` rejects (the indicator skips it too), else `outs` read after the update.
pub(super) fn run_bar_cols<T: BarIndicator, const K: usize>(
    mut ind: T,
    bars: &[Bar],
    usable: impl Fn(&T, &Bar) -> bool,
    outs: impl Fn(&T) -> [f64; K],
) -> [Vec<f64>; K] {
    columns(bars.iter().map(|b| {
        if usable(&ind, b) {
            ind.update_bar(b);
            outs(&ind)
        } else {
            [f64::NAN; K]
        }
    }))
}
