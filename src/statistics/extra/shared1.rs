//! Internal building blocks shared by the first group of statistics ports.

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::ValueIndicator;
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Running sum over the last `len` slots, or all slots while fewer than `len` exist.
///
/// A non-finite value takes a slot but adds nothing, and [`Self::count`] counts only the
/// finite values held. The oldest value is subtracted before the new one is added, the
/// order the ported sources use. The sum is recomputed exactly every 10,000 updates so it
/// cannot drift.
#[derive(Debug, Clone)]
pub(super) struct NanWindow {
    buf: RingBuffer<f64>,
    sum: f64,
    count: usize,
    since_reseed: usize,
}

impl NanWindow {
    const RESEED_INTERVAL: usize = 10_000;

    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, count: 0, since_reseed: 0 }
    }

    pub(super) fn push(&mut self, x: f64) {
        if let Some(old) = self.buf.push(x) {
            if old.is_finite() {
                self.sum -= old;
                self.count -= 1;
            }
        }
        if x.is_finite() {
            self.sum += x;
            self.count += 1;
        }
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buf.iter().filter(|v| v.is_finite()).sum();
            self.since_reseed = 0;
        }
    }

    pub(super) fn sum(&self) -> f64 {
        self.sum
    }

    /// Number of slots held (finite or not).
    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    /// Number of finite values held.
    pub(super) fn count(&self) -> usize {
        self.count
    }

    /// Mean of the finite values held; NaN when there are none.
    pub(super) fn mean(&self) -> f64 {
        if self.count > 0 { self.sum / self.count as f64 } else { f64::NAN }
    }

    /// [`Self::mean`], or `fallback` when that is not finite.
    pub(super) fn mean_or(&self, fallback: f64) -> f64 {
        let m = self.mean();
        if m.is_finite() { m } else { fallback }
    }

    pub(super) fn reset(&mut self) {
        *self = Self::new(self.buf.capacity());
    }
}

/// Checks `min <= period <= max`.
pub(super) fn check_period_max(name: &'static str, period: usize, min: usize, max: usize, reason: &'static str) -> IndicatorResult<()> {
    check_period(name, period, min)?;
    if period > max {
        return Err(IndicatorError::InvalidParameter { name, value: period as f64, reason });
    }
    Ok(())
}

/// Runs a value indicator over `data`: NaN for a non-finite input or where the indicator
/// has no value, else the value after the input.
pub(super) fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter().map(|&x| if x.is_finite() { ind.update_raw(x) } else { f64::NAN }).collect()
}

/// Runs a two-series indicator over `a` and `b`: NaN where either input is not finite (the
/// state is unchanged), else what `step` returns.
pub(super) fn run_pair<T>(ind: &mut T, a: &[f64], b: &[f64], mut step: impl FnMut(&mut T, f64, f64) -> f64) -> IndicatorResult<Vec<f64>> {
    if a.len() != b.len() {
        return Err(IndicatorError::MismatchedLength { expected: a.len(), actual: b.len() });
    }
    Ok(a.iter().zip(b).map(|(&x, &y)| if x.is_finite() && y.is_finite() { step(ind, x, y) } else { f64::NAN }).collect())
}
