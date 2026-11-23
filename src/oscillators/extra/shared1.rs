//! Internal building blocks shared by the first group of oscillator ports.

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::ValueIndicator;
use crate::core::types::{IndicatorError, IndicatorResult};

/// Running sum of the last `len` values (of all values while fewer than `len` exist).
///
/// `add_first` picks the order the ported source uses: add the new value, then subtract the
/// one leaving the window (`true`), or the other way round (`false`). The sum is recomputed
/// exactly every 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub(super) struct RunSum {
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
    add_first: bool,
}

impl RunSum {
    const RESEED_INTERVAL: usize = 10_000;

    pub(super) fn new(len: usize, add_first: bool) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, since_reseed: 0, add_first }
    }

    pub(super) fn push(&mut self, x: f64) {
        if self.add_first {
            self.sum += x;
            if let Some(old) = self.buf.push(x) {
                self.sum -= old;
            }
        } else {
            if let Some(old) = self.buf.push(x) {
                self.sum -= old;
            }
            self.sum += x;
        }
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buf.sum();
            self.since_reseed = 0;
        }
    }

    pub(super) fn sum(&self) -> f64 {
        self.sum
    }

    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    /// Mean of the values held (NaN when empty).
    pub(super) fn mean(&self) -> f64 {
        self.sum / self.buf.len() as f64
    }

    pub(super) fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

/// Running regression sums over the last `period` values, with `x` running from 0 for the
/// oldest value held to `len - 1` for the newest. Updated incrementally in the same order as
/// the ported sources and recomputed exactly every 10,000 updates so they cannot drift.
#[derive(Debug, Clone)]
pub(super) struct RegWindow {
    buf: RingBuffer<f64>,
    sum_y: f64,
    sum_y2: f64,
    sum_xy: f64,
    since_reseed: usize,
}

impl RegWindow {
    const RESEED_INTERVAL: usize = 10_000;

    pub(super) fn new(period: usize) -> Self {
        Self { buf: RingBuffer::new(period.max(1)), sum_y: 0.0, sum_y2: 0.0, sum_xy: 0.0, since_reseed: 0 }
    }

    pub(super) fn push(&mut self, v: f64) {
        if self.buf.is_full() {
            let oldest = self.buf.oldest().unwrap_or(0.0);
            self.sum_y -= oldest;
            self.sum_y2 -= oldest * oldest;
            self.sum_xy -= self.sum_y;
            self.sum_xy += (self.buf.capacity() - 1) as f64 * v;
        } else {
            self.sum_xy += self.buf.len() as f64 * v;
        }
        self.sum_y += v;
        self.sum_y2 += v * v;
        self.buf.push(v);
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum_y = self.buf.sum();
            self.sum_y2 = self.buf.iter().map(|y| y * y).sum();
            self.sum_xy = self.buf.iter().enumerate().map(|(k, y)| k as f64 * y).sum();
            self.since_reseed = 0;
        }
    }

    /// Number of values held.
    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    /// `(sum_y, sum_y2, sum_xy)`.
    pub(super) fn sums(&self) -> (f64, f64, f64) {
        (self.sum_y, self.sum_y2, self.sum_xy)
    }

    pub(super) fn reset(&mut self) {
        self.buf.clear();
        self.sum_y = 0.0;
        self.sum_y2 = 0.0;
        self.sum_xy = 0.0;
        self.since_reseed = 0;
    }
}

/// Wilder RSI with a bias-corrected warm-up: both running averages start at zero and are
/// divided by `1 - beta^n` until `beta^n` falls to `1e-10`. The first input only sets the
/// previous value and gives 50. The smoothing period may change from update to update.
#[derive(Debug, Clone)]
pub(super) struct CompensatedRsi {
    prev: f64,
    avg_gain: f64,
    avg_loss: f64,
    decay: f64,
    warmup: bool,
}

impl CompensatedRsi {
    pub(super) fn new() -> Self {
        Self { prev: f64::NAN, avg_gain: 0.0, avg_loss: 0.0, decay: 1.0, warmup: true }
    }

    /// Feeds one finite value smoothed over `period` (>= 1) bars; returns the RSI (0..=100
    /// for finite input, 50 on the first input and on a flat series).
    pub(super) fn update(&mut self, x: f64, period: f64) -> f64 {
        if self.prev.is_nan() {
            self.prev = x;
            return 50.0;
        }
        let alpha = 1.0 / period;
        let beta = 1.0 - alpha;
        let change = x - self.prev;
        let gain = if change > 0.0 { change } else { 0.0 };
        let loss = if change < 0.0 { -change } else { 0.0 };
        self.prev = x;
        self.avg_gain = alpha * gain + beta * self.avg_gain;
        self.avg_loss = alpha * loss + beta * self.avg_loss;
        if self.warmup {
            self.decay *= beta;
            let c = if self.decay > 1e-10 { 1.0 / (1.0 - self.decay) } else { 1.0 };
            let (g, l) = (self.avg_gain * c, self.avg_loss * c);
            if self.decay <= 1e-10 {
                self.warmup = false;
            }
            let total = g + l;
            if total != 0.0 { 100.0 * g / total } else { 50.0 }
        } else {
            let total = self.avg_gain + self.avg_loss;
            if total != 0.0 { 100.0 * self.avg_gain / total } else { 50.0 }
        }
    }
}

/// Exponential average with `alpha = 2 / period` and a bias-corrected warm-up. The first
/// input passes through; later raw values (started at zero) are multiplied by
/// `1 / (1 - (1 - alpha)^n)` until `(1 - alpha)^n` falls to `1e-10`.
#[derive(Debug, Clone)]
pub(super) struct BiasEma {
    alpha: f64,
    raw: f64,
    value: f64,
    decay: f64,
    warmup: bool,
    started: bool,
}

impl BiasEma {
    /// `period` must be >= 2; callers validate it.
    pub(super) fn new(period: usize) -> Self {
        Self { alpha: 2.0 / period as f64, raw: 0.0, value: f64::NAN, decay: 1.0, warmup: true, started: false }
    }

    pub(super) fn update(&mut self, x: f64) -> f64 {
        if !self.started {
            self.started = true;
            self.raw = 0.0;
            self.value = x;
            return x;
        }
        self.raw += self.alpha * (x - self.raw);
        if self.warmup {
            self.decay *= 1.0 - self.alpha;
            let c = 1.0 / (1.0 - self.decay);
            self.value = c * self.raw;
            if self.decay <= 1e-10 {
                self.warmup = false;
            }
        } else {
            self.value = self.raw;
        }
        self.value
    }

    pub(super) fn reset(&mut self) {
        *self = Self { alpha: self.alpha, ..Self::new(2) };
    }
}

/// Rejects a period above the limit the ported source clamps to.
pub(super) fn check_max(period: usize, max: usize) -> IndicatorResult<()> {
    if period > max {
        return Err(IndicatorError::InvalidPeriod { period, max });
    }
    Ok(())
}

/// Splits rows of `K` outputs into `K` columns.
pub(super) fn columns<const K: usize>(rows: impl Iterator<Item = [f64; K]>) -> [Vec<f64>; K] {
    let mut cols: [Vec<f64>; K] = std::array::from_fn(|_| Vec::new());
    for row in rows {
        for (c, v) in cols.iter_mut().zip(row) {
            c.push(v);
        }
    }
    cols
}

/// Runs a single-output streaming indicator over `data`: NaN where the input is not finite
/// or the indicator is not yet initialized, else the current value.
pub(super) fn run_values<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter()
        .map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                if ind.initialized() { ind.value() } else { f64::NAN }
            } else {
                f64::NAN
            }
        })
        .collect()
}
