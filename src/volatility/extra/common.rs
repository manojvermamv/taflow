//! Internal building blocks shared by the volatility ports.

use std::collections::VecDeque;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::ValueIndicator;
use crate::core::types::IndicatorResult;
use crate::core::validate::check_range;

/// Wilder-smoothing warm-up threshold used by the ported sources.
pub(super) const EPSILON: f64 = 1e-10;

/// Running sums over the last `len` values, or all values while fewer than `len` exist.
///
/// Non-finite values may be pushed: they take a slot but add nothing to the sums, and
/// [`Self::nan_count`] tells how many the window holds. The oldest value is subtracted
/// before the new one is added, the order the ported sources use. The sums are recomputed
/// exactly every 10,000 updates so they cannot drift.
#[derive(Debug, Clone)]
pub(super) struct WindowSums {
    buf: RingBuffer<f64>,
    sum: f64,
    sum_sq: f64,
    nans: usize,
    since_reseed: usize,
}

impl WindowSums {
    const RESEED_INTERVAL: usize = 10_000;

    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, sum_sq: 0.0, nans: 0, since_reseed: 0 }
    }

    pub(super) fn push(&mut self, x: f64) {
        if let Some(old) = self.buf.push(x) {
            if old.is_finite() {
                self.sum -= old;
                self.sum_sq -= old * old;
            } else {
                self.nans -= 1;
            }
        }
        if x.is_finite() {
            self.sum += x;
            self.sum_sq += x * x;
        } else {
            self.nans += 1;
        }
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buf.iter().filter(|v| v.is_finite()).sum();
            self.sum_sq = self.buf.iter().filter(|v| v.is_finite()).map(|v| v * v).sum();
            self.since_reseed = 0;
        }
    }

    pub(super) fn sum(&self) -> f64 {
        self.sum
    }

    /// Number of values held.
    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    pub(super) fn is_full(&self) -> bool {
        self.buf.is_full()
    }

    /// Number of non-finite values in the window.
    pub(super) fn nan_count(&self) -> usize {
        self.nans
    }

    /// Population standard deviation of the values held, as the sources compute it from the
    /// running sums (`sqrt(max(0, sum_sq / n - mean^2))`); 0 while fewer than two values
    /// are held. Only for windows without non-finite values.
    pub(super) fn pop_stdev(&self) -> f64 {
        let n = self.buf.len();
        if n > 1 {
            let count = n as f64;
            let mean = self.sum / count;
            (self.sum_sq / count - mean * mean).max(0.0).sqrt()
        } else {
            0.0
        }
    }

    pub(super) fn reset(&mut self) {
        *self = Self::new(self.buf.capacity());
    }
}

/// Running maximum or minimum over the last `window` values (a monotonic queue).
///
/// O(1) amortised per update; holds at most `window` entries.
#[derive(Debug, Clone)]
pub(super) struct MonotonicExtreme {
    window: usize,
    is_max: bool,
    queue: VecDeque<(usize, f64)>,
    index: usize,
}

impl MonotonicExtreme {
    pub(super) fn new(window: usize, is_max: bool) -> Self {
        Self { window: window.max(1), is_max, queue: VecDeque::with_capacity(window.clamp(1, 1024)), index: 0 }
    }

    /// Adds a value and returns the extreme of the window ending with it.
    pub(super) fn push(&mut self, x: f64) -> f64 {
        while let Some(&(_, back)) = self.queue.back() {
            let dominated = if self.is_max { back <= x } else { back >= x };
            if !dominated {
                break;
            }
            self.queue.pop_back();
        }
        self.queue.push_back((self.index, x));
        let start = (self.index + 1).saturating_sub(self.window);
        while let Some(&(i, _)) = self.queue.front() {
            if i >= start {
                break;
            }
            self.queue.pop_front();
        }
        self.index += 1;
        self.queue.front().map_or(x, |&(_, v)| v)
    }

    pub(super) fn reset(&mut self) {
        self.queue.clear();
        self.index = 0;
    }
}

/// Bias-corrected Wilder smoothing in the form the sources write it:
/// `raw = (raw * (len - 1) + x) / len`, starting from 0, divided by `1 - (1 - 1/len)^n`
/// while that weight is above `1e-10`.
#[derive(Debug, Clone)]
pub(super) struct WilderCompensated {
    len: f64,
    raw: f64,
    e: f64,
}

impl WilderCompensated {
    pub(super) fn new(len: usize) -> Self {
        Self { len: len as f64, raw: 0.0, e: 1.0 }
    }

    pub(super) fn update(&mut self, x: f64) -> f64 {
        self.raw = (self.raw * (self.len - 1.0) + x) / self.len;
        self.e *= 1.0 - 1.0 / self.len;
        if self.e > EPSILON { self.raw / (1.0 - self.e) } else { self.raw }
    }

    pub(super) fn reset(&mut self) {
        self.raw = 0.0;
        self.e = 1.0;
    }
}

/// Checks that `value` is finite and `>= min`.
pub(super) fn check_min(name: &'static str, value: f64, min: f64, reason: &'static str) -> IndicatorResult<()> {
    check_range(name, value, min, f64::MAX, reason)
}

/// Checks `1 <= annual_periods <= 100_000`, the range the sources accept.
pub(super) fn check_annual_periods(annual_periods: usize) -> IndicatorResult<()> {
    check_range("annual_periods", annual_periods as f64, 1.0, 100_000.0, "must be in 1..=100000")
}

/// `sqrt(annual_periods)` when annualising, else 1.
pub(super) fn annual_scale(annualize: bool, annual_periods: usize) -> f64 {
    if annualize { (annual_periods as f64).sqrt() } else { 1.0 }
}

/// Runs `step` over the inputs: `Some(row)` for a usable input (after updating), `None`
/// for a skipped one, which gives NaN in every column.
pub(super) fn collect<const K: usize>(rows: impl Iterator<Item = Option<[f64; K]>>) -> [Vec<f64>; K] {
    let mut cols: [Vec<f64>; K] = std::array::from_fn(|_| Vec::new());
    for row in rows {
        let row = row.unwrap_or([f64::NAN; K]);
        for (c, v) in cols.iter_mut().zip(row) {
            c.push(v);
        }
    }
    cols
}

/// Runs a value indicator over `data`: NaN for a non-finite input, else the value after it.
pub(super) fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter().map(|&x| if x.is_finite() { ind.update_raw(x) } else { f64::NAN }).collect()
}
