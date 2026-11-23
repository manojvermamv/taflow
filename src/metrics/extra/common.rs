//! Internal building blocks shared by the error-metric ports.

use crate::core::ring_buffer::RingBuffer;
use crate::core::types::{IndicatorError, IndicatorResult};

/// Division guard used by the ported sources.
pub(super) const EPSILON: f64 = 1e-10;

/// The sources keep at most this many errors in their averaging window.
pub(super) const MAX_WINDOW: usize = 4000;

/// How often the running sums are recomputed exactly, so they cannot drift.
const RESEED_INTERVAL: usize = 10_000;

/// Checks `1 <= period <= max`.
pub(super) fn check_period_max(period: usize, max: usize) -> IndicatorResult<()> {
    if period == 0 || period > max {
        return Err(IndicatorError::InvalidPeriod { period, max });
    }
    Ok(())
}

/// EMA seeded with the SMA of the first `period` values: NaN before that, then
/// `alpha * x + (1 - alpha) * prev` with `alpha = 2 / (period + 1)`.
#[derive(Debug, Clone)]
pub(super) struct SeededEma {
    period: usize,
    alpha: f64,
    seed_sum: f64,
    seen: usize,
    pub(super) value: f64,
}

impl SeededEma {
    pub(super) fn new(period: usize) -> Self {
        Self { period, alpha: 2.0 / (period as f64 + 1.0), seed_sum: 0.0, seen: 0, value: f64::NAN }
    }

    pub(super) fn update(&mut self, x: f64) -> f64 {
        if self.value.is_nan() {
            self.seed_sum += x;
            self.seen += 1;
            if self.seen == self.period {
                self.value = self.seed_sum / self.period as f64;
            }
        } else {
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value;
        }
        self.value
    }

    pub(super) fn reset(&mut self) {
        *self = Self::new(self.period);
    }
}

/// The last `len` values, some of which may be NaN: a running sum and count of the finite
/// ones. The oldest value is removed before the new one is added, as the sources do.
#[derive(Debug, Clone)]
pub(super) struct FiniteWindow {
    buf: RingBuffer<f64>,
    sum: f64,
    count: usize,
    since_reseed: usize,
}

impl FiniteWindow {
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
        if self.since_reseed >= RESEED_INTERVAL {
            self.sum = self.buf.iter().filter(|v| v.is_finite()).sum();
            self.since_reseed = 0;
        }
    }

    /// Sum of the finite values, or NaN when there are none.
    pub(super) fn total(&self) -> f64 {
        if self.count > 0 { self.sum } else { f64::NAN }
    }

    /// Mean of the finite values, or NaN when there are none.
    pub(super) fn mean(&self) -> f64 {
        if self.count > 0 { self.sum / self.count as f64 } else { f64::NAN }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new(self.buf.capacity());
    }
}

/// Running sums of `K` finite series over the last `len` values.
#[derive(Debug, Clone)]
pub(super) struct WindowSums<const K: usize> {
    rows: Vec<[f64; K]>,
    len: usize,
    head: usize,
    sums: [f64; K],
    since_reseed: usize,
}

impl<const K: usize> WindowSums<K> {
    pub(super) fn new(len: usize) -> Self {
        let len = len.max(1);
        Self { rows: Vec::with_capacity(len.min(1024)), len, head: 0, sums: [0.0; K], since_reseed: 0 }
    }

    /// Adds a row; returns the sums once the window is full, else `None`.
    pub(super) fn push(&mut self, row: [f64; K]) -> Option<[f64; K]> {
        if self.rows.len() < self.len {
            self.rows.push(row);
        } else {
            let old = std::mem::replace(&mut self.rows[self.head], row);
            self.head = (self.head + 1) % self.len;
            for (s, o) in self.sums.iter_mut().zip(old) {
                *s -= o;
            }
        }
        for (s, v) in self.sums.iter_mut().zip(row) {
            *s += v;
        }
        self.since_reseed += 1;
        if self.since_reseed >= RESEED_INTERVAL {
            self.sums = [0.0; K];
            for r in &self.rows {
                for (s, v) in self.sums.iter_mut().zip(r) {
                    *s += v;
                }
            }
            self.since_reseed = 0;
        }
        if self.rows.len() == self.len { Some(self.sums) } else { None }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn clear(&mut self) {
        self.rows.clear();
        self.head = 0;
        self.sums = [0.0; K];
        self.since_reseed = 0;
    }
}

/// The last `len` values and their median by nearest rank (on an even count, the lower of
/// the two middle values). O(len log len) per call.
#[derive(Debug, Clone)]
pub(super) struct MedianWindow {
    buf: RingBuffer<f64>,
    scratch: Vec<f64>,
}

impl MedianWindow {
    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), scratch: Vec::new() }
    }

    /// Adds a value; returns the median once the window is full, else NaN.
    pub(super) fn push(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        if !self.buf.is_full() {
            return f64::NAN;
        }
        self.scratch.clear();
        self.scratch.extend(self.buf.iter());
        self.scratch.sort_by(f64::total_cmp);
        let n = self.scratch.len();
        let rank = n.div_ceil(2).clamp(1, n);
        self.scratch[rank - 1]
    }

    pub(super) fn clear(&mut self) {
        self.buf.clear();
        self.scratch.clear();
    }
}

/// Implements the shared parts of an indicator that compares a single source with its own
/// SMA-seeded EMA. The type needs the fields `period`, `count`, `value`, `ema: SeededEma`,
/// `errs` (with a `clear` method), `DEFAULT_PERIOD`, `new_checked(period, extras..)` and
/// `fn step(&mut self, x: f64, ema: f64) -> f64`.
macro_rules! ema_metric {
    ($ty:ident, $name:literal $(, $p:ident: $t:ty = $d:ident)*) => {
        impl $ty {
            /// The SMA-seeded EMA of the source that serves as the prediction (NaN for the
            /// first `period - 1` values).
            pub fn ema(&self) -> f64 {
                self.ema.value
            }

            /// Batch version: runs the streaming indicator over `data`.
            ///
            /// Returns `(metric, ema)`, one value each per input. A non-finite input gives
            /// NaN at that position and does not change the state.
            ///
            /// # Errors
            /// The same as [`Self::new_checked`].
            pub fn compute_slice(data: &[f64], period: usize $(, $p: $t)*) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
                let mut ind = Self::new_checked(period $(, $p)*)?;
                let mut metric = Vec::with_capacity(data.len());
                let mut ema = Vec::with_capacity(data.len());
                for &x in data {
                    if x.is_finite() {
                        metric.push(ind.update_raw(x));
                        ema.push(ind.ema.value);
                    } else {
                        metric.push(f64::NAN);
                        ema.push(f64::NAN);
                    }
                }
                Ok((metric, ema))
            }
        }

        impl Default for $ty {
            fn default() -> Self {
                Self::new_checked(Self::DEFAULT_PERIOD $(, Self::$d)*).expect("default parameters are valid")
            }
        }

        impl Indicator for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn initialized(&self) -> bool {
                !self.value.is_nan()
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.ema.reset();
                self.errs.clear();
                self.count = 0;
                self.value = f64::NAN;
            }
        }

        impl ValueIndicator for $ty {
            fn value(&self) -> f64 {
                self.value
            }

            fn update_raw(&mut self, x: f64) -> f64 {
                if !x.is_finite() {
                    return self.value;
                }
                self.count += 1;
                let e = self.ema.update(x);
                self.value = self.step(x, e);
                self.value
            }
        }

        impl Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({}", $name, self.period)?;
                $(write!(f, ", {}", self.$p)?;)*
                write!(f, ")")
            }
        }
    };
}

/// Implements the shared parts of an indicator that compares an actual series with a
/// predicted one. The type needs the fields `length`, `count`, `value`, `win` (with a
/// `clear` method), `DEFAULT_LENGTH`, `new_checked(length, extras..)` and
/// `fn step(&mut self, actual: f64, predicted: f64) -> f64`.
macro_rules! pair_metric {
    ($ty:ident, $name:literal $(, $p:ident: $t:ty = $d:ident)*) => {
        impl $ty {
            /// The current value (NaN during warm-up).
            pub fn value(&self) -> f64 {
                self.value
            }

            /// Adds one pair of values and returns the current value.
            ///
            /// If either value is not finite, the pair is skipped: the state does not change
            /// and the current value is returned.
            pub fn update(&mut self, actual: f64, predicted: f64) -> f64 {
                if !actual.is_finite() || !predicted.is_finite() {
                    return self.value;
                }
                self.count += 1;
                self.value = self.step(actual, predicted);
                self.value
            }

            /// Batch version over two series: runs the streaming indicator over `actual`
            /// and `predicted`.
            ///
            /// A pair with a non-finite value gives NaN at that position and does not change
            /// the state.
            ///
            /// # Errors
            /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
            /// series differ in length, else the same as [`Self::new_checked`].
            pub fn compute_pair(actual: &[f64], predicted: &[f64], length: usize $(, $p: $t)*) -> IndicatorResult<Vec<f64>> {
                if actual.len() != predicted.len() {
                    return Err(crate::core::types::IndicatorError::MismatchedLength {
                        expected: actual.len(),
                        actual: predicted.len(),
                    });
                }
                let mut ind = Self::new_checked(length $(, $p)*)?;
                Ok(actual
                    .iter()
                    .zip(predicted)
                    .map(|(&a, &p)| if a.is_finite() && p.is_finite() { ind.update(a, p) } else { f64::NAN })
                    .collect())
            }
        }

        impl Default for $ty {
            fn default() -> Self {
                Self::new_checked(Self::DEFAULT_LENGTH $(, Self::$d)*).expect("default parameters are valid")
            }
        }

        impl Indicator for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn initialized(&self) -> bool {
                !self.value.is_nan()
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.win.clear();
                self.count = 0;
                self.value = f64::NAN;
            }
        }

        impl Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({}", $name, self.length)?;
                $(write!(f, ", {}", self.$p)?;)*
                write!(f, ")")
            }
        }
    };
}
