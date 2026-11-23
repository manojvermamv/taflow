//! Internal building blocks shared by the second group of statistics ports.

use crate::core::ring_buffer::RingBuffer;

/// The last `len` values in arrival order plus an ascending copy kept sorted as values
/// enter and leave (O(len) per push, no full re-sort).
#[derive(Debug, Clone)]
pub(super) struct SortedWindow {
    buf: RingBuffer<f64>,
    sorted: Vec<f64>,
}

impl SortedWindow {
    pub(super) fn new(len: usize) -> Self {
        let len = len.max(1);
        Self { buf: RingBuffer::new(len), sorted: Vec::with_capacity(len) }
    }

    /// Adds a finite value; once the window is full the oldest value leaves it.
    pub(super) fn push(&mut self, x: f64) {
        if let Some(old) = self.buf.push(x) {
            let idx = self.sorted.partition_point(|v| *v < old);
            if idx < self.sorted.len() && self.sorted[idx] == old {
                self.sorted.remove(idx);
            }
        }
        let idx = self.sorted.partition_point(|v| *v < x);
        self.sorted.insert(idx, x);
    }

    /// The values held, ascending.
    pub(super) fn sorted(&self) -> &[f64] {
        &self.sorted
    }

    pub(super) fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub(super) fn is_full(&self) -> bool {
        self.buf.is_full()
    }

    pub(super) fn clear(&mut self) {
        self.buf.clear();
        self.sorted.clear();
    }
}

/// The last `len` finite values with their running sum. The oldest value is subtracted
/// before the new one is added; the sum is recomputed exactly every 10,000 updates so it
/// cannot drift.
#[derive(Debug, Clone)]
pub(super) struct SumWindow {
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
}

impl SumWindow {
    const RESEED_INTERVAL: usize = 10_000;

    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, since_reseed: 0 }
    }

    pub(super) fn push(&mut self, x: f64) {
        if let Some(old) = self.buf.push(x) {
            self.sum -= old;
        }
        self.sum += x;
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buf.iter().sum();
            self.since_reseed = 0;
        }
    }

    pub(super) fn sum(&self) -> f64 {
        self.sum
    }

    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Value `k` steps back (0 = newest); `k` must be below [`Self::len`].
    pub(super) fn back(&self, k: usize) -> f64 {
        self.buf.get_back(k).unwrap_or(f64::NAN)
    }

    pub(super) fn clear(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

/// Value at fraction `q` (0 to 1) of an ascending, non-empty slice, interpolating
/// linearly between the two neighbouring ranks of `q * (n - 1)`.
pub(super) fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 || q == 0.0 {
        return sorted[0];
    }
    if q == 1.0 {
        return sorted[n - 1];
    }
    let rank = q * (n - 1) as f64;
    let (kf, kc) = (rank.floor(), rank.ceil());
    let (lo, hi) = (kf as usize, kc as usize);
    if lo == hi {
        return sorted[lo];
    }
    sorted[lo] + (rank - kf) * (sorted[hi] - sorted[lo])
}
