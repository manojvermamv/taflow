//! Small internal building blocks for streaming windows.

use crate::core::ring_buffer::RingBuffer;

/// Sum of the last `len` values with O(1) updates. The running sum is recomputed
/// exactly from the window every [`RollingSum::RESEED_INTERVAL`] updates so it cannot drift.
#[derive(Debug, Clone)]
pub(crate) struct RollingSum {
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
}

impl RollingSum {
    pub(crate) const RESEED_INTERVAL: usize = 10_000;

    pub(crate) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, since_reseed: 0 }
    }

    /// Adds `x`; returns the window sum once the window is full, else `None`.
    pub(crate) fn push(&mut self, x: f64) -> Option<f64> {
        if let Some(old) = self.buf.push(x) {
            self.sum -= old;
        }
        self.sum += x;
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buf.sum();
            self.since_reseed = 0;
        }
        (self.buf.len() == self.buf.capacity()).then_some(self.sum)
    }

    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

/// Smallest and largest value in a full window (NaN-free input assumed).
pub(crate) fn min_max(buf: &RingBuffer<f64>) -> (f64, f64) {
    (buf.min(), buf.max())
}

/// Median of the values in `buf` (sorts a copy: O(n log n)).
pub(crate) fn median(buf: &RingBuffer<f64>) -> f64 {
    let mut w: Vec<f64> = buf.iter().collect();
    w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = w.len();
    if !n.is_multiple_of(2) {
        w[n / 2]
    } else {
        (w[n / 2 - 1] + w[n / 2]) * 0.5
    }
}
