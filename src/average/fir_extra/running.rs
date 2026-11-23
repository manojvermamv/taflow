//! Internal running averages shared by the FIR moving averages in this module.

use crate::core::ring_buffer::RingBuffer;

/// Number of updates after which the running sums are recomputed exactly from the window.
const RECALC_EVERY: usize = 10_000;

/// Linearly weighted average (newest weight `len`, oldest weight 1) that gives a value from
/// the first update: until the window is full it weights the values seen so far 1..count and
/// divides by `count * (count + 1) / 2`. O(1) per update with running sums.
#[derive(Debug, Clone)]
pub(crate) struct RunningWma {
    period: usize,
    buf: RingBuffer<f64>,
    sum: f64,
    wsum: f64,
    since_recalc: usize,
}

impl RunningWma {
    /// `period` must be at least 1; callers validate their own parameters.
    pub(crate) fn new(period: usize) -> Self {
        Self { period, buf: RingBuffer::new(period), sum: 0.0, wsum: 0.0, since_recalc: 0 }
    }

    /// Feeds one finite value and returns the weighted average.
    pub(crate) fn update(&mut self, x: f64) -> f64 {
        if self.buf.is_full() {
            let oldest = self.buf.oldest().unwrap_or(0.0);
            let old_sum = self.sum;
            self.sum = self.sum - oldest + x;
            self.wsum = self.wsum - old_sum + self.period as f64 * x;
            self.buf.push(x);
            self.since_recalc += 1;
            if self.since_recalc >= RECALC_EVERY {
                self.since_recalc = 0;
                self.sum = self.buf.iter().sum();
                self.wsum = self.buf.iter().enumerate().map(|(k, v)| (k + 1) as f64 * v).sum();
            }
        } else {
            self.buf.push(x);
            self.sum += x;
            self.wsum += self.buf.len() as f64 * x;
        }
        let c = self.buf.len() as f64;
        self.wsum / (c * (c + 1.0) * 0.5)
    }

    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.wsum = 0.0;
        self.since_recalc = 0;
    }
}

/// Simple average over the last `period` values that divides by the number of values seen
/// so far while the window fills. O(1) per update with a running sum.
#[derive(Debug, Clone)]
pub(crate) struct ExpandingSma {
    buf: RingBuffer<f64>,
    sum: f64,
    since_recalc: usize,
}

impl ExpandingSma {
    /// `period` must be at least 1; callers validate their own parameters.
    pub(crate) fn new(period: usize) -> Self {
        Self { buf: RingBuffer::new(period), sum: 0.0, since_recalc: 0 }
    }

    /// Feeds one finite value and returns the average.
    pub(crate) fn update(&mut self, x: f64) -> f64 {
        if let Some(oldest) = self.buf.push(x) {
            self.sum -= oldest;
            self.since_recalc += 1;
        }
        self.sum += x;
        if self.since_recalc >= RECALC_EVERY {
            self.since_recalc = 0;
            self.sum = self.buf.iter().sum();
        }
        self.sum / self.buf.len() as f64
    }

    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_recalc = 0;
    }
}
