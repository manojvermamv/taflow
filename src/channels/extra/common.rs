//! Internal building blocks shared by the channel ports.

use std::f64::consts::{PI, SQRT_2};

use crate::core::ring_buffer::RingBuffer;
use crate::core::types::IndicatorResult;
use crate::core::validate::check_range;

/// Sum of the last `len` values, or of all values while fewer than `len` exist.
///
/// The oldest value is subtracted before the new one is added, the same order the ported
/// sources use. The running sum is recomputed exactly every 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub(super) struct WindowSum {
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
}

impl WindowSum {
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
            self.sum = self.buf.sum();
            self.since_reseed = 0;
        }
    }

    /// Mean of the values held (NaN when empty).
    pub(super) fn mean(&self) -> f64 {
        self.sum / self.buf.len() as f64
    }

    pub(super) fn is_full(&self) -> bool {
        self.buf.is_full()
    }

    pub(super) fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

/// Ehlers' two-pole ultrasmooth filter. The first two outputs pass the input through.
#[derive(Debug, Clone)]
pub(super) struct UltraSmooth {
    c1: f64,
    c2: f64,
    c3: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    count: usize,
}

impl UltraSmooth {
    /// `period` must be >= 1; callers validate it.
    pub(super) fn new(period: usize) -> Self {
        let arg = (SQRT_2 * PI) / period as f64;
        let exp_arg = (-arg).exp();
        let c2 = 2.0 * exp_arg * arg.cos();
        let c3 = -exp_arg * exp_arg;
        let c1 = (1.0 + c2 - c3) / 4.0;
        Self { c1, c2, c3, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0, count: 0 }
    }

    pub(super) fn update(&mut self, x: f64) -> f64 {
        let s1 = if self.count >= 1 { self.x1 } else { x };
        let s2 = if self.count >= 2 { self.x2 } else { s1 };
        let (c1, c2, c3) = (self.c1, self.c2, self.c3);
        let y = if self.count < 2 {
            x
        } else {
            (1.0 - c1) * x + (2.0 * c1 - c2) * s1 - (c1 + c3) * s2 + c2 * self.y1 + c3 * self.y2
        };
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        self.count += 1;
        y
    }

    pub(super) fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
        self.count = 0;
    }
}

/// Checks that `value` is finite and `>= min`.
pub(super) fn check_min(name: &'static str, value: f64, min: f64, reason: &'static str) -> IndicatorResult<()> {
    check_range(name, value, min, f64::MAX, reason)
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
