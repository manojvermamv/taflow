//! Internal building blocks shared by the volume ports.

use crate::channels::extra::VwapSession;
use crate::core::ring_buffer::RingBuffer;
use crate::core::types::{IndicatorError, IndicatorResult};

/// Sum of the last `len` values, or of all values while fewer than `len` exist.
///
/// The running sum is recomputed exactly every 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub(super) struct WindowSum {
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
}

impl WindowSum {
    const RESEED_INTERVAL: usize = 10_000;

    /// `len` must be >= 1; callers validate it.
    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, since_reseed: 0 }
    }

    /// Adds `x`; the value that leaves the window is subtracted first, then `x` is added.
    pub(super) fn push(&mut self, x: f64) {
        if let Some(old) = self.buf.push(x) {
            self.sum -= old;
        }
        self.sum += x;
        self.reseed();
    }

    /// Adds `x`; `x` is added first, then the value that leaves the window is subtracted.
    pub(super) fn push_add_first(&mut self, x: f64) {
        self.sum += x;
        if let Some(old) = self.buf.push(x) {
            self.sum -= old;
        }
        self.reseed();
    }

    fn reseed(&mut self) {
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buf.sum();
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

    pub(super) fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

/// Checks a session: minute sessions must be 1..=1440 minutes.
pub(super) fn check_session(session: VwapSession) -> IndicatorResult<()> {
    match session {
        VwapSession::Minutes(m) if !(1..=1440).contains(&m) => Err(IndicatorError::InvalidParameter {
            name: "session",
            value: f64::from(m),
            reason: "minutes must be in 1..=1440",
        }),
        _ => Ok(()),
    }
}

/// Session detection is shared with the session VWAP bands (anchored minute buckets).
pub(super) use crate::channels::extra::SessionClock;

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

/// Runs a two-input update over `a` and `b`: NaN where either input is not finite, else the
/// row returned by `step`. Returns one column per output.
pub(super) fn run_pair<T, const K: usize>(
    ind: &mut T,
    a: &[f64],
    b: &[f64],
    mut step: impl FnMut(&mut T, f64, f64) -> [f64; K],
) -> IndicatorResult<[Vec<f64>; K]> {
    if a.len() != b.len() {
        return Err(IndicatorError::MismatchedLength { expected: a.len(), actual: b.len() });
    }
    Ok(columns(
        a.iter().zip(b).map(|(&x, &y)| if x.is_finite() && y.is_finite() { step(ind, x, y) } else { [f64::NAN; K] }),
    ))
}

/// Runs a single-input update over `data`: NaN where the input is not finite, else the row
/// returned by `step`. Returns one column per output.
pub(super) fn run_single<T, const K: usize>(
    ind: &mut T,
    data: &[f64],
    mut step: impl FnMut(&mut T, f64) -> [f64; K],
) -> [Vec<f64>; K] {
    columns(data.iter().map(|&x| if x.is_finite() { step(ind, x) } else { [f64::NAN; K] }))
}

/// Runs a bar update over `bars`: NaN where `usable` is false, else the row returned by
/// `step`. Returns one column per output.
pub(super) fn run_bars<T, const K: usize>(
    ind: &mut T,
    bars: &[crate::core::types::Bar],
    usable: impl Fn(&T, &crate::core::types::Bar) -> bool,
    mut step: impl FnMut(&mut T, &crate::core::types::Bar) -> [f64; K],
) -> [Vec<f64>; K] {
    columns(bars.iter().map(|b| if usable(ind, b) { step(ind, b) } else { [f64::NAN; K] }))
}
