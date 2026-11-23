use std::fmt::Display;

use super::shared1::{check_period_max, run_pair};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::Indicator;
use crate::core::types::IndicatorResult;

/// Spearman rank correlation of two series over the last `length` pairs.
///
/// Each window is replaced by its one-based ranks (tied values share the mean of their
/// ranks) and the Pearson correlation of the two rank series is taken, from -1 to 1. It is
/// unmoved by outliers and by any monotonic rescaling of either series. 0 when either
/// window is flat.
///
/// Warm-up: NaN until the window is full (`length` pairs).
///
/// Ported from mihakralj/pinescript (MIT), indicator `spearman`.
///
/// Streaming: O(length log length) per update (both windows are ranked); memory O(length).
#[derive(Debug, Clone)]
pub struct SpearmanRankCorrelation {
    length: usize,
    a: RingBuffer<f64>,
    b: RingBuffer<f64>,
    scratch: Vec<f64>,
    ra: Vec<f64>,
    rb: Vec<f64>,
    order: Vec<usize>,
    value: f64,
}

/// Short name for [`SpearmanRankCorrelation`].
pub type SPEARMAN = SpearmanRankCorrelation;

/// One-based ranks of `w` into `ranks`, ties averaged.
fn ranks_of(w: &[f64], ranks: &mut [f64], order: &mut Vec<usize>) {
    let n = w.len();
    order.clear();
    order.extend(0..n);
    order.sort_by(|&i, &j| w[i].total_cmp(&w[j]));
    let mut k = 0;
    while k < n {
        let mut j = k;
        while j + 1 < n && w[order[j + 1]] == w[order[k]] {
            j += 1;
        }
        let avg = (k + j) as f64 / 2.0 + 1.0;
        for &idx in &order[k..=j] {
            ranks[idx] = avg;
        }
        k = j + 1;
    }
}

/// Pearson correlation of two equal-length slices (n >= 2); 0 when either is flat.
fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mut sx, mut sy) = (0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sx += a;
        sy += b;
    }
    let (mx, my) = (sx / n, sy / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        let (dx, dy) = (a - mx, b - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx == 0.0 || syy == 0.0 {
        return 0.0;
    }
    let denom = (sxx * syy).sqrt();
    if denom > 0.0 { sxy / denom } else { 0.0 }
}

impl SpearmanRankCorrelation {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Largest window length accepted.
    pub const MAX_LENGTH: usize = 60;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it
    /// is 1 or above [`Self::MAX_LENGTH`].
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period_max("length", length, 2, Self::MAX_LENGTH, "must be in 2..=60")?;
        Ok(Self {
            length,
            a: RingBuffer::new(length),
            b: RingBuffer::new(length),
            scratch: Vec::with_capacity(length),
            ra: vec![0.0; length],
            rb: vec![0.0; length],
            order: Vec::with_capacity(length),
            value: f64::NAN,
        })
    }

    /// Current rho (NaN before the window is full).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one value of each series; returns rho. A pair with a non-finite value is
    /// skipped (the state is unchanged and the current value is returned).
    pub fn update(&mut self, a: f64, b: f64) -> f64 {
        if !a.is_finite() || !b.is_finite() {
            return self.value;
        }
        self.a.push(a);
        self.b.push(b);
        if !self.a.is_full() {
            return self.value;
        }
        self.scratch.clear();
        self.scratch.extend(self.a.iter());
        ranks_of(&self.scratch, &mut self.ra, &mut self.order);
        self.scratch.clear();
        self.scratch.extend(self.b.iter());
        ranks_of(&self.scratch, &mut self.rb, &mut self.order);
        let rho = pearson(&self.ra, &self.rb);
        self.value = if rho.is_finite() { rho } else { f64::NAN };
        self.value
    }

    /// Batch version: runs the streaming indicator over the two series.
    ///
    /// One value per pair. A pair with a non-finite value gives NaN and does not change the
    /// state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], or
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(a: &[f64], b: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(length)?;
        run_pair(&mut ind, a, b, |x, p, q| x.update(p, q))
    }
}

impl Default for SpearmanRankCorrelation {
    /// Settings: length 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for SpearmanRankCorrelation {
    fn name(&self) -> &str {
        "SPEARMAN"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.a.is_empty()
    }

    fn reset(&mut self) {
        self.a.clear();
        self.b.clear();
        self.value = f64::NAN;
    }
}

impl Display for SpearmanRankCorrelation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SPEARMAN({})", self.length)
    }
}
