use std::fmt::Display;

use super::shared1::{check_period_max, run_pair};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::Indicator;
use crate::core::types::IndicatorResult;

/// Kendall rank correlation (tau-a) of two series over the last `period` pairs.
///
/// Every pair of bars in the window is compared: concordant when both series move the same
/// way between them, discordant when they move opposite ways (a tie in either series counts
/// as neither). The output is `(concordant - discordant) / (period * (period - 1) / 2)`,
/// from -1 to 1.
///
/// Warm-up: NaN until the window is full (`period` pairs).
///
/// Ported from mihakralj/pinescript (MIT), indicator `kendall`.
///
/// Streaming: O(period^2) per update (every pair is compared); memory O(period).
#[derive(Debug, Clone)]
pub struct KendallTau {
    period: usize,
    a: RingBuffer<f64>,
    b: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`KendallTau`].
pub type KENDALL = KendallTau;

impl KendallTau {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Largest window length accepted.
    pub const MAX_PERIOD: usize = 60;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it
    /// is 1 or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period_max("period", period, 2, Self::MAX_PERIOD, "must be in 2..=60")?;
        Ok(Self { period, a: RingBuffer::new(period), b: RingBuffer::new(period), value: f64::NAN })
    }

    /// Current tau (NaN before the window is full).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one value of each series; returns tau. A pair with a non-finite value is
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
        let (mut conc, mut disc) = (0i64, 0i64);
        for i in 0..self.period - 1 {
            let (ai, bi) = (self.a.get_back(i).unwrap_or(f64::NAN), self.b.get_back(i).unwrap_or(f64::NAN));
            for j in i + 1..self.period {
                let p = (ai - self.a.get_back(j).unwrap_or(f64::NAN)) * (bi - self.b.get_back(j).unwrap_or(f64::NAN));
                if p > 0.0 {
                    conc += 1;
                } else if p < 0.0 {
                    disc += 1;
                }
            }
        }
        let pairs = (self.period * (self.period - 1)) as f64 / 2.0;
        self.value = (conc - disc) as f64 / pairs;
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
    pub fn compute_pair(a: &[f64], b: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        run_pair(&mut ind, a, b, |x, p, q| x.update(p, q))
    }
}

impl Default for KendallTau {
    /// Settings: period 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for KendallTau {
    fn name(&self) -> &str {
        "KENDALL"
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

impl Display for KendallTau {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KENDALL({})", self.period)
    }
}
