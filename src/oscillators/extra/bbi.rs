use std::fmt::Display;

use super::shared1::{check_max, run_values, RunSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Bulls Bears Index (BBI).
///
/// The plain average of four simple moving averages of the price, with lengths `p1`..`p4`
/// (by default 3, 6, 12 and 24 bars), so one line carries the ultra-short, short, medium and
/// long trend at once.
///
/// No warm-up: while fewer than `p` prices exist, each average covers the prices so far, so
/// there is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bbi`.
///
/// Streaming: O(1) per update; memory O(p1 + p2 + p3 + p4).
#[derive(Debug, Clone)]
pub struct BullsBearsIndex {
    periods: [usize; 4],
    means: [RunSum; 4],
    value: f64,
}

/// Short name for [`BullsBearsIndex`].
pub type BBI = BullsBearsIndex;

impl BullsBearsIndex {
    /// Default ultra-short length.
    pub const DEFAULT_P1: usize = 3;
    /// Default short length.
    pub const DEFAULT_P2: usize = 6;
    /// Default medium length.
    pub const DEFAULT_P3: usize = 12;
    /// Default long length.
    pub const DEFAULT_P4: usize = 24;
    /// Largest accepted length.
    pub const MAX_LENGTH: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is 0
    /// or above [`Self::MAX_LENGTH`].
    pub fn new_checked(p1: usize, p2: usize, p3: usize, p4: usize) -> IndicatorResult<Self> {
        for (name, p) in [("p1", p1), ("p2", p2), ("p3", p3), ("p4", p4)] {
            check_period(name, p, 1)?;
            check_max(p, Self::MAX_LENGTH)?;
        }
        Ok(Self {
            periods: [p1, p2, p3, p4],
            means: [p1, p2, p3, p4].map(|p| RunSum::new(p, false)),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], p1: usize, p2: usize, p3: usize, p4: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(p1, p2, p3, p4)?, data))
    }
}

impl Default for BullsBearsIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_P1, Self::DEFAULT_P2, Self::DEFAULT_P3, Self::DEFAULT_P4)
            .expect("default parameters are valid")
    }
}

impl Indicator for BullsBearsIndex {
    fn name(&self) -> &str {
        "BBI"
    }

    fn initialized(&self) -> bool {
        self.means[0].len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.means[0].len() > 0
    }

    fn reset(&mut self) {
        self.means.iter_mut().for_each(RunSum::reset);
        self.value = f64::NAN;
    }
}

impl ValueIndicator for BullsBearsIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.means.iter_mut().for_each(|m| m.push(x));
        let [a, b, c, d] = &self.means;
        self.value = (a.mean() + b.mean() + c.mean() + d.mean()) / 4.0;
        self.value
    }
}

impl Display for BullsBearsIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [a, b, c, d] = self.periods;
        write!(f, "BBI({a}, {b}, {c}, {d})")
    }
}
