use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Natural Moving Average (NMA).
///
/// Jim Sloman's adaptive average. With `ln_k = 1000 * ln(price_k)` (0 for a price of 0 or
/// below) and `o_i = |ln_i - ln_(i+1)|` for `i = 0` (newest) to `n - 1`, the smoothing ratio
/// is `sum(o_i * (sqrt(i + 1) - sqrt(i))) / sum(o_i)` (0 when the sum is 0), and
/// `nma += ratio * (price - nma)`. The first bar sets the average to the price, so there is
/// a value from the first bar on.
///
/// Warm-up as in the source: `n = min(bars so far, period)`, and the log buffer
/// (`period + 1` slots) starts filled with 0, so on the first bars the oldest difference is
/// taken against 0 and is large.
///
/// Ported from mihakralj/pinescript (MIT), indicator `nma`.
///
/// Streaming: O(period) per update (a scan of the window); memory O(period).
#[derive(Debug, Clone)]
pub struct NaturalMovingAverage {
    period: usize,
    ln_buf: Vec<f64>,
    weights: Vec<f64>,
    head: usize,
    value: f64,
    count: usize,
}

/// Short name for [`NaturalMovingAverage`].
pub type NMA = NaturalMovingAverage;

impl NaturalMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let weights = (0..period).map(|i| ((i + 1) as f64).sqrt() - (i as f64).sqrt()).collect();
        Ok(Self { period, ln_buf: vec![0.0; period + 1], weights, head: 0, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for NaturalMovingAverage {
    fn name(&self) -> &str {
        "NMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ln_buf.fill(0.0);
        self.head = 0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for NaturalMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let size = self.period + 1;
        self.ln_buf[self.head] = if x > 0.0 { x.ln() * 1000.0 } else { 0.0 };
        let mut num = 0.0;
        let mut denom = 0.0;
        let n = (self.count + 1).min(self.period);
        for i in 0..n {
            let idx0 = (self.head + size - i) % size;
            let idx1 = (self.head + size - i - 1) % size;
            let oi = (self.ln_buf[idx0] - self.ln_buf[idx1]).abs();
            num += oi * self.weights[i];
            denom += oi;
        }
        self.head = (self.head + 1) % size;
        let ratio = if denom != 0.0 { num / denom } else { 0.0 };
        self.value = if self.count == 0 { x } else { self.value + ratio * (x - self.value) };
        self.count += 1;
        self.value
    }
}

impl MovingAverage for NaturalMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for NaturalMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NMA({})", self.period)
    }
}
