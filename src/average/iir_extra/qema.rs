use std::fmt::Display;

use super::run_slice;
use crate::core::compensated::WARMUP_EPSILON;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Bias correction `1 / (1 - e)`, or 1 when `1 - e` is not positive.
fn comp(e: f64) -> f64 {
    if 1.0 - e > 0.0 { 1.0 / (1.0 - e) } else { 1.0 }
}

/// Quadruple Exponential Moving Average (QEMA).
///
/// Four cascaded EMA stages whose smoothing factors rise geometrically:
/// `a1 = 2 / (period + 1)`, `r = (1 / a1)^(1/3)`, `a2 = a1 r`, `a3 = a2 r`, `a4 = a3 r`
/// (so `a4` is about 1). Output: `4 e1 - 6 e2 + 4 e3 - e4`.
///
/// Each stage starts from 0 and, during warm-up, is multiplied by its own correction
/// `1 / (1 - prod(1 - a_k))`, so the first output equals the first price. The corrections
/// stop together once `(1 - a1)^n` falls to `1e-10` or below. There is a value from the
/// first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `qema`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct QuadrupleExponentialMovingAverage {
    period: usize,
    a: [f64; 4],
    e: [f64; 4],
    raw: [f64; 4],
    warmup: bool,
    value: f64,
    count: usize,
}

/// Short name for [`QuadrupleExponentialMovingAverage`].
pub type QEMA = QuadrupleExponentialMovingAverage;

impl QuadrupleExponentialMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let a1 = 2.0 / (period as f64 + 1.0);
        let r = (1.0 / a1).powf(1.0 / 3.0);
        let a2 = a1 * r;
        let a3 = a2 * r;
        let a4 = a3 * r;
        Ok(Self { period, a: [a1, a2, a3, a4], e: [1.0; 4], raw: [0.0; 4], warmup: true, value: f64::NAN, count: 0 })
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

impl Indicator for QuadrupleExponentialMovingAverage {
    fn name(&self) -> &str {
        "QEMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.e = [1.0; 4];
        self.raw = [0.0; 4];
        self.warmup = true;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for QuadrupleExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let a = self.a;
        let raw = &mut self.raw;
        let mut ema = [0.0; 4];
        raw[0] += a[0] * (x - raw[0]);
        if self.warmup {
            for k in 0..4 {
                self.e[k] *= 1.0 - a[k];
            }
            let c = self.e.map(comp);
            ema[0] = raw[0] * c[0];
            for k in 1..4 {
                raw[k] += a[k] * (ema[k - 1] - raw[k]);
                ema[k] = raw[k] * c[k];
            }
            self.warmup = self.e[0] > WARMUP_EPSILON;
        } else {
            for k in 1..4 {
                raw[k] += a[k] * (raw[k - 1] - raw[k]);
            }
            ema = *raw;
        }
        self.count += 1;
        self.value = 4.0 * ema[0] - 6.0 * ema[1] + 4.0 * ema[2] - ema[3];
        self.value
    }
}

impl MovingAverage for QuadrupleExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for QuadrupleExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QEMA({})", self.period)
    }
}
