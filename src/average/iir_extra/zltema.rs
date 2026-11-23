use std::fmt::Display;

use super::run_slice;
use crate::core::compensated::WARMUP_EPSILON;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Zero-Lag Triple Exponential Moving Average (ZLTEMA).
///
/// A triple EMA of the lag-corrected price `2 * price - price[lag]`, where
/// `lag = max(1, (period - 1) / 2)` (integer division). Until `lag` earlier prices exist,
/// the first price stands in for the lagged one. The three stages use rising smoothing
/// factors: `a1 = 2 / (period + 1)`, `r = (1 / a1)^(1/3)`, `a2 = a1 r`, `a3 = a2 r`.
/// Output: `3 e1 - 3 e2 + e3`.
///
/// Each stage starts from 0 and, during warm-up, is multiplied by the same correction
/// `1 / (1 - (1 - a1)^n)` (taken from the first stage), until `(1 - a1)^n` falls to `1e-10`
/// or below. There is a value from the first bar on. Because the second and third stages use
/// the first stage's correction rather than their own, the first outputs overshoot, as in the
/// source (with period 10 the first value is about 3.2 times the first price).
///
/// Ported from mihakralj/pinescript (MIT), indicator `zltema`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct ZeroLagTripleExponentialMovingAverage {
    period: usize,
    a: [f64; 3],
    lagged: RingBuffer<f64>,
    first: f64,
    decay: f64,
    warmup: bool,
    raw: [f64; 3],
    value: f64,
    count: usize,
}

/// Short name for [`ZeroLagTripleExponentialMovingAverage`].
pub type ZLTEMA = ZeroLagTripleExponentialMovingAverage;

impl ZeroLagTripleExponentialMovingAverage {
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
        let lag = ((period - 1) / 2).max(1);
        Ok(Self {
            period,
            a: [a1, a2, a3],
            lagged: RingBuffer::new(lag + 1),
            first: f64::NAN,
            decay: 1.0,
            warmup: true,
            raw: [0.0; 3],
            value: f64::NAN,
            count: 0,
        })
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

impl Indicator for ZeroLagTripleExponentialMovingAverage {
    fn name(&self) -> &str {
        "ZLTEMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.lagged.clear();
        self.first = f64::NAN;
        self.decay = 1.0;
        self.warmup = true;
        self.raw = [0.0; 3];
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for ZeroLagTripleExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        if self.count == 0 {
            self.first = x;
        }
        self.lagged.push(x);
        let lagged = if self.lagged.is_full() { self.lagged.oldest().unwrap_or(x) } else { self.first };
        let signal = 2.0 * x - lagged;
        let [a1, a2, a3] = self.a;
        let raw = &mut self.raw;
        raw[0] += a1 * (signal - raw[0]);
        let (e1, e2, e3);
        if self.warmup {
            self.decay *= 1.0 - a1;
            let denom = 1.0 - self.decay;
            let c = if denom != 0.0 { 1.0 / denom } else { 1.0 };
            e1 = c * raw[0];
            raw[1] += a2 * (e1 - raw[1]);
            e2 = c * raw[1];
            raw[2] += a3 * (e2 - raw[2]);
            e3 = c * raw[2];
            self.warmup = self.decay > WARMUP_EPSILON;
        } else {
            e1 = raw[0];
            raw[1] += a2 * (e1 - raw[1]);
            e2 = raw[1];
            raw[2] += a3 * (e2 - raw[2]);
            e3 = raw[2];
        }
        self.count += 1;
        self.value = 3.0 * e1 - 3.0 * e2 + e3;
        self.value
    }
}

impl MovingAverage for ZeroLagTripleExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for ZeroLagTripleExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZLTEMA({})", self.period)
    }
}
