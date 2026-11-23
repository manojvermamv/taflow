use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Simple Moving Average (SMA)
///
/// Follows O(1) incremental update logic with numerical re-seeding to prevent drift.
#[derive(Debug, Clone)]
pub struct SimpleMovingAverage {
    period: usize,
    buffer: RingBuffer<f64>,
    sum: f64,
    value: f64,
    count: usize,
    reseed_interval: usize,
    updates_since_reseed: usize,
}

impl SimpleMovingAverage {
    pub const MAX_PERIOD: usize = 100_000;
    pub const DEFAULT_RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid SMA period")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        Ok(Self {
            period,
            buffer: RingBuffer::new(period),
            sum: 0.0,
            value: 0.0,
            count: 0,
            reseed_interval: Self::DEFAULT_RESEED_INTERVAL,
            updates_since_reseed: 0,
        })
    }

    /// Vectorized computation on a slice of values
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut sma = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            sma.update_raw(val);
            out.push(if sma.initialized() { sma.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for SimpleMovingAverage {
    fn name(&self) -> &str {
        "SimpleMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.sum = 0.0;
        self.value = 0.0;
        self.count = 0;
        self.updates_since_reseed = 0;
    }
}

impl ValueIndicator for SimpleMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        self.updates_since_reseed += 1;

        if let Some(oldest) = self.buffer.push(val) {
            self.sum -= oldest;
        }
        self.sum += val;

        if self.updates_since_reseed >= self.reseed_interval {
            self.sum = self.buffer.sum();
            self.updates_since_reseed = 0;
        }

        self.value = self.sum / self.buffer.len() as f64;
        self.value
    }
}

impl MovingAverage for SimpleMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for SimpleMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SMA({})", self.period)
    }
}
