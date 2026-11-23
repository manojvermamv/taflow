use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Weighted Moving Average (WMA)
#[derive(Debug, Clone)]
pub struct WeightedMovingAverage {
    period: usize,
    buffer: RingBuffer<f64>,
    weights_sum: f64,
    /// Running plain sum and linearly weighted sum of the window (O(1) updates).
    sum: f64,
    wsum: f64,
    value: f64,
    count: usize,
    updates_since_reseed: usize,
}

impl WeightedMovingAverage {
    pub const MAX_PERIOD: usize = 10_000;
    /// Recompute the running sums exactly from the window every this many updates.
    pub const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid WMA period")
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
        let weights_sum = (period * (period + 1)) as f64 * 0.5;
        Ok(Self {
            period,
            buffer: RingBuffer::new(period),
            weights_sum,
            sum: 0.0,
            wsum: 0.0,
            value: 0.0,
            count: 0,
            updates_since_reseed: 0,
        })
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut wma = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            wma.update_raw(val);
            out.push(if wma.initialized() { wma.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for WeightedMovingAverage {
    fn name(&self) -> &str {
        "WeightedMovingAverage"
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
        self.wsum = 0.0;
        self.value = 0.0;
        self.count = 0;
        self.updates_since_reseed = 0;
    }
}

impl ValueIndicator for WeightedMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        // Oldest item has weight 1, newest has weight len.
        if let Some(old) = self.buffer.push(val) {
            // Every remaining weight drops by 1 (the evicted item drops to 0).
            self.wsum += self.period as f64 * val - self.sum;
            self.sum += val - old;
        } else {
            self.wsum += self.buffer.len() as f64 * val;
            self.sum += val;
        }
        self.updates_since_reseed += 1;
        if self.updates_since_reseed >= Self::RESEED_INTERVAL {
            self.sum = self.buffer.sum();
            self.wsum = self
                .buffer
                .iter()
                .enumerate()
                .map(|(i, x)| (i + 1) as f64 * x)
                .sum();
            self.updates_since_reseed = 0;
        }

        if self.count >= self.period {
            self.value = self.wsum / self.weights_sum;
        } else {
            self.value = val;
        }

        self.value
    }
}

impl MovingAverage for WeightedMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for WeightedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WMA({})", self.period)
    }
}
