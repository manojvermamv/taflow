use std::fmt::Display;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Exponential Moving Average (EMA)
#[derive(Debug, Clone)]
pub struct ExponentialMovingAverage {
    period: usize,
    alpha: f64,
    value: f64,
    /// Running sum of the first `period` inputs (SMA seed).
    seed_sum: f64,
    count: usize,
    initialized: bool,
}

impl ExponentialMovingAverage {
    pub const MAX_PERIOD: usize = 100_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid EMA period")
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
        let alpha = 2.0 / (period as f64 + 1.0);
        Ok(Self {
            period,
            alpha,
            value: 0.0,
            seed_sum: 0.0,
            count: 0,
            initialized: false,
        })
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ema = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            ema.update_raw(val);
            out.push(if ema.initialized() { ema.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for ExponentialMovingAverage {
    fn name(&self) -> &str {
        "ExponentialMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = 0.0;
        self.seed_sum = 0.0;
        self.count = 0;
        self.initialized = false;
    }
}

impl ValueIndicator for ExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        if self.count <= self.period {
            // Standard SMA seed: until `period` inputs, the value is their mean.
            self.seed_sum += val;
            self.value = self.seed_sum / self.count as f64;
            if self.count == self.period {
                self.initialized = true;
            }
        } else {
            self.value += self.alpha * (val - self.value);
        }

        self.value
    }
}

impl MovingAverage for ExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for ExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EMA({})", self.period)
    }
}
