use std::fmt::Display;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Running Moving Average (RMA) / Wilder's Smoothing
///
/// Uses alpha = 1 / period. Standard moving average used in RSI, ATR, and ADX.
#[derive(Debug, Clone)]
pub struct RunningMovingAverage {
    period: usize,
    alpha: f64,
    value: f64,
    sum: f64,
    count: usize,
}

impl RunningMovingAverage {
    pub const MAX_PERIOD: usize = 100_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid RMA period")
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
        let alpha = 1.0 / period as f64;
        Ok(Self {
            period,
            alpha,
            value: 0.0,
            sum: 0.0,
            count: 0,
        })
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut rma = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            rma.update_raw(val);
            out.push(if rma.initialized() { rma.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for RunningMovingAverage {
    fn name(&self) -> &str {
        "RunningMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = 0.0;
        self.sum = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for RunningMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        if self.count <= self.period {
            self.sum += val;
            self.value = self.sum / self.count as f64;
        } else {
            self.value = self.alpha * val + (1.0 - self.alpha) * self.value;
        }

        self.value
    }
}

impl MovingAverage for RunningMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for RunningMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RMA({})", self.period)
    }
}
