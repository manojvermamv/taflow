use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Rate of Change (ROC) and Momentum (MOM)
#[derive(Debug, Clone)]
pub struct RateOfChange {
    period: usize,
    buffer: RingBuffer<f64>,
    roc_value: f64,
    mom_value: f64,
    count: usize,
}

impl RateOfChange {
    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid ROC period")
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
            buffer: RingBuffer::new(period + 1),
            roc_value: 0.0,
            mom_value: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn roc(&self) -> f64 {
        self.roc_value
    }

    #[inline]
    pub fn momentum(&self) -> f64 {
        self.mom_value
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut roc = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            roc.update_raw(val);
            out.push(if roc.initialized() { roc.roc() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for RateOfChange {
    fn name(&self) -> &str {
        "RateOfChange"
    }

    fn initialized(&self) -> bool {
        self.count > self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.roc_value = 0.0;
        self.mom_value = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for RateOfChange {
    fn value(&self) -> f64 {
        self.roc_value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.roc_value;
        }

        self.count += 1;
        self.buffer.push(val);

        if self.count > self.period {
            if let Some(oldest) = self.buffer.oldest() {
                self.mom_value = val - oldest;
                self.roc_value = if oldest.abs() > 1e-12 {
                    (self.mom_value / oldest) * 100.0
                } else {
                    0.0
                };
            }
        }

        self.roc_value
    }
}

impl Display for RateOfChange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ROC({})", self.period)
    }
}
