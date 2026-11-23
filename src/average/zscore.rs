use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Rolling Z-Score
#[derive(Debug, Clone)]
pub struct ZScore {
    period: usize,
    buffer: RingBuffer<f64>,
    /// Window mean and sum of squared deviations (sliding Welford).
    mean: f64,
    m2: f64,
    value: f64,
    count: usize,
    updates_since_reseed: usize,
}

impl ZScore {
    pub const MAX_PERIOD: usize = 50_000;
    /// Recompute mean/m2 exactly from the window every this many updates.
    pub const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid ZScore period")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if !(2..=Self::MAX_PERIOD).contains(&period) {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        Ok(Self {
            period,
            buffer: RingBuffer::new(period),
            mean: 0.0,
            m2: 0.0,
            value: 0.0,
            count: 0,
            updates_since_reseed: 0,
        })
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut z = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            z.update_raw(val);
            out.push(if z.initialized() { z.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for ZScore {
    fn name(&self) -> &str {
        "ZScore"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.mean = 0.0;
        self.m2 = 0.0;
        self.value = 0.0;
        self.count = 0;
        self.updates_since_reseed = 0;
    }
}

impl ValueIndicator for ZScore {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        if let Some(old) = self.buffer.push(val) {
            let n = self.buffer.len() as f64;
            let old_mean = self.mean;
            self.mean += (val - old) / n;
            self.m2 += (val - old) * (val - self.mean + old - old_mean);
        } else {
            let k = self.buffer.len() as f64;
            let delta = val - self.mean;
            self.mean += delta / k;
            self.m2 += delta * (val - self.mean);
        }
        self.updates_since_reseed += 1;
        if self.updates_since_reseed >= Self::RESEED_INTERVAL {
            let n = self.buffer.len() as f64;
            self.mean = self.buffer.sum() / n;
            self.m2 = self.buffer.iter().map(|x| (x - self.mean).powi(2)).sum();
            self.updates_since_reseed = 0;
        }
        self.m2 = self.m2.max(0.0);

        let n = self.buffer.len() as f64;
        if self.count >= self.period && n > 1.0 {
            let std = (self.m2 / n).sqrt();
            self.value = if std > 1e-12 { (val - self.mean) / std } else { 0.0 };
        } else {
            self.value = 0.0;
        }

        self.value
    }
}

impl Display for ZScore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZScore({})", self.period)
    }
}
