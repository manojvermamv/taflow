use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Arnaud Legoux Moving Average (ALMA)
///
/// Gaussian-weighted moving average with adjustable offset and sigma.
#[derive(Debug, Clone)]
pub struct ArnaudLegouxMovingAverage {
    period: usize,
    offset: f64,
    sigma: f64,
    weights: Vec<f64>,
    weights_sum: f64,
    buffer: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl ArnaudLegouxMovingAverage {
    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, offset: f64, sigma: f64) -> Self {
        Self::new_checked(period, offset, sigma).expect("Invalid ALMA parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize, offset: f64, sigma: f64) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        if !(0.0..=1.0).contains(&offset) {
            return Err(IndicatorError::InvalidParameter {
                name: "offset",
                value: offset,
                reason: "offset must be in range [0.0, 1.0]",
            });
        }
        if sigma <= 0.0 {
            return Err(IndicatorError::InvalidParameter {
                name: "sigma",
                value: sigma,
                reason: "sigma must be > 0.0",
            });
        }

        let m = offset * (period as f64 - 1.0);
        let s = period as f64 / sigma;
        let s2 = 2.0 * s * s;

        let mut weights = Vec::with_capacity(period);
        let mut weights_sum = 0.0;
        for i in 0..period {
            let diff = i as f64 - m;
            let w = (-diff * diff / s2).exp();
            weights.push(w);
            weights_sum += w;
        }

        Ok(Self {
            period,
            offset,
            sigma,
            weights,
            weights_sum,
            buffer: RingBuffer::new(period),
            value: 0.0,
            count: 0,
        })
    }

    pub fn compute_slice(
        data: &[f64],
        period: usize,
        offset: f64,
        sigma: f64,
    ) -> IndicatorResult<Vec<f64>> {
        let mut alma = Self::new_checked(period, offset, sigma)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            alma.update_raw(val);
            out.push(if alma.initialized() { alma.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for ArnaudLegouxMovingAverage {
    fn name(&self) -> &str {
        "ArnaudLegouxMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.value = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for ArnaudLegouxMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        self.buffer.push(val);

        if self.count >= self.period {
            let mut sum = 0.0;
            for (w, item) in self.weights.iter().zip(self.buffer.iter()) {
                sum += w * item;
            }
            self.value = if self.weights_sum > 0.0 {
                sum / self.weights_sum
            } else {
                val
            };
        } else {
            self.value = val;
        }

        self.value
    }
}

impl MovingAverage for ArnaudLegouxMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for ArnaudLegouxMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ALMA({}, offset={}, sigma={})",
            self.period, self.offset, self.sigma
        )
    }
}
