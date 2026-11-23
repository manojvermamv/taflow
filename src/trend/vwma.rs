use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Volume Weighted Moving Average (VWMA)
///
/// Weights price by volume over a sliding window:
/// VWMA = sum(Price * Volume, period) / sum(Volume, period)
#[derive(Debug, Clone)]
pub struct VolumeWeightedMovingAverage {
    period: usize,
    pv_buf: RingBuffer<f64>,
    v_buf: RingBuffer<f64>,
    sum_pv: f64,
    sum_v: f64,
    value: f64,
    count: usize,
}

impl VolumeWeightedMovingAverage {
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid VWMA parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "VWMA period must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            period,
            pv_buf: RingBuffer::new(period),
            v_buf: RingBuffer::new(period),
            sum_pv: 0.0,
            sum_v: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, price: f64, volume: f64) -> f64 {
        if !price.is_finite() || !volume.is_finite() {
            return self.value;
        }

        self.count += 1;
        let pv = price * volume;

        if let Some(old_pv) = self.pv_buf.push(pv) {
            self.sum_pv -= old_pv;
        }
        if let Some(old_v) = self.v_buf.push(volume) {
            self.sum_v -= old_v;
        }

        self.sum_pv += pv;
        self.sum_v += volume;

        if self.count >= self.period {
            self.value = if self.sum_v > 0.0 {
                self.sum_pv / self.sum_v
            } else {
                price
            };
        }

        self.value
    }

    pub fn compute_slice(data: &[f64], volume: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let n = data.len().min(volume.len());
        let mut vwma = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            out.push(vwma.update(data[i], volume[i]));
        }

        Ok(out)
    }
}

impl Indicator for VolumeWeightedMovingAverage {
    fn name(&self) -> &str {
        "VWMA"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.pv_buf.clear();
        self.v_buf.clear();
        self.sum_pv = 0.0;
        self.sum_v = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for VolumeWeightedMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl ValueIndicator for VolumeWeightedMovingAverage {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, 1.0)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl MovingAverage for VolumeWeightedMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for VolumeWeightedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VWMA({})", self.period)
    }
}

pub type VWMA = VolumeWeightedMovingAverage;
