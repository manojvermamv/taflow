use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Commodity Channel Index (CCI)
#[derive(Debug, Clone)]
pub struct CommodityChannelIndex {
    period: usize,
    buffer: RingBuffer<f64>,
    sum: f64,
    value: f64,
    count: usize,
}

impl CommodityChannelIndex {
    /// Lambert's original lookback.
    pub const DEFAULT_PERIOD: usize = 20;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid CCI period")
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
        })
    }

    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut cci = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            cci.update_bar(bar);
            out.push(if cci.initialized() { cci.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for CommodityChannelIndex {
    fn name(&self) -> &str {
        "CommodityChannelIndex"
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
    }
}

impl ValueIndicator for CommodityChannelIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, tp: f64) -> f64 {
        if !tp.is_finite() {
            return self.value;
        }

        self.count += 1;
        if let Some(evicted) = self.buffer.push(tp) {
            self.sum -= evicted;
        }
        self.sum += tp;

        if self.count >= self.period {
            // The mean-deviation pass is O(period) anyway; recompute the sum here so
            // the running sum cannot drift.
            self.sum = self.buffer.sum();
            let mean = self.sum / self.period as f64;
            let mut mean_dev = 0.0;
            for val in self.buffer.iter() {
                mean_dev += (val - mean).abs();
            }
            mean_dev /= self.period as f64;

            self.value = if mean_dev > 1e-12 {
                (tp - mean) / (0.015 * mean_dev)
            } else {
                0.0
            };
        } else {
            self.value = 0.0;
        }

        self.value
    }
}

impl BarIndicator for CommodityChannelIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_raw(bar.hlc3());
    }
}

impl Display for CommodityChannelIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CCI({})", self.period)
    }
}

impl Default for CommodityChannelIndex {
    /// Textbook settings: `CCI(20)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
