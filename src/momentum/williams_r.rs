use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Williams %R Momentum Indicator
#[derive(Debug, Clone)]
pub struct WilliamsR {
    period: usize,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl WilliamsR {
    /// Standard lookback.
    pub const DEFAULT_PERIOD: usize = 14;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid Williams %R period")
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
            high_buf: RingBuffer::new(period),
            low_buf: RingBuffer::new(period),
            value: -50.0,
            count: 0,
        })
    }

    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut wr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            wr.update_bar(bar);
            out.push(if wr.initialized() { wr.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for WilliamsR {
    fn name(&self) -> &str {
        "WilliamsR"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.high_buf.clear();
        self.low_buf.clear();
        self.value = -50.0;
        self.count = 0;
    }
}

impl BarIndicator for WilliamsR {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        self.high_buf.push(bar.high);
        self.low_buf.push(bar.low);

        if self.count >= self.period {
            let hh = self.high_buf.max();
            let ll = self.low_buf.min();
            let range = hh - ll;

            self.value = if range > 1e-12 {
                ((hh - bar.close) / range) * -100.0
            } else {
                -50.0
            };
        }
    }
}

impl ValueIndicator for WilliamsR {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        self.count += 1;
        self.high_buf.push(val);
        self.low_buf.push(val);
        if self.count >= self.period {
            let hh = self.high_buf.max();
            let ll = self.low_buf.min();
            let range = hh - ll;
            self.value = if range > 1e-12 {
                ((hh - val) / range) * -100.0
            } else {
                -50.0
            };
        }
        self.value
    }
}

impl Display for WilliamsR {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WILLR({})", self.period)
    }
}

impl Default for WilliamsR {
    /// Textbook settings: `Williams %R(14)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
