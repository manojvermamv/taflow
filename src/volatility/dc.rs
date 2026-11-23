use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Donchian Channel (DC)
#[derive(Debug, Clone)]
pub struct DonchianChannel {
    period: usize,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    upper: f64,
    lower: f64,
    middle: f64,
    count: usize,
}

impl DonchianChannel {
    /// Standard lookback.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid Donchian Channel period")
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
            return Err(IndicatorError::InvalidPeriod { period, max: 10_000 });
        }
        Ok(Self {
            period,
            high_buf: RingBuffer::new(period),
            low_buf: RingBuffer::new(period),
            upper: 0.0,
            lower: 0.0,
            middle: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn upper(&self) -> f64 {
        self.upper
    }

    #[inline]
    pub fn lower(&self) -> f64 {
        self.lower
    }

    #[inline]
    pub fn middle(&self) -> f64 {
        self.middle
    }

    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut dc = Self::new_checked(period)?;
        let mut up = Vec::with_capacity(bars.len());
        let mut mid = Vec::with_capacity(bars.len());
        let mut low = Vec::with_capacity(bars.len());

        for bar in bars {
            dc.update_bar(bar);
            if dc.initialized() {
                up.push(dc.upper());
                mid.push(dc.middle());
                low.push(dc.lower());
            } else {
                up.push(f64::NAN);
                mid.push(f64::NAN);
                low.push(f64::NAN);
            }
        }
        Ok((mid, up, low))
    }
}

impl Indicator for DonchianChannel {
    fn name(&self) -> &str {
        "DonchianChannel"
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
        self.upper = 0.0;
        self.lower = 0.0;
        self.middle = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for DonchianChannel {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        self.high_buf.push(bar.high);
        self.low_buf.push(bar.low);

        if self.count >= self.period {
            self.upper = self.high_buf.max();
            self.lower = self.low_buf.min();
            self.middle = (self.upper + self.lower) * 0.5;
        }
    }
}

impl Display for DonchianChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DC({})", self.period)
    }
}

impl Default for DonchianChannel {
    /// Textbook settings: `Donchian(20)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
