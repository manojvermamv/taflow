use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Chaikin Money Flow (CMF)
///
/// Sum of (CLV * Volume) over N periods divided by Sum of Volume over N periods.
#[derive(Debug, Clone)]
pub struct ChaikinMoneyFlow {
    period: usize,
    mfv_buf: RingBuffer<f64>,
    vol_buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl ChaikinMoneyFlow {
    /// Standard lookback.
    pub const DEFAULT_PERIOD: usize = 20;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid CMF period")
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
            mfv_buf: RingBuffer::new(period),
            vol_buf: RingBuffer::new(period),
            value: 0.0,
            count: 0,
        })
    }

    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut cmf = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            cmf.update_bar(bar);
            out.push(if cmf.initialized() { cmf.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for ChaikinMoneyFlow {
    fn name(&self) -> &str {
        "ChaikinMoneyFlow"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.mfv_buf.clear();
        self.vol_buf.clear();
        self.value = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for ChaikinMoneyFlow {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        let hl = bar.high - bar.low;
        let clv = if hl > 1e-12 {
            ((bar.close - bar.low) - (bar.high - bar.close)) / hl
        } else {
            0.0
        };

        let mfv = clv * bar.volume;
        self.mfv_buf.push(mfv);
        self.vol_buf.push(bar.volume);

        if self.count >= self.period {
            let sum_vol: f64 = self.vol_buf.sum();
            self.value = if sum_vol > 1e-12 {
                self.mfv_buf.sum() / sum_vol
            } else {
                0.0
            };
        }
    }
}

impl ValueIndicator for ChaikinMoneyFlow {
    fn value(&self) -> f64 {
        self.value
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// High = low, so the money-flow multiplier is 0 and CMF stays 0. Not meaningful: use
    /// `update_bar`.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.value
    }
}

impl Display for ChaikinMoneyFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CMF({})", self.period)
    }
}

impl Default for ChaikinMoneyFlow {
    /// Textbook settings: `CMF(20)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
