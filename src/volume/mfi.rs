use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Money Flow Index (MFI) - Volume-Weighted RSI
#[derive(Debug, Clone)]
pub struct MoneyFlowIndex {
    period: usize,
    pos_mf: RingBuffer<f64>,
    neg_mf: RingBuffer<f64>,
    prev_tp: Option<f64>,
    value: f64,
    count: usize,
}

impl MoneyFlowIndex {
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
        Self::new_checked(period).expect("Invalid MFI period")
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
            pos_mf: RingBuffer::new(period),
            neg_mf: RingBuffer::new(period),
            prev_tp: None,
            value: 50.0,
            count: 0,
        })
    }

    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut mfi = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            mfi.update_bar(bar);
            out.push(if mfi.initialized() { mfi.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for MoneyFlowIndex {
    fn name(&self) -> &str {
        "MoneyFlowIndex"
    }

    fn initialized(&self) -> bool {
        self.count > self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.pos_mf.clear();
        self.neg_mf.clear();
        self.prev_tp = None;
        self.value = 50.0;
        self.count = 0;
    }
}

impl BarIndicator for MoneyFlowIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        let tp = bar.hlc3();
        let raw_mf = tp * bar.volume;

        if let Some(prev) = self.prev_tp {
            if tp > prev {
                self.pos_mf.push(raw_mf);
                self.neg_mf.push(0.0);
            } else if tp < prev {
                self.pos_mf.push(0.0);
                self.neg_mf.push(raw_mf);
            } else {
                self.pos_mf.push(0.0);
                self.neg_mf.push(0.0);
            }

            if self.count > self.period {
                let pos_sum: f64 = self.pos_mf.sum();
                let neg_sum: f64 = self.neg_mf.sum();

                if neg_sum == 0.0 {
                    self.value = 100.0;
                } else {
                    let mfr = pos_sum / neg_sum;
                    self.value = 100.0 - (100.0 / (1.0 + mfr));
                }
            }
        }

        self.prev_tp = Some(tp);
    }
}

impl ValueIndicator for MoneyFlowIndex {
    fn value(&self) -> f64 {
        self.value
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// Typical price becomes `val` and volume is 1, so the result is an unweighted, RSI-like
    /// ratio of up/down moves. Use `update_bar` for real money flow.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.value
    }
}

impl Display for MoneyFlowIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MFI({})", self.period)
    }
}

impl Default for MoneyFlowIndex {
    /// Textbook settings: `MFI(14)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
