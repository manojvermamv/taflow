use std::fmt::Display;
use crate::average::rma::RunningMovingAverage;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Relative Strength Index (RSI) using Wilder's RMA
#[derive(Debug, Clone)]
pub struct RelativeStrengthIndex {
    period: usize,
    gain_rma: RunningMovingAverage,
    loss_rma: RunningMovingAverage,
    prev_val: Option<f64>,
    value: f64,
    count: usize,
}

impl RelativeStrengthIndex {
    /// Wilder's original lookback.
    pub const DEFAULT_PERIOD: usize = 14;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid RSI period")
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
            gain_rma: RunningMovingAverage::new_checked(period)?,
            loss_rma: RunningMovingAverage::new_checked(period)?,
            prev_val: None,
            value: 50.0,
            count: 0,
        })
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut rsi = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            rsi.update_raw(val);
            out.push(if rsi.initialized() { rsi.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for RelativeStrengthIndex {
    fn name(&self) -> &str {
        "RelativeStrengthIndex"
    }

    fn initialized(&self) -> bool {
        self.count > self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.gain_rma.reset();
        self.loss_rma.reset();
        self.prev_val = None;
        self.value = 50.0;
        self.count = 0;
    }
}

impl ValueIndicator for RelativeStrengthIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;

        if let Some(prev) = self.prev_val {
            let change = val - prev;
            let gain = change.max(0.0);
            let loss = (-change).max(0.0);

            let avg_gain = self.gain_rma.update_raw(gain);
            let avg_loss = self.loss_rma.update_raw(loss);

            if self.count > self.period {
                if avg_loss == 0.0 && avg_gain == 0.0 {
                    self.value = 50.0; // flat series: no gains and no losses
                } else if avg_loss == 0.0 {
                    self.value = 100.0;
                } else if avg_gain == 0.0 {
                    self.value = 0.0;
                } else {
                    let rs = avg_gain / avg_loss;
                    self.value = 100.0 - (100.0 / (1.0 + rs));
                }
            }
        }

        self.prev_val = Some(val);
        self.value
    }
}

impl Display for RelativeStrengthIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RSI({})", self.period)
    }
}

impl Default for RelativeStrengthIndex {
    /// Textbook settings: `RSI(14)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
