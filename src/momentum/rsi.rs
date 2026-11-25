use std::fmt::Display;
use crate::core::wilder::WilderAverage;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Options for [`RelativeStrengthIndex::with_options`]. The default is what [`RelativeStrengthIndex::new`] does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RsiOptions {
    /// The value of a completely flat series (no gains and no losses). Default 50; many
    /// reference implementations give 100.
    pub flat_value: f64,
    /// Smooth as `(old * (period - 1) + x) / period` (Wilder's recurrence, bit-identical to most
    /// reference implementations) instead of the default `alpha * x + (1 - alpha) * old`. The
    /// maths is the same; the last bits can differ.
    pub divided_smoothing: bool,
}

impl Default for RsiOptions {
    fn default() -> Self {
        Self { flat_value: 50.0, divided_smoothing: false }
    }
}

/// Relative Strength Index (RSI) using Wilder's RMA
#[derive(Debug, Clone)]
pub struct RelativeStrengthIndex {
    period: usize,
    flat_value: f64,
    gain_rma: WilderAverage,
    loss_rma: WilderAverage,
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
        Self::with_options(period, RsiOptions::default())
    }

    /// Creates the indicator with [`RsiOptions`] (flat-series value, smoothing form).
    ///
    /// With `RsiOptions { flat_value: 100.0, divided_smoothing: true }` the output matches the
    /// classic reference RSI bit for bit.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) for an out-of-range
    /// period; [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `flat_value` is not in 0..=100.
    pub fn with_options(period: usize, options: RsiOptions) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period, max: Self::MAX_PERIOD });
        }
        crate::core::validate::check_range("flat_value", options.flat_value, 0.0, 100.0, "must be in 0..=100")?;
        Ok(Self {
            period,
            flat_value: options.flat_value,
            gain_rma: WilderAverage::new(period, options.divided_smoothing),
            loss_rma: WilderAverage::new(period, options.divided_smoothing),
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

    /// Batch version of [`Self::with_options`]: NaN until the first value (bar `period`).
    ///
    /// # Errors
    /// The same as [`Self::with_options`].
    pub fn compute_slice_with_options(data: &[f64], period: usize, options: RsiOptions) -> IndicatorResult<Vec<f64>> {
        let mut rsi = Self::with_options(period, options)?;
        Ok(data
            .iter()
            .map(|&val| {
                rsi.update_raw(val);
                if rsi.initialized() { rsi.value() } else { f64::NAN }
            })
            .collect())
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

            let avg_gain = self.gain_rma.update(gain);
            let avg_loss = self.loss_rma.update(loss);

            if self.count > self.period {
                if avg_loss == 0.0 && avg_gain == 0.0 {
                    self.value = self.flat_value; // flat series: no gains and no losses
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
