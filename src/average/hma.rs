use std::fmt::Display;
use crate::average::wma::WeightedMovingAverage;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Hull Moving Average (HMA)
///
/// HMA = WMA(2 * WMA(n/2) - WMA(n), sqrt(n))
#[derive(Debug, Clone)]
pub struct HullMovingAverage {
    period: usize,
    wma_half: WeightedMovingAverage,
    wma_full: WeightedMovingAverage,
    wma_sqrt: WeightedMovingAverage,
    value: f64,
    count: usize,
}

impl HullMovingAverage {
    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid HMA period")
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
        let half_period = (period / 2).max(1);
        let sqrt_period = ((period as f64).sqrt().floor() as usize).max(1);

        Ok(Self {
            period,
            wma_half: WeightedMovingAverage::new_checked(half_period)?,
            wma_full: WeightedMovingAverage::new_checked(period)?,
            wma_sqrt: WeightedMovingAverage::new_checked(sqrt_period)?,
            value: 0.0,
            count: 0,
        })
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut hma = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            hma.update_raw(val);
            out.push(if hma.initialized() { hma.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for HullMovingAverage {
    fn name(&self) -> &str {
        "HullMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.wma_sqrt.initialized()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.wma_half.reset();
        self.wma_full.reset();
        self.wma_sqrt.reset();
        self.value = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for HullMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        let v_half = self.wma_half.update_raw(val);
        let v_full = self.wma_full.update_raw(val);

        if self.wma_full.initialized() {
            let diff = 2.0 * v_half - v_full;
            self.value = self.wma_sqrt.update_raw(diff);
        } else {
            self.value = val;
        }

        self.value
    }
}

impl MovingAverage for HullMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for HullMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HMA({})", self.period)
    }
}
