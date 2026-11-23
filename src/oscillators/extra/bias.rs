use std::fmt::Display;

use super::shared1::{run_values, RunSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Bias (BIAS): distance of the price from its simple moving average, as a fraction of that
/// average: `(price - SMA) / SMA` over the last `length` prices.
///
/// No NaN warm-up: until `length` prices exist the average covers the prices seen so far, so
/// the first output is 0. NaN only where the average is exactly 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bias`.
///
/// Streaming: O(1) per update (running sum, recomputed exactly every 10,000 updates);
/// memory O(length).
#[derive(Debug, Clone)]
pub struct BiasOscillator {
    length: usize,
    sum: RunSum,
    value: f64,
}

/// Short name for [`BiasOscillator`].
pub type BIAS = BiasOscillator;

impl BiasOscillator {
    /// Default window.
    pub const DEFAULT_LENGTH: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, sum: RunSum::new(length, false), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(length)?, data))
    }
}

impl Default for BiasOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for BiasOscillator {
    fn name(&self) -> &str {
        "BIAS"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.sum.len() > 0
    }

    fn reset(&mut self) {
        self.sum.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for BiasOscillator {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.sum.push(x);
        let ma = self.sum.mean();
        self.value = if ma != 0.0 && ma.is_finite() { (x - ma) / ma } else { f64::NAN };
        self.value
    }
}

impl Display for BiasOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BIAS({})", self.length)
    }
}
