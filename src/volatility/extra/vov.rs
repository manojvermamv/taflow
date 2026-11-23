use std::fmt::Display;

use super::common::{run_slice, WindowSums};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Volatility of Volatility (VOV): the rolling population standard deviation (over
/// `vov_period` values) of the rolling population standard deviation of the input (over
/// `volatility_period` values).
///
/// Both deviations use the values seen so far until their window is full, and are 0 while
/// fewer than two values exist.
///
/// Warm-up: a value from the first input on (0 there).
///
/// Ported from mihakralj/pinescript (MIT), indicator `vov`.
///
/// Streaming: O(1) per update (running sums); memory O(volatility_period + vov_period).
#[derive(Debug, Clone)]
pub struct VolatilityOfVolatility {
    volatility_period: usize,
    vov_period: usize,
    inner: WindowSums,
    outer: WindowSums,
    volatility: f64,
    value: f64,
}

/// Short name for [`VolatilityOfVolatility`].
pub type VOV = VolatilityOfVolatility;

impl VolatilityOfVolatility {
    /// Default period of the first deviation.
    pub const DEFAULT_VOLATILITY_PERIOD: usize = 20;
    /// Default period of the second deviation.
    pub const DEFAULT_VOV_PERIOD: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(volatility_period: usize, vov_period: usize) -> IndicatorResult<Self> {
        check_period("volatility_period", volatility_period, 1)?;
        check_period("vov_period", vov_period, 1)?;
        Ok(Self {
            volatility_period,
            vov_period,
            inner: WindowSums::new(volatility_period),
            outer: WindowSums::new(vov_period),
            volatility: f64::NAN,
            value: f64::NAN,
        })
    }

    /// The first-stage deviation of the input.
    pub fn volatility(&self) -> f64 {
        self.volatility
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], volatility_period: usize, vov_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(volatility_period, vov_period)?, data))
    }
}

impl Default for VolatilityOfVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_VOLATILITY_PERIOD, Self::DEFAULT_VOV_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for VolatilityOfVolatility {
    fn name(&self) -> &str {
        "VOV"
    }

    fn initialized(&self) -> bool {
        self.inner.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.inner.len() > 0
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.outer.reset();
        self.volatility = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for VolatilityOfVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.inner.push(x);
        self.volatility = self.inner.pop_stdev();
        self.outer.push(self.volatility);
        self.value = self.outer.pop_stdev();
        self.value
    }
}

impl Display for VolatilityOfVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VOV({}, {})", self.volatility_period, self.vov_period)
    }
}
