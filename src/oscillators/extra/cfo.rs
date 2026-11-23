use std::fmt::Display;

use super::shared1::{check_max, run_values, RegWindow};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Chande Forecast Oscillator (CFO).
///
/// Fits a least-squares line through the last `period` prices and takes its value at the
/// current bar (the time-series forecast `tsf`). The output is `100 * (price - tsf) / price`,
/// the percentage by which the price sits away from its own trend line.
///
/// Warm-up: NaN until `period` prices exist. The output is also NaN on a bar whose price is
/// exactly 0 (the percentage is undefined); `initialized()` stays true there.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cfo`.
///
/// Streaming: O(1) per update (running sums); memory O(period).
#[derive(Debug, Clone)]
pub struct ChandeForecastOscillator {
    period: usize,
    window: RegWindow,
    value: f64,
}

/// Short name for [`ChandeForecastOscillator`].
pub type CFO = ChandeForecastOscillator;

impl ChandeForecastOscillator {
    /// Default regression length.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`Self::MAX_PERIOD`].
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is 1: a one-bar regression has no slope and the output would always be NaN.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_max(period, Self::MAX_PERIOD)?;
        Ok(Self { period, window: RegWindow::new(period), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for ChandeForecastOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for ChandeForecastOscillator {
    fn name(&self) -> &str {
        "CFO"
    }

    fn initialized(&self) -> bool {
        self.window.len() >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.window.len() > 0
    }

    fn reset(&mut self) {
        self.window.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for ChandeForecastOscillator {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.window.push(x);
        if self.window.len() < self.period {
            return self.value;
        }
        let p = self.period as f64;
        let sum_x = (p * (p - 1.0)) / 2.0;
        let sum_x2 = (p * (p - 1.0) * (2.0 * p - 1.0)) / 6.0;
        let denom_x = p * sum_x2 - sum_x * sum_x;
        let (sum_y, _, sum_xy) = self.window.sums();
        let slope = (p * sum_xy - sum_x * sum_y) / denom_x;
        let intercept = (sum_y - slope * sum_x) / p;
        let tsf = intercept + slope * (p - 1.0);
        self.value = if x == 0.0 { f64::NAN } else { (100.0 * (x - tsf)) / x };
        self.value
    }
}

impl Display for ChandeForecastOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CFO({})", self.period)
    }
}
