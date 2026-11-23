use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// McNicholl Moving Average (MCNMA).
///
/// Dennis McNicholl's zero-lag average: `2 * TEMA(price) - TEMA(TEMA(price))`, built from six
/// cascaded EMA stages with `alpha = 2 / (period + 1)`, where
/// `TEMA = 3 * e1 - 3 * e2 + e3`. All six stages start at the first price, so the first
/// output is the first price and there is a value from the first bar on. This differs from
/// taflow's [`TEMA`](crate::average::TEMA), which starts from an SMA seed.
///
/// Ported from mihakralj/pinescript (MIT), indicator `mcnma`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct McNichollMovingAverage {
    period: usize,
    alpha: f64,
    beta: f64,
    e: [f64; 6],
    value: f64,
    count: usize,
}

/// Short name for [`McNichollMovingAverage`].
pub type MCNMA = McNichollMovingAverage;

impl McNichollMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let alpha = 2.0 / (period as f64 + 1.0);
        Ok(Self { period, alpha, beta: 1.0 - alpha, e: [f64::NAN; 6], value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for McNichollMovingAverage {
    fn name(&self) -> &str {
        "MCNMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.e = [f64::NAN; 6];
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for McNichollMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let (a, b) = (self.alpha, self.beta);
        let e = &mut self.e;
        if self.count == 0 {
            *e = [x; 6];
        } else {
            e[0] = a * x + b * e[0];
            e[1] = a * e[0] + b * e[1];
            e[2] = a * e[1] + b * e[2];
            let stage1 = 3.0 * e[0] - 3.0 * e[1] + e[2];
            e[3] = a * stage1 + b * e[3];
            e[4] = a * e[3] + b * e[4];
            e[5] = a * e[4] + b * e[5];
        }
        self.count += 1;
        let tema1 = 3.0 * e[0] - 3.0 * e[1] + e[2];
        let tema2 = 3.0 * e[3] - 3.0 * e[4] + e[5];
        self.value = 2.0 * tema1 - tema2;
        self.value
    }
}

impl MovingAverage for McNichollMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for McNichollMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MCNMA({})", self.period)
    }
}
