use std::fmt::Display;

use super::run_slice;
use crate::core::compensated::CompensatedEma;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Generalized Double Exponential Moving Average (GDEMA).
///
/// `(1 + v) * ema1 - v * ema2`, where `ema1` is an EMA of the price and `ema2` an EMA of
/// `ema1` (`alpha = 2 / (period + 1)`). `v = 0` gives a plain EMA, `v = 1` the usual DEMA,
/// and larger `v` removes more lag at the cost of overshoot.
///
/// Both EMA stages use a bias-corrected warm-up (the raw EMA divided by
/// `1 - (1 - alpha)^n`), so there is a value from the first bar on and it starts on price.
/// This differs from taflow's [`DEMA`](crate::average::DEMA), which starts from an SMA seed
/// and has no `v`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `gdema`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct GeneralizedDoubleExponentialMovingAverage {
    period: usize,
    vfactor: f64,
    ema1: CompensatedEma,
    ema2: CompensatedEma,
    value: f64,
}

/// Short name for [`GeneralizedDoubleExponentialMovingAverage`].
pub type GDEMA = GeneralizedDoubleExponentialMovingAverage;

impl GeneralizedDoubleExponentialMovingAverage {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default lag-compensation factor (standard DEMA).
    pub const DEFAULT_VFACTOR: f64 = 1.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `vfactor` is not in `0..=3` (NaN included).
    pub fn new_checked(period: usize, vfactor: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("vfactor", vfactor, 0.0, 3.0, "must be in 0..=3")?;
        Ok(Self {
            period,
            vfactor,
            ema1: CompensatedEma::with_period(period),
            ema2: CompensatedEma::with_period(period),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, vfactor: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, vfactor)?, data))
    }
}

impl Default for GeneralizedDoubleExponentialMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_VFACTOR).expect("valid defaults")
    }
}

impl Indicator for GeneralizedDoubleExponentialMovingAverage {
    fn name(&self) -> &str {
        "GDEMA"
    }

    fn initialized(&self) -> bool {
        self.ema1.count() > 0
    }

    fn has_inputs(&self) -> bool {
        self.ema1.count() > 0
    }

    fn reset(&mut self) {
        self.ema1.reset();
        self.ema2.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for GeneralizedDoubleExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let e1 = self.ema1.update(x);
        let e2 = self.ema2.update(e1);
        self.value = (1.0 + self.vfactor) * e1 - self.vfactor * e2;
        self.value
    }
}

impl MovingAverage for GeneralizedDoubleExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.ema1.count()
    }
}

impl Display for GeneralizedDoubleExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GDEMA({}, {})", self.period, self.vfactor)
    }
}
