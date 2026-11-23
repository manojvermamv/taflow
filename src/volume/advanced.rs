use std::fmt::Display;

use crate::average::ema::ExponentialMovingAverage;
use crate::average::sma::SimpleMovingAverage;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};

// =========================================================================
// 1. Ease of Movement (EOM)
// =========================================================================

#[derive(Debug, Clone)]
pub struct EaseOfMovement {
    pub period: usize,
    pub divisor: f64,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    prev_mid: f64,
    sma: SimpleMovingAverage,
}

impl EaseOfMovement {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `divisor` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, divisor: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_positive("divisor", divisor)?;
        Self::new(period, divisor)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `divisor <= 0` is replaced by `10000.0`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, divisor: f64) -> IndicatorResult<Self> {
        let div = if divisor <= 0.0 { 10000.0 } else { divisor };
        Ok(Self {
            period,
            divisor: div,
            value: f64::NAN,
            count: 0,
            initialized: false,
            prev_mid: f64::NAN,
            sma: SimpleMovingAverage::new_checked(period)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        let mid = (bar.high + bar.low) / 2.0;
        self.count += 1;

        if self.prev_mid.is_nan() {
            self.prev_mid = mid;
            self.value = 0.0;
            return self.value;
        }

        let hl = (bar.high - bar.low).max(1e-12);
        let box_ratio = (bar.volume / self.divisor) / hl;
        let dist = mid - self.prev_mid;
        self.prev_mid = mid;

        let raw_eom = if box_ratio > 0.0 {
            dist / box_ratio
        } else {
            0.0
        };

        self.value = self.sma.update_raw(raw_eom);
        self.initialized = self.sma.initialized();
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

impl Display for EaseOfMovement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EOM({})", self.period)
    }
}

impl Indicator for EaseOfMovement {
    fn name(&self) -> &str {
        "EaseOfMovement"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.value = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.prev_mid = f64::NAN;
        self.sma.reset();
    }
}
pub type EOM = EaseOfMovement;

// =========================================================================
// 2. Elder's Force Index (EFI)
// =========================================================================

#[derive(Debug, Clone)]
pub struct ForceIndex {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    prev_close: f64,
    ema: ExponentialMovingAverage,
}

impl ForceIndex {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Self::new(period)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// Same as [`Self::new_checked`] for valid input; errors may use `CalculationError`
    /// and there is no upper limit on periods.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize) -> IndicatorResult<Self> {
        Ok(Self {
            period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            prev_close: f64::NAN,
            ema: ExponentialMovingAverage::new_checked(period)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        self.count += 1;
        if self.prev_close.is_nan() {
            self.prev_close = bar.close;
            self.value = 0.0;
            return self.value;
        }

        let raw_fi = bar.volume * (bar.close - self.prev_close);
        self.prev_close = bar.close;

        self.value = self.ema.update_raw(raw_fi);
        self.initialized = self.ema.initialized();
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

impl Display for ForceIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ForceIndex({})", self.period)
    }
}

impl Indicator for ForceIndex {
    fn name(&self) -> &str {
        "ForceIndex"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.value = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.prev_close = f64::NAN;
        self.ema.reset();
    }
}
pub type EFI = ForceIndex;

// =========================================================================
// 3. Volume Price Trend (VPT)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct VolumePriceTrend {
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    prev_close: f64,
}

impl VolumePriceTrend {
    pub fn new() -> IndicatorResult<Self> {
        Ok(Self {
            value: 0.0,
            count: 0,
            initialized: false,
            prev_close: f64::NAN,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        self.count += 1;
        if self.prev_close.is_nan() {
            self.prev_close = bar.close;
            self.initialized = true;
            return self.value;
        }

        let ret = (bar.close - self.prev_close) / self.prev_close.max(1e-12);
        self.prev_close = bar.close;
        self.value += bar.volume * ret;
        self.value
    }
}

impl Display for VolumePriceTrend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VPT")
    }
}

impl Indicator for VolumePriceTrend {
    fn name(&self) -> &str {
        "VolumePriceTrend"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.value = 0.0;
        self.count = 0;
        self.initialized = false;
        self.prev_close = f64::NAN;
    }
}
pub type VPT = VolumePriceTrend;

impl Default for VolumePriceTrend {
    /// Same as `new()`, which has no parameters.
    fn default() -> Self {
        Self::new().expect("no parameters to validate")
    }
}
