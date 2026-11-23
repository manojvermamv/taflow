use std::fmt::Display;

use crate::average::sma::SimpleMovingAverage;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::volatility::atr::AverageTrueRange;

// =========================================================================
// 1. Acceleration Bands (ACCBANDS)
// =========================================================================

#[derive(Debug, Clone)]
pub struct AccelerationBands {
    pub period: usize,
    pub width_factor: f64,
    pub upper: f64,
    pub middle: f64,
    pub lower: f64,
    pub count: usize,
    pub initialized: bool,
    upper_sma: SimpleMovingAverage,
    middle_sma: SimpleMovingAverage,
    lower_sma: SimpleMovingAverage,
}

impl AccelerationBands {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `width_factor` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, width_factor: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_positive("width_factor", width_factor)?;
        Self::new(period, width_factor)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `width_factor <= 0` is replaced by `2.0`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, width_factor: f64) -> IndicatorResult<Self> {
        let wf = if width_factor <= 0.0 { 2.0 } else { width_factor };
        Ok(Self {
            period,
            width_factor: wf,
            upper: f64::NAN,
            middle: f64::NAN,
            lower: f64::NAN,
            count: 0,
            initialized: false,
            upper_sma: SimpleMovingAverage::new_checked(period)?,
            middle_sma: SimpleMovingAverage::new_checked(period)?,
            lower_sma: SimpleMovingAverage::new_checked(period)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> (f64, f64, f64) {
        let hl_sum = bar.high + bar.low;
        let hl_diff = bar.high - bar.low;
        let factor = if hl_sum > 0.0 {
            self.width_factor * (hl_diff / hl_sum)
        } else {
            0.0
        };

        let raw_upper = bar.high * (1.0 + factor);
        let raw_lower = bar.low * (1.0 - factor);

        self.upper = self.upper_sma.update_raw(raw_upper);
        self.middle = self.middle_sma.update_raw(bar.close);
        self.lower = self.lower_sma.update_raw(raw_lower);
        self.count += 1;

        if self.middle_sma.initialized() {
            self.initialized = true;
        }

        (self.upper, self.middle, self.lower)
    }

    pub fn upper(&self) -> f64 {
        self.upper
    }
    pub fn middle(&self) -> f64 {
        self.middle
    }
    pub fn lower(&self) -> f64 {
        self.lower
    }
}

impl Display for AccelerationBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AccelerationBands({}, wf={:.1})", self.period, self.width_factor)
    }
}

impl Indicator for AccelerationBands {
    fn name(&self) -> &str {
        "AccelerationBands"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.upper = f64::NAN;
        self.middle = f64::NAN;
        self.lower = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.upper_sma.reset();
        self.middle_sma.reset();
        self.lower_sma.reset();
    }
}

impl BarIndicator for AccelerationBands {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_bar(bar);
    }
}
pub type ACCBANDS = AccelerationBands;

// =========================================================================
// 2. Moving Average Envelope (MAE)
// =========================================================================

#[derive(Debug, Clone)]
pub struct MovingAverageEnvelope {
    pub period: usize,
    pub percentage: f64,
    pub upper: f64,
    pub middle: f64,
    pub lower: f64,
    pub count: usize,
    pub initialized: bool,
    sma: SimpleMovingAverage,
}

impl MovingAverageEnvelope {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `percentage` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, percentage: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_positive("percentage", percentage)?;
        Self::new(period, percentage)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `percentage <= 0` is replaced by `0.025`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, percentage: f64) -> IndicatorResult<Self> {
        let pct = if percentage <= 0.0 { 0.025 } else { percentage };
        Ok(Self {
            period,
            percentage: pct,
            upper: f64::NAN,
            middle: f64::NAN,
            lower: f64::NAN,
            count: 0,
            initialized: false,
            sma: SimpleMovingAverage::new_checked(period)?,
        })
    }

    pub fn update_raw(&mut self, price: f64) -> (f64, f64, f64) {
        let mid = self.sma.update_raw(price);
        self.count += 1;
        self.initialized = self.sma.initialized();

        self.middle = mid;
        self.upper = mid * (1.0 + self.percentage);
        self.lower = mid * (1.0 - self.percentage);

        (self.upper, self.middle, self.lower)
    }
}

impl Display for MovingAverageEnvelope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Envelope({}, pct={:.2}%)", self.period, self.percentage * 100.0)
    }
}

impl Indicator for MovingAverageEnvelope {
    fn name(&self) -> &str {
        "MovingAverageEnvelope"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.upper = f64::NAN;
        self.middle = f64::NAN;
        self.lower = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.sma.reset();
    }
}
pub type Envelope = MovingAverageEnvelope;

// =========================================================================
// 3. Stoller Average Range Channels (STARC Bands)
// =========================================================================

#[derive(Debug, Clone)]
pub struct StarcBands {
    pub sma_period: usize,
    pub atr_period: usize,
    pub multiplier: f64,
    pub upper: f64,
    pub middle: f64,
    pub lower: f64,
    pub count: usize,
    pub initialized: bool,
    sma: SimpleMovingAverage,
    atr: AverageTrueRange,
}

impl StarcBands {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `sma_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `atr_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `multiplier` is not finite or not > 0 (NaN included).
    pub fn new_checked(sma_period: usize, atr_period: usize, multiplier: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("sma_period", sma_period, 1)?;
        crate::core::validate::check_period("atr_period", atr_period, 1)?;
        crate::core::validate::check_positive("multiplier", multiplier)?;
        Self::new(sma_period, atr_period, multiplier)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `multiplier <= 0` is replaced by `2.0`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(sma_period: usize, atr_period: usize, multiplier: f64) -> IndicatorResult<Self> {
        let m = if multiplier <= 0.0 { 2.0 } else { multiplier };
        Ok(Self {
            sma_period,
            atr_period,
            multiplier: m,
            upper: f64::NAN,
            middle: f64::NAN,
            lower: f64::NAN,
            count: 0,
            initialized: false,
            sma: SimpleMovingAverage::new_checked(sma_period)?,
            atr: AverageTrueRange::new_checked(atr_period)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> (f64, f64, f64) {
        let mid = self.sma.update_raw(bar.close);
        self.atr.update_bar(bar);
        let atr_val = self.atr.value();
        self.count += 1;

        if self.sma.initialized() && self.atr.initialized() {
            self.initialized = true;
            self.middle = mid;
            self.upper = mid + self.multiplier * atr_val;
            self.lower = mid - self.multiplier * atr_val;
        } else {
            self.middle = mid;
            self.upper = mid + self.multiplier * atr_val;
            self.lower = mid - self.multiplier * atr_val;
        }

        (self.upper, self.middle, self.lower)
    }
}

impl Display for StarcBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "StarcBands({}, {}, mult={:.1})",
            self.sma_period, self.atr_period, self.multiplier
        )
    }
}

impl Indicator for StarcBands {
    fn name(&self) -> &str {
        "StarcBands"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.upper = f64::NAN;
        self.middle = f64::NAN;
        self.lower = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.sma.reset();
        self.atr.reset();
    }
}
pub type STARC = StarcBands;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
