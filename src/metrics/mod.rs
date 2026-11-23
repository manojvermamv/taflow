use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

// =========================================================================
// 1. Mean Absolute Error (MAE)
// =========================================================================

#[derive(Debug, Clone)]
pub struct MeanAbsoluteError {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl MeanAbsoluteError {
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
        if period == 0 {
            return Err(IndicatorError::CalculationError("Period cannot be zero".into()));
        }
        Ok(Self {
            period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(period),
        })
    }

    pub fn update(&mut self, actual: f64, predicted: f64) -> f64 {
        let err = (actual - predicted).abs();
        self.buf.push(err);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        let sum: f64 = (0..len).map(|i| self.buf[i]).sum();
        self.value = sum / (len as f64);
        self.value
    }
}

impl Display for MeanAbsoluteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MAE({})", self.period)
    }
}

impl Indicator for MeanAbsoluteError {
    fn name(&self) -> &str {
        "MeanAbsoluteError"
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
        self.buf.clear();
    }
}

impl ValueIndicator for MeanAbsoluteError {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, 0.0)
    }
}
pub type MAE = MeanAbsoluteError;

// =========================================================================
// 2. Root Mean Squared Error (RMSE)
// =========================================================================

#[derive(Debug, Clone)]
pub struct RootMeanSquaredError {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl RootMeanSquaredError {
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
        if period == 0 {
            return Err(IndicatorError::CalculationError("Period cannot be zero".into()));
        }
        Ok(Self {
            period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(period),
        })
    }

    pub fn update(&mut self, actual: f64, predicted: f64) -> f64 {
        let diff = actual - predicted;
        self.buf.push(diff * diff);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        let sum: f64 = (0..len).map(|i| self.buf[i]).sum();
        self.value = (sum / (len as f64)).sqrt();
        self.value
    }
}

impl Display for RootMeanSquaredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RMSE({})", self.period)
    }
}

impl Indicator for RootMeanSquaredError {
    fn name(&self) -> &str {
        "RootMeanSquaredError"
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
        self.buf.clear();
    }
}

impl ValueIndicator for RootMeanSquaredError {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, 0.0)
    }
}
pub type RMSE = RootMeanSquaredError;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
