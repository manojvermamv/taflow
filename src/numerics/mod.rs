use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

// =========================================================================
// 1. Difference / Change
// =========================================================================

#[derive(Debug, Clone)]
pub struct Change {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl Change {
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
    /// # Fallbacks
    /// - `period == 0` is replaced by `1`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize) -> IndicatorResult<Self> {
        let p = if period == 0 { 1 } else { period };
        Ok(Self {
            period: p,
            value: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(p + 1),
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.buf.push(val);
        self.count += 1;

        if self.buf.len() > self.period {
            self.initialized = true;
            let past = self.buf[self.period];
            self.value = val - past;
        } else {
            self.value = 0.0;
        }
        self.value
    }
}

impl Display for Change {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Change({})", self.period)
    }
}

impl Indicator for Change {
    fn name(&self) -> &str {
        "Change"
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

impl ValueIndicator for Change {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

// =========================================================================
// 2. Percent Rank
// =========================================================================

#[derive(Debug, Clone)]
pub struct PercentRank {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl PercentRank {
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

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.buf.push(val);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        if len == 0 {
            self.value = 50.0;
            return self.value;
        }

        let mut count_below = 0;
        for i in 0..len {
            if self.buf[i] < val {
                count_below += 1;
            }
        }

        self.value = (count_below as f64) * 100.0 / (len as f64);
        self.value
    }
}

impl Display for PercentRank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PercentRank({})", self.period)
    }
}

impl Indicator for PercentRank {
    fn name(&self) -> &str {
        "PercentRank"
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

impl ValueIndicator for PercentRank {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

// =========================================================================
// 3. Min-Max Normalization (0.0 to 1.0)
// =========================================================================

#[derive(Debug, Clone)]
pub struct MinMaxNormalization {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl MinMaxNormalization {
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

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.buf.push(val);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        let mut min = val;
        let mut max = val;
        for i in 0..len {
            let v = self.buf[i];
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }

        let diff = max - min;
        self.value = if diff.abs() > 1e-12 {
            (val - min) / diff
        } else {
            0.5
        };
        self.value
    }
}

impl Display for MinMaxNormalization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MinMaxNormalization({})", self.period)
    }
}

impl Indicator for MinMaxNormalization {
    fn name(&self) -> &str {
        "MinMaxNormalization"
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

impl ValueIndicator for MinMaxNormalization {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type MinMax = MinMaxNormalization;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
