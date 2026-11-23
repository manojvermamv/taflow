use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

// =========================================================================
// 1. Center of Gravity Oscillator (CG)
// =========================================================================

#[derive(Debug, Clone)]
pub struct CenterOfGravity {
    pub period: usize,
    pub value: f64,
    pub trigger: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
    prev_cg: f64,
}

impl CenterOfGravity {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) / [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period` is 0, below 2, or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 2)?;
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
        if period < 2 {
            return Err(IndicatorError::CalculationError("Period must be >= 2".into()));
        }
        Ok(Self {
            period,
            value: f64::NAN,
            trigger: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(period),
            prev_cg: f64::NAN,
        })
    }

    pub fn update_raw(&mut self, price: f64) -> (f64, f64) {
        self.buf.push(price);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        let mut num = 0.0;
        let mut denom = 0.0;

        for i in 0..len {
            // i=0 is newest, i=len-1 is oldest
            // Ehlers CG weighs 1 + count backwards
            let weight = (i + 1) as f64;
            let p = self.buf[i];
            num += weight * p;
            denom += p;
        }

        let cg = if denom.abs() > 1e-12 {
            -num / denom
        } else {
            0.0
        };

        self.trigger = self.prev_cg;
        self.prev_cg = cg;
        self.value = cg;

        (self.value, self.trigger)
    }
}

impl Display for CenterOfGravity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CG({})", self.period)
    }
}

impl Indicator for CenterOfGravity {
    fn name(&self) -> &str {
        "CenterOfGravity"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.value = f64::NAN;
        self.trigger = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.buf.clear();
        self.prev_cg = f64::NAN;
    }
}

impl ValueIndicator for CenterOfGravity {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        let (cg, _) = self.update_raw(val);
        cg
    }
}
pub type CG = CenterOfGravity;

// =========================================================================
// 2. Ehlers Even Better Sinewave (EBSW)
// =========================================================================

#[derive(Debug, Clone)]
pub struct EvenBetterSinewave {
    pub period: usize,
    pub value: f64,
    pub lead_sine: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
    prev_hp: f64,
    prev_hp2: f64,
    prev_filt: f64,
    prev_wave: f64,
}

impl EvenBetterSinewave {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) / [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period` is 0, below 10, or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 10)?;
        Self::new(period)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `period < 10` is replaced by `40`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize) -> IndicatorResult<Self> {
        let p = if period < 10 { 40 } else { period };
        Ok(Self {
            period: p,
            value: f64::NAN,
            lead_sine: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(p),
            prev_hp: 0.0,
            prev_hp2: 0.0,
            prev_filt: 0.0,
            prev_wave: 0.0,
        })
    }

    pub fn update_raw(&mut self, price: f64) -> (f64, f64) {
        self.buf.push(price);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        // Highpass filter component
        let alpha1 = (1.0 - (2.0 * PI / (self.period as f64)).cos()) / (2.0 * PI / (self.period as f64)).sin();
        let hp = 0.5 * (1.0 + alpha1) * (price - self.buf.get_back(1).unwrap_or(price)) + alpha1 * self.prev_hp;
        self.prev_hp = hp;

        // Smooth wave calculation
        let wave = 0.5 * (hp + self.prev_hp2);
        self.prev_hp2 = hp;

        // Approximate 45-degree advance
        let lead = 0.707 * wave + 0.707 * self.prev_wave;
        self.prev_wave = wave;

        self.value = wave;
        self.lead_sine = lead;

        (self.value, self.lead_sine)
    }
}

impl Display for EvenBetterSinewave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EBSW({})", self.period)
    }
}

impl Indicator for EvenBetterSinewave {
    fn name(&self) -> &str {
        "EvenBetterSinewave"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.value = f64::NAN;
        self.lead_sine = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.buf.clear();
        self.prev_hp = 0.0;
        self.prev_hp2 = 0.0;
        self.prev_filt = 0.0;
        self.prev_wave = 0.0;
    }
}

impl ValueIndicator for EvenBetterSinewave {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        let (w, _) = self.update_raw(val);
        w
    }
}
pub type EBSW = EvenBetterSinewave;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
