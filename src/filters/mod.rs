use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

// =========================================================================
// 1. Ehlers 2-Pole Super Smoother Filter (SSF2)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct EhlersSuperSmoother {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    c1: f64,
    c2: f64,
    c3: f64,
    prev_x: f64,
    prev_s1: f64,
    prev_s2: f64,
}

impl EhlersSuperSmoother {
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
        let p = period as f64;
        let a1 = (-std::f64::consts::SQRT_2 * PI / p).exp();
        let b1 = 2.0 * a1 * (std::f64::consts::SQRT_2 * PI / p).cos();
        let c2 = b1;
        let c3 = -a1 * a1;
        let c1 = 1.0 - c2 - c3;

        Ok(Self {
            period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            c1,
            c2,
            c3,
            prev_x: 0.0,
            prev_s1: 0.0,
            prev_s2: 0.0,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.count += 1;
        if self.count == 1 {
            self.prev_x = val;
            self.prev_s1 = val;
            self.prev_s2 = val;
            self.value = val;
            return self.value;
        }

        self.initialized = true;
        let ssf = self.c1 * 0.5 * (val + self.prev_x) + self.c2 * self.prev_s1 + self.c3 * self.prev_s2;
        self.prev_s2 = self.prev_s1;
        self.prev_s1 = ssf;
        self.prev_x = val;
        self.value = ssf;
        self.value
    }
}

impl Display for EhlersSuperSmoother {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SuperSmoother({})", self.period)
    }
}

impl Indicator for EhlersSuperSmoother {
    fn name(&self) -> &str {
        "EhlersSuperSmoother"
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
        self.prev_x = 0.0;
        self.prev_s1 = 0.0;
        self.prev_s2 = 0.0;
    }
}

impl ValueIndicator for EhlersSuperSmoother {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type SSF = EhlersSuperSmoother;

// =========================================================================
// 2. Ehlers 2-Pole Butterworth Filter (BUTTER2)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct EhlersButterworth2Pole {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    c1: f64,
    c2: f64,
    c3: f64,
    prev_x1: f64,
    prev_x2: f64,
    prev_y1: f64,
    prev_y2: f64,
}

impl EhlersButterworth2Pole {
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
        let p = period as f64;
        let a1 = (-PI / p).exp();
        let b1 = 2.0 * a1 * (PI / p).cos();
        let c2 = b1;
        let c3 = -a1 * a1;
        let c1 = (1.0 - b1 + a1 * a1) / 4.0;

        Ok(Self {
            period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            c1,
            c2,
            c3,
            prev_x1: 0.0,
            prev_x2: 0.0,
            prev_y1: 0.0,
            prev_y2: 0.0,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.count += 1;
        if self.count == 1 {
            self.prev_x1 = val;
            self.prev_x2 = val;
            self.prev_y1 = val;
            self.prev_y2 = val;
            self.value = val;
            return self.value;
        }

        self.initialized = true;
        let y = self.c1 * (val + 2.0 * self.prev_x1 + self.prev_x2)
            + self.c2 * self.prev_y1
            + self.c3 * self.prev_y2;

        self.prev_x2 = self.prev_x1;
        self.prev_x1 = val;
        self.prev_y2 = self.prev_y1;
        self.prev_y1 = y;
        self.value = y;
        self.value
    }
}

impl Display for EhlersButterworth2Pole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Butterworth2Pole({})", self.period)
    }
}

impl Indicator for EhlersButterworth2Pole {
    fn name(&self) -> &str {
        "EhlersButterworth2Pole"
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
        self.prev_x1 = 0.0;
        self.prev_x2 = 0.0;
        self.prev_y1 = 0.0;
        self.prev_y2 = 0.0;
    }
}

impl ValueIndicator for EhlersButterworth2Pole {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type Butterworth = EhlersButterworth2Pole;

// =========================================================================
// 3. Ehlers 4-Element Laguerre Filter (LAGUERRE)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct EhlersLaguerreFilter {
    pub gamma: f64,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    l0: f64,
    l1: f64,
    l2: f64,
    l3: f64,
}

impl EhlersLaguerreFilter {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `gamma` is not finite or outside `0.01..=0.99`.
    pub fn new_checked(gamma: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_range("gamma", gamma, 0.01, 0.99, "must be within 0.01..=0.99")?;
        Self::new(gamma)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `gamma` is clamped to `0.01..=0.99`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(gamma: f64) -> IndicatorResult<Self> {
        let g = gamma.clamp(0.01, 0.99);
        Ok(Self {
            gamma: g,
            value: f64::NAN,
            count: 0,
            initialized: false,
            l0: 0.0,
            l1: 0.0,
            l2: 0.0,
            l3: 0.0,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.count += 1;
        if self.count == 1 {
            self.l0 = val;
            self.l1 = val;
            self.l2 = val;
            self.l3 = val;
            self.value = val;
            return self.value;
        }

        self.initialized = true;
        let g = self.gamma;
        let prev_l0 = self.l0;
        let prev_l1 = self.l1;
        let prev_l2 = self.l2;
        let prev_l3 = self.l3;

        self.l0 = (1.0 - g) * val + g * prev_l0;
        self.l1 = -g * self.l0 + prev_l0 + g * prev_l1;
        self.l2 = -g * self.l1 + prev_l1 + g * prev_l2;
        self.l3 = -g * self.l2 + prev_l2 + g * prev_l3;

        self.value = (self.l0 + 2.0 * self.l1 + 2.0 * self.l2 + self.l3) / 6.0;
        self.value
    }
}

impl Display for EhlersLaguerreFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LaguerreFilter(gamma={:.2})", self.gamma)
    }
}

impl Indicator for EhlersLaguerreFilter {
    fn name(&self) -> &str {
        "EhlersLaguerreFilter"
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
        self.l0 = 0.0;
        self.l1 = 0.0;
        self.l2 = 0.0;
        self.l3 = 0.0;
    }
}

impl ValueIndicator for EhlersLaguerreFilter {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type Laguerre = EhlersLaguerreFilter;

// =========================================================================
// 4. 1D Scalar Kalman Filter (KALMAN)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct KalmanFilter {
    pub q: f64, // Process noise covariance
    pub r: f64, // Measurement noise covariance
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    p_estimate: f64, // Error covariance
}

impl KalmanFilter {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `q` is not finite or not > 0 (NaN included).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `r` is not finite or not > 0 (NaN included).
    pub fn new_checked(q: f64, r: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_positive("q", q)?;
        crate::core::validate::check_positive("r", r)?;
        Self::new(q, r)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `q <= 0` is replaced by `1.0` and `r <= 0` by `10.0`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(q: f64, r: f64) -> IndicatorResult<Self> {
        let q = if q <= 0.0 { 1.0 } else { q };
        let r = if r <= 0.0 { 10.0 } else { r };
        Ok(Self {
            q,
            r,
            value: f64::NAN,
            count: 0,
            initialized: false,
            p_estimate: 1.0,
        })
    }

    pub fn update_raw(&mut self, measurement: f64) -> f64 {
        self.count += 1;
        if self.count == 1 || self.value.is_nan() {
            self.value = measurement;
            self.p_estimate = self.r;
            return self.value;
        }

        self.initialized = true;
        // Prediction step
        let p_prior = self.p_estimate + self.q;

        // Kalman gain
        let k = p_prior / (p_prior + self.r);

        // Update estimate with measurement
        self.value = self.value + k * (measurement - self.value);

        // Update error covariance
        self.p_estimate = (1.0 - k) * p_prior;

        self.value
    }
}

impl Display for KalmanFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KalmanFilter(q={:.2}, r={:.2})", self.q, self.r)
    }
}

impl Indicator for KalmanFilter {
    fn name(&self) -> &str {
        "KalmanFilter"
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
        self.p_estimate = 1.0;
    }
}

impl ValueIndicator for KalmanFilter {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type Kalman = KalmanFilter;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
