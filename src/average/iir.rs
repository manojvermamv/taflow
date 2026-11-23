use std::fmt::Display;

use crate::average::ema::ExponentialMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType};

// =========================================================================
// 1. Double Exponential Moving Average (DEMA)
// =========================================================================

#[derive(Debug, Clone)]
pub struct DoubleExponentialMovingAverage {
    pub period: usize,
    pub price_type: PriceType,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    ema1: ExponentialMovingAverage,
    ema2: ExponentialMovingAverage,
}

impl DoubleExponentialMovingAverage {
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
        let ema1 = ExponentialMovingAverage::new_checked(period)?;
        let ema2 = ExponentialMovingAverage::new_checked(period)?;
        Ok(Self {
            period,
            price_type: PriceType::Close,
            value: f64::NAN,
            count: 0,
            initialized: false,
            ema1,
            ema2,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        let e1 = self.ema1.update_raw(val);
        let e2 = self.ema2.update_raw(e1);
        self.count += 1;

        if self.ema2.initialized() {
            self.initialized = true;
            self.value = 2.0 * e1 - e2;
        } else {
            self.value = e1;
        }
        self.value
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        self.update_raw(bar.close)
    }
}

impl Display for DoubleExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DEMA({})", self.period)
    }
}

impl Indicator for DoubleExponentialMovingAverage {
    fn name(&self) -> &str {
        "DoubleExponentialMovingAverage"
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
        self.ema1.reset();
        self.ema2.reset();
    }
}

impl ValueIndicator for DoubleExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for DoubleExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }
    fn count(&self) -> usize {
        self.count
    }
}
pub type DEMA = DoubleExponentialMovingAverage;

// =========================================================================
// 2. Triple Exponential Moving Average (TEMA)
// =========================================================================

#[derive(Debug, Clone)]
pub struct TripleExponentialMovingAverage {
    pub period: usize,
    pub price_type: PriceType,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    ema1: ExponentialMovingAverage,
    ema2: ExponentialMovingAverage,
    ema3: ExponentialMovingAverage,
}

impl TripleExponentialMovingAverage {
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
        let ema1 = ExponentialMovingAverage::new_checked(period)?;
        let ema2 = ExponentialMovingAverage::new_checked(period)?;
        let ema3 = ExponentialMovingAverage::new_checked(period)?;
        Ok(Self {
            period,
            price_type: PriceType::Close,
            value: f64::NAN,
            count: 0,
            initialized: false,
            ema1,
            ema2,
            ema3,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        let e1 = self.ema1.update_raw(val);
        let e2 = self.ema2.update_raw(e1);
        let e3 = self.ema3.update_raw(e2);
        self.count += 1;

        if self.ema3.initialized() {
            self.initialized = true;
            self.value = 3.0 * e1 - 3.0 * e2 + e3;
        } else {
            self.value = e1;
        }
        self.value
    }
}

impl Display for TripleExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TEMA({})", self.period)
    }
}

impl Indicator for TripleExponentialMovingAverage {
    fn name(&self) -> &str {
        "TripleExponentialMovingAverage"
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
        self.ema1.reset();
        self.ema2.reset();
        self.ema3.reset();
    }
}

impl ValueIndicator for TripleExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for TripleExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }
    fn count(&self) -> usize {
        self.count
    }
}
pub type TEMA = TripleExponentialMovingAverage;

// =========================================================================
// 3. Zero-Lag Exponential Moving Average (ZLEMA)
// =========================================================================

#[derive(Debug, Clone)]
pub struct ZeroLagExponentialMovingAverage {
    pub period: usize,
    pub lag: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
    ema: ExponentialMovingAverage,
}

impl ZeroLagExponentialMovingAverage {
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
        let lag = if period > 1 { (period - 1) / 2 } else { 0 };
        let ema = ExponentialMovingAverage::new_checked(period)?;
        Ok(Self {
            period,
            lag,
            value: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(lag + 1),
            ema,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.buf.push(val);
        self.count += 1;

        let lag_val = if self.buf.len() > self.lag {
            self.buf[self.lag]
        } else {
            val
        };

        // Zero-lag transformed data point: 2 * price - price_lag
        let zldata = 2.0 * val - lag_val;
        self.value = self.ema.update_raw(zldata);
        self.initialized = self.ema.initialized();
        self.value
    }
}

impl Display for ZeroLagExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZLEMA({})", self.period)
    }
}

impl Indicator for ZeroLagExponentialMovingAverage {
    fn name(&self) -> &str {
        "ZeroLagExponentialMovingAverage"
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
        self.ema.reset();
    }
}

impl ValueIndicator for ZeroLagExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for ZeroLagExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }
    fn count(&self) -> usize {
        self.count
    }
}
pub type ZLEMA = ZeroLagExponentialMovingAverage;

// =========================================================================
// 4. McGinley Dynamic (MD)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct McGinleyDynamic {
    pub period: usize,
    pub k: f64,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
}

impl McGinleyDynamic {
    /// Common lookback.
    pub const DEFAULT_PERIOD: usize = 14;
    /// McGinley's constant.
    pub const DEFAULT_K: f64 = 0.6;

    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `k` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, k: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_positive("k", k)?;
        Self::new(period, k)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `k <= 0` is replaced by `0.6`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, k: f64) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError("Period cannot be zero".into()));
        }
        Ok(Self {
            period,
            k: if k <= 0.0 { 0.6 } else { k },
            value: f64::NAN,
            count: 0,
            initialized: false,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.count += 1;
        if self.count == 1 || self.value.is_nan() {
            self.value = val;
            return self.value;
        }

        self.initialized = true;
        let prev = self.value;
        let ratio = val / prev.max(1e-12);
        let ratio4 = ratio * ratio * ratio * ratio;
        let denom = (self.k * (self.period as f64) * ratio4).max(1e-6);
        self.value = prev + (val - prev) / denom;
        self.value
    }
}

impl Display for McGinleyDynamic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "McGinleyDynamic({}, k={:.2})", self.period, self.k)
    }
}

impl Indicator for McGinleyDynamic {
    fn name(&self) -> &str {
        "McGinleyDynamic"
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
    }
}

impl ValueIndicator for McGinleyDynamic {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for McGinleyDynamic {
    fn period(&self) -> usize {
        self.period
    }
    fn count(&self) -> usize {
        self.count
    }
}

// =========================================================================
// 5. Tillson T3 Moving Average (T3)
// =========================================================================

#[derive(Debug, Clone)]
pub struct TillsonT3MovingAverage {
    pub period: usize,
    pub volume_factor: f64,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    e1: ExponentialMovingAverage,
    e2: ExponentialMovingAverage,
    e3: ExponentialMovingAverage,
    e4: ExponentialMovingAverage,
    e5: ExponentialMovingAverage,
    e6: ExponentialMovingAverage,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
}

impl TillsonT3MovingAverage {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `volume_factor` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, volume_factor: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_positive("volume_factor", volume_factor)?;
        Self::new(period, volume_factor)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `volume_factor <= 0` is replaced by `0.7`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, volume_factor: f64) -> IndicatorResult<Self> {
        let vf = if volume_factor <= 0.0 { 0.7 } else { volume_factor };
        let b = vf;
        let b2 = b * b;
        let b3 = b2 * b;

        let c1 = -b3;
        let c2 = 3.0 * (b2 + b3);
        let c3 = -6.0 * b2 - 3.0 * (b + b3);
        let c4 = 1.0 + 3.0 * b + b3 + 3.0 * b2;

        Ok(Self {
            period,
            volume_factor: vf,
            value: f64::NAN,
            count: 0,
            initialized: false,
            e1: ExponentialMovingAverage::new_checked(period)?,
            e2: ExponentialMovingAverage::new_checked(period)?,
            e3: ExponentialMovingAverage::new_checked(period)?,
            e4: ExponentialMovingAverage::new_checked(period)?,
            e5: ExponentialMovingAverage::new_checked(period)?,
            e6: ExponentialMovingAverage::new_checked(period)?,
            c1,
            c2,
            c3,
            c4,
        })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        let v1 = self.e1.update_raw(val);
        let v2 = self.e2.update_raw(v1);
        let v3 = self.e3.update_raw(v2);
        let v4 = self.e4.update_raw(v3);
        let v5 = self.e5.update_raw(v4);
        let v6 = self.e6.update_raw(v5);
        self.count += 1;

        if self.e6.initialized() {
            self.initialized = true;
            self.value = self.c1 * v6 + self.c2 * v5 + self.c3 * v4 + self.c4 * v3;
        } else {
            self.value = v1;
        }
        self.value
    }
}

impl Display for TillsonT3MovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "T3({}, vf={:.2})", self.period, self.volume_factor)
    }
}

impl Indicator for TillsonT3MovingAverage {
    fn name(&self) -> &str {
        "TillsonT3MovingAverage"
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
        self.e1.reset();
        self.e2.reset();
        self.e3.reset();
        self.e4.reset();
        self.e5.reset();
        self.e6.reset();
    }
}

impl ValueIndicator for TillsonT3MovingAverage {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for TillsonT3MovingAverage {
    fn period(&self) -> usize {
        self.period
    }
    fn count(&self) -> usize {
        self.count
    }
}
pub type T3 = TillsonT3MovingAverage;

// =========================================================================
// 6. Ehlers Decycler
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone)]
pub struct EhlersDecycler {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    alpha: f64,
    prev_price: f64,
    prev_decycler: f64,
}

impl EhlersDecycler {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) / [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period` is below 5 or so long that the filter coefficient leaves `0.01..=0.99` (about 600).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 5)?;
        let x = 2.0 * std::f64::consts::PI / period as f64;
        let alpha = (x.cos() + x.sin() - 1.0) / x.cos();
        if !(0.01..=0.99).contains(&alpha) {
            return Err(IndicatorError::InvalidParameter {
                name: "period",
                value: period as f64,
                reason: "gives a filter coefficient outside 0.01..=0.99 (use about 5..=600)",
            });
        }
        Self::new(period)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - the filter coefficient is clamped to `0.01..=0.99` (affects periods below 5 and above about 600).
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError("Period cannot be zero".into()));
        }
        let pi = std::f64::consts::PI;
        // Highpass filter cutoff frequency
        let cos_val = (2.0 * pi / (period as f64)).cos();
        let alpha = (cos_val + (2.0 * pi / (period as f64)).sin() - 1.0) / cos_val;

        Ok(Self {
            period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            alpha: alpha.clamp(0.01, 0.99),
            prev_price: 0.0,
            prev_decycler: 0.0,
        })
    }

    pub fn update_raw(&mut self, price: f64) -> f64 {
        self.count += 1;
        if self.count == 1 {
            self.prev_price = price;
            self.prev_decycler = price;
            self.value = price;
            return self.value;
        }

        self.initialized = true;
        // Highpass component: HP = (1 - alpha/2)*(price - prev_price) + (1 - alpha)*prev_HP
        // Decycler = price - HP = (alpha/2)*(price + prev_price) + (1 - alpha)*prev_Decycler
        let half_alpha = self.alpha / 2.0;
        self.value = half_alpha * (price + self.prev_price) + (1.0 - self.alpha) * self.prev_decycler;
        self.prev_price = price;
        self.prev_decycler = self.value;
        self.value
    }
}

impl Display for EhlersDecycler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Decycler({})", self.period)
    }
}

impl Indicator for EhlersDecycler {
    fn name(&self) -> &str {
        "EhlersDecycler"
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
        self.prev_price = 0.0;
        self.prev_decycler = 0.0;
    }
}

impl ValueIndicator for EhlersDecycler {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for EhlersDecycler {
    fn period(&self) -> usize {
        self.period
    }
    fn count(&self) -> usize {
        self.count
    }
}
pub type Decycler = EhlersDecycler;

impl Default for McGinleyDynamic {
    /// Textbook settings: `McGinleyDynamic(14, 0.6)`.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_K).expect("default parameters are valid")
    }
}
