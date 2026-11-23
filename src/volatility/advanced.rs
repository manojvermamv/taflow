use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

// =========================================================================
// 1. Choppiness Index (CHOP)
// =========================================================================

#[derive(Debug, Clone)]
pub struct ChoppinessIndex {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    atr_buf: RingBuffer<f64>,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    prev_close: f64,
}

impl ChoppinessIndex {
    /// Standard lookback.
    pub const DEFAULT_PERIOD: usize = 14;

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
            count: 0,
            initialized: false,
            atr_buf: RingBuffer::new(period),
            high_buf: RingBuffer::new(period),
            low_buf: RingBuffer::new(period),
            prev_close: f64::NAN,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        let tr = if self.prev_close.is_nan() {
            bar.high - bar.low
        } else {
            let hl = bar.high - bar.low;
            let hc = (bar.high - self.prev_close).abs();
            let lc = (bar.low - self.prev_close).abs();
            hl.max(hc).max(lc)
        };
        self.prev_close = bar.close;

        self.atr_buf.push(tr);
        self.high_buf.push(bar.high);
        self.low_buf.push(bar.low);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.high_buf.len();
        if len < 2 {
            self.value = 50.0;
            return self.value;
        }

        let mut max_h = self.high_buf[0];
        let mut min_l = self.low_buf[0];
        let mut sum_tr = 0.0;
        for i in 0..len {
            if self.high_buf[i] > max_h {
                max_h = self.high_buf[i];
            }
            if self.low_buf[i] < min_l {
                min_l = self.low_buf[i];
            }
            sum_tr += self.atr_buf[i];
        }

        let range = (max_h - min_l).max(1e-12);
        let ratio: f64 = (sum_tr / range).max(1e-12);
        let chop = 100.0 * ratio.log10() / (self.period as f64).log10();
        self.value = chop.clamp(0.0, 100.0);
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

impl Display for ChoppinessIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CHOP({})", self.period)
    }
}

impl Indicator for ChoppinessIndex {
    fn name(&self) -> &str {
        "ChoppinessIndex"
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
        self.atr_buf.clear();
        self.high_buf.clear();
        self.low_buf.clear();
        self.prev_close = f64::NAN;
    }
}

impl BarIndicator for ChoppinessIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_bar(bar);
    }
}
pub type CHOP = ChoppinessIndex;

// =========================================================================
// 2. Parkinson Volatility (PV)
// =========================================================================

#[derive(Debug, Clone)]
pub struct ParkinsonVolatility {
    pub period: usize,
    pub annual_days: f64,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl ParkinsonVolatility {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) / [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period` is 0, below 2, or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `annual_days` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, annual_days: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 2)?;
        crate::core::validate::check_positive("annual_days", annual_days)?;
        Self::new(period, annual_days)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `annual_days <= 0` is replaced by `252.0`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, annual_days: f64) -> IndicatorResult<Self> {
        if period < 2 {
            return Err(IndicatorError::CalculationError("Period must be >= 2".into()));
        }
        let days = if annual_days <= 0.0 { 252.0 } else { annual_days };
        Ok(Self {
            period,
            annual_days: days,
            value: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(period),
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        let ratio = (bar.high / bar.low.max(1e-12)).max(1.0);
        let log_hl = ratio.ln();
        let log_hl_sq = log_hl * log_hl;

        self.buf.push(log_hl_sq);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        if len == 0 {
            self.value = 0.0;
            return self.value;
        }

        let mut sum = 0.0;
        for i in 0..len {
            sum += self.buf[i];
        }

        let factor = 1.0 / (4.0 * std::f64::consts::LN_2 * (len as f64));
        self.value = (factor * sum).sqrt() * self.annual_days.sqrt();
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

impl Display for ParkinsonVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ParkinsonVolatility({})", self.period)
    }
}

impl Indicator for ParkinsonVolatility {
    fn name(&self) -> &str {
        "ParkinsonVolatility"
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
pub type PV = ParkinsonVolatility;

// =========================================================================
// 3. Historical Volatility (HV)
// =========================================================================

#[derive(Debug, Clone)]
pub struct HistoricalVolatility {
    pub period: usize,
    pub annual_days: f64,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
    prev_close: f64,
}

impl HistoricalVolatility {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) / [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period` is 0, below 2, or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `annual_days` is not finite or not > 0 (NaN included).
    pub fn new_checked(period: usize, annual_days: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 2)?;
        crate::core::validate::check_positive("annual_days", annual_days)?;
        Self::new(period, annual_days)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `annual_days <= 0` is replaced by `252.0`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, annual_days: f64) -> IndicatorResult<Self> {
        if period < 2 {
            return Err(IndicatorError::CalculationError("Period must be >= 2".into()));
        }
        let days = if annual_days <= 0.0 { 252.0 } else { annual_days };
        Ok(Self {
            period,
            annual_days: days,
            value: f64::NAN,
            count: 0,
            initialized: false,
            buf: RingBuffer::new(period),
            prev_close: f64::NAN,
        })
    }

    pub fn update_raw(&mut self, close: f64) -> f64 {
        if self.prev_close.is_nan() {
            self.prev_close = close;
            return f64::NAN;
        }

        let ret = (close / self.prev_close.max(1e-12)).ln();
        self.prev_close = close;
        self.buf.push(ret);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        if len < 2 {
            self.value = 0.0;
            return self.value;
        }

        let mean: f64 = (0..len).map(|i| self.buf[i]).sum::<f64>() / (len as f64);
        let variance: f64 = (0..len)
            .map(|i| {
                let diff = self.buf[i] - mean;
                diff * diff
            })
            .sum::<f64>()
            / ((len - 1) as f64);

        self.value = variance.sqrt() * self.annual_days.sqrt();
        self.value
    }
}

impl Display for HistoricalVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HistoricalVolatility({})", self.period)
    }
}

impl Indicator for HistoricalVolatility {
    fn name(&self) -> &str {
        "HistoricalVolatility"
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
        self.prev_close = f64::NAN;
    }
}

impl ValueIndicator for HistoricalVolatility {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type HV = HistoricalVolatility;

// =========================================================================
// 4. Ulcer Index (UI)
// =========================================================================

#[derive(Debug, Clone)]
pub struct UlcerIndex {
    pub period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
}

impl UlcerIndex {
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
            count: 0,
            initialized: false,
            buf: RingBuffer::new(period),
        })
    }

    pub fn update_raw(&mut self, price: f64) -> f64 {
        self.buf.push(price);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        if len < 2 {
            self.value = 0.0;
            return self.value;
        }

        let max_price = (0..len).fold(price, |m, i| m.max(self.buf[i]));
        let sum_dd_sq: f64 = (0..len)
            .map(|i| {
                let dd = 100.0 * (self.buf[i] - max_price) / max_price.max(1e-12);
                dd * dd
            })
            .sum();

        self.value = (sum_dd_sq / (len as f64)).sqrt();
        self.value
    }
}

impl Display for UlcerIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UlcerIndex({})", self.period)
    }
}

impl Indicator for UlcerIndex {
    fn name(&self) -> &str {
        "UlcerIndex"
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

impl ValueIndicator for UlcerIndex {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type UI = UlcerIndex;

impl Default for ChoppinessIndex {
    /// Textbook settings: `CHOP(14)`.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}
