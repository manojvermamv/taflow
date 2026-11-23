use std::fmt::Display;

use crate::average::sma::SimpleMovingAverage;
use crate::average::wma::WeightedMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::momentum::rsi::RelativeStrengthIndex;

pub mod advanced;
pub use advanced::*;

// =========================================================================
// 1. Connors RSI (CRSI)
// =========================================================================

#[derive(Debug, Clone)]
pub struct ConnorsRsi {
    pub rsi_period: usize,
    pub streak_period: usize,
    pub rank_period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    price_rsi: RelativeStrengthIndex,
    streak_rsi: RelativeStrengthIndex,
    return_buffer: RingBuffer<f64>,
    prev_price: f64,
    current_streak: f64,
}

impl ConnorsRsi {
    /// Connors' price RSI period.
    pub const DEFAULT_RSI_PERIOD: usize = 3;
    /// Connors' streak RSI period.
    pub const DEFAULT_STREAK_PERIOD: usize = 2;
    /// Connors' percent-rank lookback.
    pub const DEFAULT_RANK_PERIOD: usize = 100;

    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `rsi_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `streak_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `rank_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(rsi_period: usize, streak_period: usize, rank_period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("rsi_period", rsi_period, 1)?;
        crate::core::validate::check_period("streak_period", streak_period, 1)?;
        crate::core::validate::check_period("rank_period", rank_period, 1)?;
        Self::new(rsi_period, streak_period, rank_period)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// Same as [`Self::new_checked`] for valid input; errors may use `CalculationError`
    /// and there is no upper limit on periods.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(
        rsi_period: usize,
        streak_period: usize,
        rank_period: usize,
    ) -> IndicatorResult<Self> {
        if rank_period == 0 {
            // Previously reached RingBuffer::new(0) and panicked.
            return Err(IndicatorError::InvalidPeriod { period: 0, max: crate::core::validate::MAX_PERIOD });
        }
        Ok(Self {
            rsi_period,
            streak_period,
            rank_period,
            value: f64::NAN,
            count: 0,
            initialized: false,
            price_rsi: RelativeStrengthIndex::new_checked(rsi_period)?,
            streak_rsi: RelativeStrengthIndex::new_checked(streak_period)?,
            return_buffer: RingBuffer::new(rank_period),
            prev_price: f64::NAN,
            current_streak: 0.0,
        })
    }

    pub fn update_raw(&mut self, price: f64) -> f64 {
        self.count += 1;
        let p_rsi = self.price_rsi.update_raw(price);

        if self.prev_price.is_nan() {
            self.prev_price = price;
            return f64::NAN;
        }

        // 1. Calculate streak
        if price > self.prev_price {
            self.current_streak = if self.current_streak < 0.0 {
                1.0
            } else {
                self.current_streak + 1.0
            };
        } else if price < self.prev_price {
            self.current_streak = if self.current_streak > 0.0 {
                -1.0
            } else {
                self.current_streak - 1.0
            };
        } else {
            self.current_streak = 0.0;
        }
        let s_rsi = self.streak_rsi.update_raw(self.current_streak);

        // 2. Calculate 1-bar return and percent rank
        let ret = (price - self.prev_price) / self.prev_price.max(1e-12);
        self.prev_price = price;
        self.return_buffer.push(ret);

        let mut rank = 0.0;
        let buf_len = self.return_buffer.len();
        if buf_len > 0 {
            let mut count_below = 0;
            for i in 0..buf_len {
                if self.return_buffer[i] < ret {
                    count_below += 1;
                }
            }
            rank = (count_below as f64) * 100.0 / (buf_len as f64);
        }

        if self.price_rsi.initialized()
            && self.streak_rsi.initialized()
            && self.return_buffer.is_full()
        {
            self.initialized = true;
            self.value = (p_rsi + s_rsi + rank) / 3.0;
        } else {
            self.value = (p_rsi + s_rsi + rank) / 3.0;
        }

        self.value
    }
}

impl Display for ConnorsRsi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CRSI({}, {}, {})",
            self.rsi_period, self.streak_period, self.rank_period
        )
    }
}

impl Indicator for ConnorsRsi {
    fn name(&self) -> &str {
        "ConnorsRsi"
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
        self.price_rsi.reset();
        self.streak_rsi.reset();
        self.return_buffer.clear();
        self.prev_price = f64::NAN;
        self.current_streak = 0.0;
    }
}

impl ValueIndicator for ConnorsRsi {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type CRSI = ConnorsRsi;

// =========================================================================
// 2. Awesome Oscillator (AO)
// =========================================================================

#[derive(Debug, Clone)]
pub struct AwesomeOscillator {
    pub fast_period: usize,
    pub slow_period: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    fast_sma: SimpleMovingAverage,
    slow_sma: SimpleMovingAverage,
}

impl AwesomeOscillator {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `fast_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `slow_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `fast_period >= slow_period`.
    pub fn new_checked(fast_period: usize, slow_period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("fast_period", fast_period, 1)?;
        crate::core::validate::check_period("slow_period", slow_period, 1)?;
        if fast_period >= slow_period {
            return Err(IndicatorError::InvalidParameter {
                name: "fast_period",
                value: fast_period as f64,
                reason: "must be < slow_period",
            });
        }
        Self::new(fast_period, slow_period)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `fast_period == 0` is replaced by `5` and `slow_period == 0` by `34`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(fast_period: usize, slow_period: usize) -> IndicatorResult<Self> {
        let f = if fast_period == 0 { 5 } else { fast_period };
        let s = if slow_period == 0 { 34 } else { slow_period };
        Ok(Self {
            fast_period: f,
            slow_period: s,
            value: f64::NAN,
            count: 0,
            initialized: false,
            fast_sma: SimpleMovingAverage::new_checked(f)?,
            slow_sma: SimpleMovingAverage::new_checked(s)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        let median = (bar.high + bar.low) / 2.0;
        let fast = self.fast_sma.update_raw(median);
        let slow = self.slow_sma.update_raw(median);
        self.count += 1;

        if self.slow_sma.initialized() {
            self.initialized = true;
            self.value = fast - slow;
        } else {
            self.value = fast - slow;
        }
        self.value
    }
}

impl Display for AwesomeOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AO({}, {})", self.fast_period, self.slow_period)
    }
}

impl Indicator for AwesomeOscillator {
    fn name(&self) -> &str {
        "AwesomeOscillator"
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
        self.fast_sma.reset();
        self.slow_sma.reset();
    }
}

impl ValueIndicator for AwesomeOscillator {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        let fast = self.fast_sma.update_raw(val);
        let slow = self.slow_sma.update_raw(val);
        self.count += 1;
        self.initialized = self.slow_sma.initialized();
        self.value = fast - slow;
        self.value
    }
}
pub type AO = AwesomeOscillator;

// =========================================================================
// 3. Accelerator Oscillator (AC)
// =========================================================================

#[derive(Debug, Clone)]
pub struct AcceleratorOscillator {
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    ao: AwesomeOscillator,
    ao_sma: SimpleMovingAverage,
}

impl AcceleratorOscillator {
    pub fn new() -> IndicatorResult<Self> {
        Ok(Self {
            value: f64::NAN,
            count: 0,
            initialized: false,
            ao: AwesomeOscillator::new(5, 34)?,
            ao_sma: SimpleMovingAverage::new_checked(5)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> f64 {
        let ao_val = self.ao.update_bar(bar);
        let ao_smooth = self.ao_sma.update_raw(ao_val);
        self.count += 1;

        if self.ao.initialized() && self.ao_sma.initialized() {
            self.initialized = true;
            self.value = ao_val - ao_smooth;
        } else {
            self.value = ao_val - ao_smooth;
        }
        self.value
    }

    pub fn value(&self) -> f64 {
        self.value
    }
}

impl Display for AcceleratorOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AC")
    }
}

impl Indicator for AcceleratorOscillator {
    fn name(&self) -> &str {
        "AcceleratorOscillator"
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
        self.ao.reset();
        self.ao_sma.reset();
    }
}
pub type AC = AcceleratorOscillator;

// =========================================================================
// 4. Coppock Curve (COPPOCK)
// =========================================================================

#[derive(Debug, Clone)]
pub struct CoppockCurve {
    pub wma_period: usize,
    pub fast_roc: usize,
    pub slow_roc: usize,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    wma: WeightedMovingAverage,
    buf: RingBuffer<f64>,
}

impl CoppockCurve {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `wma_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `fast_roc` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `slow_roc` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(wma_period: usize, fast_roc: usize, slow_roc: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("wma_period", wma_period, 1)?;
        crate::core::validate::check_period("fast_roc", fast_roc, 1)?;
        crate::core::validate::check_period("slow_roc", slow_roc, 1)?;
        Self::new(wma_period, fast_roc, slow_roc)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// Same as [`Self::new_checked`] for valid input; errors may use `CalculationError`
    /// and there is no upper limit on periods.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(wma_period: usize, fast_roc: usize, slow_roc: usize) -> IndicatorResult<Self> {
        let max_p = fast_roc.max(slow_roc);
        Ok(Self {
            wma_period,
            fast_roc,
            slow_roc,
            value: f64::NAN,
            count: 0,
            initialized: false,
            wma: WeightedMovingAverage::new_checked(wma_period)?,
            buf: RingBuffer::new(max_p + 1),
        })
    }

    pub fn update_raw(&mut self, price: f64) -> f64 {
        self.buf.push(price);
        self.count += 1;

        let len = self.buf.len();
        let roc1 = if len > self.fast_roc {
            let past = self.buf[self.fast_roc];
            100.0 * (price - past) / past.max(1e-12)
        } else {
            0.0
        };

        let roc2 = if len > self.slow_roc {
            let past = self.buf[self.slow_roc];
            100.0 * (price - past) / past.max(1e-12)
        } else {
            0.0
        };

        let sum_roc = roc1 + roc2;
        self.value = self.wma.update_raw(sum_roc);
        self.initialized = self.wma.initialized() && len > self.slow_roc;
        self.value
    }
}

impl Display for CoppockCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CoppockCurve({}, {}, {})",
            self.wma_period, self.fast_roc, self.slow_roc
        )
    }
}

impl Indicator for CoppockCurve {
    fn name(&self) -> &str {
        "CoppockCurve"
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
        self.wma.reset();
        self.buf.clear();
    }
}

impl ValueIndicator for CoppockCurve {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}
pub type Coppock = CoppockCurve;

// =========================================================================
// 5. Fisher Transform
// =========================================================================

#[derive(Debug, Clone)]
pub struct FisherTransform {
    pub period: usize,
    pub value: f64,
    pub trigger: f64,
    pub count: usize,
    pub initialized: bool,
    buf: RingBuffer<f64>,
    prev_val: f64,
    prev_fisher: f64,
}

impl FisherTransform {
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
            prev_val: 0.0,
            prev_fisher: 0.0,
        })
    }

    pub fn update_raw(&mut self, price: f64) -> (f64, f64) {
        self.buf.push(price);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let mut min = price;
        let mut max = price;
        for i in 0..self.buf.len() {
            let v = self.buf[i];
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }

        let denom = (max - min).max(1e-12);
        let raw_val = 0.33 * 2.0 * ((price - min) / denom - 0.5) + 0.67 * self.prev_val;
        let clamped = raw_val.clamp(-0.999, 0.999);
        self.prev_val = clamped;

        let fisher = 0.5 * ((1.0 + clamped) / (1.0 - clamped)).ln() + 0.5 * self.prev_fisher;
        self.trigger = self.prev_fisher;
        self.prev_fisher = fisher;
        self.value = fisher;

        (self.value, self.trigger)
    }
}

impl Display for FisherTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FisherTransform({})", self.period)
    }
}

impl Indicator for FisherTransform {
    fn name(&self) -> &str {
        "FisherTransform"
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
        self.prev_val = 0.0;
        self.prev_fisher = 0.0;
    }
}

impl ValueIndicator for FisherTransform {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        let (f, _) = self.update_raw(val);
        f
    }
}

impl Default for ConnorsRsi {
    /// Textbook settings: `ConnorsRsi(3, 2, 100)`.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_RSI_PERIOD, Self::DEFAULT_STREAK_PERIOD, Self::DEFAULT_RANK_PERIOD).expect("default parameters are valid")
    }
}

impl Default for AcceleratorOscillator {
    /// Same as `new()`, which has no parameters.
    fn default() -> Self {
        Self::new().expect("no parameters to validate")
    }
}

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
