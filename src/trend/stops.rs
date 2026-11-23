use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::volatility::atr::AverageTrueRange;

/// Chandelier Exit Indicator
///
/// Designed by Chuck LeBeau:
/// - Long Stop: Highest High over `period` - `multiplier` * ATR(`period`)
/// - Short Stop: Lowest Low over `period` + `multiplier` * ATR(`period`)
#[derive(Debug, Clone)]
pub struct ChandelierExit {
    period: usize,
    multiplier: f64,
    atr: AverageTrueRange,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    long_stop: f64,
    short_stop: f64,
    count: usize,
}

impl ChandelierExit {
    pub const DEFAULT_PERIOD: usize = 22;
    pub const DEFAULT_MULTIPLIER: f64 = 3.0;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, multiplier: f64) -> Self {
        Self::new_checked(period, multiplier).expect("Invalid ChandelierExit parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize, multiplier: f64) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "Period must be greater than 0".to_string(),
            ));
        }
        if multiplier <= 0.0 {
            return Err(IndicatorError::CalculationError(
                "Multiplier must be positive".to_string(),
            ));
        }

        Ok(Self {
            period,
            multiplier,
            atr: AverageTrueRange::new_checked(period)?,
            high_buf: RingBuffer::new(period),
            low_buf: RingBuffer::new(period),
            long_stop: f64::NAN,
            short_stop: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn long_stop(&self) -> f64 {
        self.long_stop
    }

    #[inline]
    pub fn short_stop(&self) -> f64 {
        self.short_stop
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        if !high.is_finite() || !low.is_finite() || !close.is_finite() {
            return (self.long_stop, self.short_stop);
        }

        self.count += 1;
        self.high_buf.push(high);
        self.low_buf.push(low);
        let bar = Bar::new(close, high, low, close, 0.0);
        self.atr.update_bar(&bar);

        if self.count >= self.period {
            let hh = self.high_buf.iter().fold(f64::NEG_INFINITY, f64::max);
            let ll = self.low_buf.iter().fold(f64::INFINITY, f64::min);
            let atr_val = ValueIndicator::value(&self.atr);
            self.long_stop = hh - atr_val * self.multiplier;
            self.short_stop = ll + atr_val * self.multiplier;
        }

        (self.long_stop, self.short_stop)
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        close: &[f64],
        period: usize,
        multiplier: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = high.len().min(low.len()).min(close.len());
        let mut ce = Self::new_checked(period, multiplier)?;
        let mut long_out = Vec::with_capacity(n);
        let mut short_out = Vec::with_capacity(n);

        for i in 0..n {
            let (l, s) = ce.update(high[i], low[i], close[i]);
            long_out.push(l);
            short_out.push(s);
        }

        Ok((long_out, short_out))
    }
}

impl Indicator for ChandelierExit {
    fn name(&self) -> &str {
        "ChandelierExit"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.atr.reset();
        self.high_buf.clear();
        self.low_buf.clear();
        self.long_stop = f64::NAN;
        self.short_stop = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for ChandelierExit {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low, bar.close);
    }
}

impl Display for ChandelierExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChandelierExit({}, mult={})", self.period, self.multiplier)
    }
}

/// Chande Kroll Stop (`ckstop`)
///
/// Designed by Tushar Chande and Stanley Kroll:
/// 1. Preliminary High Stop = Highest(High, p) - x * ATR(p)
/// 2. Preliminary Low Stop = Lowest(Low, p) + x * ATR(p)
/// 3. Long Stop = Highest(Preliminary High Stop, q)
/// 4. Short Stop = Lowest(Preliminary Low Stop, q)
#[derive(Debug, Clone)]
pub struct ChandeKrollStop {
    p: usize,
    x: f64,
    q: usize,
    atr: AverageTrueRange,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    first_high_stops: RingBuffer<f64>,
    first_low_stops: RingBuffer<f64>,
    long_stop: f64,
    short_stop: f64,
    count: usize,
}

impl ChandeKrollStop {
    pub const DEFAULT_P: usize = 10;
    pub const DEFAULT_X: f64 = 1.0;
    pub const DEFAULT_Q: usize = 9;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(p: usize, x: f64, q: usize) -> Self {
        Self::new_checked(p, x, q).expect("Invalid ChandeKrollStop parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_P, Self::DEFAULT_X, Self::DEFAULT_Q)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(p: usize, x: f64, q: usize) -> IndicatorResult<Self> {
        if p == 0 || q == 0 {
            return Err(IndicatorError::CalculationError(
                "p and q must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            p,
            x,
            q,
            atr: AverageTrueRange::new_checked(p)?,
            high_buf: RingBuffer::new(p),
            low_buf: RingBuffer::new(p),
            first_high_stops: RingBuffer::new(q),
            first_low_stops: RingBuffer::new(q),
            long_stop: f64::NAN,
            short_stop: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn long_stop(&self) -> f64 {
        self.long_stop
    }

    #[inline]
    pub fn short_stop(&self) -> f64 {
        self.short_stop
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        if !high.is_finite() || !low.is_finite() || !close.is_finite() {
            return (self.long_stop, self.short_stop);
        }

        self.count += 1;
        self.high_buf.push(high);
        self.low_buf.push(low);
        let bar = Bar::new(close, high, low, close, 0.0);
        self.atr.update_bar(&bar);

        if self.count >= self.p {
            let hh = self.high_buf.iter().fold(f64::NEG_INFINITY, f64::max);
            let ll = self.low_buf.iter().fold(f64::INFINITY, f64::min);
            let atr_val = ValueIndicator::value(&self.atr);
            let fhs = hh - self.x * atr_val;
            let fls = ll + self.x * atr_val;
            self.first_high_stops.push(fhs);
            self.first_low_stops.push(fls);

            if self.first_high_stops.len() >= self.q {
                self.long_stop = self.first_high_stops.iter().fold(f64::NEG_INFINITY, f64::max);
                self.short_stop = self.first_low_stops.iter().fold(f64::INFINITY, f64::min);
            }
        }

        (self.long_stop, self.short_stop)
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        close: &[f64],
        p: usize,
        x: f64,
        q: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = high.len().min(low.len()).min(close.len());
        let mut cks = Self::new_checked(p, x, q)?;
        let mut long_out = Vec::with_capacity(n);
        let mut short_out = Vec::with_capacity(n);

        for i in 0..n {
            let (l, s) = cks.update(high[i], low[i], close[i]);
            long_out.push(l);
            short_out.push(s);
        }

        Ok((long_out, short_out))
    }
}

impl Indicator for ChandeKrollStop {
    fn name(&self) -> &str {
        "ChandeKrollStop"
    }

    fn initialized(&self) -> bool {
        self.count >= self.p + self.q - 1
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.atr.reset();
        self.high_buf.clear();
        self.low_buf.clear();
        self.first_high_stops.clear();
        self.first_low_stops.clear();
        self.long_stop = f64::NAN;
        self.short_stop = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for ChandeKrollStop {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low, bar.close);
    }
}

impl Display for ChandeKrollStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChandeKrollStop(p={}, x={}, q={})", self.p, self.x, self.q)
    }
}

impl Default for ChandelierExit {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for ChandeKrollStop {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}
