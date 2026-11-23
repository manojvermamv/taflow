use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Aroon Indicator
///
/// Designed by Tushar Chande in 1995:
/// - Aroon Up: measures time elapsed since highest price over `period + 1` window
/// - Aroon Down: measures time elapsed since lowest price over `period + 1` window
#[derive(Debug, Clone)]
pub struct Aroon {
    period: usize,
    lookback: usize,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    aroon_up: f64,
    aroon_down: f64,
    count: usize,
}

impl Aroon {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid Aroon parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "Aroon period must be greater than 0".to_string(),
            ));
        }

        let lookback = period + 1;
        Ok(Self {
            period,
            lookback,
            high_buf: RingBuffer::new(lookback),
            low_buf: RingBuffer::new(lookback),
            aroon_up: f64::NAN,
            aroon_down: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn up(&self) -> f64 {
        self.aroon_up
    }

    #[inline]
    pub fn down(&self) -> f64 {
        self.aroon_down
    }

    pub fn update(&mut self, high: f64, low: f64) -> (f64, f64) {
        if !high.is_finite() || !low.is_finite() {
            return (self.aroon_up, self.aroon_down);
        }

        self.count += 1;
        self.high_buf.push(high);
        self.low_buf.push(low);

        if self.count >= self.lookback {
            let mut hp = 0;
            let mut lp = 0;
            let mut max_h = self.high_buf[0];
            let mut min_l = self.low_buf[0];

            for j in 1..self.lookback {
                let h = self.high_buf[j];
                let l = self.low_buf[j];
                if h > max_h {
                    max_h = h;
                    hp = j;
                }
                if l < min_l {
                    min_l = l;
                    lp = j;
                }
            }

            let p = self.period as f64;
            let periods_since_hh = (self.lookback - 1 - hp) as f64;
            let periods_since_ll = (self.lookback - 1 - lp) as f64;

            self.aroon_up = 100.0 * (p - periods_since_hh) / p;
            self.aroon_down = 100.0 * (p - periods_since_ll) / p;
        }

        (self.aroon_up, self.aroon_down)
    }

    pub fn compute_slice(high: &[f64], low: &[f64], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = high.len().min(low.len());
        let mut aroon = Self::new_checked(period)?;
        let mut up_out = Vec::with_capacity(n);
        let mut down_out = Vec::with_capacity(n);

        for i in 0..n {
            let (u, d) = aroon.update(high[i], low[i]);
            up_out.push(u);
            down_out.push(d);
        }

        Ok((up_out, down_out))
    }
}

impl Indicator for Aroon {
    fn name(&self) -> &str {
        "Aroon"
    }

    fn initialized(&self) -> bool {
        self.count >= self.lookback
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.high_buf.clear();
        self.low_buf.clear();
        self.aroon_up = f64::NAN;
        self.aroon_down = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for Aroon {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low);
    }
}

impl Display for Aroon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Aroon({})", self.period)
    }
}

/// Aroon Oscillator
///
/// Calculated as Aroon Up - Aroon Down.
#[derive(Debug, Clone)]
pub struct AroonOscillator {
    aroon: Aroon,
    value: f64,
}

impl AroonOscillator {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid AroonOscillator parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        let aroon = Aroon::new_checked(period)?;
        Ok(Self {
            aroon,
            value: f64::NAN,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, high: f64, low: f64) -> f64 {
        let (u, d) = self.aroon.update(high, low);
        if u.is_finite() && d.is_finite() {
            self.value = u - d;
        } else {
            self.value = f64::NAN;
        }
        self.value
    }

    pub fn compute_slice(high: &[f64], low: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let n = high.len().min(low.len());
        let mut osc = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            out.push(osc.update(high[i], low[i]));
        }

        Ok(out)
    }
}

impl Indicator for AroonOscillator {
    fn name(&self) -> &str {
        "AroonOscillator"
    }

    fn initialized(&self) -> bool {
        self.aroon.initialized()
    }

    fn has_inputs(&self) -> bool {
        self.aroon.has_inputs()
    }

    fn reset(&mut self) {
        self.aroon.reset();
        self.value = f64::NAN;
    }
}

impl BarIndicator for AroonOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low);
    }
}

impl ValueIndicator for AroonOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for AroonOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AroonOscillator({})", self.aroon.period)
    }
}

impl Default for Aroon {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for AroonOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}
