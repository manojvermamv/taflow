use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Fractal Adaptive Moving Average (FRAMA)
///
/// Designed by John Ehlers, FRAMA uses fractal dimension to dynamically adjust
/// its smoothing parameter $\alpha$. It acts as a fast moving average during
/// strong trends and slows down dramatically during consolidation.
#[derive(Debug, Clone)]
pub struct FractalAdaptiveMovingAverage {
    period: usize,
    half_period: usize,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    frama_val: f64,
    count: usize,
}

impl FractalAdaptiveMovingAverage {
    pub const DEFAULT_PERIOD: usize = 26;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid FRAMA parameters")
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
        if period < 2 || !period.is_multiple_of(2) {
            return Err(IndicatorError::CalculationError(
                "FRAMA period must be an even integer >= 2".to_string(),
            ));
        }

        Ok(Self {
            period,
            half_period: period / 2,
            high_buf: RingBuffer::new(period),
            low_buf: RingBuffer::new(period),
            frama_val: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.frama_val
    }

    pub fn update(&mut self, high: f64, low: f64) -> f64 {
        if !high.is_finite() || !low.is_finite() {
            return self.frama_val;
        }

        self.count += 1;
        self.high_buf.push(high);
        self.low_buf.push(low);
        let hl2 = (high + low) * 0.5;

        if self.count < self.period {
            self.frama_val = hl2;
            return self.frama_val;
        }

        let n = self.period;
        let half = self.half_period;

        // Older half [0..half]
        let mut max1 = f64::NEG_INFINITY;
        let mut min1 = f64::INFINITY;
        for i in 0..half {
            let h = self.high_buf[i];
            let l = self.low_buf[i];
            if h > max1 { max1 = h; }
            if l < min1 { min1 = l; }
        }
        let n1 = (max1 - min1) / (half as f64);

        // Newer half [half..n]
        let mut max2 = f64::NEG_INFINITY;
        let mut min2 = f64::INFINITY;
        for i in half..n {
            let h = self.high_buf[i];
            let l = self.low_buf[i];
            if h > max2 { max2 = h; }
            if l < min2 { min2 = l; }
        }
        let n2 = (max2 - min2) / (half as f64);

        // Full window [0..n]
        let mut max3 = f64::NEG_INFINITY;
        let mut min3 = f64::INFINITY;
        for i in 0..n {
            let h = self.high_buf[i];
            let l = self.low_buf[i];
            if h > max3 { max3 = h; }
            if l < min3 { min3 = l; }
        }
        let n3 = (max3 - min3) / (n as f64);

        let d = if (n1 + n2) > 0.0 && n3 > 0.0 {
            ((n1 + n2).ln() - n3.ln()) / std::f64::consts::LN_2
        } else {
            1.0
        };

        let alpha = (-4.6 * (d - 1.0)).exp().clamp(0.01, 1.0);

        if self.frama_val.is_nan() {
            self.frama_val = hl2;
        } else {
            self.frama_val = alpha * hl2 + (1.0 - alpha) * self.frama_val;
        }

        self.frama_val
    }

    pub fn compute_slice(high: &[f64], low: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let n = high.len().min(low.len());
        let mut frama = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            out.push(frama.update(high[i], low[i]));
        }

        Ok(out)
    }
}

impl Indicator for FractalAdaptiveMovingAverage {
    fn name(&self) -> &str {
        "FRAMA"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.high_buf.clear();
        self.low_buf.clear();
        self.frama_val = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for FractalAdaptiveMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low);
    }
}

impl ValueIndicator for FractalAdaptiveMovingAverage {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, val)
    }

    fn value(&self) -> f64 {
        self.frama_val
    }
}

impl Display for FractalAdaptiveMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FRAMA({})", self.period)
    }
}

/// Variable Index Dynamic Average (VIDYA)
///
/// Designed by Tushar Chande, VIDYA is an exponential moving average whose smoothing
/// weight is dynamically adapted by the Chande Momentum Oscillator (CMO).
#[derive(Debug, Clone)]
pub struct VariableIndexDynamicAverage {
    period: usize,
    alpha: f64,
    price_buf: RingBuffer<f64>,
    vidya_val: f64,
    count: usize,
}

impl VariableIndexDynamicAverage {
    pub const DEFAULT_PERIOD: usize = 14;
    pub const DEFAULT_ALPHA: f64 = 0.2;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, alpha: f64) -> Self {
        Self::new_checked(period, alpha).expect("Invalid VIDYA parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_PERIOD, Self::DEFAULT_ALPHA)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize, alpha: f64) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "Period must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            period,
            alpha,
            price_buf: RingBuffer::new(period + 1),
            vidya_val: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.vidya_val
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.vidya_val;
        }

        self.count += 1;
        self.price_buf.push(val);

        if self.count <= self.period {
            if self.count == self.period {
                self.vidya_val = val;
            }
            return self.vidya_val;
        }

        // Calculate CMO over the buffer
        let mut gains = 0.0;
        let mut losses = 0.0;
        let buf_len = self.price_buf.len();
        for i in 1..buf_len {
            let diff = self.price_buf[i] - self.price_buf[i - 1];
            if diff > 0.0 {
                gains += diff;
            } else {
                losses += -diff;
            }
        }

        let cmo = if (gains + losses) > 0.0 {
            100.0 * (gains - losses) / (gains + losses)
        } else {
            0.0
        };

        let sc = self.alpha * cmo.abs() / 100.0;
        if self.vidya_val.is_nan() {
            self.vidya_val = val;
        } else {
            self.vidya_val += sc * (val - self.vidya_val);
        }

        self.vidya_val
    }

    pub fn compute_slice(data: &[f64], period: usize, alpha: f64) -> IndicatorResult<Vec<f64>> {
        let n = data.len();
        let mut vidya = Self::new_checked(period, alpha)?;
        let mut out = Vec::with_capacity(n);

        for &val in data {
            let v = vidya.update_raw(val);
            out.push(v);
        }

        Ok(out)
    }
}

impl Indicator for VariableIndexDynamicAverage {
    fn name(&self) -> &str {
        "VIDYA"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.price_buf.clear();
        self.vidya_val = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for VariableIndexDynamicAverage {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }

    fn value(&self) -> f64 {
        self.vidya_val
    }
}

impl Display for VariableIndexDynamicAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VIDYA({}, alpha={})", self.period, self.alpha)
    }
}

pub type FRAMA = FractalAdaptiveMovingAverage;
pub type VIDYA = VariableIndexDynamicAverage;

impl Default for FractalAdaptiveMovingAverage {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for VariableIndexDynamicAverage {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}
