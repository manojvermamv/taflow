use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Linear Regression & Statistics (Slope, Angle, Intercept, Correlation, Beta, TSF)
#[derive(Debug, Clone)]
pub struct LinearRegression {
    period: usize,
    buffer: RingBuffer<f64>,
    sum_x: f64,
    sum_x2: f64,
    slope: f64,
    intercept: f64,
    angle: f64,
    r_squared: f64,
    tsf: f64,
    value: f64,
    count: usize,
}

impl LinearRegression {
    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid Linear Regression period")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if !(2..=Self::MAX_PERIOD).contains(&period) {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        let sum_x = (period * (period - 1)) as f64 * 0.5;
        let sum_x2: f64 = (0..period).map(|i| (i * i) as f64).sum();

        Ok(Self {
            period,
            buffer: RingBuffer::new(period),
            sum_x,
            sum_x2,
            slope: 0.0,
            intercept: 0.0,
            angle: 0.0,
            r_squared: 0.0,
            tsf: 0.0,
            value: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn slope(&self) -> f64 {
        self.slope
    }

    #[inline]
    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    #[inline]
    pub fn angle(&self) -> f64 {
        self.angle
    }

    #[inline]
    pub fn r_squared(&self) -> f64 {
        self.r_squared
    }

    #[inline]
    pub fn tsf(&self) -> f64 {
        self.tsf
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut lr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            lr.update_raw(val);
            out.push(if lr.initialized() { lr.value() } else { f64::NAN });
        }
        Ok(out)
    }

    pub fn compute_angle_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut lr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            lr.update_raw(val);
            out.push(if lr.initialized() { lr.angle() } else { f64::NAN });
        }
        Ok(out)
    }

    pub fn compute_intercept_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut lr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            lr.update_raw(val);
            out.push(if lr.initialized() { lr.intercept() } else { f64::NAN });
        }
        Ok(out)
    }

    pub fn compute_slope_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut lr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            lr.update_raw(val);
            out.push(if lr.initialized() { lr.slope() } else { f64::NAN });
        }
        Ok(out)
    }

    pub fn compute_tsf_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut lr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            lr.update_raw(val);
            out.push(if lr.initialized() { lr.tsf() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for LinearRegression {
    fn name(&self) -> &str {
        "LinearRegression"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.slope = 0.0;
        self.intercept = 0.0;
        self.angle = 0.0;
        self.r_squared = 0.0;
        self.tsf = 0.0;
        self.value = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for LinearRegression {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        self.buffer.push(val);

        if self.count >= self.period {
            let n = self.period as f64;
            let mut sum_y = 0.0;
            let mut sum_xy = 0.0;
            let mut sum_y2 = 0.0;

            for (x, y) in (0..self.period).zip(self.buffer.iter()) {
                let x_f = x as f64;
                sum_y += y;
                sum_xy += x_f * y;
                sum_y2 += y * y;
            }

            let denom = n * self.sum_x2 - self.sum_x * self.sum_x;
            if denom.abs() > 1e-12 {
                self.slope = (n * sum_xy - self.sum_x * sum_y) / denom;
                self.intercept = (sum_y - self.slope * self.sum_x) / n;
                self.value = self.intercept + self.slope * (n - 1.0);
                self.tsf = self.intercept + self.slope * n;
                self.angle = self.slope.atan() * (180.0 / std::f64::consts::PI);

                let ss_tot = sum_y2 - (sum_y * sum_y) / n;
                if ss_tot > 1e-12 {
                    let ss_reg = self.slope * (sum_xy - (self.sum_x * sum_y) / n);
                    self.r_squared = (ss_reg / ss_tot).clamp(0.0, 1.0);
                } else {
                    self.r_squared = 1.0;
                }
            }
        } else {
            self.value = val;
        }

        self.value
    }
}

impl Display for LinearRegression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LinReg({})", self.period)
    }
}
