use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::Indicator;
use crate::core::types::{IndicatorError, IndicatorResult};

/// Rolling Pearson Correlation & Beta between two series
#[derive(Debug, Clone)]
pub struct Correlation {
    period: usize,
    buf_x: RingBuffer<f64>,
    buf_y: RingBuffer<f64>,
    corr_value: f64,
    beta_value: f64,
    count: usize,
}

impl Correlation {
    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid Correlation period")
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
        Ok(Self {
            period,
            buf_x: RingBuffer::new(period),
            buf_y: RingBuffer::new(period),
            corr_value: 0.0,
            beta_value: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn correlation(&self) -> f64 {
        self.corr_value
    }

    #[inline]
    pub fn beta(&self) -> f64 {
        self.beta_value
    }

    pub fn update(&mut self, x: f64, y: f64) -> (f64, f64) {
        if !x.is_finite() || !y.is_finite() {
            return (self.corr_value, self.beta_value);
        }

        self.count += 1;
        self.buf_x.push(x);
        self.buf_y.push(y);

        if self.count >= self.period {
            let n = self.period as f64;
            let mean_x = self.buf_x.sum() / n;
            let mean_y = self.buf_y.sum() / n;

            let mut cov = 0.0;
            let mut var_x = 0.0;
            let mut var_y = 0.0;

            for (xi, yi) in self.buf_x.iter().zip(self.buf_y.iter()) {
                let dx = xi - mean_x;
                let dy = yi - mean_y;
                cov += dx * dy;
                var_x += dx * dx;
                var_y += dy * dy;
            }

            self.corr_value = if var_x > 1e-12 && var_y > 1e-12 {
                cov / (var_x.sqrt() * var_y.sqrt())
            } else {
                0.0
            };

            self.beta_value = if var_y > 1e-12 { cov / var_y } else { 0.0 };
        }

        (self.corr_value, self.beta_value)
    }

    pub fn compute_slices(x: &[f64], y: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        if x.len() != y.len() {
            return Err(IndicatorError::MismatchedLength {
                expected: x.len(),
                actual: y.len(),
            });
        }
        let mut corr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(x.len());
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            let (c, _) = corr.update(xi, yi);
            out.push(if corr.initialized() { c } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for Correlation {
    fn name(&self) -> &str {
        "Correlation"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buf_x.clear();
        self.buf_y.clear();
        self.corr_value = 0.0;
        self.beta_value = 0.0;
        self.count = 0;
    }
}

impl Display for Correlation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Correlation({}) = {:.4} (Beta: {:.4})",
            self.period, self.corr_value, self.beta_value
        )
    }
}
