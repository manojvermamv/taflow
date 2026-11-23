use std::fmt::Display;
use crate::average::ema::ExponentialMovingAverage;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Moving Average Convergence Divergence (MACD)
#[derive(Debug, Clone)]
pub struct MovingAverageConvergenceDivergence {
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
    fast_ema: ExponentialMovingAverage,
    slow_ema: ExponentialMovingAverage,
    signal_ema: ExponentialMovingAverage,
    macd_line: f64,
    signal_line: f64,
    histogram: f64,
    count: usize,
}

impl MovingAverageConvergenceDivergence {
    /// Standard fast EMA period.
    pub const DEFAULT_FAST: usize = 12;
    /// Standard slow EMA period.
    pub const DEFAULT_SLOW: usize = 26;
    /// Standard signal EMA period.
    pub const DEFAULT_SIGNAL: usize = 9;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(fast_period: usize, slow_period: usize, signal_period: usize) -> Self {
        Self::new_checked(fast_period, slow_period, signal_period).expect("Invalid MACD parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(
        fast_period: usize,
        slow_period: usize,
        signal_period: usize,
    ) -> IndicatorResult<Self> {
        if fast_period >= slow_period {
            return Err(IndicatorError::InvalidParameter {
                name: "fast_period",
                value: fast_period as f64,
                reason: "fast_period must be < slow_period",
            });
        }
        Ok(Self {
            fast_period,
            slow_period,
            signal_period,
            fast_ema: ExponentialMovingAverage::new_checked(fast_period)?,
            slow_ema: ExponentialMovingAverage::new_checked(slow_period)?,
            signal_ema: ExponentialMovingAverage::new_checked(signal_period)?,
            macd_line: 0.0,
            signal_line: 0.0,
            histogram: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn macd(&self) -> f64 {
        self.macd_line
    }

    #[inline]
    pub fn signal(&self) -> f64 {
        self.signal_line
    }

    #[inline]
    pub fn histogram(&self) -> f64 {
        self.histogram
    }

    pub fn compute_slice(
        data: &[f64],
        fast: usize,
        slow: usize,
        signal: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut m = Self::new_checked(fast, slow, signal)?;
        let mut macd_out = Vec::with_capacity(data.len());
        let mut sig_out = Vec::with_capacity(data.len());
        let mut hist_out = Vec::with_capacity(data.len());

        for &val in data {
            m.update_raw(val);
            if m.initialized() {
                macd_out.push(m.macd());
                sig_out.push(m.signal());
                hist_out.push(m.histogram());
            } else {
                macd_out.push(f64::NAN);
                sig_out.push(f64::NAN);
                hist_out.push(f64::NAN);
            }
        }
        Ok((macd_out, sig_out, hist_out))
    }
}

impl Indicator for MovingAverageConvergenceDivergence {
    fn name(&self) -> &str {
        "MovingAverageConvergenceDivergence"
    }

    fn initialized(&self) -> bool {
        self.signal_ema.initialized()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.fast_ema.reset();
        self.slow_ema.reset();
        self.signal_ema.reset();
        self.macd_line = 0.0;
        self.signal_line = 0.0;
        self.histogram = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for MovingAverageConvergenceDivergence {
    fn value(&self) -> f64 {
        self.macd_line
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.macd_line;
        }

        self.count += 1;
        let fast = self.fast_ema.update_raw(val);
        let slow = self.slow_ema.update_raw(val);

        self.macd_line = fast - slow;

        if self.slow_ema.initialized() {
            self.signal_line = self.signal_ema.update_raw(self.macd_line);
            self.histogram = self.macd_line - self.signal_line;
        }

        self.macd_line
    }
}

impl Display for MovingAverageConvergenceDivergence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MACD({}, {}, {})",
            self.fast_period, self.slow_period, self.signal_period
        )
    }
}

impl Default for MovingAverageConvergenceDivergence {
    /// Textbook settings: `MACD(12, 26, 9)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_FAST, Self::DEFAULT_SLOW, Self::DEFAULT_SIGNAL)
    }
}
