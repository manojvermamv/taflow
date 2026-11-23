use std::fmt::Display;
use crate::average::sma::SimpleMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Stochastic Oscillator (%K and %D)
#[derive(Debug, Clone)]
pub struct StochasticOscillator {
    k_period: usize,
    d_period: usize,
    high_buf: RingBuffer<f64>,
    low_buf: RingBuffer<f64>,
    d_sma: SimpleMovingAverage,
    k: f64,
    d: f64,
    count: usize,
}

impl StochasticOscillator {
    /// Standard %K lookback.
    pub const DEFAULT_K_PERIOD: usize = 14;
    /// Standard %D smoothing.
    pub const DEFAULT_D_PERIOD: usize = 3;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(k_period: usize, d_period: usize) -> Self {
        Self::new_checked(k_period, d_period).expect("Invalid Stochastic parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(k_period: usize, d_period: usize) -> IndicatorResult<Self> {
        if k_period == 0 || d_period == 0 {
            return Err(IndicatorError::InvalidPeriod {
                period: k_period.min(d_period),
                max: 10_000,
            });
        }
        Ok(Self {
            k_period,
            d_period,
            high_buf: RingBuffer::new(k_period),
            low_buf: RingBuffer::new(k_period),
            d_sma: SimpleMovingAverage::new_checked(d_period)?,
            k: 50.0,
            d: 50.0,
            count: 0,
        })
    }

    #[inline]
    pub fn k(&self) -> f64 {
        self.k
    }

    #[inline]
    pub fn d(&self) -> f64 {
        self.d
    }

    pub fn compute_bars(
        bars: &[Bar],
        k_period: usize,
        d_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut stoch = Self::new_checked(k_period, d_period)?;
        let mut k_out = Vec::with_capacity(bars.len());
        let mut d_out = Vec::with_capacity(bars.len());

        for bar in bars {
            stoch.update_bar(bar);
            if stoch.initialized() {
                k_out.push(stoch.k());
                d_out.push(stoch.d());
            } else {
                k_out.push(f64::NAN);
                d_out.push(f64::NAN);
            }
        }
        Ok((k_out, d_out))
    }
}

impl Indicator for StochasticOscillator {
    fn name(&self) -> &str {
        "StochasticOscillator"
    }

    fn initialized(&self) -> bool {
        self.count >= self.k_period + self.d_period - 1
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.high_buf.clear();
        self.low_buf.clear();
        self.d_sma.reset();
        self.k = 50.0;
        self.d = 50.0;
        self.count = 0;
    }
}

impl BarIndicator for StochasticOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        self.high_buf.push(bar.high);
        self.low_buf.push(bar.low);

        if self.count >= self.k_period {
            let highest = self.high_buf.max();
            let lowest = self.low_buf.min();
            let range = highest - lowest;

            self.k = if range > 1e-12 {
                ((bar.close - lowest) / range) * 100.0
            } else {
                50.0
            };

            use crate::core::traits::ValueIndicator;
            self.d = self.d_sma.update_raw(self.k);
        }
    }
}

impl Display for StochasticOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "STOCH({}, {})", self.k_period, self.d_period)
    }
}

impl Default for StochasticOscillator {
    /// Textbook settings: `Stochastic(14, 3)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_K_PERIOD, Self::DEFAULT_D_PERIOD)
    }
}
