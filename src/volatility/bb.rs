use std::fmt::Display;
use crate::average::sma::SimpleMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Bollinger Bands (BB)
#[derive(Debug, Clone)]
pub struct BollingerBands {
    period: usize,
    k: f64,
    sma: SimpleMovingAverage,
    buffer: RingBuffer<f64>,
    middle: f64,
    upper: f64,
    lower: f64,
    percent_b: f64,
    bandwidth: f64,
    count: usize,
}

impl BollingerBands {
    /// Standard lookback.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Standard deviation multiplier.
    pub const DEFAULT_K: f64 = 2.0;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, k: f64) -> Self {
        Self::new_checked(period, k).expect("Invalid Bollinger Bands parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize, k: f64) -> IndicatorResult<Self> {
        if !(2..=Self::MAX_PERIOD).contains(&period) {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        if k <= 0.0 {
            return Err(IndicatorError::InvalidParameter {
                name: "k",
                value: k,
                reason: "k multiplier must be > 0.0",
            });
        }
        Ok(Self {
            period,
            k,
            sma: SimpleMovingAverage::new_checked(period)?,
            buffer: RingBuffer::new(period),
            middle: 0.0,
            upper: 0.0,
            lower: 0.0,
            percent_b: 0.5,
            bandwidth: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn middle(&self) -> f64 {
        self.middle
    }

    #[inline]
    pub fn upper(&self) -> f64 {
        self.upper
    }

    #[inline]
    pub fn lower(&self) -> f64 {
        self.lower
    }

    #[inline]
    pub fn percent_b(&self) -> f64 {
        self.percent_b
    }

    #[inline]
    pub fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    pub fn compute_slice(
        data: &[f64],
        period: usize,
        k: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut bb = Self::new_checked(period, k)?;
        let mut mid_out = Vec::with_capacity(data.len());
        let mut up_out = Vec::with_capacity(data.len());
        let mut low_out = Vec::with_capacity(data.len());

        for &val in data {
            bb.update_raw(val);
            if bb.initialized() {
                mid_out.push(bb.middle());
                up_out.push(bb.upper());
                low_out.push(bb.lower());
            } else {
                mid_out.push(f64::NAN);
                up_out.push(f64::NAN);
                low_out.push(f64::NAN);
            }
        }
        Ok((mid_out, up_out, low_out))
    }
}

impl Indicator for BollingerBands {
    fn name(&self) -> &str {
        "BollingerBands"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.sma.reset();
        self.buffer.clear();
        self.middle = 0.0;
        self.upper = 0.0;
        self.lower = 0.0;
        self.percent_b = 0.5;
        self.bandwidth = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for BollingerBands {
    fn value(&self) -> f64 {
        self.middle
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.middle;
        }

        self.count += 1;
        self.buffer.push(val);
        self.middle = self.sma.update_raw(val);

        if self.count >= self.period {
            let n = self.period as f64;
            let variance: f64 = self
                .buffer
                .iter()
                .map(|x| (x - self.middle).powi(2))
                .sum::<f64>()
                / n;
            let std_dev = variance.sqrt();

            self.upper = self.middle + self.k * std_dev;
            self.lower = self.middle - self.k * std_dev;

            let band_spread = self.upper - self.lower;
            self.percent_b = if band_spread > 1e-12 {
                (val - self.lower) / band_spread
            } else {
                0.5
            };
            self.bandwidth = if self.middle.abs() > 1e-12 {
                (band_spread / self.middle) * 100.0
            } else {
                0.0
            };
        } else {
            self.upper = val;
            self.lower = val;
        }

        self.middle
    }
}

impl Display for BollingerBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BB({}, k={})", self.period, self.k)
    }
}

impl Default for BollingerBands {
    /// Textbook settings: `BB(20, 2.0)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD, Self::DEFAULT_K)
    }
}
