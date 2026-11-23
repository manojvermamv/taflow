use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Kaufman Adaptive Moving Average (KAMA)
#[derive(Debug, Clone)]
pub struct KaufmanAdaptiveMovingAverage {
    period: usize,
    fast_period: usize,
    slow_period: usize,
    fast_sc: f64,
    slow_sc: f64,
    buffer: RingBuffer<f64>,
    diff_buffer: RingBuffer<f64>,
    prev_val: Option<f64>,
    value: f64,
    count: usize,
}

impl KaufmanAdaptiveMovingAverage {
    /// Kaufman's efficiency-ratio lookback.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Fastest smoothing period.
    pub const DEFAULT_FAST: usize = 2;
    /// Slowest smoothing period.
    pub const DEFAULT_SLOW: usize = 30;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, fast_period: usize, slow_period: usize) -> Self {
        Self::new_checked(period, fast_period, slow_period).expect("Invalid KAMA parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(
        period: usize,
        fast_period: usize,
        slow_period: usize,
    ) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        let fast_sc = 2.0 / (fast_period as f64 + 1.0);
        let slow_sc = 2.0 / (slow_period as f64 + 1.0);

        Ok(Self {
            period,
            fast_period,
            slow_period,
            fast_sc,
            slow_sc,
            buffer: RingBuffer::new(period + 1),
            diff_buffer: RingBuffer::new(period),
            prev_val: None,
            value: 0.0,
            count: 0,
        })
    }

    pub fn compute_slice(
        data: &[f64],
        period: usize,
        fast_period: usize,
        slow_period: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let mut kama = Self::new_checked(period, fast_period, slow_period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            kama.update_raw(val);
            out.push(if kama.initialized() { kama.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for KaufmanAdaptiveMovingAverage {
    fn name(&self) -> &str {
        "KaufmanAdaptiveMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.count > self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.diff_buffer.clear();
        self.prev_val = None;
        self.value = 0.0;
        self.count = 0;
    }
}

impl ValueIndicator for KaufmanAdaptiveMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;

        if let Some(prev) = self.prev_val {
            let diff = (val - prev).abs();
            self.diff_buffer.push(diff);
        }
        self.prev_val = Some(val);
        self.buffer.push(val);

        if self.count == 1 {
            self.value = val;
            return self.value;
        }

        if self.count > self.period {
            let oldest = self.buffer.oldest().unwrap_or(val);
            let direction = (val - oldest).abs();
            let volatility: f64 = self.diff_buffer.iter().sum();

            let er = if volatility > 0.0 {
                direction / volatility
            } else {
                0.0
            };

            let sc = (er * (self.fast_sc - self.slow_sc) + self.slow_sc).powi(2);
            self.value += sc * (val - self.value);
        } else {
            self.value = val;
        }

        self.value
    }
}

impl MovingAverage for KaufmanAdaptiveMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for KaufmanAdaptiveMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "KAMA({}, {}, {})",
            self.period, self.fast_period, self.slow_period
        )
    }
}

impl Default for KaufmanAdaptiveMovingAverage {
    /// Textbook settings: `KAMA(10, 2, 30)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD, Self::DEFAULT_FAST, Self::DEFAULT_SLOW)
    }
}
