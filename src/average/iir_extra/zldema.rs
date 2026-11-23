use std::fmt::Display;

use crate::core::compensated::CompensatedEma;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Zero-Lag Double EMA (ZLDEMA).
///
/// A double EMA of the lag-corrected price `2 * price - price[lag]`, where
/// `lag = max(1, (period - 1) / 2)` (integer division). Until `lag` earlier prices exist,
/// the current price stands in for the lagged one. Output: `2 * ema1 - ema2`, where `ema2`
/// smooths `ema1`.
///
/// Both EMA stages use a bias-corrected warm-up (the raw EMA divided by
/// `1 - (1 - alpha)^n`), so there is a value from the first bar on and it starts on price.
/// This differs from taflow's [`DEMA`](crate::average::DEMA), which starts from an SMA seed.
///
/// Ported from mihakralj/pinescript (MIT), indicator `zldema`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct ZeroLagDoubleExponentialMovingAverage {
    period: usize,
    lagged: RingBuffer<f64>,
    ema1: CompensatedEma,
    ema2: CompensatedEma,
    value: f64,
}

/// Short name for [`ZeroLagDoubleExponentialMovingAverage`].
pub type ZLDEMA = ZeroLagDoubleExponentialMovingAverage;

impl ZeroLagDoubleExponentialMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let lag = ((period - 1) / 2).max(1);
        Ok(Self {
            period,
            lagged: RingBuffer::new(lag + 1),
            ema1: CompensatedEma::with_period(period),
            ema2: CompensatedEma::with_period(period),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(data
            .iter()
            .map(|&x| {
                if x.is_finite() {
                    ind.update_raw(x);
                    if ind.initialized() { ind.value } else { f64::NAN }
                } else {
                    f64::NAN
                }
            })
            .collect())
    }
}

impl Indicator for ZeroLagDoubleExponentialMovingAverage {
    fn name(&self) -> &str {
        "ZLDEMA"
    }

    fn initialized(&self) -> bool {
        self.ema1.count() > 0
    }

    fn has_inputs(&self) -> bool {
        self.ema1.count() > 0
    }

    fn reset(&mut self) {
        self.lagged.clear();
        self.ema1.reset();
        self.ema2.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for ZeroLagDoubleExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.lagged.push(x);
        let lagged = if self.lagged.is_full() { self.lagged.oldest().unwrap_or(x) } else { x };
        let e1 = self.ema1.update(2.0 * x - lagged);
        let e2 = self.ema2.update(e1);
        self.value = 2.0 * e1 - e2;
        self.value
    }
}

impl MovingAverage for ZeroLagDoubleExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.ema1.count()
    }
}

impl Display for ZeroLagDoubleExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZLDEMA({})", self.period)
    }
}
