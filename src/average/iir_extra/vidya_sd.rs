use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, MAX_PERIOD};

/// Variable Index Dynamic Average driven by a standard-deviation ratio.
///
/// `vidya = sc * price + (1 - sc) * vidya` with `sc = alpha * k`, `alpha = 2 / (period + 1)`
/// and `k = clamp(std5 / std, 0, 1)`: the population standard deviation of the last 5 prices
/// divided by that of the last `std_period` prices (`std_period = 0` means `period`;
/// `k = 1` when the long deviation is 0). Before a window is full it uses the prices that
/// exist. The first bar sets the average to the price, so there is a value from the first
/// bar on.
///
/// This differs from taflow's [`VIDYA`](crate::trend::VIDYA), which uses the Chande
/// momentum oscillator as its volatility index.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vidya`.
///
/// Streaming: O(max(std_period, 5)) per update (scans the window); memory
/// O(max(std_period, 5)).
#[derive(Debug, Clone)]
pub struct StandardDeviationVidya {
    period: usize,
    std_period: usize,
    p: usize,
    alpha: f64,
    window: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`StandardDeviationVidya`] (`VIDYA` is taken by the CMO version).
#[allow(non_camel_case_types)]
pub type VIDYA_SD = StandardDeviationVidya;

impl StandardDeviationVidya {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default deviation window: 0 means "the same as `period`".
    pub const DEFAULT_STD_PERIOD: usize = 0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or `std_period` is above
    ///   `MAX_PERIOD` (0 is allowed and means `period`).
    pub fn new_checked(period: usize, std_period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        if std_period > MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period: std_period, max: MAX_PERIOD });
        }
        let p = if std_period > 0 { std_period } else { period };
        Ok(Self {
            period,
            std_period,
            p,
            alpha: 2.0 / (period as f64 + 1.0),
            window: RingBuffer::new(p.max(5)),
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, std_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, std_period)?, data))
    }
}

impl Default for StandardDeviationVidya {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_STD_PERIOD).expect("valid defaults")
    }
}

impl Indicator for StandardDeviationVidya {
    fn name(&self) -> &str {
        "VIDYA_SD"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.window.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for StandardDeviationVidya {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.window.push(x);

        let (mut sum_p, mut sum_sq_p, mut count_p) = (0.0, 0.0, 0usize);
        let (mut sum5, mut sum_sq5, mut count5) = (0.0, 0.0, 0usize);
        for k in 0..self.window.len() {
            let v = self.window[k];
            if k < self.p {
                sum_p += v;
                sum_sq_p += v * v;
                count_p += 1;
            }
            if k < 5 {
                sum5 += v;
                sum_sq5 += v * v;
                count5 += 1;
            }
        }
        let std_dev = |sum: f64, sum_sq: f64, n: usize| {
            if n == 0 {
                return 0.0;
            }
            let mean = sum / n as f64;
            (sum_sq / n as f64 - mean * mean).max(0.0).sqrt()
        };
        let std = std_dev(sum_p, sum_sq_p, count_p);
        let std5 = std_dev(sum5, sum_sq5, count5);

        let mut vol_idx = if std > 0.0 { std5 / std } else { 1.0 };
        if !vol_idx.is_finite() {
            vol_idx = 1.0;
        }
        let vol_idx = vol_idx.clamp(0.0, 1.0);
        let sc = self.alpha * vol_idx;
        self.value = if self.value.is_finite() { x * sc + self.value * (1.0 - sc) } else { x };
        self.value
    }
}

impl MovingAverage for StandardDeviationVidya {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for StandardDeviationVidya {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VIDYA_SD({}, {})", self.period, self.std_period)
    }
}
