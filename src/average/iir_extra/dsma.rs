use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Deviation-Scaled Moving Average (DSMA).
///
/// An adaptive average. The tracking error `price - dsma` goes through a two-pole
/// super-smoother (`a1 = exp(-1.414 pi / (period / 2))`), and the smoothing factor is
/// `alpha = min(scale * 5 / period * |filt / rms|, 1)`, where `rms` is the root mean square
/// of the last `period` filter outputs (missing ones count as 0, floored at `1e-5`). Then
/// `dsma = alpha * price + (1 - alpha) * dsma`. The first bar sets the average to the price;
/// there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dsma`.
///
/// Streaming: O(1) per update (running sum of squares, recomputed exactly every 10,000
/// updates); memory O(period).
#[derive(Debug, Clone)]
pub struct DeviationScaledMovingAverage {
    period: usize,
    scale: f64,
    a1_sq: f64,
    b1: f64,
    c1_half: f64,
    period_recip: f64,
    scale_adjustment: f64,
    filt1: f64,
    filt2: f64,
    zeros1: f64,
    sum_squared: f64,
    squares: Vec<f64>,
    index: usize,
    since_reseed: usize,
    value: f64,
    count: usize,
}

/// Short name for [`DeviationScaledMovingAverage`].
pub type DSMA = DeviationScaledMovingAverage;

impl DeviationScaledMovingAverage {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 25;
    /// Default scale factor.
    pub const DEFAULT_SCALE: f64 = 0.9;

    /// Interval at which the running sum of squares is recomputed from the window.
    const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is 1.
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `scale`
    ///   is not in `0.01..=0.9` (NaN included).
    pub fn new_checked(period: usize, scale: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_range("scale", scale, 0.01, 0.9, "must be in 0.01..=0.9")?;
        let p = period as f64;
        let pi = std::f64::consts::PI;
        let a1 = ((-1.414 * pi) / (p * 0.5)).exp();
        let b1 = 2.0 * a1 * ((1.414 * pi) / (p * 0.5)).cos();
        let c1 = 1.0 - b1 + a1 * a1;
        let period_recip = 1.0 / p;
        Ok(Self {
            period,
            scale,
            a1_sq: a1 * a1,
            b1,
            c1_half: c1 * 0.5,
            period_recip,
            scale_adjustment: scale * 5.0 * period_recip,
            filt1: 0.0,
            filt2: 0.0,
            zeros1: 0.0,
            sum_squared: 0.0,
            squares: vec![0.0; period],
            index: 0,
            since_reseed: 0,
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
    pub fn compute_slice(data: &[f64], period: usize, scale: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, scale)?, data))
    }
}

impl Default for DeviationScaledMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_SCALE).expect("valid defaults")
    }
}

impl Indicator for DeviationScaledMovingAverage {
    fn name(&self) -> &str {
        "DSMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.filt1 = 0.0;
        self.filt2 = 0.0;
        self.zeros1 = 0.0;
        self.sum_squared = 0.0;
        self.squares.fill(0.0);
        self.index = 0;
        self.since_reseed = 0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for DeviationScaledMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        if !self.value.is_finite() {
            self.value = x;
            return self.value;
        }
        let zeros = x - self.value;
        let filt = self.c1_half * (zeros + self.zeros1) + self.b1 * self.filt1 - self.a1_sq * self.filt2;
        let filt_sq = filt * filt;
        self.sum_squared = self.sum_squared + filt_sq - self.squares[self.index];
        self.squares[self.index] = filt_sq;
        self.index = (self.index + 1) % self.period;
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.sum_squared = self.squares.iter().sum();
            self.since_reseed = 0;
        }
        let rms = (self.sum_squared * self.period_recip).max(1e-10).sqrt();
        let alpha = (self.scale_adjustment * (filt / rms).abs()).min(1.0);
        self.value = alpha * x + (1.0 - alpha) * self.value;
        self.zeros1 = zeros;
        self.filt2 = self.filt1;
        self.filt1 = filt;
        self.value
    }
}

impl MovingAverage for DeviationScaledMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for DeviationScaledMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DSMA({}, {})", self.period, self.scale)
    }
}
