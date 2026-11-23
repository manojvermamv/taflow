use std::fmt::Display;

use super::run_slice;
use crate::core::compensated::WARMUP_EPSILON;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Hull Exponential Moving Average (HEMA).
///
/// Hull's lag cancellation built on EMAs instead of weighted averages. A slow EMA
/// (`alpha_slow = 3 / (2 period - 1)`) and a fast EMA (`alpha_fast = 1 - exp(-lambda / r)`,
/// `lambda = -ln(1 - alpha_slow)`, `r = ln 2 / (1 + ln 2)`) are combined as
/// `fast / (1 - r) - r * slow / (1 - r)`, and that is smoothed by a third EMA with
/// `alpha = 2 / (sqrt(period) / 2 + 1)`.
///
/// All three EMAs start from zero and are divided by `1 - (1 - alpha)^n` during warm-up; the
/// correction stops for all three once `(1 - alpha_slow)^n <= 1e-10`. There is a value from
/// the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hema`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct HullExponentialMovingAverage {
    period: usize,
    alpha_slow: f64,
    alpha_fast: f64,
    alpha_smooth: f64,
    ratio: f64,
    warmup: bool,
    decay_slow: f64,
    decay_fast: f64,
    decay_smooth: f64,
    slow_raw: f64,
    fast_raw: f64,
    smooth_raw: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HullExponentialMovingAverage`].
pub type HEMA = HullExponentialMovingAverage;

impl HullExponentialMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is 1
    /// (the slow factor would be 3 and every output undefined).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        let n = period as f64;
        let alpha_slow = 3.0 / (2.0 * n - 1.0);
        let lambda_slow = -(1.0 - alpha_slow).ln();
        let ln2 = 2.0_f64.ln();
        let ratio = ln2 / (1.0 + ln2);
        Ok(Self {
            period,
            alpha_slow,
            alpha_fast: 1.0 - (-lambda_slow / ratio).exp(),
            alpha_smooth: 2.0 / (n.sqrt() / 2.0 + 1.0),
            ratio,
            warmup: true,
            decay_slow: 1.0,
            decay_fast: 1.0,
            decay_smooth: 1.0,
            slow_raw: 0.0,
            fast_raw: 0.0,
            smooth_raw: 0.0,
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
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for HullExponentialMovingAverage {
    fn name(&self) -> &str {
        "HEMA"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.warmup = true;
        self.decay_slow = 1.0;
        self.decay_fast = 1.0;
        self.decay_smooth = 1.0;
        self.slow_raw = 0.0;
        self.fast_raw = 0.0;
        self.smooth_raw = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for HullExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.slow_raw += self.alpha_slow * (x - self.slow_raw);
        self.fast_raw += self.alpha_fast * (x - self.fast_raw);
        let r = self.ratio;
        if self.warmup {
            self.decay_slow *= 1.0 - self.alpha_slow;
            self.decay_fast *= 1.0 - self.alpha_fast;
            self.decay_smooth *= 1.0 - self.alpha_smooth;
            let slow = (1.0 / (1.0 - self.decay_slow)) * self.slow_raw;
            let fast = (1.0 / (1.0 - self.decay_fast)) * self.fast_raw;
            let de_lag = fast / (1.0 - r) - (r * slow) / (1.0 - r);
            self.smooth_raw += self.alpha_smooth * (de_lag - self.smooth_raw);
            self.value = (1.0 / (1.0 - self.decay_smooth)) * self.smooth_raw;
            self.warmup = self.decay_slow > WARMUP_EPSILON;
        } else {
            let de_lag = self.fast_raw / (1.0 - r) - (r * self.slow_raw) / (1.0 - r);
            self.smooth_raw += self.alpha_smooth * (de_lag - self.smooth_raw);
            self.value = self.smooth_raw;
        }
        self.value
    }
}

impl MovingAverage for HullExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for HullExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HEMA({})", self.period)
    }
}
