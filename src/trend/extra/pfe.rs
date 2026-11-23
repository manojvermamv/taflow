use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::rolling::RollingSum;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Residual below which the EMA warm-up compensation stops.
const WARMUP_EPSILON: f64 = 1e-10;

/// Polarized Fractal Efficiency (PFE).
///
/// The straight-line distance `sqrt(dp^2 + period^2)` (with `dp = price - price[period]`)
/// divided by the bar-by-bar path `sum sqrt(d^2 + 1)` over the last `period` changes,
/// times 100, signed by `dp` (`+` when `dp >= 0`). That raw value is smoothed by an EMA
/// (`alpha = 2 / (smooth + 1)`) that starts at the first raw value and is scaled by
/// `1 / (1 - (1 - alpha)^k)` until that residual drops to 1e-10.
///
/// Warm-up: NaN for the first `period` inputs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pfe`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct PolarizedFractalEfficiency {
    period: usize,
    smooth: usize,
    alpha: f64,
    beta: f64,
    closes: RingBuffer<f64>,
    path: RollingSum,
    ema: f64,
    e: f64,
    warmup: bool,
    value: f64,
    count: usize,
}

/// Short name for [`PolarizedFractalEfficiency`].
pub type PFE = PolarizedFractalEfficiency;

impl PolarizedFractalEfficiency {
    /// Default lookback.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default EMA smoothing period.
    pub const DEFAULT_SMOOTH: usize = 5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 2..=200 or `smooth` is outside 1..=100.
    pub fn new_checked(period: usize, smooth: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_range("period", period as f64, 2.0, 200.0, "must be <= 200")?;
        check_period("smooth", smooth, 1)?;
        check_range("smooth", smooth as f64, 1.0, 100.0, "must be <= 100")?;
        let alpha = 2.0 / (smooth as f64 + 1.0);
        Ok(Self {
            period,
            smooth,
            alpha,
            beta: 1.0 - alpha,
            closes: RingBuffer::new(period + 1),
            path: RollingSum::new(period),
            ema: f64::NAN,
            e: 1.0,
            warmup: true,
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
    pub fn compute_slice(data: &[f64], period: usize, smooth: usize) -> IndicatorResult<Vec<f64>> {
        Ok(super::run_slice(Self::new_checked(period, smooth)?, data))
    }
}

impl Default for PolarizedFractalEfficiency {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_SMOOTH).expect("valid defaults")
    }
}

impl Indicator for PolarizedFractalEfficiency {
    fn name(&self) -> &str {
        "PFE"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.closes.clear();
        self.path.reset();
        self.ema = f64::NAN;
        self.e = 1.0;
        self.warmup = true;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for PolarizedFractalEfficiency {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let path = match self.closes.latest() {
            Some(prev) => {
                let d = x - prev;
                self.path.push((d * d + 1.0).sqrt())
            }
            None => None,
        };
        self.closes.push(x);
        self.count += 1;
        let Some(fractal_path) = path else { return self.value };
        if !self.closes.is_full() || fractal_path <= 0.0 {
            return self.value;
        }
        let period = self.period as f64;
        let price_diff = x - self.closes.oldest().unwrap_or(x);
        let straight = (price_diff * price_diff + period * period).sqrt();
        let efficiency = (straight / fractal_path) * 100.0;
        let raw = if price_diff >= 0.0 { efficiency } else { -efficiency };

        if !self.ema.is_finite() {
            self.ema = raw;
            self.e = self.beta;
            self.value = raw;
        } else {
            self.ema = self.alpha * raw + self.beta * self.ema;
            if self.warmup {
                self.e *= self.beta;
                let comp = 1.0 / (1.0 - self.e);
                self.value = if comp.is_finite() { comp * self.ema } else { self.ema };
                self.warmup = self.e > WARMUP_EPSILON;
            } else {
                self.value = self.ema;
            }
        }
        self.value
    }
}

impl Display for PolarizedFractalEfficiency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PFE({}, {})", self.period, self.smooth)
    }
}
