use std::fmt::Display;

use super::shared1::{run_values, CompensatedRsi, RunSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Population standard deviation of the last `len` values (of all values so far before).
#[derive(Debug, Clone)]
struct WindowStdDev {
    sum: RunSum,
    sum_sq: RunSum,
}

impl WindowStdDev {
    fn new(len: usize) -> Self {
        Self { sum: RunSum::new(len, false), sum_sq: RunSum::new(len, false) }
    }

    fn push(&mut self, x: f64) -> f64 {
        self.sum.push(x);
        self.sum_sq.push(x * x);
        let n = self.sum.len() as f64;
        let mean = self.sum.sum() / n;
        let variance = self.sum_sq.sum() / n - mean * mean;
        if variance > 0.0 { variance.sqrt() } else { 0.0 }
    }

    fn reset(&mut self) {
        self.sum.reset();
        self.sum_sq.reset();
    }
}

/// Dynamic Momentum Index (DYMOI), Chande and Kroll's volatility-adaptive RSI.
///
/// Each bar the RSI period is `round(base_period / v)`, clamped to
/// `[min_period, max_period]`, where `v` is the ratio of the population standard deviation
/// of the price over `short_period` bars to that over `long_period` bars (1 when the long
/// deviation is about 0; `max_period` when `v` is about 0). A Wilder RSI is updated with that
/// changing period (`alpha = 1 / period`), its averages started at zero and divided by
/// `1 - beta^n` (with the current `beta`) until `beta^n` falls to `1e-10`. Output clamped to
/// `[0, 100]`.
///
/// No warm-up: the first input gives 50, and the deviations cover the prices so far until
/// their windows fill.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dymoi`.
///
/// Streaming: O(1) per update; memory O(short_period + long_period).
#[derive(Debug, Clone)]
pub struct DynamicMomentumIndex {
    base_period: usize,
    short_period: usize,
    long_period: usize,
    min_period: usize,
    max_period: usize,
    sd_short: WindowStdDev,
    sd_long: WindowStdDev,
    rsi: CompensatedRsi,
    count: usize,
    value: f64,
}

/// Short name for [`DynamicMomentumIndex`].
pub type DYMOI = DynamicMomentumIndex;

impl DynamicMomentumIndex {
    /// Default base RSI period.
    pub const DEFAULT_BASE_PERIOD: usize = 14;
    /// Default short deviation window.
    pub const DEFAULT_SHORT_PERIOD: usize = 5;
    /// Default long deviation window.
    pub const DEFAULT_LONG_PERIOD: usize = 10;
    /// Default smallest RSI period.
    pub const DEFAULT_MIN_PERIOD: usize = 3;
    /// Default largest RSI period.
    pub const DEFAULT_MAX_PERIOD: usize = 30;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if a
    ///   period is 1, `long_period <= short_period`, or `max_period < min_period`.
    pub fn new_checked(
        base_period: usize,
        short_period: usize,
        long_period: usize,
        min_period: usize,
        max_period: usize,
    ) -> IndicatorResult<Self> {
        check_period("base_period", base_period, 2)?;
        check_period("short_period", short_period, 2)?;
        check_period("long_period", long_period, 2)?;
        check_period("min_period", min_period, 2)?;
        check_period("max_period", max_period, 2)?;
        if long_period <= short_period {
            return Err(IndicatorError::InvalidParameter {
                name: "long_period",
                value: long_period as f64,
                reason: "must be > short_period",
            });
        }
        if max_period < min_period {
            return Err(IndicatorError::InvalidParameter {
                name: "max_period",
                value: max_period as f64,
                reason: "must be >= min_period",
            });
        }
        Ok(Self {
            base_period,
            short_period,
            long_period,
            min_period,
            max_period,
            sd_short: WindowStdDev::new(short_period),
            sd_long: WindowStdDev::new(long_period),
            rsi: CompensatedRsi::new(),
            count: 0,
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
    pub fn compute_slice(
        data: &[f64],
        base_period: usize,
        short_period: usize,
        long_period: usize,
        min_period: usize,
        max_period: usize,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(base_period, short_period, long_period, min_period, max_period)?, data))
    }
}

impl Default for DynamicMomentumIndex {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_BASE_PERIOD,
            Self::DEFAULT_SHORT_PERIOD,
            Self::DEFAULT_LONG_PERIOD,
            Self::DEFAULT_MIN_PERIOD,
            Self::DEFAULT_MAX_PERIOD,
        )
        .expect("default parameters are valid")
    }
}

impl Indicator for DynamicMomentumIndex {
    fn name(&self) -> &str {
        "DYMOI"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.sd_short.reset();
        self.sd_long.reset();
        self.rsi = CompensatedRsi::new();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for DynamicMomentumIndex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let short = self.sd_short.push(x);
        let long = self.sd_long.push(x);
        let v = if long > 1e-10 { short / long } else { 1.0 };
        let raw = if v > 1e-10 { (self.base_period as f64 / v).round() } else { self.max_period as f64 };
        let period = raw.min(self.max_period as f64).max(self.min_period as f64);
        let result = self.rsi.update(x, period);
        self.value = result.clamp(0.0, 100.0);
        self.value
    }
}

impl Display for DynamicMomentumIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DYMOI({}, {}, {}, {}, {})",
            self.base_period, self.short_period, self.long_period, self.min_period, self.max_period
        )
    }
}
