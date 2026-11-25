use std::fmt::Display;

use super::shared1::{check_max, run_values, RunSum};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Options for [`EfficiencyRatio::with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErOptions {
    /// The value when the ratio is undefined: the path is 0 (flat prices), fewer than two prices
    /// are in the window, or (without `partial_window`) the window is not full yet.
    pub undefined_value: f64,
    /// Compute over the prices seen so far until the window is full, instead of waiting.
    pub partial_window: bool,
}

impl Default for ErOptions {
    /// `undefined_value` 0 and no partial window.
    fn default() -> Self {
        Self { undefined_value: 0.0, partial_window: false }
    }
}

/// Kaufman Efficiency Ratio (ER).
///
/// The net move over `period` bars, `|price - price[period]|`, divided by the sum of the
/// `period` latest bar-to-bar moves `|price - price[1]|`: 1 is a straight trend and 0 pure
/// chop. The result is 0 when the noise sum is 0 and is clamped to `[0, 1]`.
///
/// No warm-up: the net move counts as 0 until `period` earlier prices exist, so the output
/// is 0 for the first `period` inputs.
///
/// [`EfficiencyRatio::with_options`] changes this: the value is `ErOptions::undefined_value` where the ratio is
/// undefined, a partial window can be used, nothing is clamped, and the path is summed afresh
/// from the oldest price on each update (O(period), bit-identical to a plain
/// `abs(last - first) / sum(abs(moves))` over the same prices).
///
/// Ported from mihakralj/pinescript (MIT), indicator `er`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct EfficiencyRatio {
    period: usize,
    prices: RingBuffer<f64>,
    noise: RunSum,
    value: f64,
    options: Option<ErOptions>,
}

/// Short name for [`EfficiencyRatio`].
pub type ER = EfficiencyRatio;

impl EfficiencyRatio {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 500;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_max(period, Self::MAX_PERIOD)?;
        Ok(Self { period, prices: RingBuffer::new(period + 1), noise: RunSum::new(period, false), value: f64::NAN, options: None })
    }

    /// Creates the indicator with [`ErOptions`] (see the type docs). `period` is the number of
    /// bar-to-bar moves, so the window holds `period + 1` prices.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `undefined_value` is not finite.
    pub fn with_options(period: usize, options: ErOptions) -> IndicatorResult<Self> {
        let mut er = Self::new_checked(period)?;
        if !options.undefined_value.is_finite() {
            return Err(crate::core::types::IndicatorError::InvalidParameter {
                name: "undefined_value",
                value: options.undefined_value,
                reason: "must be finite",
            });
        }
        er.options = Some(options);
        Ok(er)
    }

    /// Batch version of [`Self::with_options`].
    ///
    /// # Errors
    /// The same as [`Self::with_options`].
    pub fn compute_slice_with_options(data: &[f64], period: usize, options: ErOptions) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::with_options(period, options)?, data))
    }

    fn optioned(&self, o: ErOptions) -> f64 {
        let n = self.prices.len();
        if n < 2 || (!o.partial_window && !self.prices.is_full()) {
            return o.undefined_value;
        }
        let mut it = self.prices.iter();
        let first = it.next().unwrap_or(f64::NAN);
        let (mut prev, mut path) = (first, 0.0);
        for p in it {
            path += (p - prev).abs();
            prev = p;
        }
        if path > 0.0 { (prev - first).abs() / path } else { o.undefined_value }
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for EfficiencyRatio {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for EfficiencyRatio {
    fn name(&self) -> &str {
        "ER"
    }

    fn initialized(&self) -> bool {
        !self.prices.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.prices.is_empty()
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.noise.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for EfficiencyRatio {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, cur: f64) -> f64 {
        if !cur.is_finite() {
            return self.value;
        }
        let change = self.prices.latest().map_or(0.0, |p| (cur - p).abs());
        self.noise.push(change);
        self.prices.push(cur);
        if let Some(o) = self.options {
            self.value = self.optioned(o);
            return self.value;
        }
        let signal = if self.prices.is_full() { (cur - self.prices.oldest().unwrap_or(cur)).abs() } else { 0.0 };
        let noise = self.noise.sum();
        let result = if noise != 0.0 && noise.is_finite() { signal / noise } else { 0.0 };
        self.value = result.clamp(0.0, 1.0);
        self.value
    }
}

impl Display for EfficiencyRatio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ER({})", self.period)
    }
}
